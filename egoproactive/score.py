"""Score one model on EgoProactive with one command: serve it with vLLM, run eval_policy.py, print the summary.

    python egoproactive/score.py --data <dataset> --seed 0                      # the base model
    python egoproactive/score.py --data <dataset> --adapter <adapter> --seed 0  # the trained adapter
    python egoproactive/score.py --data <dataset> --base_model <merged> --seed 0  # merged weights (merge.py)

``--data`` and ``--adapter`` are each a local folder or a public HuggingFace repository ID. The data folder holds
``ep_chunks.jsonl`` (one row per decision, with its split), ``frames/<video_id>/NNNNN.jpg`` and
``narrations/<split>.jsonl``. ``--mode tf`` is the benchmark's own protocol (its starter kit's
run_generate_proactive.py): every decision gets the reference coach's earlier lines as history; ``--mode free``
gives the model its own earlier lines. Needs one GPU and
the vLLM build of the Halo image; it uses no token and uploads nothing. Outputs go to ``--out`` (default under
/tmp, outside the repository).
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE_MODEL = "google/gemma-4-26B-A4B-it"
ADAPTER_NAME = "ep"


def resolve(ref: str, repo_type: str, patterns=None) -> str:
    """A local folder as it is; anything else is downloaded from the Hub (public, no token)."""
    if os.path.isdir(ref):
        return ref
    from huggingface_hub import snapshot_download

    return snapshot_download(ref, repo_type=repo_type, allow_patterns=patterns)


def wait_healthy(proc, port: int, timeout_s: int = 2700) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"vllm serve exited with code {proc.returncode}")
        try:
            if urllib.request.urlopen(f"http://localhost:{port}/health", timeout=5).status == 200:
                return
        except Exception:  # noqa: BLE001
            time.sleep(5)
    raise TimeoutError("vllm serve did not become healthy")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder or HuggingFace dataset ID with ep_chunks.jsonl and frames/")
    ap.add_argument("--adapter", default="", help="folder or HuggingFace model ID of the LoRA adapter; empty: base")
    ap.add_argument("--base_model", default=BASE_MODEL)
    ap.add_argument("--split", default="eval")
    ap.add_argument("--mode", default="tf", choices=["tf", "free"],
                    help="tf: the reference coach's earlier lines as history (the benchmark's protocol); free: its own")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit_videos", type=int, default=0, help="score only the first N videos (a quick check)")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--out", default="/tmp/egoproactive_score")
    a = ap.parse_args()

    # Only the frames of the split's videos are downloaded (the whole set is 3.5 GB).
    meta = resolve(a.data, "dataset", ["ep_chunks.jsonl", "narrations/*"])
    vids = sorted({r["video_id"] for r in map(json.loads, open(os.path.join(meta, "ep_chunks.jsonl")))
                   if r["split"] == a.split})
    if a.limit_videos:
        vids = vids[: a.limit_videos]
    data = resolve(a.data, "dataset", ["ep_chunks.jsonl", "narrations/*"] + [f"frames/{v}/*" for v in vids])
    frames = os.path.join(data, "frames")
    for v in vids:  # eval_policy.py reads a video's frame rate and count from its .done file (frames are 2 per second)
        done = Path(frames, v, ".done")
        if not done.exists() or not done.read_text().strip():
            n = 1 + max(int(f.stem) for f in Path(frames, v).glob("*.jpg"))  # the set holds only the frames the eval reads
            done.write_text(json.dumps({"fps": 2.0, "size": 960, "n_frames": n}))
    adapter = resolve(a.adapter, "model") if a.adapter else ""
    serve = ["vllm", "serve", a.base_model, "--port", str(a.port), "--max-model-len", "8192",
             "--limit-mm-per-prompt", '{"image": 16}', "--gpu-memory-utilization", "0.90"]
    if adapter:
        serve += ["--enable-lora", "--max-lora-rank", "32", "--lora-modules", f"{ADAPTER_NAME}={adapter}"]
    os.makedirs(a.out, exist_ok=True)
    name = f"{a.split}_{'ep' if adapter else 'base'}_{a.mode}_s{a.seed}"
    prefix = os.path.join(a.out, name)
    proc = subprocess.Popen(serve, stdout=open(prefix + ".vllm.log", "w"), stderr=subprocess.STDOUT)
    try:
        wait_healthy(proc, a.port)
        cmd = [sys.executable, str(HERE / "eval_policy.py"), "--base_url", f"http://localhost:{a.port}/v1",
               "--model", ADAPTER_NAME if adapter else a.base_model, "--mode", a.mode, "--seed", str(a.seed),
               "--split", a.split, "--chunks", os.path.join(data, "ep_chunks.jsonl"), "--frames_root", frames,
               "--done", "--max_tokens", "192", "--out", prefix]
        if a.mode == "tf":  # what was seen at the earlier decisions comes from the released narrations
            cmd += ["--narrations", os.path.join(data, "narrations", f"{a.split}.jsonl")]
        if a.limit_videos:
            cmd += ["--limit_videos", str(a.limit_videos)]
        rc = subprocess.run(cmd).returncode
    finally:
        proc.terminate()
    if rc != 0:
        return rc
    s = json.load(open(prefix + ".summary.json"))
    print(name, json.dumps({k: s.get(k) for k in ("macro_f1", "macro_f1_ci95", "macro_f1_window", "speak_rate",
                                                   "precision", "recall", "repeat_rate", "malformed", "n")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
