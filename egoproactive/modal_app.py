"""Run the EgoProactive jobs on Modal with Halo's released image.

    modal run egoproactive/modal_app.py::sft --config egoproactive/configs/sft-gemma4-e4b-ep-lora.yaml \
        --overrides "--max_steps=10 --output_dir=/mnt/halo/checkpoints/smoke"

The jobs run the Halo that the image holds at /workspace; this folder is copied beside it, so the configs and
scripts here are the checkout's own. Data, caches and checkpoints live on the Modal volume `halo-ep` at /mnt/halo.
"""

import json
import shlex
import subprocess
from pathlib import Path

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.1"
HERE = Path(__file__).resolve().parent

app = modal.App("halo-egoproactive")
image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
            "HALO_IN_CONTAINER": "1",
            "WANDB_PROJECT": "halo-egoproactive",
        }
    )
    .add_local_dir(str(HERE), "/workspace/egoproactive", ignore=["__pycache__", "*.pyc", "data", "outputs"])
)
volume = modal.Volume.from_name("halo-ep", create_if_missing=True, version=2)
# Weights & Biases key for runs whose config sets report_to: wandb (modal secret create wandb WANDB_API_KEY=...).
wandb_secret = modal.Secret.from_name("wandb")


def _run(cmd: list[str]) -> int:
    print("+", " ".join(shlex.quote(c) for c in cmd), flush=True)
    return subprocess.run(cmd, cwd="/workspace").returncode


def _resume_flag(config: str, overrides: str) -> list[str]:
    """Modal can restart a container mid-run (preemption), and Halo refuses an output folder that already holds
    checkpoints: continue from the latest one there."""
    import re

    import yaml

    if "resume_from_checkpoint" in overrides:
        return []
    m = re.search(r"--output_dir[= ](\S+)", overrides)
    out = m.group(1) if m else (yaml.safe_load((Path("/workspace") / config).read_text()) or {}).get("output_dir")
    found = sorted(Path(out).glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1])) if out else []
    return [f"--resume_from_checkpoint={found[-1]}"] if found else []


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=8 * 3600, cpu=8, memory=98304,
              secrets=[wandb_secret])
def sft_job(config: str, overrides: str = "", kind: str = "sft") -> int:
    for sub in ("hf", "hf/datasets", "tmp", "checkpoints"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)
    # GPU memory and load every 30 s, to size a run on a bigger model from its first steps
    watch = subprocess.Popen("nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu "
                             "--format=csv,noheader -l 30 | sed -u 's/^/[gpu] /'", shell=True)
    rc = _run(["halo", "launch", kind, config, "-n", "1", *shlex.split(overrides), *_resume_flag(config, overrides)])
    watch.terminate()
    volume.commit()
    return rc


@app.function(image=image, volumes={"/mnt/halo": volume}, timeout=2 * 3600, cpu=8, memory=65536,
              secrets=[wandb_secret])
def shell_job(command: str) -> int:
    """One shell command in the image with the volume mounted: inspect data, list checkpoints."""
    rc = subprocess.run(command, shell=True, cwd="/workspace").returncode
    volume.commit()
    return rc


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=3 * 3600, cpu=16, memory=131072,
              secrets=[modal.Secret.from_name("huggingface-secret")])
def merge_job(adapter: str, out: str, repo: str = "", base_model: str = "google/gemma-4-26B-A4B-it") -> int:
    """merge.py on the volume, then (with ``repo``) upload the merged folder to that HuggingFace model repo."""
    import os

    print("HF token variables set:", [k for k in os.environ if "HF" in k or "HUGGING" in k], flush=True)
    if not Path(out, "config.json").exists():
        rc = _run(["python", "/workspace/egoproactive/merge.py", "--adapter", adapter, "--out", out,
                   "--base_model", base_model])
        volume.commit()
        if rc != 0:
            return rc
    if repo:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(repo, repo_type="model", private=True, exist_ok=True)
        api.upload_folder(repo_id=repo, folder_path=out, repo_type="model", commit_message="Merged weights")
        print("uploaded to", repo, flush=True)
    return 0


@app.local_entrypoint()
def merge(adapter: str, out: str, repo: str = ""):
    rc = merge_job.remote(adapter, out, repo)
    if rc != 0:
        raise SystemExit(rc)


# --- Serving and scoring: one vLLM server answers for the base model and for the adapter -------------------------

VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.1"
BASE_MODEL = "google/gemma-4-E4B-it"
ADAPTER_NAME = "ep"

vllm_image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    .env({"VLLM_SERVER_DEV_MODE": "0", "HF_HOME": "/mnt/halo/hf"})
    .add_local_dir(str(HERE), "/opt/egoproactive", ignore=["__pycache__", "*.pyc", "data", "outputs"])
)


def _serve_command(adapter: str, lora_rank: int, port: int = 8000, image_tokens: int = 0,
                   base_model: str = "") -> list[str]:
    """``image_tokens``: Gemma 4's vision tokens per image (70, 140, 280, 560 or 1120); 0 keeps the model's 280.
    ``base_model``: the model the adapter was trained on, when it is not the E4B."""
    cmd = ["vllm", "serve", base_model or BASE_MODEL, "--port", str(port), "--max-model-len", "8192",
           "--limit-mm-per-prompt", '{"image": 16}', "--gpu-memory-utilization", "0.90"]
    if image_tokens:
        cmd += ["--mm-processor-kwargs", json.dumps({"max_soft_tokens": image_tokens})]
    if adapter:
        cmd += ["--enable-lora", "--max-lora-rank", str(lora_rank), "--lora-modules", f"{ADAPTER_NAME}={adapter}"]
    return cmd


def _wait_healthy(proc, port: int = 8000, timeout_s: int = 2700) -> None:
    import time
    import urllib.request

    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"vllm serve exited with code {proc.returncode}")
        try:
            if urllib.request.urlopen(f"http://localhost:{port}/health", timeout=5).status == 200:
                print(f"server healthy after {time.time() - t0:.0f}s", flush=True)
                return
        except Exception:  # noqa: BLE001
            time.sleep(5)
    raise TimeoutError("vllm serve did not become healthy")


@app.function(image=vllm_image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=3 * 3600, cpu=16, memory=65536)
def eval_job(adapter: str = "", runs: str = "", tag: str = "run", lora_rank: int = 32, image_tokens: int = 0,
             frames: str = "frames_ep", base_model: str = "") -> dict:
    """Serve the base (and the adapter at ``adapter``, a checkpoint folder on the volume) and run a list of scorings.
    ``runs`` is JSON: [{"name", "model": "base"|"ep", "mode": "tf"|"free", "split", "seed", "extra": "<more flags>"}]."""
    import json

    proc = subprocess.Popen(_serve_command(adapter, lora_rank, image_tokens=image_tokens, base_model=base_model))
    out = {}
    try:
        _wait_healthy(proc)
        for run in json.loads(runs):
            served = (base_model or BASE_MODEL) if run.get("model", "ep") == "base" or not adapter else ADAPTER_NAME
            prefix = f"/mnt/halo/eval/{tag}/{run['name']}"
            cmd = ["python3", "/opt/egoproactive/eval_policy.py", "--model", served, "--mode", run.get("mode", "free"),
                   "--seed", str(run.get("seed", 0)), "--split", run.get("split", "eval"),
                   "--chunks", "/mnt/halo/data/ep_chunks.jsonl", "--frames_root", f"/mnt/halo/data/{frames}",
                   "--out", prefix, *shlex.split(run.get("extra", ""))]
            print("+", " ".join(cmd), flush=True)
            if subprocess.run(cmd).returncode == 0:
                out[run["name"]] = json.load(open(prefix + ".summary.json"))
            volume.commit()
    finally:
        proc.terminate()
        volume.commit()
    return out


@app.cls(image=vllm_image, gpu="H100", volumes={"/mnt/halo": volume}, scaledown_window=600, timeout=3600, cpu=8,
         memory=65536)
@modal.concurrent(max_inputs=16)
class Policy:
    """The model behind the live demo: one decision per call. `modal deploy egoproactive/modal_app.py`, then call it
    with the caller's own Modal credentials (no public address): egoproactive/demo/server.py does. The container
    stops ten minutes after its last call."""

    adapter: str = modal.parameter(default="")
    image_tokens: int = modal.parameter(default=0)
    base_model: str = modal.parameter(default="")  # the model the adapter was trained on, when it is not the E4B

    @modal.enter()
    def start(self):
        self.proc = subprocess.Popen(_serve_command(self.adapter, 32, image_tokens=self.image_tokens,
                                                    base_model=self.base_model))
        _wait_healthy(self.proc)

    @modal.method()
    def decide(self, messages: list, model: str = ADAPTER_NAME, max_tokens: int = 64, temperature: float = 0.0,
               logprobs: bool = False, prefill: str = "") -> dict:
        """One answer. ``logprobs`` also returns the per-token alternatives (for P(speak)); ``prefill`` starts the
        answer with that text and lets the model continue it."""
        import json
        import time
        import urllib.request

        served = (self.base_model or BASE_MODEL) if model == "base" or not self.adapter else ADAPTER_NAME
        req = {"model": served, "messages": messages, "max_tokens": max_tokens, "temperature": temperature}
        if logprobs:
            req.update(logprobs=True, top_logprobs=10)
        if prefill:
            req["messages"] = messages + [{"role": "assistant", "content": prefill}]
            req.update(continue_final_message=True, add_generation_prompt=False)
        body = json.dumps(req).encode()
        t0 = time.time()
        req = urllib.request.Request("http://localhost:8000/v1/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            out = json.loads(resp.read())
        choice = out["choices"][0]
        return {"text": prefill + (choice["message"]["content"] or ""), "model": served,
                "logprobs": (choice.get("logprobs") or {}).get("content") if logprobs else None,
                "server_seconds": round(time.time() - t0, 3), "prompt_tokens": out.get("usage", {}).get("prompt_tokens")}

    @modal.exit()
    def stop(self):
        self.proc.terminate()


@app.local_entrypoint()
def evaluate(adapter: str = "", models: str = "base,ep", modes: str = "tf,free", seeds: str = "0",
             split: str = "eval", tag: str = "run", extra: str = "", runs: str = "", image_tokens: int = 0,
             frames: str = "frames_ep", base_model: str = ""):
    """Score models x modes x seeds on a split, or pass ``runs`` (JSON, see eval_job) for anything else."""
    import json

    if not runs:
        runs = json.dumps([{"name": f"{split}_{m}_{mode}_s{s}", "model": m, "mode": mode, "split": split, "seed": int(s),
                            "extra": extra}
                           for m in models.split(",") if m == "base" or adapter
                           for mode in modes.split(",") for s in seeds.split(",")])
    res = eval_job.remote(adapter, runs, tag, 32, image_tokens, frames, base_model)
    keys = ("macro_f1", "macro_f1_ci95", "speak_rate", "precision", "recall", "repeat_rate", "auc", "best_threshold",
            "macro_f1_best_threshold", "threshold", "no_probability", "no_observation", "malformed", "n",
            "checks", "check_agreement", "check_not_followed",
            "mean_latency_s")
    for name, s in res.items():
        print(name, json.dumps({k: s.get(k) for k in keys}))
    if res:
        print("baselines", json.dumps(next(iter(res.values()))["baselines"]))


@app.function(image=vllm_image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=3 * 3600, cpu=16, memory=65536)
def score_job(args: str) -> int:
    """score.py, the one-command scorer, as the judges run it: `modal run ...::score --args "--data ... --seed 0"`."""
    return subprocess.run(["python3", "/opt/egoproactive/score.py", *shlex.split(args)]).returncode


@app.local_entrypoint()
def score(args: str):
    rc = score_job.remote(args)
    if rc != 0:
        raise SystemExit(rc)


@app.local_entrypoint()
def sft(config: str, overrides: str = ""):
    rc = sft_job.remote(config, overrides)
    if rc != 0:
        raise SystemExit(rc)


@app.local_entrypoint()
def grpo(config: str, overrides: str = ""):
    """Offline GRPO (halo launch grpo/offline) on one H100."""
    rc = sft_job.remote(config, overrides, "grpo/offline")
    if rc != 0:
        raise SystemExit(rc)


@app.local_entrypoint()
def shell(command: str):
    rc = shell_job.remote(command)
    if rc != 0:
        raise SystemExit(rc)
