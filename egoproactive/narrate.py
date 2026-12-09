"""One-sentence narrations of what the user is doing at each decision, written by a vision model from the same frames
the policy sees, and a blind check of how well a narrator is grounded.

    narrate   write a narration per segment of a split with one model (OpenRouter)
    check     judge narrations blind: is each accurate for its frames, and can the judge tell the segment it was
              written for from another moment of the same video (shown as sets A and B in random order)?

    python egoproactive/narrate.py narrate --chunks ep_chunks.jsonl --frames_root data/frames_ep --split dev \
        --per_video 5 --model qwen/qwen4-35b-a3b --out out/narr_qwen4.jsonl
    python egoproactive/narrate.py check --chunks ep_chunks.jsonl --frames_root data/frames_ep \
        --narrations out/narr_qwen4.jsonl out/narr_gemini.jsonl --out out/narr_check
"""

import argparse
import base64
import json
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_rows import frame_info, recent_frames  # noqa: E402

NARRATE_PROMPT = """{frames_note} The person wearing the camera is working on this: "{query}"
{context}
In ONE sentence of at most 20 words, say what the person is doing right now, in the latest frames: the action of their hands and the objects involved. Describe only what is visible. Give no advice and do not guess what comes next. If the hands are idle or out of view, say what is in view.

Answer with the sentence only."""

CHECK_PROMPT = """A sentence was written to describe what a person is doing in a few seconds of first-person video.
The person is working on this: "{query}"

Sentence: "{sentence}"

SET A is the first {n} images, SET B is the last {n} images. Each set is a few seconds of the same video, oldest first.

1. "match": which set does the sentence describe? "A", "B", "both" (it fits both equally) or "neither".
2. "accurate": judged against the set you picked (or set A if neither): is everything the sentence states visible there? "yes", "partly" (right objects but wrong or missing action, or one wrong detail) or "no".
3. "specific": does it name the actual action and objects, not something that would be true of most of this video? "yes" or "no".

Answer with JSON only: {{"match": "A|B|both|neither", "accurate": "yes|partly|no", "specific": "yes|no", "why": "<at most 15 words>"}}"""


def b64(path):
    with open(path, "rb") as fh:
        return base64.b64encode(fh.read()).decode()


def frame_paths(frames_root, video_id, now, n, span):
    fps, total = frame_info(frames_root, video_id)
    return [os.path.join(frames_root, video_id, f"{k:05d}.jpg") for k in recent_frames(fps, total, now, n, span)]


def images(paths):
    return [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64(p)}"}} for p in paths]


class Router:
    def __init__(self, model, provider, reasoning, max_tokens):
        from openai import OpenAI

        self.model, self.max_tokens = model, max_tokens
        self.lock, self.cost, self.calls, self.seconds, self.tokens = threading.Lock(), 0.0, 0, 0.0, 0
        self.out_tokens = 0
        if provider == "nebius":  # Nebius Token Factory serves the model itself: no routing, no cost in the answer
            self.client = OpenAI(base_url="https://api.tokenfactory.nebius.com/v1", api_key=os.environ["NEBIUS_API_KEY"])
            self.extra = {"chat_template_kwargs": {"enable_thinking": False}} if reasoning == "off" else {}
            return
        self.client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"])
        self.extra = {"usage": {"include": True}}
        if reasoning == "off":
            self.extra["reasoning"] = {"enabled": False}
        elif reasoning:
            self.extra["reasoning"] = {"effort": reasoning}
        if provider:
            self.extra["provider"] = json.loads(provider) if provider.startswith("{") else {"order": [provider], "allow_fallbacks": False}

    def ask(self, content):
        err = None
        for attempt in range(4):
            try:
                t0 = time.time()
                r = self.client.chat.completions.create(model=self.model, max_tokens=self.max_tokens, temperature=0.0,
                                                        messages=[{"role": "user", "content": content}],
                                                        extra_body=self.extra)
                with self.lock:
                    self.calls += 1
                    self.seconds += time.time() - t0
                    self.cost += float((r.usage.model_extra or {}).get("cost") or 0.0)
                    self.tokens += r.usage.prompt_tokens
                    self.out_tokens += r.usage.completion_tokens
                return (r.choices[0].message.content or "").strip(), (r.model_extra or {}).get("provider")
            except Exception as e:  # noqa: BLE001
                err = e
                time.sleep(3 * (attempt + 1))
        return "", f"ERROR {str(err)[:200]}"

    def stats(self):
        n = max(1, self.calls)
        return {"calls": self.calls, "cost_usd": round(self.cost, 4), "mean_seconds": round(self.seconds / n, 2),
                "mean_prompt_tokens": round(self.tokens / n), "prompt_tokens": self.tokens,
                "completion_tokens": self.out_tokens}


def load_rows(chunks, frames_root, split):
    rows = [r for r in map(json.loads, open(chunks)) if r["split"] == split]
    rows = [r for r in rows if os.path.exists(os.path.join(frames_root, r["video_id"], ".done"))]
    by_video = {}
    for r in rows:
        by_video.setdefault(r["video_id"], []).append(r)
    for v in by_video:
        by_video[v].sort(key=lambda r: r["chunk"])
    return by_video


def narrate(a):
    by_video = load_rows(a.chunks, a.frames_root, a.split)
    keep = None
    if a.same_as:  # only the segments another narration file holds
        keep = {(d["video_id"], d["chunk"]) for d in map(json.loads, open(a.same_as))}
    plan = {}
    for v, rows in sorted(by_video.items()):
        if a.per_video and len(rows) > a.per_video and not a.prev_narrations:
            step = (len(rows) - 1) / (a.per_video - 1)
            rows = [rows[round(i * step)] for i in range(a.per_video)]
        plan[v] = rows  # with earlier narrations in the prompt a video is narrated in order, every segment
    done = {}
    if os.path.exists(a.out):
        done = {(d["video_id"], d["chunk"]): d for d in map(json.loads, open(a.out)) if d.get("narration")}
    router = Router(a.model, a.provider, a.reasoning, a.max_tokens)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fh, lock, n_new = open(a.out, "a"), threading.Lock(), [0]

    def one(r, earlier):
        paths = frame_paths(a.frames_root, r["video_id"], r["end"], a.n_frames, a.span_s)
        past = []
        if a.past_frames:
            fps, total = frame_info(a.frames_root, r["video_id"])
            t0 = max(0.0, r["end"] - a.span_s)
            if t0 > 1.0:
                past = [os.path.join(a.frames_root, r["video_id"], f"{k:05d}.jpg")
                        for k in recent_frames(fps, total, t0, a.past_frames, a.past_span_s)]
        if past:
            note = (f"The first {len(past)} frames are from the {a.past_span_s:.0f} seconds before, for background only. "
                    f"The last {len(paths)} frames are the last {a.span_s:.0f} seconds of a first-person video, oldest first.")
        else:
            note = f"These {len(paths)} frames are the last {a.span_s:.0f} seconds of a first-person video, oldest first."
        ctx = []
        if a.coach_lines and r["history"]:
            ctx.append("A coach has told the person so far:\n" + "\n".join(f"- {h['t']:.0f}s: {h['text']}" for h in r["history"][-6:]))
        if earlier:
            ctx.append("Your earlier descriptions of this video (use the same names for the same objects):\n"
                       + "\n".join(f"- {t:.0f}s: {x}" for t, x in earlier[-a.prev_narrations:]))
        text, provider = router.ask(images(past + paths) + [{"type": "text", "text": NARRATE_PROMPT.format(
            frames_note=note, query=r["query"], context=("\n" + "\n\n".join(ctx) + "\n") if ctx else "")}])
        text = text.split("\n")[0].strip().strip('"')
        with lock:
            n_new[0] += 1
            fh.write(json.dumps({"video_id": r["video_id"], "chunk": r["chunk"], "t": r["end"], "query": r["query"],
                                 "narration": text, "model": a.tag or a.model, "provider": provider}, ensure_ascii=False) + "\n")
            fh.flush()
        return text

    def video(v):
        earlier = []
        for r in plan[v]:
            k = (r["video_id"], r["chunk"])
            if k in done:
                text = done[k]["narration"]
            elif keep is not None and k not in keep and not a.prev_narrations:
                continue
            else:
                text = one(r, earlier if a.prev_narrations else [])
            earlier.append((r["end"], text))

    with ThreadPoolExecutor(a.workers) as pool:
        list(pool.map(video, sorted(plan)))
    fh.close()
    print(json.dumps({"model": a.tag or a.model, "narrated": n_new[0], "already_done": len(done), **router.stats()}))


def check(a):
    by_video = load_rows(a.chunks, a.frames_root, a.split)
    items = []
    for path in a.narrations:
        for d in map(json.loads, open(path)):
            if d.get("narration"):
                items.append(dict(d, source=d["model"]))
    if a.same_as:
        keep = {(d["video_id"], d["chunk"]) for d in map(json.loads, open(a.same_as))}
        items = [it for it in items if (it["video_id"], it["chunk"]) in keep]
    rng = random.Random(a.seed)
    router = Router(a.judge, a.judge_provider, a.judge_reasoning, 2048)
    out_path = a.out + ".jsonl"
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fh, lock = open(out_path, "w"), threading.Lock()
    for it in items:  # the other moment and the A/B order are fixed per segment, so every narrator gets the same test
        rows = by_video[it["video_id"]]
        seg = random.Random(f"{a.seed}-{it['video_id']}-{it['chunk']}")
        far = [r for r in rows if abs(r["end"] - it["t"]) >= a.min_gap_s] or [r for r in rows if r["chunk"] != it["chunk"]]
        it["other_t"], it["truth"] = seg.choice(far)["end"], seg.choice(["A", "B"])
    rng.shuffle(items)

    def one(it):
        true_p = frame_paths(a.frames_root, it["video_id"], it["t"], a.check_frames, a.span_s)
        other_p = frame_paths(a.frames_root, it["video_id"], it["other_t"], a.check_frames, a.span_s)
        sets = true_p + other_p if it["truth"] == "A" else other_p + true_p
        text, _ = router.ask(images(sets) + [{"type": "text", "text": CHECK_PROMPT.format(
            query=it["query"], sentence=it["narration"].replace('"', "'"), n=a.check_frames)}])
        rec = {k: it[k] for k in ("source", "video_id", "chunk", "t", "other_t", "truth", "narration")}
        try:
            rec.update(json.loads(re.search(r"\{.*\}", text, re.S).group(0)))
        except Exception:  # noqa: BLE001
            rec["error"] = text[:200]
        with lock:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()

    with ThreadPoolExecutor(a.workers) as pool:
        list(pool.map(one, items))
    fh.close()
    recs = [d for d in map(json.loads, open(out_path)) if "match" in d]
    summ = {"judge": a.judge, **router.stats()}
    for src in sorted({d["source"] for d in recs}):
        s = [d for d in recs if d["source"] == src]
        n = len(s)
        words = [len(d["narration"].split()) for d in s]
        summ[src] = {"n": n, "picked_right_segment": round(sum(d["match"] == d["truth"] for d in s) / n, 3),
                     "picked_wrong_segment": round(sum(d["match"] in ("A", "B") and d["match"] != d["truth"] for d in s) / n, 3),
                     "fits_both": round(sum(d["match"] == "both" for d in s) / n, 3),
                     "fits_neither": round(sum(d["match"] == "neither" for d in s) / n, 3),
                     "accurate": round(sum(d["accurate"] == "yes" for d in s) / n, 3),
                     "partly": round(sum(d["accurate"] == "partly" for d in s) / n, 3),
                     "specific": round(sum(d["specific"] == "yes" for d in s) / n, 3),
                     "mean_words": round(sum(words) / n, 1)}
    json.dump(summ, open(a.out + ".summary.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("narrate", "check"):
        p = sub.add_parser(name)
        p.add_argument("--chunks", required=True)
        p.add_argument("--frames_root", required=True)
        p.add_argument("--split", default="dev")
        p.add_argument("--span_s", type=float, default=8.0)
        p.add_argument("--workers", type=int, default=12)
        p.add_argument("--out", required=True)
    n = sub.choices["narrate"]
    n.add_argument("--model", required=True)
    n.add_argument("--provider", default="", help="OpenRouter provider tag, or a JSON provider object")
    n.add_argument("--reasoning", default="off", help="off, or an effort: minimal | low | medium | high")
    n.add_argument("--max_tokens", type=int, default=512)
    n.add_argument("--n_frames", type=int, default=8)
    n.add_argument("--per_video", type=int, default=0, help="evenly spaced segments per video (0 = all)")
    n.add_argument("--same_as", default="", help="narrate only the segments this narration file holds")
    n.add_argument("--tag", default="", help="name written as the narrator, to tell variants of one model apart")
    n.add_argument("--prev_narrations", type=int, default=0, help="show this many of its own earlier narrations")
    n.add_argument("--coach_lines", action="store_true", help="show the reference coach's earlier lines")
    n.add_argument("--past_frames", type=int, default=0, help="also show this many frames from before the window")
    n.add_argument("--past_span_s", type=float, default=24.0)
    c = sub.choices["check"]
    c.add_argument("--narrations", nargs="+", required=True)
    c.add_argument("--judge", default="google/gemini-4-hydrogen")
    c.add_argument("--judge_provider", default="google-ai-studio/flex")
    c.add_argument("--judge_reasoning", default="low")
    c.add_argument("--check_frames", type=int, default=4, help="frames per set")
    c.add_argument("--min_gap_s", type=float, default=30.0, help="the other moment is at least this far away")
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--same_as", default="", help="judge only the segments this narration file holds")
    a = ap.parse_args()
    (narrate if a.cmd == "narrate" else check)(a)


if __name__ == "__main__":
    main()
