"""A second model looks at each remark of remarks.py and says whether it may be trained on.

A remark is kept only if it is true of the frames, is about what the person is already doing (not a new instruction),
does not give away a later step, is not generic, and (for a filler) the thing it approves is part of the task. A remark
that counts objects is dropped without a call: counting is where the student's eyes are weakest.

    python egoproactive/remarks_check.py --remarks remarks/full.jsonl --chunks ep_chunks.jsonl \
        --frames_root data/frames_ep --out remarks/full_checked.jsonl
"""

import argparse
import collections
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from label_checks import frame_sets, parse_json, plan_text, run_calls  # noqa: E402
from narrate import Router, images, load_rows  # noqa: E402

COUNT = re.compile(r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten|half|halfway|a couple|few)\b", re.I)
QUESTIONS = ("true", "already_doing", "new_instruction", "next_step", "generic", "on_task")

PROMPT = """You are checking one short remark that a coach on smart glasses wants to say to someone doing a hands-on task, seen in first-person video. The task: "{query}"

The coach's most recent instruction, said at t={last_t:.0f}s: "{last}"
It is now t={now:.0f}s. The images are in time order and all are from before NOW:
{image_note}

The reference guide's lines for the whole task (the correct order of steps):
{plan}

The remark the coach wants to say NOW: "{remark}"

Look at the images, then answer each question with "yes" or "no". Be strict: if you cannot clearly see it, the answer to 1 and 2 is "no".
1. "true": every object and action the remark mentions is clearly visible in the last images, and what it says about them is correct.
2. "already_doing": the remark is about the action the person is performing in the last images (how to do it, how it is going, or that it is fine).
3. "new_instruction": the remark tells the person to start something they are not doing, to fetch or use a tool they are not holding, or to do a different action.
4. "next_step": the remark gives or hints at a step that comes later in the reference guide than what the person is doing now.
5. "generic": the remark could be said about almost any task (it names no object or detail of this one).
6. "on_task": what the person is doing in the last images is a step of this task that the reference guide has, or a preparation one of its steps plainly needs. Tidying, using a phone, handling unrelated objects or another chore is "no".

Answer with JSON only: {{"seen": "at most 12 words: what the person is doing in the last images", "true": "yes|no", "already_doing": "yes|no", "new_instruction": "yes|no", "next_step": "yes|no", "generic": "yes|no", "on_task": "yes|no"}}"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--remarks", required=True)
    ap.add_argument("--chunks", required=True)
    ap.add_argument("--frames_root", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--span_s", type=float, default=8.0)
    ap.add_argument("--model", default="qwen/qwen4-35b-a3b")
    ap.add_argument("--provider", default='{"quantizations": ["fp8", "bf16", "unknown"], "sort": "price"}')
    ap.add_argument("--reasoning", default="off")
    ap.add_argument("--max_tokens", type=int, default=300)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    by_video = load_rows(a.chunks, a.frames_root, a.split)
    at = {(v, r["chunk"]): r for v, rows in by_video.items() for r in rows}
    items = [dict(at[(d["video_id"], d["chunk"])], rem=d) for d in map(json.loads, open(a.remarks))
             if d.get("status") not in (None, "none") and d.get("remark")]
    router = Router(a.model, a.provider, a.reasoning, a.max_tokens)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

    def one(r):
        d = r["rem"]
        rec = {**{k: d[k] for k in ("video_id", "chunk", "t", "check_status", "last_t", "last_line", "see", "remark")},
               "kind": d["status"], "checker": a.model}
        if COUNT.search(d["remark"]):
            return {**rec, "status": "drop", "why": "count"}
        paths, note = frame_sets(a.frames_root, r, d["last_t"], a.span_s, future=False, small=True)
        text, provider = router.ask(images(paths) + [{"type": "text", "text": PROMPT.format(
            query=r["query"], last_t=d["last_t"], last=d["last_line"].replace('"', "'"), now=r["end"], image_note=note,
            plan=plan_text(by_video[r["video_id"]]), remark=d["remark"].replace('"', "'"))}])
        got = parse_json(text)
        if not got or any(str(got.get(q, "")).lower()[:1] not in ("y", "n") for q in QUESTIONS):
            return {**rec, "error": (text or str(provider))[:200]}
        ans = {q: str(got[q]).lower().startswith("y") for q in QUESTIONS}
        why = [q for q in ("true", "already_doing") if not ans[q]] + \
              [q for q in ("new_instruction", "next_step", "generic") if ans[q]] + \
              (["off_task"] if d["status"] == "filler" and not ans["on_task"] else [])
        return {**rec, **ans, "seen": str(got.get("seen", ""))[:120], "status": "drop" if why else "keep",
                "why": ",".join(why)}

    run_calls(items, one, a.out, a.workers)
    recs = [d for d in map(json.loads, open(a.out))]
    by = collections.defaultdict(collections.Counter)
    for d in recs:
        by[d["kind"]][d.get("status", "error")] += 1
    why = collections.Counter(w for d in recs for w in d.get("why", "").split(",") if w)
    print(json.dumps({**router.stats(), "rows": len(recs), "by_kind": {k: dict(v) for k, v in by.items()},
                      "why": dict(why.most_common())}))


if __name__ == "__main__":
    main()
