"""Short remarks for the moments the coach is silent today: a teacher pass over built training rows.

A round-8 row either gives a step ($interrupt$) or says nothing ($silent$), so a session is quiet for as long as a
step takes. This pass looks at the silent rows (and the rows where the user moved on to another step) and writes, only
where there is something specific to say, one short remark of one of these kinds:

    tip        how to do well what they are doing now
    progress   what is visibly done or left of the current step
    caution    something about to go wrong
    encourage  they did what the last line asked: a word of praise that names what they did
    filler     they are on a different step than the last line asked, and it is a valid step: say that it is fine
    none       nothing specific to say (the usual answer)

The teacher sees the frames up to now (none from after), the row's own $see$ and $check$ lines, what the coach has said,
and the reference guide's lines. It never gives the next step: that stays the job of $interrupt$.

    python egoproactive/remarks.py --rows rows/ep_train_r8b_own_r8_native.jsonl --chunks ep_chunks.jsonl \
        --frames_root data/frames_ep --videos 30 --out remarks/pilot.jsonl
"""

import argparse
import collections
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from label_checks import frame_sets, lines_text, parse_json, plan_text, run_calls  # noqa: E402
from narrate import Router, images, load_rows  # noqa: E402

SAID = re.compile(r"t=(\d+(?:\.\d+)?)s:.*?said: (.+)$", re.M)
KINDS = ("tip", "progress", "caution", "encourage", "filler", "none")
ALLOWED = {"underway": ("tip", "progress", "caution"), "followed": ("encourage", "tip", "caution"),
           "not_yet": ("filler", "caution"), "not_followed": ("filler", "caution"), "moved_on": ("filler",)}

PROMPT = """You are writing for a coach who speaks through smart glasses to someone doing a hands-on task, seen in first-person video. The task: "{query}"

The coach has said these lines so far:
{lines}
The MOST RECENT line, said at t={last_t:.0f}s: "{last}"

It is now t={now:.0f}s. The images are in time order and all are from before NOW:
{image_note}

The coach's own note about what is visible NOW: "{see}"
The coach's own judgement of how the person responded to the most recent line: "{check}"

The reference guide's lines for the whole task (the correct order of steps; the person has not heard the ones after now):
{plan}

Right now the coach is going to stay quiet. Decide whether a good human coach standing next to this person would instead say ONE short remark at this moment. A remark is worth saying only when it is specific to what the images show now and tells the person something useful about the task; otherwise answer "none". When the person is visibly in the middle of the action, a useful remark exists about one time in three.

Where to find something useful to say while they are working: compare the coach's most recent line with the reference guide's line for the same step. If the guide gives a detail the coach left out (an amount, a time, a direction, how firmly, how to tell it is done) and it applies to what they are doing right now, that detail is a good "tip". What the images show of how far along they are is a good "progress".

Kinds you may choose here: {allowed}, or "none".
- "tip": how to do well the thing they are doing right now (a detail of technique, amount, direction, pressure, time). Only if they are visibly doing it.
- "progress": what is visibly done or still left of the step they are on ("two corners left", "one more slice").
- "caution": something visibly about to go wrong.
- "encourage": they have just done what the most recent line asked. A few words of praise that name what they did well. Use it sparingly.
- "filler": they are working on a different step than the most recent line asked, and that step is a correct part of THIS task: the reference guide has it, or it is a preparation that step plainly needs (fetching its tool, clearing its surface). Tell them it is fine and name what they are doing, so they know the coach is following them. Never send them back. If what they are doing is not part of this task (a phone, notes, tidying something else, another chore), it is not a filler: answer "none".

Rules for the remark:
- 3 to 9 words, spoken, friendly, plain. No exclamation marks.
- It must be true of the last images and must not contradict the coach's note about NOW. Name only objects you can clearly see.
- It must NOT give or hint at the next step, and must NOT repeat or reword anything the coach already said.
- No generic filler such as "keep going", "you're doing great", "nice work", "almost there" on their own: if that is all there is to say, answer "none".

Answer with JSON only: {{"kind": "{kinds}", "remark": "...", "about": "at most 10 words: what in the images the remark refers to"}}"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True, help="built training rows (their $see$ and $check$ lines are used)")
    ap.add_argument("--chunks", required=True)
    ap.add_argument("--frames_root", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--span_s", type=float, default=8.0)
    ap.add_argument("--min_quiet_s", type=float, default=6.0, help="no remark sooner than this after the last line")
    ap.add_argument("--videos", type=int, default=0, help="this many videos, not all")
    ap.add_argument("--model", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--provider", default="nebius")
    ap.add_argument("--reasoning", default="off")
    ap.add_argument("--max_tokens", type=int, default=300)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    by_video = load_rows(a.chunks, a.frames_root, a.split)
    at = {(v, r["chunk"]): r for v, rows in by_video.items() for r in rows}
    built = [r for r in map(json.loads, open(a.rows)) if (r["video_id"], r["chunk"]) in at]
    if a.videos:
        keep = set(random.Random(0).sample(sorted({r["video_id"] for r in built}), a.videos))
        built = [r for r in built if r["video_id"] in keep]
    items = []
    for r in built:
        target = r["messages"][-1]["content"][0]["text"]
        said = [{"t": float(t), "text": x.strip()} for t, x in SAID.findall(r["messages"][1]["content"][-1]["text"])]
        status = r.get("check_status")
        silent = target.rstrip().endswith("$silent$")
        if status not in ALLOWED or not said or not (silent or status == "moved_on"):
            continue
        base = at[(r["video_id"], r["chunk"])]
        if base["end"] - said[-1]["t"] < a.min_quiet_s:
            continue
        see = re.search(r"\$see\$(.*)", target)
        check = re.search(r"\$check\$(.*)", target)
        items.append(dict(base, said=said, status=status, see=see.group(1).strip() if see else "",
                          check=check.group(1).strip() if check else "", target=target))
    print(f"{len(built)} rows, {len(items)} candidates", dict(collections.Counter(i["status"] for i in items)), flush=True)
    router = Router(a.model, a.provider, a.reasoning, a.max_tokens)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

    def one(r):
        last = r["said"][-1]
        paths, note = frame_sets(a.frames_root, r, last["t"], a.span_s, future=False)
        allowed = ALLOWED[r["status"]]
        text, provider = router.ask(images(paths) + [{"type": "text", "text": PROMPT.format(
            query=r["query"], lines=lines_text(r["said"]), last_t=last["t"], last=last["text"].replace('"', "'"),
            now=r["end"], image_note=note, see=r["see"].replace('"', "'"), check=r["check"].replace('"', "'"),
            plan=plan_text(by_video[r["video_id"]]), allowed=", ".join(f'"{k}"' for k in allowed),
            kinds="|".join(allowed + ("none",)))}])
        rec = {"video_id": r["video_id"], "chunk": r["chunk"], "t": r["end"], "check_status": r["status"],
               "last_t": last["t"], "last_line": last["text"], "see": r["see"], "check": r["check"],
               "was_silent": r["target"].rstrip().endswith("$silent$"), "model": a.model}
        got = parse_json(text)
        if got and got.get("kind") in KINDS:
            remark = str(got.get("remark") or "").strip()
            kind = got["kind"] if got["kind"] in allowed and 2 <= len(remark.split()) <= 12 else "none"
            rec.update(status=kind, remark=remark if kind != "none" else "", about=str(got.get("about", ""))[:120])
        else:
            rec["error"] = (text or str(provider))[:200]
        return rec

    run_calls(items, one, a.out, a.workers)
    recs = [d for d in map(json.loads, open(a.out))]
    by = collections.defaultdict(collections.Counter)
    for d in recs:
        by[d["check_status"]][d.get("status", "error")] += 1
    print(json.dumps({**router.stats(), "rows": len(recs), "by_check": {k: dict(v) for k, v in by.items()}}))


if __name__ == "__main__":
    main()
