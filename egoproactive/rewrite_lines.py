"""Rewrite the coach's target lines so they read like speech, one episode per teacher call.

Why: "Time to ..." opens 18% of the reference lines, and under greedy decoding the round-7 model opened 51% of its
live lines with it. 67% of the reference lines carry a dash and 55% end in "!". The instruction in each line is
kept; only how it is said changes. A whole episode goes in one call so the teacher can vary the lines against
each other.

    python egoproactive/rewrite_lines.py --chunks ep_chunks.jsonl --split train --out lines_rewrite.jsonl

One record per video: {"video_id", "lines": [{"t", "old", "new", "kept"}]}; "kept" says why a rewrite was refused
and the old line (minus a leading "Time to") stands. build_rows applies the map to targets and to the dialog.
"""

import argparse
import collections
import json
import os
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_rows import stems  # noqa: E402
from label_checks import parse_json  # noqa: E402
from narrate import Router  # noqa: E402

PROMPT = """These are the lines a coach says through smart glasses while a person does a hands-on task, in the \
order they are said. The person asked: "{query}"
Each line comes with what the person was doing at that moment and how far they were with the coach's previous step.

{lines}

Rewrite every line the way a calm, friendly person standing next to them would say it out loud.

Keep in each line:
- the same instruction: every action, object, tool and amount it names. Add no step and no fact.
- its kind: a next step stays a next step, a tip stays a tip, a line that brings the person back to the task still \
does that, a closing line still closes.
- its length or less: one or two short sentences.

How to say it:
- Lead with the action in most lines. Never start a line with "Time to".
- When the previous step is still in progress, say the line as what comes after it, and tie it to the thing they \
are finishing right now. Word that differently each time.
- When a line repeats an earlier step on the other side or a second time, say that the way a person would, and \
keep its details.
- A line that brings the person back to the task must still say clearly that it is doing so.
- No opening word may start more than two lines, and lines next to each other never start alike.
- At most one dash in a line; prefer a comma or a new sentence.
{style}

Answer with JSON only: {{"lines": ["...", ...]}} with exactly {n} strings, in the same order."""

STYLES = {
    "plain": """- Keep it plain. A two-word acknowledgement of what they just finished is fine in at most one line in four, \
and never when the previous step is still in progress.
- At most one line in four ends with "!".
- Cut flourishes that carry no instruction ("let's get cooking", "nice and neat", "just right").""",
    "warm": """- Sound encouraging and personal, like a friend who is glad to be helping. About half of the lines carry a \
little warmth: a short, specific word of praise that names what they just finished, a reassurance, or a friendly \
aside. Put it at the start of some lines and at the end of others.
- Never praise a step that is still in progress or not started.
- Keep the warmth light: at most six extra words in a line, and at most one line in three ends with "!".
- Cut flourishes that are only filler, but a friendly closing remark may stay.""",
}

PREVIOUS = {"nothing_pending": "none given yet", "followed": "finished", "underway": "still in progress",
            "moved_on": "skipped, they are on another step", "not_yet": "not started",
            "not_followed": "not started, they have left the task"}

TIME_TO = re.compile(r"^\s*time to\s+", re.I)


def strip_time_to(line):
    """The rule-only fallback: 'Time to mix the feta—stir well!' -> 'Mix the feta—stir well!'"""
    out = TIME_TO.sub("", line)
    return out[:1].upper() + out[1:]


def refused(old, new, extra=2):
    """Why a rewritten line is not used, or ''. Length and shared content words guard against a changed instruction."""
    if not isinstance(new, str) or not new.strip():
        return "empty"
    if TIME_TO.match(new):
        return "starts with Time to"
    if len(new.split()) > 1.25 * len(old.split()) + extra:
        return "longer"
    a, b = stems(old), stems(new)
    if a and len(a & b) / len(a) < 0.5:
        return "content changed"
    return ""


def moments(rows_path):
    """(video_id, t) -> what the person is doing and the check status, from built training rows."""
    out = {}
    for r in map(json.loads, open(rows_path)):
        target = r["messages"][-1]["content"]
        target = target if isinstance(target, str) else target[0]["text"]
        seen = re.search(r"\$see\$(.*)", target)
        out[(r["video_id"], round(float(r["t"]), 1))] = (seen.group(1).strip() if seen else "", r.get("check_status") or "")
    return out


def episodes(chunks, split, only, at=None):
    at = at or {}
    by_video = collections.defaultdict(list)
    for r in map(json.loads, open(chunks)):
        if r["split"] == split and int(r["label"]) and (not only or r["video_id"] in only):
            by_video[r["video_id"]].append(r)
    return [{"video_id": v, "query": rs[0]["query"],
             "lines": [dict(zip(("doing", "status"), at.get((v, round(float(r["end"]), 1)), ("", ""))),
                            t=float(r["end"]), old=r["answer"]) for r in sorted(rs, key=lambda r: int(r["chunk"]))]}
            for v, rs in sorted(by_video.items())]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", required=True)
    ap.add_argument("--videos", default="", help="comma-separated video ids: only these")
    ap.add_argument("--rows", default="", help="built training rows, for what the person is doing at each line")
    ap.add_argument("--style", default="plain", choices=sorted(STYLES))
    ap.add_argument("--model", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--provider", default="nebius")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    eps = episodes(a.chunks, a.split, set(filter(None, a.videos.split(","))), moments(a.rows) if a.rows else None)
    done = {json.loads(l)["video_id"] for l in open(a.out)} if os.path.exists(a.out) else set()
    todo = [e for e in eps if e["video_id"] not in done]
    print(f"{len(eps)} episodes, {len(done)} already rewritten, {len(todo)} to do", flush=True)
    router, fh, lock = Router(a.model, a.provider, "off", 1500), open(a.out, "a"), threading.Lock()

    def one(ep):
        listed = "\n".join(
            f"{i + 1}. (t={l['t']:.0f}s) doing: {l['doing'] or 'unknown'} | previous step: "
            f"{PREVIOUS.get(l['status'], 'unknown')}\n   line: {l['old']}" for i, l in enumerate(ep["lines"]))
        text, _ = router.ask(PROMPT.format(query=ep["query"], lines=listed, n=len(ep["lines"]), style=STYLES[a.style]))
        new = (parse_json(text) or {}).get("lines") or []
        if len(new) != len(ep["lines"]):
            new = [None] * len(ep["lines"])
        for l, n in zip(ep["lines"], new):
            l["kept"] = refused(l["old"], n, extra=8 if a.style == "warm" else 2)
            l["new"] = strip_time_to(l["old"]) if l["kept"] else n.strip()
        with lock:
            fh.write(json.dumps(ep, ensure_ascii=False) + "\n")
            fh.flush()

    with ThreadPoolExecutor(a.workers) as pool:
        list(pool.map(one, todo))
    fh.close()
    recs = [json.loads(l) for l in open(a.out)]
    lines = [l for r in recs for l in r["lines"]]
    first = collections.Counter(" ".join(re.sub(r"[^a-z' ]", " ", l["new"].lower()).split()[:2]) for l in lines)
    print(json.dumps({"episodes": len(recs), "lines": len(lines), "refused": collections.Counter(l["kept"] for l in lines if l["kept"]),
                      "top_openers": first.most_common(6), **router.stats()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
