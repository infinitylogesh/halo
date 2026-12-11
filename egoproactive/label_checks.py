"""Label, for every decision, how the user responded to the coach's most recent line: the ``$check$`` a round-6 row
writes between what it sees and what it decides.

A vision model (the teacher) reads what the student will see (the lines said so far, the current frames) and three
things the student never sees: frames of the 8 seconds that follow, a description of each segment, and the reference
coach's lines for the whole video. It answers with one of

    followed        the user has done what the line asks
    underway        the user is doing it now
    not_yet         the user is still, correctly, on an earlier step: the line was early
    not_followed    the user is doing something else, doing it wrongly, or idle
    no_action       the line asks for nothing (praise, a remark)

and a reason of at most 15 words that cites only what the student can see. A decision with no line said yet is
``nothing_pending`` and costs no call.

    label     one call per decision of a split, for the reference coach's lines or for a model's own rollout
    confirm   a second model looks at the not_followed rows again and writes the line the coach should say
    follow    for the not_yet rows: has the user moved on to another step of the task (then the coach follows them
              there at once, with a line for that step), or have they not started anything (then it waits)?
    report    counts, and how the labels sit around the scripted deviations ("Let's get back on track")

    python egoproactive/label_checks.py label --chunks ep_chunks.jsonl --frames_root data/frames_ep --split train \
        --narrations narr/train_qwen4.jsonl --rollout rollouts/train_free.jsonl --out checks/train_own.jsonl
"""

import argparse
import collections
import json
import os
import random
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_rows import frame_info  # noqa: E402
from narrate import Router, images, load_rows  # noqa: E402

STATUSES = ("followed", "underway", "not_yet", "not_followed", "no_action")
WORDS = {"followed": "followed", "underway": "underway", "not_yet": "not yet", "not_followed": "not followed",
         "no_action": "nothing pending", "nothing_pending": "nothing pending"}

LABEL_PROMPT = """You are annotating a first-person video of someone doing a hands-on task while a coach on their smart glasses gives short spoken guidance. The task: "{query}"

The coach has said these lines so far:
{lines}
The MOST RECENT line, said at t={last_t:.0f}s: "{last}"

It is now t={now:.0f}s. The images are in time order:
{image_note}

What an earlier annotator wrote about each segment since that line (it can be wrong: trust the images over it):
{notes}

The reference guide's lines for the whole task. This is the correct order of steps; the coach does not know the ones after now:
{plan}

First decide "on_plan" from the reference guide alone, ignoring the coach's lines: is what the person is doing NOW a step the reference guide gives at about this time, or the step just before it? "yes" or "no". The coach's lines can be early or wrong; the reference guide is always right about the order.

Then judge how the person has responded to the coach's MOST RECENT line, as of NOW:
- "followed": they have done what the line asks.
- "underway": they are doing it now, or are clearly starting it.
- "not_yet": they are not doing it, and on_plan is "yes": they are correctly doing the task's step for this moment, and the coach's line was early or was not the right step.
- "not_followed": they are not doing it, and on_plan is "no": they have left the task (doing something unrelated, doing the step wrongly, or idle).
- "no_action": the line asks for no action (praise, a remark).

"reason": at most 15 words in the coach's own voice, always calling the person "they", such as "I said to cut the liner, they are wiping the counter." Cite only the lines said and what is visible NOW. Never mention the images of what follows, the reference guide or the annotator.

Answer with JSON only: {{"on_plan": "yes|no", "status": "followed|underway|not_yet|not_followed|no_action", "reason": "..."}}"""

CONFIRM_PROMPT = """You are checking one moment of a first-person video of someone doing a hands-on task while a coach on their smart glasses gives short spoken guidance. The task: "{query}"

The coach has said these lines so far:
{lines}
The MOST RECENT line, said at t={last_t:.0f}s: "{last}"

It is now t={now:.0f}s. The images are in time order:
{image_note}

The reference guide's lines for the whole task (the correct order of steps; the coach does not know the ones after now):
{plan}

1. "status": how has the person responded to the MOST RECENT line, as of NOW?
   "followed" (done), "underway" (doing it now), "not_yet" (still correctly on an earlier step; the line was early),
   "not_followed" (doing something that is not the task's step at this point, doing it wrongly, or idle), "no_action" (the line asks for nothing).
2. "line": if and only if the status is "not_followed", the ONE short sentence the coach should say now to get the person back to the right step: friendly, concrete, at most 22 words, naming the object and the action. It must fit what is visible NOW and must not reveal steps beyond the next one. Otherwise "".
3. "reason": at most 15 words in the coach's own voice, citing only the lines said and what is visible NOW.

Answer with JSON only: {{"status": "...", "line": "...", "reason": "..."}}"""


FOLLOW_PROMPT = """You are annotating one moment of a first-person video of someone doing a hands-on task while a coach on their smart glasses gives short spoken guidance. The task: "{query}"

The coach has said these lines so far:
{lines}
The MOST RECENT line, said at t={last_t:.0f}s: "{last}"

It is now t={now:.0f}s. The images are in time order and all of them are from before NOW:
{image_note}

The coach's own note about what is visible NOW: "{obs}"
What an earlier annotator wrote about each segment since that line (it can be wrong: trust the images over it):
{notes}

The reference guide's lines for the whole task (the correct order of steps; the coach does not know the ones after now):
{plan}

1. "doing": what the person is doing NOW, at most 12 words. It must be visible in the last images and must not contradict the coach's note about NOW. Do not guess what they will do next.
2. "relation": how what they are doing NOW relates to the MOST RECENT line. A line can ask for several things; any one of them counts.
   "doing_it": they are doing some part of what the line asks, or finishing it (pressing a fold they were told to make, writing the name when told to address the envelope).
   "done_it": they have done what the line asks and are now on a later step.
   "other_step": they are actively working on a different step of this task that the line does not ask for, and they have not done what the line asks.
   "waiting": they have not started a step: pausing, looking around, walking, reaching for or putting away things.
   "off_task": they are doing something unrelated to the task, or doing a step wrongly.
   If it could be "doing_it" or "other_step", answer "doing_it".
3. "covered": "yes" if an EARLIER line of the coach (not the most recent one) already gives the guidance for what they are doing now, otherwise "no".
4. "line": if and only if covered is "no" and relation is "other_step" or "done_it": the ONE sentence the coach should say right now to follow the person onto the step they are on. Do not tell them to start or to fetch what they are already visibly doing or holding. {opener}, then say what comes right after it in the reference guide's order. Friendly and concrete, at most 24 words, naming the object and the action, in the style of the reference guide's lines. It must not repeat a line the coach already said, must not send them back to the most recent line unless that really is what comes right after, and must not reveal anything beyond that one next step. Otherwise "".
5. "reason": at most 15 words in the coach's own voice, always calling the person "they". Its first half restates the MOST RECENT line quoted above in a few words (that line, no other); its second half says what they are doing NOW, as in "doing". Such as "I said to spread the mix, but they are chopping herbs." or "I said to fold the corner, they are pressing the fold flat." Never mention the reference guide or the annotator.

Answer with JSON only: {{"doing": "...", "relation": "doing_it|done_it|other_step|waiting|off_task", "covered": "yes|no", "line": "...", "reason": "..."}}"""


OPENERS = ("Open with a short imperative tip for doing well what they are doing now, with no praise word",
           "Open by saying what to watch for in what they are doing now, with no praise word",
           "Open with a short imperative about what they are doing now (such as 'Keep ...' or 'Finish ...'), with no praise word",
           "Open with two or three words that accept what they are doing (such as 'Okay', 'That works', 'Good call')",
           "Open with the word 'Nice' and what they are doing")
RELATION_STATUS = {"doing_it": "underway", "done_it": "followed"}


def frames_between(frames_root, video_id, after, upto, n):
    """Up to n evenly spaced frames with after < time <= upto."""
    fps, total = frame_info(frames_root, video_id)
    idx = [k for k in range(total) if after + 1e-6 < k / fps <= upto + 1e-6]
    if len(idx) > n:
        step = (len(idx) - 1) / (n - 1) if n > 1 else 0
        idx = [idx[round(i * step)] for i in range(n)]
    return [os.path.join(frames_root, video_id, f"{k:05d}.jpg") for k in idx]


def frame_sets(frames_root, row, last_t, span, future=True, small=False):
    """(paths, note): frames since the line and before the current window, the current window, and what follows.
    ``small`` keeps it to 8 images, for a model that takes no more."""
    now, v = row["end"], row["video_id"]
    n_since, n_cur, n_next = (2, 4, 2) if small else (4, 8, 4)
    since = frames_between(frames_root, v, last_t, now - span, n_since) if now - span - last_t >= 1.5 else []
    cur = frames_between(frames_root, v, max(0.0, now - span), now, n_cur + (0 if since else n_since if small else 0))
    nxt = frames_between(frames_root, v, now, now + span, n_next) if future else []
    note = []
    if since:
        note.append(f"- the first {len(since)}: between the line and the last {span:.0f} seconds")
    note.append(f"- the next {len(cur)}: the last {span:.0f} seconds, ending NOW" if since else
                f"- the first {len(cur)}: the last {span:.0f} seconds, ending NOW")
    if nxt:
        note.append(f"- the last {len(nxt)}: the {span:.0f} seconds that FOLLOW now (for you only: the coach cannot see them)")
    return since + cur + nxt, "\n".join(note)


def parse_json(text):
    for cand in (text, "{" + text):  # some answers lose the opening brace
        try:
            return json.loads(re.search(r"\{.*\}", cand, re.S).group(0))
        except Exception:  # noqa: BLE001
            continue
    return None


def histories(by_video, rollout):
    """{(video, chunk): the lines said before this decision}: the reference coach's, or a rollout's own."""
    out = {}
    if not rollout:
        for v, rows in by_video.items():
            for r in rows:
                out[(v, r["chunk"])] = [{"t": h["t"], "text": h["text"]} for h in r["history"]]
        return out
    said = collections.defaultdict(list)
    for d in map(json.loads, open(rollout)):
        if d["pred"]:
            said[d["video_id"]].append({"chunk": d["chunk"], "t": d["t"], "text": d["line"]})
    for v, rows in by_video.items():
        lines = sorted(said.get(v, []), key=lambda s: s["chunk"])
        for r in rows:
            out[(v, r["chunk"])] = [{"t": s["t"], "text": s["text"]} for s in lines if s["chunk"] < r["chunk"]]
    return out


def plan_text(rows):
    return "\n".join(f"- t={r['end']:.0f}s: {r['answer']}" for r in rows if r["label"]) or "- (none)"


def lines_text(hist, cap=12):
    return "\n".join(f"- t={h['t']:.0f}s: {h['text']}" for h in hist[-cap:])


def run_calls(items, one, out_path, workers):
    done = set()
    if os.path.exists(out_path):
        done = {(d["video_id"], d["chunk"]) for d in map(json.loads, open(out_path)) if "status" in d}
        kept = [l for l in open(out_path) if "status" in json.loads(l)]
        open(out_path, "w").writelines(kept)
    todo = [it for it in items if (it["video_id"], it["chunk"]) not in done]
    print(f"{len(items)} decisions, {len(done)} already labelled, {len(todo)} to do", flush=True)
    fh, lock = open(out_path, "a"), threading.Lock()

    def wrapped(it):
        rec = one(it)
        with lock:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(wrapped, todo))
    fh.close()


def label(a):
    by_video = load_rows(a.chunks, a.frames_root, a.split)
    vids = sorted(by_video)[: a.limit_videos] if a.limit_videos else sorted(by_video)
    if a.videos:
        vids = [v for v in map(str.strip, open(a.videos)) if v in by_video]
    narr = {(d["video_id"], d["chunk"]): d["narration"] for d in map(json.loads, open(a.narrations))}
    hist = histories(by_video, a.rollout)
    router = Router(a.model, a.provider, a.reasoning, 300)
    source = f"own:{os.path.basename(a.rollout)}" if a.rollout else "reference"
    items = [dict(r, hist=hist[(v, r["chunk"])]) for v in vids for r in by_video[v]]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

    def one(r):
        base = {"video_id": r["video_id"], "chunk": r["chunk"], "t": r["end"], "source": source}
        if not r["hist"]:
            return dict(base, status="nothing_pending", on_plan="", reason="I have not given a step yet.", last_t=None,
                        last_line="")
        last = r["hist"][-1]
        rows = by_video[r["video_id"]]
        paths, note = frame_sets(a.frames_root, r, last["t"], a.span_s)
        notes = "\n".join(f"- t={x['end']:.0f}s: {narr.get((r['video_id'], x['chunk']), '(no description)')}"
                          for x in rows if last["t"] - 1e-6 <= x["end"] <= r["end"] + 1e-6)[-2500:]
        text, provider = router.ask(images(paths) + [{"type": "text", "text": LABEL_PROMPT.format(
            query=r["query"], lines=lines_text(r["hist"]), last_t=last["t"], last=last["text"].replace('"', "'"),
            now=r["end"], image_note=note, notes=notes or "- (none)", plan=plan_text(rows))}])
        rec = dict(base, last_t=last["t"], last_line=last["text"], model=a.model, provider=str(provider)[:60])
        got = parse_json(text)
        if got and got.get("status") in STATUSES:
            rec.update(status=got["status"], on_plan=str(got.get("on_plan", "")), reason=str(got.get("reason", ""))[:200])
        else:
            rec["error"] = (text or str(provider))[:200]
        return rec

    run_calls(items, one, a.out, a.workers)
    recs = [d for d in map(json.loads, open(a.out))]
    print(json.dumps({"source": source, **router.stats(), "errors": sum("error" in d for d in recs),
                      "status": dict(collections.Counter(d.get("status", "error") for d in recs).most_common())}))


def confirm(a):
    by_video = load_rows(a.chunks, a.frames_root, a.split)
    want = a.statuses.split(",")
    labels = [d for d in map(json.loads, open(a.labels)) if d.get("status") in want]
    if a.only:
        keep = {(d["video_id"], d["chunk"]) for d in map(json.loads, open(a.only)) if "status" in d}
        labels = [d for d in labels if (d["video_id"], d["chunk"]) in keep]
    if a.sample:  # the same number of each status, for a second model's blind look at the first one's labels
        rng, picked = random.Random(0), []
        for s in want:
            rows = sorted((d for d in labels if d["status"] == s), key=lambda d: (d["video_id"], d["chunk"]))
            picked += rng.sample(rows, min(a.sample, len(rows)))
        labels = picked
    if a.ref_labels:  # only where the user has also left the reference coach's line: elsewhere the own line was early
        ref = {(d["video_id"], d["chunk"]) for d in map(json.loads, open(a.ref_labels)) if d.get("status") == "not_followed"}
        labels = [d for d in labels if (d["video_id"], d["chunk"]) in ref]
    hist = histories(by_video, a.rollout)
    rows_at = {(v, r["chunk"]): r for v, rows in by_video.items() for r in rows}
    router = Router(a.model, a.provider, a.reasoning, a.max_tokens)
    items = [dict(rows_at[(d["video_id"], d["chunk"])], hist=hist[(d["video_id"], d["chunk"])], first=d) for d in labels]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

    def one(r):
        last = r["hist"][-1]
        paths, note = frame_sets(a.frames_root, r, last["t"], a.span_s, small=a.small)
        text, provider = router.ask(images(paths) + [{"type": "text", "text": CONFIRM_PROMPT.format(
            query=r["query"], lines=lines_text(r["hist"]), last_t=last["t"], last=last["text"].replace('"', "'"),
            now=r["end"], image_note=note, plan=plan_text(by_video[r["video_id"]]))}])
        rec = {"video_id": r["video_id"], "chunk": r["chunk"], "t": r["end"], "source": r["first"]["source"],
               "first_status": r["first"]["status"], "first_reason": r["first"]["reason"], "last_line": last["text"],
               "model": a.model}
        got = parse_json(text)
        if got and got.get("status") in STATUSES:
            rec.update(status=got["status"], line=str(got.get("line", "")).strip()[:300], reason=str(got.get("reason", ""))[:200])
        else:
            rec["error"] = (text or str(provider))[:200]
        return rec

    run_calls(items, one, a.out, a.workers)
    recs = [d for d in map(json.loads, open(a.out))]
    table = collections.Counter((d["first_status"], d.get("status", "error")) for d in recs)
    print(json.dumps({**router.stats(), "errors": sum("error" in d for d in recs),
                      "agree": round(sum(d.get("status") == d["first_status"] for d in recs) / max(1, len(recs)), 3),
                      "first_then_second": {f"{a_}>{b_}": n for (a_, b_), n in sorted(table.items())}}))


def follow(a):
    """A look at the rows where the user is not doing the coach's most recent line: ``moved_on`` (they are on another
    step of the task that no line of the coach covers, and ``line`` follows them there) or the first status again."""
    by_video = load_rows(a.chunks, a.frames_root, a.split)
    want = a.statuses.split(",")
    labels = [d for d in map(json.loads, open(a.labels)) if d.get("status") in want]
    if a.ref_speaks:  # only the decisions where the reference coach speaks ("yes") or stays silent ("no")
        spoken = {(v, r["chunk"]) for v, rows in by_video.items() for r in rows if r["label"]}
        labels = [d for d in labels if ((d["video_id"], d["chunk"]) in spoken) == (a.ref_speaks == "yes")]
    if a.sample:
        rng = random.Random(0)
        labels = rng.sample(sorted(labels, key=lambda d: (d["video_id"], d["chunk"])), min(a.sample, len(labels)))
    narr = {(d["video_id"], d["chunk"]): d["narration"] for d in map(json.loads, open(a.narrations))}
    hist = histories(by_video, a.rollout)
    rows_at = {(v, r["chunk"]): r for v, rows in by_video.items() for r in rows}
    router = Router(a.model, a.provider, a.reasoning, a.max_tokens)
    items = [dict(rows_at[(d["video_id"], d["chunk"])], hist=hist[(d["video_id"], d["chunk"])], first=d) for d in labels]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

    def one(r):
        last, rows = r["hist"][-1], by_video[r["video_id"]]
        # no frames from after now: a teacher that saw them described what the user does next, which the student's
        # frames do not show, and the check then contradicted the $see$ note
        paths, note = frame_sets(a.frames_root, r, last["t"], a.span_s, future=False)
        notes = "\n".join(f"- t={x['end']:.0f}s: {narr.get((r['video_id'], x['chunk']), '(no description)')}"
                          for x in rows if last["t"] - 1e-6 <= x["end"] <= r["end"] + 1e-6)[-2500:]
        text, provider = router.ask(images(paths) + [{"type": "text", "text": FOLLOW_PROMPT.format(
            obs=narr.get((r["video_id"], r["chunk"]), "(none)").replace('"', "'"),
            query=r["query"], lines=lines_text(r["hist"]), last_t=last["t"], last=last["text"].replace('"', "'"),
            now=r["end"], image_note=note, notes=notes or "- (none)", plan=plan_text(rows),
            opener=OPENERS[(sum(map(ord, r["video_id"])) + r["chunk"]) % len(OPENERS)])}])
        rec = {"video_id": r["video_id"], "chunk": r["chunk"], "t": r["end"], "source": r["first"]["source"],
               "first_status": r["first"]["status"], "first_reason": r["first"].get("reason", ""),
               "last_t": last["t"], "last_line": last["text"], "model": a.model}
        got = parse_json(text)
        if got and got.get("relation") in ("doing_it", "done_it", "other_step", "waiting", "off_task"):
            line = str(got.get("line") or "").strip()[:300]
            moved = got["relation"] == "other_step" and str(got.get("covered", "")).lower().startswith("n") and bool(line)
            # doing_it / done_it correct a first label that missed that the user is on the line (or past it)
            status = "moved_on" if moved else RELATION_STATUS.get(got["relation"], r["first"]["status"])
            if got["relation"] == "done_it" and str(got.get("covered", "")).lower().startswith("n"):
                rec["next_line"] = line  # past the line and on something no line covers: what to say if nothing else is due
            rec.update(status=status, kind=got["relation"],
                       covered=str(got.get("covered", "")), doing=str(got.get("doing", ""))[:160],
                       line=line if moved else "", reason=str(got.get("reason", ""))[:200])
        else:
            rec["error"] = (text or str(provider))[:200]
        return rec

    run_calls(items, one, a.out, a.workers)
    recs = [d for d in map(json.loads, open(a.out))]
    print(json.dumps({**router.stats(), "errors": sum("error" in d for d in recs),
                      "status": dict(collections.Counter(d.get("status", "error") for d in recs).most_common()),
                      "kind_covered": dict(collections.Counter(f"{d.get('kind')}/{d.get('covered')}" for d in recs).most_common())}))


def report(a):
    """Counts, and the scripted-deviation test: in the reference rows a "Let's get back on track" line answers a user
    who left the script, so not_followed should be far more common at those decisions than elsewhere."""
    by_video = load_rows(a.chunks, a.frames_root, a.split)
    rows_at = {(v, r["chunk"]): r for v, rows in by_video.items() for r in rows}
    for path in a.labels:
        recs = [d for d in map(json.loads, open(path)) if "status" in d]
        n = len(recs)
        out = {"file": os.path.basename(path), "n": n,
               "status": {k: round(c / n, 3) for k, c in collections.Counter(d["status"] for d in recs).most_common()}}
        dev = [d for d in recs if re.search(r"back on track", rows_at[(d["video_id"], d["chunk"])]["answer"] or "", re.I)
               and rows_at[(d["video_id"], d["chunk"])]["label"]]
        rest = [d for d in recs if d not in dev and d["status"] != "nothing_pending"]
        if dev:
            out["at_back_on_track_lines"] = {"n": len(dev), "not_followed": round(sum(d["status"] == "not_followed" for d in dev) / len(dev), 3)}
            out["elsewhere"] = {"n": len(rest), "not_followed": round(sum(d["status"] == "not_followed" for d in rest) / max(1, len(rest)), 3)}
        print(json.dumps(out))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("label", "confirm", "follow", "report"):
        p = sub.add_parser(name)
        p.add_argument("--chunks", required=True)
        p.add_argument("--frames_root", required=True)
        p.add_argument("--split", default="train")
        p.add_argument("--span_s", type=float, default=8.0)
        p.add_argument("--workers", type=int, default=16)
    for name, model, provider, reasoning in (
            ("label", "qwen/qwen4-35b-a3b", '{"quantizations": ["fp8", "bf16", "unknown"], "sort": "price"}', "off"),
            ("confirm", "google/gemini-4-hydrogen", "google-ai-studio/flex", "low"),
            ("follow", "Qwen/Qwen3.8-27B", "nebius", "off")):
        p = sub.choices[name]
        p.add_argument("--model", default=model)
        p.add_argument("--provider", default=provider)
        p.add_argument("--reasoning", default=reasoning)
        p.add_argument("--rollout", default="", help="a free-running output of eval_policy.py: label the model's own "
                                                      "lines, not the reference coach's")
        p.add_argument("--out", required=True)
    sub.choices["label"].add_argument("--narrations", required=True)
    f = sub.choices["follow"]
    f.add_argument("--narrations", required=True)
    f.add_argument("--labels", required=True, help="a label file: its not_yet rows are looked at")
    f.add_argument("--statuses", default="not_yet,not_followed",
                   help="first statuses to look at (an own-history not_followed row becomes not_yet in build_rows.py "
                        "unless the user has also left the reference coach's line)")
    f.add_argument("--sample", type=int, default=0, help="this many rows, not all")
    f.add_argument("--ref_speaks", default="", choices=["", "yes", "no"],
                   help="only decisions where the reference coach speaks (yes) or is silent (no)")
    f.add_argument("--max_tokens", type=int, default=400)
    sub.choices["label"].add_argument("--limit_videos", type=int, default=0)
    sub.choices["label"].add_argument("--videos", default="", help="a file of video ids, one a line: label only these")
    sub.choices["confirm"].add_argument("--labels", required=True, help="a label file: its not_followed rows are checked")
    sub.choices["confirm"].add_argument("--max_tokens", type=int, default=2048, help="room for the model's reasoning too")
    sub.choices["confirm"].add_argument("--small", action="store_true", help="8 images a call, not 16")
    sub.choices["confirm"].add_argument("--only", default="", help="a confirm output: look only at its rows")
    sub.choices["confirm"].add_argument("--statuses", default="not_followed", help="the statuses to look at again")
    sub.choices["confirm"].add_argument("--sample", type=int, default=0, help="this many rows of each status, not all")
    sub.choices["confirm"].add_argument("--ref_labels", default="",
                                        help="the reference coach's labels: keep rows not_followed there too")
    sub.choices["report"].add_argument("--labels", nargs="+", required=True)
    a = ap.parse_args()
    {"label": label, "confirm": confirm, "follow": follow, "report": report}[a.cmd](a)


if __name__ == "__main__":
    main()
