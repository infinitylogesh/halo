"""Round 8: reword the coach's lines in built training rows, and mark the end of a task.

Why reword: "Time to ..." opens 18% of the reference lines, and under greedy decoding the round-7 model opened 51%
of its live lines with it; 67% of the reference lines carry a dash and 55% end in "!". The teacher gets one
episode per call (every line a rows file shows for a video, as a target or as something said earlier), with what
the person was doing at each line and whether the previous step was finished, and rewrites how each line is said.
The instruction in a line is kept. A rewrite that is empty, much longer, or shares under half of the content words
is refused, and the old line stands without its "Time to".

Why "all done": after the last step is finished the reference coach is silent and the check says "followed", so
the model had no state for a finished task and proposed an old step again at every decision. A silent decision
after the reference coach's final line whose check is "followed" now reads "all done".

    python egoproactive/rewrite_lines.py rewrite --rows rows/ep_train_chk3_ref_native.jsonl --style warm \
        --out checks/rewrite_ref_warm.jsonl
    python egoproactive/rewrite_lines.py apply --rows rows/ep_train_chk3_ref_native.jsonl \
        --map checks/rewrite_ref_warm.jsonl --chunks ep_chunks.jsonl --out rows/ep_train_r8_ref_native.jsonl

The map has one record per video: {"video_id", "query", "lines": [{"t", "old", "new", "kept", "status"}]}.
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
from build_rows import SYSTEM_PROMPT_DONE, SYSTEM_PROMPT_FOLLOW, stems  # noqa: E402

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
- At most one dash in a line, and no semicolons or colons: use a comma or a new sentence.
{style}

Answer with JSON only: {{"lines": ["...", ...]}} with exactly {n} strings, in the same order."""

STYLES = {
    "plain": """- Keep it plain. A two-word acknowledgement of what they just finished is fine in at most one line in four, \
and only where the previous step is marked finished.
- At most one line in four ends with "!".
- Cut flourishes that carry no instruction ("let's get cooking", "nice and neat", "just right").""",
    "warm": """- Sound encouraging and personal, like a friend who is glad to be helping. About one line in three carries a \
little warmth: a short, specific word of praise that names what they just finished, a reassurance, or a friendly \
aside. Put it at the start of some lines and at the end of others.
- Praise only where the previous step is marked finished. Where it is still in progress, not started or unknown, \
give no praise at all.
- Say that the task is done only in a line that already says so.
- Keep the warmth light: at most six extra words in a line, and at most one line in three ends with "!".
- Cut flourishes that are only filler, but a friendly closing remark may stay.""",
}

PREVIOUS = {"nothing_pending": "none given yet", "followed": "finished", "underway": "still in progress",
            "moved_on": "skipped, they are on another step", "not_yet": "not started",
            "not_followed": "not started, they have left the task"}

TIME_TO = re.compile(r"^\s*time to\s+", re.I)
PRAISE = re.compile(r"^(nice|great|good|perfect|awesome|lovely|excellent|well done|nicely done|beautiful|wonderful|"
                    r"you're doing|you are doing|looking good|that's it|there you go|all done|all set)\b", re.I)
FIRST_SENTENCE = re.compile(r"^(.{1,48}?[.!])\s+(\S.*)$", re.S)
SAID = re.compile(r"^(- t=(\d+)s: )(?:(saw: .*) \| said: |said: )(.*)$")
ALL_DONE = "all done: my last step is finished and nothing is left."


def strip_time_to(line):
    """The rule-only fallback: 'Time to mix the feta—stir well!' -> 'Mix the feta—stir well!'"""
    out = TIME_TO.sub("", line)
    return out[:1].upper() + out[1:]


def opens_with_praise(line):
    m = FIRST_SENTENCE.match(line)
    return bool(m and len(m.group(1).split()) <= 6 and PRAISE.match(m.group(1)))


def strip_praise(line):
    """'Great hold. Now switch to your right wrist.' -> 'Now switch to your right wrist.'"""
    rest = FIRST_SENTENCE.match(line).group(2)
    return rest[:1].upper() + rest[1:]


def refused(old, new, extra=2, doing=""):
    """Why a rewritten line is not used, or ''. Length and shared content words guard against a changed instruction;
    four or more content words that are in neither the old line nor what the person was doing are an added step."""
    if not isinstance(new, str) or not new.strip():
        return "empty"
    if TIME_TO.match(new):
        return "starts with Time to"
    if len(new.split()) > 1.25 * len(old.split()) + extra:
        return "longer"
    a, b = stems(old), stems(new)
    if a and len(a & b) / len(a) < 0.5:
        return "content changed"
    body = strip_praise(new) if opens_with_praise(new) else new
    if len(stems(body) - a - stems(doing)) >= 4:
        return "content added"
    return ""


GENERIC = re.compile(r"^(nice|great|good)( (work|job|one|start|setup|going))?$|^(well|nicely) done$|"
                     r"^(perfect|awesome|excellent|wonderful)$", re.I)
PRAISE_SHARE = 10  # about one line in this many may open with praise (at least one per episode)


def earned_praise_only(lines):
    """Praise the teacher put where the step was not finished is cut, and so is praise beyond about one line in ten
    (never on two lines in a row) and praise that names nothing ("Nice work."). Praise the old line already opened
    with stays. Why so little: a model decoded greedily says the most common opener far more often than the data
    does ("Time to" opened 18% of the lines it learned from and 51% of the lines it said), and after a first run of
    the teacher 10.7% of the lines opened with "Nice"."""
    cap, kept, prev = max(1, round(len(lines) / PRAISE_SHARE)), 0, False
    for l in lines:
        if not opens_with_praise(l["new"]) or opens_with_praise(l["old"]):
            prev = False
            continue
        generic = GENERIC.match(FIRST_SENTENCE.match(l["new"]).group(1).rstrip(".!").strip())
        if l["status"] == "followed" and kept < cap and not prev and not generic:
            kept, prev = kept + 1, True
        else:
            l["new"], l["praise_cut"], prev = strip_praise(l["new"]), True, False


def text_of(message):
    c = message["content"]
    return c if isinstance(c, str) else next(p["text"] for p in c if p["type"] == "text")


def set_text(message, text):
    if isinstance(message["content"], str):
        message["content"] = text
    else:
        next(p for p in message["content"] if p["type"] == "text")["text"] = text


def target_parts(row):
    """(what the model sees, the spoken line or '') of a row's answer."""
    answer = text_of(row["messages"][-1])
    seen = re.search(r"^\$see\$(.*)$", answer, re.M)
    return (seen.group(1).strip() if seen else ""), (answer.split("$interrupt$", 1)[1].strip() if "$interrupt$" in answer else "")


def episodes(rows_path, only=None):
    """Per video, every line the rows show: as an answer (with its check status) or as something said earlier."""
    by_video, query = collections.defaultdict(dict), {}
    for r in map(json.loads, open(rows_path)):
        v = r["video_id"]
        if only and v not in only:
            continue
        user = text_of(r["messages"][1])
        query[v] = re.search(r"^User's request: (.*)$", user, re.M).group(1)
        for ln in user.split("\n"):
            m = SAID.match(ln)
            if m and m.group(4) not in by_video[v]:
                by_video[v][m.group(4)] = {"t": float(m.group(2)), "status": "", "doing": (m.group(3) or "")[5:]}
        doing, line = target_parts(r)
        if line:
            by_video[v][line] = {"t": float(r["t"]), "status": r.get("check_status") or "", "doing": doing}
    return [{"video_id": v, "query": query[v],
             "lines": [dict(d, old=old) for old, d in sorted(lines.items(), key=lambda kv: kv[1]["t"])]}
            for v, lines in sorted(by_video.items()) if lines]


def rewrite(a):
    from label_checks import parse_json
    from narrate import Router

    eps = episodes(a.rows, set(filter(None, a.videos.split(","))))
    done = {json.loads(l)["video_id"] for l in open(a.out)} if os.path.exists(a.out) else set()
    todo = [e for e in eps if e["video_id"] not in done]
    print(f"{len(eps)} episodes, {len(done)} already rewritten, {len(todo)} to do", flush=True)
    router, fh, lock = Router(a.model, a.provider, "off", 3000), open(a.out, "a"), threading.Lock()

    def one(ep):
        listed = "\n".join(
            f"{i + 1}. (t={l['t']:.0f}s) doing: {l['doing'] or 'unknown'} | previous step: "
            f"{PREVIOUS.get(l['status'], 'unknown')}\n   line: {l['old']}" for i, l in enumerate(ep["lines"]))
        text, _ = router.ask(PROMPT.format(query=ep["query"], lines=listed, n=len(ep["lines"]), style=STYLES[a.style]))
        new = (parse_json(text) or {}).get("lines") or []
        if len(new) != len(ep["lines"]):
            new = [None] * len(ep["lines"])
        for l, n in zip(ep["lines"], new):
            l["kept"] = refused(l["old"], n, extra=8 if a.style == "warm" else 2, doing=l["doing"])
            l["new"] = strip_time_to(l["old"]) if l["kept"] else " ".join(n.split())
        earned_praise_only(ep["lines"])
        with lock:
            fh.write(json.dumps(ep, ensure_ascii=False) + "\n")
            fh.flush()

    with ThreadPoolExecutor(a.workers) as pool:
        list(pool.map(one, todo))
    fh.close()
    print(json.dumps({**report(a.out), **router.stats()}, ensure_ascii=False))


def load_map(map_path):
    recs = [json.loads(l) for l in open(map_path)]
    for r in recs:  # a map written under looser rules is brought to the current ones
        earned_praise_only(r["lines"])
    return recs


def report(map_path):
    lines = [l for r in load_map(map_path) for l in r["lines"]]
    n = max(1, len(lines))
    words = lambda t, k: " ".join(re.sub(r"[^a-z' ]", " ", t.lower()).split()[:k])  # noqa: E731
    pct = lambda c: [(k, round(100 * v / n, 1)) for k, v in c.most_common(8)]  # noqa: E731
    return {"lines": len(lines), "refused": dict(collections.Counter(l["kept"] for l in lines if l["kept"])),
            "praise_cut": sum(bool(l.get("praise_cut")) for l in lines),
            "opens_with_praise_pct": round(100 * sum(opens_with_praise(l["new"]) for l in lines) / n, 1),
            "ends_with_bang_pct": [round(100 * sum(l[k].rstrip().endswith("!") for l in lines) / n, 1) for k in ("old", "new")],
            "has_dash_pct": [round(100 * sum("—" in l[k] or " - " in l[k] for l in lines) / n, 1) for k in ("old", "new")],
            "mean_words": [round(sum(len(l[k].split()) for l in lines) / n, 1) for k in ("old", "new")],
            "first_word_old_pct": pct(collections.Counter(words(l["old"], 1) for l in lines)),
            "first_word_new_pct": pct(collections.Counter(words(l["new"], 1) for l in lines)),
            "first_two_new_pct": pct(collections.Counter(words(l["new"], 2) for l in lines))}


def apply(a):
    new = {(r["video_id"], l["old"]): l["new"] for r in load_map(a.map) for l in r["lines"]}
    final_t = collections.defaultdict(float)  # when the reference coach says its last line in each video
    for r in map(json.loads, open(a.chunks)):
        if int(r["label"]):
            final_t[r["video_id"]] = max(final_t[r["video_id"]], float(r["end"]))
    n = collections.Counter()
    with open(a.out, "w") as fh:
        for r in map(json.loads, open(a.rows)):
            v = r["video_id"]
            user = text_of(r["messages"][1]).split("\n")
            for i, ln in enumerate(user):
                m = SAID.match(ln)
                if m:
                    n["said" if (v, m.group(4)) in new else "said_unmapped"] += 1
                    user[i] = m.group(1) + (m.group(3) + " | said: " if m.group(3) else "said: ") + new.get((v, m.group(4)), m.group(4))
            set_text(r["messages"][1], "\n".join(user))
            answer = text_of(r["messages"][-1])
            _, line = target_parts(r)
            if line:
                n["target" if (v, line) in new else "target_unmapped"] += 1
                answer = answer.split("$interrupt$", 1)[0] + "$interrupt$" + new.get((v, line), line)
            elif r.get("check_status") == "followed" and v in final_t and float(r["t"]) > final_t[v]:
                answer = re.sub(r"^\$check\$.*$", lambda _: "$check$" + ALL_DONE, answer, flags=re.M)
                r["check_status"] = "all_done"
                n["all_done"] += 1
            set_text(r["messages"][-1], answer)
            system = text_of(r["messages"][0])
            if system != SYSTEM_PROMPT_FOLLOW:
                raise SystemExit("a row was not built with the round-7 prompt")
            set_text(r["messages"][0], SYSTEM_PROMPT_DONE)
            n["rows"] += 1
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps(dict(n)))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("rewrite")
    w.add_argument("--rows", required=True, help="built training rows (round 7)")
    w.add_argument("--out", required=True)
    w.add_argument("--style", default="warm", choices=sorted(STYLES))
    w.add_argument("--videos", default="", help="comma-separated video ids: only these")
    w.add_argument("--model", default="Qwen/Qwen3.8-27B")
    w.add_argument("--provider", default="nebius")
    w.add_argument("--workers", type=int, default=8)
    p = sub.add_parser("apply")
    p.add_argument("--rows", required=True)
    p.add_argument("--map", required=True)
    p.add_argument("--chunks", required=True, help="for the time of the reference coach's final line in each video")
    p.add_argument("--out", required=True)
    r = sub.add_parser("report")
    r.add_argument("--map", required=True)
    a = ap.parse_args()
    if a.cmd == "report":
        print(json.dumps(report(a.map), ensure_ascii=False, indent=1))
    else:
        {"rewrite": rewrite, "apply": apply}[a.cmd](a)


if __name__ == "__main__":
    main()
