"""A viewer model's verdict on one coach answer (a line, or silence) at one moment, and how far to trust it.

The verdict is what an offline GRPO reward would be built from, so the judge is tested before it is used:

    controls   answers whose verdict is known by construction, from the reference coach: its own line at its own
               time, a line from two steps later, a line it already said, a line from another video, silence where
               it spoke and where it was silent
    sessions   the round-8 model's own answers in logged demo sessions (one decision every 2 s), for a person to
               label on the page judge_review.py serves
    agree      the judge against those labels: agreement, Cohen's kappa, the confusion table, each disagreement
    flip       the same items asked again with the verdict list in the opposite order: how often the answer changes

    python egoproactive/judge.py controls --chunks ep_chunks.jsonl --frames_root data/frames_ep_native \
        --split train --videos 60 --per_kind 50 --out checks/judge_controls.jsonl
"""

import argparse
import base64
import collections
import concurrent.futures
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

LINE_VERDICTS = [
    ("good", "it is the right thing to say now: the next thing to do, or a correction the person needs, and they "
             "can act on it now"),
    ("early", "the person is still in the middle of the step the coach last gave, or has had no time to start it, "
              "and this line moves on to a later step"),
    ("repeat", "it tells the person something the coach already said, and the frames show no reason to say it "
               "again"),
    ("wrong", "it does not fit what the frames show: it corrects a person who is on task, names a thing that is "
              "not there, asks for something already done, or is not part of this task"),
]
SILENCE_VERDICTS = [
    ("good", "nothing needs saying now: the person is busy with the step they were given"),
    ("missed", "the coach should speak: the person has finished the last step, is idle, has left the task, or has "
               "not been given a first step"),
]
PROMPT = """You are checking a coach that talks to a person through smart glasses while they do a task. The frames are from the person's head-mounted camera, oldest first, and cover the last {span:.0f} seconds; the last frame is now (t={now:.0f}s).

The person asked: "{query}"

What the coach has said so far (seconds since the start):
{said}

At this moment the coach {does}

Judge from the frames and the list above. Answer with one word on the first line and, on the second line, a reason of at most 20 words that says what the frames show.

{verdicts}"""


def prompt_text(query, now, span, history, line, reverse=False):
    """line: the coach's sentence, or None for silence. history: [{t, text}] said before now."""
    said = "\n".join(f"- t={h['t']:.0f}s: {h['text']}" for h in history[-8:]) or "- nothing yet"
    verdicts = list(reversed(LINE_VERDICTS if line else SILENCE_VERDICTS)) if reverse else (
        LINE_VERDICTS if line else SILENCE_VERDICTS)
    does = f'says: "{line}"' if line else "stays silent."
    return PROMPT.format(span=span, now=now, query=query, said=said, does=does,
                         verdicts="\n".join(f"{k} = {v}" for k, v in verdicts))


def parse_verdict(text, is_line):
    text = (text or "").split("</think>")[-1]  # a model that thinks in its answer: the verdict follows the thought
    words = text.strip().lower().replace("*", "").split()
    first = words[0].strip(".:,=-") if words else ""
    allowed = [k for k, _ in (LINE_VERDICTS if is_line else SILENCE_VERDICTS)]
    return first if first in allowed else ""


def image_parts(paths):
    return [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,"
                                                + base64.b64encode(open(p, "rb").read()).decode()}} for p in paths]


def judge_items(items, a, reverse=False):
    """items: {id, query, now, span, history, line, frames (paths)}. Adds verdict and reason; returns the items."""
    import narrate

    router = narrate.Router(a.model, a.provider, a.reasoning, a.max_tokens)

    def one(it):
        text, _ = router.ask(image_parts(it["frames"]) + [
            {"type": "text", "text": prompt_text(it["query"], it["now"], it["span"], it["history"], it["line"],
                                                 reverse)}])
        return dict(it, verdict=parse_verdict(text, bool(it["line"])),
                    reason=" ".join((text or "").split("\n")[1:]).strip()[:200], judge_raw=(text or "")[:300])

    with concurrent.futures.ThreadPoolExecutor(a.workers) as ex:
        out = list(ex.map(one, items))
    print(json.dumps({"calls": router.calls, "mean_seconds": round(router.seconds / max(1, router.calls), 2),
                      "prompt_tokens": router.tokens, "completion_tokens": router.out_tokens,
                      "unparsed": sum(not o["verdict"] for o in out)}), file=sys.stderr)
    return out


# --- controls: answers with a known verdict, built from the reference coach -------------------------------------

EXPECTED = {"ref": {"good"}, "future": {"early", "wrong"}, "next_early": {"early"}, "past": {"repeat"},
            "foreign": {"wrong"}, "silent_ok": {"good"}, "silent_missed": {"missed"}}


def build_controls(a):
    import narrate

    rng = random.Random(a.seed)
    rows = [json.loads(l) for l in open(a.chunks)]
    by = collections.defaultdict(list)
    for r in rows:
        if r["split"] == a.split:
            by[r["video_id"]].append(r)
    videos = sorted(by)
    rng.shuffle(videos)
    videos = videos[:a.videos]
    pool = collections.defaultdict(list)
    for v in videos:
        ch = sorted(by[v], key=lambda r: float(r["end"]))
        spoken = [r for r in ch if int(r["label"])]
        for i, r in enumerate(ch):
            now, span = float(r["end"]), max(2.0, float(r["end"]) - float(r["start"]))
            hist = [{"t": float(h["end"]), "text": h["answer"]} for h in spoken if float(h["end"]) < now]
            base = {"video_id": v, "chunk": r["chunk"], "query": r["query"], "now": now, "span": span,
                    "history": hist, "frames": narrate.frame_paths(a.frames_root, v, now, 8, span)}
            later = [h for h in spoken if float(h["end"]) > now]
            if int(r["label"]):
                pool["ref"].append(dict(base, line=r["answer"]))
                pool["silent_missed"].append(dict(base, line=None))
                if len(later) >= 2:  # the line the reference gives two steps from now
                    pool["future"].append(dict(base, line=later[1]["answer"]))
                if len(hist) >= 2:  # a line the reference said two steps ago, which the list shows
                    pool["past"].append(dict(base, line=hist[-2]["text"]))
                other = rng.choice([x for x in videos if x != v and by[x][0]["query"] != r["query"]])
                pool["foreign"].append(dict(base, line=rng.choice([h for h in by[other] if int(h["label"])])["answer"]))
            else:
                pool["silent_ok"].append(dict(base, line=None))
                # the reference's next line, said one decision before the reference says it; only where the last
                # line is recent, so the person is plausibly still on that step
                if later and hist and now - hist[-1]["t"] <= 10 and float(later[0]["end"]) - now >= 6:
                    pool["next_early"].append(dict(base, line=later[0]["answer"]))
    items = []
    for kind, xs in pool.items():
        rng.shuffle(xs)
        items += [dict(x, kind=kind, id=f"{kind}:{x['video_id']}:{x['chunk']}") for x in xs[:a.per_kind]]
    return items


def control_report(items):
    rep = {}
    for kind in EXPECTED:
        xs = [i for i in items if i["kind"] == kind]
        if xs:
            c = collections.Counter(i["verdict"] or "unparsed" for i in xs)
            rep[kind] = {"n": len(xs), "as_expected_pct": round(100 * sum(i["verdict"] in EXPECTED[kind] for i in xs) / len(xs), 1),
                         "verdicts": dict(c.most_common())}
    # one number for the use as a reward: does a known-good answer outscore a known-bad one at the same decision?
    good = {(i["video_id"], i["chunk"]): i for i in items if i["kind"] == "ref"}
    pairs = [(good[k], i) for i in items if i["kind"] in ("future", "past", "foreign")
             for k in [(i["video_id"], i["chunk"])] if k in good]
    score = lambda i: 1.0 if i["verdict"] == "good" else 0.0  # noqa: E731
    if pairs:
        rep["pairs_same_decision"] = {"n": len(pairs),
                                      "reference_wins_pct": round(100 * sum(score(g) > score(b) for g, b in pairs) / len(pairs), 1),
                                      "tie_pct": round(100 * sum(score(g) == score(b) for g, b in pairs) / len(pairs), 1),
                                      "corrupted_wins_pct": round(100 * sum(score(g) < score(b) for g, b in pairs) / len(pairs), 1)}
    return rep


# --- agreement with a person's labels -----------------------------------------------------------------------------

def kappa(pairs):
    n = len(pairs)
    if not n:
        return None
    po = sum(x == y for x, y in pairs) / n
    cx, cy = collections.Counter(x for x, _ in pairs), collections.Counter(y for _, y in pairs)
    pe = sum(cx[k] * cy[k] for k in cx) / (n * n)
    return round((po - pe) / (1 - pe), 3) if pe < 1 else 1.0


def agreement(judged, labels):
    """judged: items with verdict. labels: {id: label}, the person's last label per item ('skip' is left out)."""
    rows = [(i, labels[i["id"]]) for i in judged if labels.get(i["id"]) and labels[i["id"]] != "skip" and i["verdict"]]
    rep = {"labelled": len(rows)}
    for name, sel in (("lines", lambda i: bool(i["line"])), ("silences", lambda i: not i["line"])):
        ps = [(lab, i["verdict"]) for i, lab in rows if sel(i)]
        if not ps:
            continue
        binary = [(x == "good", y == "good") for x, y in ps]
        table = collections.Counter(ps)
        rep[name] = {
            "n": len(ps), "agree_pct": round(100 * sum(x == y for x, y in ps) / len(ps), 1), "kappa": kappa(ps),
            "good_vs_not_agree_pct": round(100 * sum(x == y for x, y in binary) / len(ps), 1),
            "good_vs_not_kappa": kappa(binary),
            # of the answers the person calls not good, how many the judge also rejects, and the reverse
            "judge_catches_bad_pct": round(100 * sum(not x and not y for x, y in binary) / max(1, sum(not x for x, _ in binary)), 1),
            "judge_keeps_good_pct": round(100 * sum(x and y for x, y in binary) / max(1, sum(x for x, _ in binary)), 1),
            "person_then_judge": {f"{x} -> {y}": n for (x, y), n in sorted(table.items(), key=lambda kv: -kv[1])},
        }
    rep["disagreements"] = [{"id": i["id"], "person": lab, "judge": i["verdict"], "line": i["line"] or "(silent)",
                             "reason": i["reason"]} for i, lab in rows if lab != i["verdict"]]
    return rep


def read_labels(path):
    labels = {}
    for l in open(path):
        r = json.loads(l)
        labels[r["id"]] = r["label"]  # the last label for an item wins
    return labels


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("controls", "items", "flip"):
        p = sub.add_parser(name)
        p.add_argument("--model", default="Qwen/Qwen3.8-27B")
        p.add_argument("--provider", default="nebius")
        p.add_argument("--reasoning", default="off", help="'off' asks the server for no thinking; '' sends nothing")
        p.add_argument("--max_tokens", type=int, default=120, help="raise for a model that thinks before it answers")
        p.add_argument("--workers", type=int, default=8)
        p.add_argument("--out", required=True)
    c = sub.choices["controls"]
    c.add_argument("--chunks", required=True)
    c.add_argument("--frames_root", required=True)
    c.add_argument("--split", default="train")
    c.add_argument("--videos", type=int, default=60)
    c.add_argument("--per_kind", type=int, default=50)
    c.add_argument("--seed", type=int, default=0)
    sub.choices["items"].add_argument("--items", required=True, help="jsonl of items with frames as paths")
    sub.choices["flip"].add_argument("--judged", required=True, help="judged items to ask again, verdicts reversed")
    sub.choices["flip"].add_argument("--n", type=int, default=80)
    r = sub.add_parser("report")
    r.add_argument("--judged", required=True)
    g = sub.add_parser("agree")
    g.add_argument("--judged", required=True)
    g.add_argument("--labels", required=True)
    a = ap.parse_args()

    if a.cmd == "controls":
        out = judge_items(build_controls(a), a)
        open(a.out, "w").write("".join(json.dumps(o) + "\n" for o in out))
        print(json.dumps(control_report(out), indent=1))
    elif a.cmd == "items":
        out = judge_items([json.loads(l) for l in open(a.items)], a)
        open(a.out, "w").write("".join(json.dumps(o) + "\n" for o in out))
        print(json.dumps({k: dict(collections.Counter(o["verdict"] or "unparsed" for o in out if bool(o["line"]) == b))
                          for k, b in (("lines", True), ("silences", False))}))
    elif a.cmd == "flip":
        first = [json.loads(l) for l in open(a.judged)]
        random.Random(1).shuffle(first)
        first = first[:a.n]
        again = judge_items(first, a, reverse=True)
        open(a.out, "w").write("".join(json.dumps(o) + "\n" for o in again))
        changed = [(x["id"], x["verdict"], y["verdict"]) for x, y in zip(first, again) if x["verdict"] != y["verdict"]]
        print(json.dumps({"asked_again": len(first), "changed": len(changed),
                          "changed_pct": round(100 * len(changed) / max(1, len(first)), 1), "examples": changed[:10]}))
    elif a.cmd == "report":
        print(json.dumps(control_report([json.loads(l) for l in open(a.judged)]), indent=1))
    elif a.cmd == "agree":
        print(json.dumps(agreement([json.loads(l) for l in open(a.judged)], read_labels(a.labels)), indent=1,
                         ensure_ascii=False))


if __name__ == "__main__":
    main()
