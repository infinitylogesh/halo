"""Content-aware scoring of eval_policy.py outputs: is a line said at the right time also the right step?

    python egoproactive/judge_lines.py --runs OUT/eval_base_free_s0.jsonl OUT/eval_ep_free_s0.jsonl --out OUT/judge

A judge model (text only, it never sees which model wrote a line) compares each model line with the reference
coach's line of the same decision, and of the decision before and after it, and answers SAME, PARTIAL or
DIFFERENT. Verdicts are cached in OUT/judge.cache.jsonl by (request, reference, line), so identical pairs of
several runs cost one call. Reported per run:

  timing_f1          eval_policy.py's macro F1 of speak/silent (for reference)
  timing_f1_norepeat the same with a repeated line counted as silence
  step_f1            F1 of "the right step at the right decision": a model line is correct only when the reference
                     coach also speaks at that decision and the judge says SAME; precision over all model lines,
                     recall over all reference lines
  step_f1_partial    the same with PARTIAL also accepted
  step_f1_window     a reference line is delivered if a SAME line comes at its decision or the one before or after;
                     a model line is correct if it is SAME as a reference line in that window
"""
import argparse
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_policy import score  # noqa: E402
from narrate import Router  # noqa: E402

PROMPT = """A coach is guiding a person through a task, one instruction at a time, while watching them.
The person asked: {query}

Line A is what a reference coach said at one moment. Line B is what another coach said at about the same moment.
Does line B ask the person to do the same step as line A?

SAME: B asks for the same action on the same things as A (wording, tone and extra detail may differ).
PARTIAL: B covers part of A's step, or the same step plus a different one, or the same action on a different thing.
DIFFERENT: B asks for another step, or is not an instruction for this task.

Line A: {ref}
Line B: {line}

Answer with one word: SAME, PARTIAL or DIFFERENT."""


def f1(correct_lines, n_lines, covered_refs, n_refs):
    p, r = correct_lines / max(1, n_lines), covered_refs / max(1, n_refs)
    return round(2 * p * r / (p + r), 4) if p + r else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="eval_policy.py OUT.jsonl files")
    ap.add_argument("--chunks", required=True, help="ep_chunks.jsonl, for each video's request")
    ap.add_argument("--judge", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--provider", default="nebius")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    query = {}
    for line in open(a.chunks):
        r = json.loads(line)
        query[r["video_id"]] = r["query"]
    runs = {}
    for path in a.runs:
        by_video = {}
        for r in map(json.loads, open(path)):
            r["label"] = int(r["label"])
            by_video.setdefault(r["video_id"], []).append(r)
        for recs in by_video.values():
            recs.sort(key=lambda r: r["chunk"])
        runs[os.path.basename(path).replace(".jsonl", "")] = by_video

    def pairs(by_video):  # (video, index of the reference decision, index of the model line's decision)
        for v, recs in by_video.items():
            for i, r in enumerate(recs):
                if r["label"] and r.get("reference"):
                    for j in range(max(0, i - 1), min(len(recs), i + 2)):
                        if recs[j]["pred"] and recs[j].get("line"):
                            yield v, i, j

    cache_path, cache = a.out + ".cache.jsonl", {}
    if os.path.exists(cache_path):
        for line in open(cache_path):
            c = json.loads(line)
            cache[(c["query"], c["ref"], c["line"])] = c["verdict"]
    todo = sorted({(query[v], by_video[v][i]["reference"], by_video[v][j]["line"])
                   for by_video in runs.values() for v, i, j in pairs(by_video)} - set(cache))
    judge = Router(a.judge, a.provider, "off", 8)

    def ask(key):
        text, _ = judge.ask(PROMPT.format(query=key[0], ref=key[1], line=key[2]))
        m = re.search(r"SAME|PARTIAL|DIFFERENT", text.upper())
        return key, m.group(0) if m else "ERROR"

    with ThreadPoolExecutor(a.workers) as ex, open(cache_path, "a") as f:
        for key, verdict in ex.map(ask, todo):
            if verdict != "ERROR":
                cache[key] = verdict
                f.write(json.dumps({"query": key[0], "ref": key[1], "line": key[2], "verdict": verdict}) + "\n")
    print(f"judged {len(todo)} new pairs, {len(cache)} cached, {len(todo) - sum(k in cache for k in todo)} errors",
          file=sys.stderr)

    out = {}
    for name, by_video in runs.items():
        verdict = {(v, i, j): cache.get((query[v], by_video[v][i]["reference"], by_video[v][j]["line"]))
                   for v, i, j in pairs(by_video)}
        n_lines = sum(bool(r["pred"]) for recs in by_video.values() for r in recs)
        n_refs = sum(r["label"] for recs in by_video.values() for r in recs)
        at = {k: x for k, x in verdict.items() if k[1] == k[2]}
        same = sum(x == "SAME" for x in at.values())
        part = sum(x in ("SAME", "PARTIAL") for x in at.values())
        win_refs = len({(v, i) for (v, i, j), x in verdict.items() if x == "SAME"})
        win_lines = len({(v, j) for (v, i, j), x in verdict.items() if x == "SAME"})
        out[name] = {
            "timing_f1": score(by_video, lambda r: r["pred"])["macro_f1"],
            "timing_f1_norepeat": score(by_video, lambda r: r["pred"] and not r.get("repeat"))["macro_f1"],
            "step_f1": f1(same, n_lines, same, n_refs), "step_f1_partial": f1(part, n_lines, part, n_refs),
            "step_f1_window": f1(win_lines, n_lines, win_refs, n_refs),
            "lines": n_lines, "reference_lines": n_refs, "lines_at_reference_decisions": len(at),
            "same_at_decision": same, "same_or_partial_at_decision": part,
            "reference_lines_delivered_window": win_refs, "unjudged": sum(x is None for x in verdict.values()),
        }
        print(name, json.dumps(out[name]))
    json.dump({"judge": f"{a.provider}: {a.judge}", "runs": out}, open(a.out + ".summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
