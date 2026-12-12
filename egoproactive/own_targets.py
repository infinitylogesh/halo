"""Round 8b: two fixes to the targets of own-history rows (rows whose "said so far" is the model's own session).

An own-history row pairs what the model said in its own session with the reference coach's decision for that
moment. Two things can make the reference line a poor target there:

  1. The session already gave that step. build_rows.py drops a target that repeats an earlier line word for word;
     this also catches the same step in other words (a text-only question, grpo_groups.same_step: 88% of same
     pairs and 97% of different pairs right). If one of the last lines, said at most --recent_s seconds before,
     gives the target's step, the target becomes silence. Older than that, the line stands as a reminder.
  2. The model, sampled at this decision (eval_policy.py --sample_groups), wrote the same step in its own words.
     Then its line replaces the reference coach's, so the target reads like the session it continues.

    python egoproactive/own_targets.py --rows rows/own.jsonl --samples grpo/train_groups.jsonl --out rows/own_fixed.jsonl
"""

import argparse
import collections
import concurrent.futures
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_rows import already_said, stems  # noqa: E402
from eval_policy import is_repeat, parse  # noqa: E402
from grpo_groups import same_step, well_formed  # noqa: E402

SAID = re.compile(r"t=(\d+(?:\.\d+)?)s:.*?said: (.+)$", re.M)
QUERY = re.compile(r"User's request: (.+)$", re.M)


def user_text(row):
    return [p["text"] for p in row["messages"][1]["content"] if p["type"] == "text"][-1]


def said_before(row):
    return [(float(m.group(1)), m.group(2).strip()) for m in SAID.finditer(user_text(row))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True, help="built own-history rows, after rewrite_lines.py apply")
    ap.add_argument("--samples", nargs="*", default=[], help="eval_policy.py --sample_groups outputs for these sessions")
    ap.add_argument("--recent_s", type=float, default=30.0)
    ap.add_argument("--last_lines", type=int, default=2, help="how many of the latest own lines the target is compared with")
    ap.add_argument("--model", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--provider", default="nebius")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import narrate

    router = narrate.Router(a.model, a.provider, "off", 20)
    rows = [json.loads(l) for l in open(a.rows)]
    cands = {}
    for f in a.samples:
        for r in map(json.loads, open(f)):
            if r.get("cands"):
                cands[(r["video_id"], r["chunk"])] = [c["text"] for c in r["cands"]]

    # every question once: (task, line A, line B)
    asks, plan = {}, []
    for i, row in enumerate(rows):
        out = row["messages"][-1]["content"][0]["text"]
        speak, line, _ = parse(out)
        if not speak:
            plan.append(None)
            continue
        query = (QUERY.search(user_text(row)) or [None, ""])[1]
        hist = said_before(row)
        recent = [x for t, x in hist[-a.last_lines:] if float(row["t"]) - t <= a.recent_s]
        own = []
        for text in cands.get((row["video_id"], row["chunk"]), []):
            s, own_line, _ = parse(text)
            if (s and well_formed(text) and own_line not in own and not is_repeat(own_line, [x for _, x in hist])
                    and not already_said(own_line, [x for _, x in hist])):
                own.append(own_line)
        for x in recent:
            asks[(query, x, line)] = None
        for x in own[:4]:
            asks[(query, line, x)] = None
        plan.append((query, line, recent, own[:4]))
    keys = list(asks)
    with concurrent.futures.ThreadPoolExecutor(a.workers) as ex:
        for k, v in zip(keys, ex.map(lambda k: same_step(router, *k), keys)):
            asks[k] = v

    stats, shown = collections.Counter(rows=len(rows), questions=len(keys)), collections.defaultdict(list)
    with open(a.out, "w") as f:
        for row, p in zip(rows, plan):
            if p is None:
                stats["silent_targets"] += 1
            else:
                query, line, recent, own = p
                stats["spoken_targets"] += 1
                part = row["messages"][-1]["content"][0]
                head = part["text"][:part["text"].rindex("$interrupt$")]
                said = next((x for x in recent if asks[(query, x, line)]), None)
                mine = next((x for x in own if asks[(query, line, x)]), None)
                if said:
                    part["text"], row["label"] = head + "$silent$", 0
                    row["own_fix"] = "already_said"
                    stats["made_silent_step_already_said"] += 1
                    shown["silent"].append((said, line))
                elif mine:
                    part["text"] = head + "$interrupt$" + mine
                    row["own_fix"] = "own_words"
                    stats["line_in_own_words"] += 1
                    shown["own"].append((line, mine))
                stats["had_sampled_lines"] += bool(own)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(stats))
    for k, title in (("silent", "made silent (said before || target)"), ("own", "own words (reference || model)")):
        print(title)
        for x, y in shown[k][:8]:
            print("   ", x[:110], "||", y[:110])


if __name__ == "__main__":
    main()
