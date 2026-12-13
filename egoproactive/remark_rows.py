"""Round-9 rows: round-8b rows with the remarks that passed remarks_check.py written into their answers.

    a silent row with a kept remark      "$silent$" becomes "$silent$\\n$remark$<remark>"
    a "moved on" row with a kept filler  "$interrupt$<line>" becomes "$interrupt$<filler> <line>", on a share of them

Every row gets SYSTEM_PROMPT_REMARK, also the rows of files that have no remarks (--plain), so one prompt is trained.
The decision line of a silent row is not touched: a remark is silence to the benchmark.

    python egoproactive/remark_rows.py --rows rows/own.jsonl --checked remarks/full_checked.jsonl --out rows/own_r9.jsonl
    python egoproactive/remark_rows.py --rows rows/ref.jsonl --plain --out rows/ref_r9.jsonl
"""

import argparse
import collections
import hashlib
import json

from build_rows import SYSTEM_PROMPT_DONE, SYSTEM_PROMPT_REMARK


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--checked", default="")
    ap.add_argument("--plain", action="store_true", help="only swap the system prompt")
    ap.add_argument("--filler_share", type=float, default=0.5, help="share of moved-on rows that open with their filler")
    ap.add_argument("--repeat", type=int, default=2, help="write a silent row with a remark this many times")
    ap.add_argument("--repeat_kinds", default="", help="per kind, in place of --repeat: tip=5,encourage=5,filler=1")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    per_kind = {k: int(v) for k, v in (x.split("=") for x in a.repeat_kinds.split(",") if x)}
    kept = {}
    if not a.plain:
        kept = {(d["video_id"], d["chunk"]): d for d in map(json.loads, open(a.checked)) if d.get("status") == "keep"}
    n, out = collections.Counter(), open(a.out, "w")
    for r in map(json.loads, open(a.rows)):
        system, last = r["messages"][0]["content"][0], r["messages"][-1]["content"][0]
        assert system["text"] == SYSTEM_PROMPT_DONE, "not a round-8 row"
        system["text"] = SYSTEM_PROMPT_REMARK
        d, times = kept.get((r["video_id"], r["chunk"])), 1
        if d:
            remark = d["remark"].strip().rstrip(".!") + "."
            head, _, decision = last["text"].rpartition("\n")
            if decision == "$silent$":
                last["text"] = f"{head}\n$silent$\n$remark${remark}"
                r["remark_kind"], times = d["kind"], per_kind.get(d["kind"], a.repeat)
                n["remark:" + d["kind"]] += 1
            elif decision.startswith("$interrupt$") and d["kind"] == "filler" and r.get("check_status") == "moved_on":
                h = int(hashlib.md5(f"{r['video_id']}:{r['chunk']}".encode()).hexdigest(), 16) % 1000
                if h < a.filler_share * 1000:
                    last["text"] = f"{head}\n$interrupt${remark} {decision[len('$interrupt$'):].strip()}"
                    r["remark_kind"] = "filler_lead"
                    n["filler_lead"] += 1
        for _ in range(times):
            out.write(json.dumps(r, ensure_ascii=False) + "\n")
            n["rows"] += 1
    print(json.dumps(dict(n)))


if __name__ == "__main__":
    main()
