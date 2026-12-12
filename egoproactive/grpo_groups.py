"""Offline GRPO groups for the coach: several answers to one decision, each with a reward.

The answers come from a free run of the round-8 model over training videos (eval_policy.py --sample_groups): at every
decision the greedy answer, which decides how the session goes on, five drawn at temperature 1, and one with the
opposite decision. The reward has four parts and no judgement about timing by a model:

    timing      from the dataset: speak where the reference coach spoke, stay silent where it was silent. A line one
                decision before the reference's counts half, as in the strict-window score (eval_policy.window_counts),
                and uses that reference line up.
    right step  where a line is due: the same step as the reference line (a text-only question to a model; step_check
                measures that question on pairs with a known answer)
    repeat      by rule: a line the model already said in this session
    scene       only for a due line that gives another step than the reference: a viewer model's verdict "wrong"
                (judge.py; 98% on lines from another video for meta-models/muse-spark-open)

    python egoproactive/grpo_groups.py step_check --map checks/rewrite_ref_warm.jsonl
    python egoproactive/grpo_groups.py build --samples grpo/train_groups.jsonl --chunks ep_chunks.jsonl \
        --frames_root data --out grpo/ep_grpo_r9.jsonl
"""

import argparse
import collections
import concurrent.futures
import json
import os
import random
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_rows import stems  # noqa: E402
from eval_policy import is_repeat, parse, parse_check  # noqa: E402

STEP_PROMPT = """Two lines from a coach who guides a person through this task: "{query}"

A: {a}
B: {b}

Do A and B ask the person to do the same step? Wording, tone and praise do not matter; the action and the things it is done to must match. A line that gives an earlier or a later step, or corrects something else, is different.

Answer with one word: same or different."""

R_MALFORMED, R_REPEAT = -1.0, -0.5
R_DUE, R_STEP, R_WRONG = 1.0, 0.5, -0.5     # a due line; the reference's step; another step that does not fit the scene
R_EARLY, R_EARLY_STEP = 0.5, 0.25           # a line one decision before the reference's; and it is that step
R_SILENT_OK, R_SILENT_MISSED, R_EXTRA = 1.0, 0.0, 0.0


def same_step(router, query, a, b):
    text, _ = router.ask(STEP_PROMPT.format(query=query, a=a, b=b))
    word = (text or "").split("</think>")[-1].strip().lower().split()
    return (word[0].strip(".:,\"'") if word else "") == "same"


def step_check(a):
    """The step question on pairs with a known answer: a reference line and its rewording (same), a reference line
    and the rewording of the next line in that video (different)."""
    import narrate

    router = narrate.Router(a.model, a.provider, "off", 20)
    rng, same, diff = random.Random(0), [], []
    for r in map(json.loads, open(a.map)):
        ls = [l for l in r["lines"] if l["status"] and not l["kept"] and l["old"] != l["new"]]
        for x, y in zip(ls, ls[1:]):
            same.append((r["query"], x["old"], x["new"]))
            diff.append((r["query"], x["old"], y["new"]))
    rng.shuffle(same), rng.shuffle(diff)
    with concurrent.futures.ThreadPoolExecutor(12) as ex:
        s = list(ex.map(lambda p: same_step(router, *p), same[:a.n]))
        d = list(ex.map(lambda p: same_step(router, *p), diff[:a.n]))
    print(json.dumps({"same_pairs": len(s), "called_same_pct": round(100 * sum(s) / len(s), 1),
                      "different_pairs": len(d), "called_different_pct": round(100 * (len(d) - sum(d)) / len(d), 1)}))
    for (q, x, y), v in list(zip(diff, d))[:200]:
        if v and a.show:
            print("  called same:", x[:80], "||", y[:80])


def well_formed(text):
    lines = [ln.strip() for ln in (text or "").strip().split("\n") if ln.strip()]
    return (len(lines) == 3 and lines[0].startswith("$see$") and len(lines[0]) > 12 and bool(parse_check(text)[0])
            and parse(text)[2])


def due_lines(recs):
    """Per decision of one video, in order: ("due", line) the reference speaks here and its line is still owed,
    ("early", line) it speaks at the next decision, or ("none", None). A greedy line said one decision early uses
    the reference line up, as the strict-window score counts it."""
    out, used = [], False
    for i, r in enumerate(recs):
        nxt = recs[i + 1] if i + 1 < len(recs) else None
        if int(r["label"]) and not used:
            kind = ("due", r["reference"])
        elif nxt is not None and int(nxt["label"]):
            kind = ("early", nxt["reference"])
        else:
            kind = ("none", None)
        used = kind[0] == "early" and bool(parse(r["cands"][0]["text"])[0])
        out.append(kind)
    return out


def build(a):
    import judge
    import narrate

    chunks = {(r["video_id"], r["chunk"]): r for r in map(json.loads, open(a.chunks))}
    by = collections.defaultdict(list)
    for r in map(json.loads, open(a.samples)):
        if r.get("cands"):
            by[r["video_id"]].append(r)
    cands = []  # one entry per distinct answer of a decision
    for v, recs in by.items():
        recs.sort(key=lambda r: r["chunk"])
        own = []
        for r, (kind, ref) in zip(recs, due_lines(recs)):
            seen = set()
            for c in r["cands"]:
                text = c["text"].strip()
                if text in seen:
                    continue
                seen.add(text)
                speak, line, _ = parse(text)
                ok = well_formed(text)
                cands.append({"key": (v, r["chunk"]), "src": c["src"], "text": text, "ok": ok, "speak": bool(speak and ok),
                              "line": line, "kind": kind, "ref": ref, "own": list(own),
                              "repeat": bool(speak and any(is_repeat(line, [p["text"]]) and len(stems(line) - stems(p["text"])) < 2
                                                           for p in own))})
            g_speak, g_line, _ = parse(r["cands"][0]["text"])
            if g_speak:
                own.append({"t": float(r["t"]), "text": g_line})
    recs_of = {(r["video_id"], r["chunk"]): r for recs in by.values() for r in recs}

    # right step: a text-only question, for every spoken, well-formed, non-repeated answer with a reference line near
    text_router = narrate.Router(a.step_model, a.provider, "off", 20)
    ask = [c for c in cands if c["speak"] and not c["repeat"] and c["kind"] != "none"]
    with concurrent.futures.ThreadPoolExecutor(a.workers) as ex:
        for c, v in zip(ask, ex.map(lambda c: same_step(text_router, chunks[c["key"]]["query"], c["ref"], c["line"]), ask)):
            c["same_step"] = v
    # scene: the viewer's verdict, only for a due line that gives another step than the reference
    look = [c for c in cands if c["speak"] and not c["repeat"] and c["kind"] == "due" and not c.get("same_step")]
    items = []
    for n, c in enumerate(look):
        ch, rec = chunks[c["key"]], recs_of[c["key"]]
        frames = [p["image"].replace(a.volume_root, a.frames_root) for p in rec["prompt"][1]["content"] if p["type"] == "image"]
        items.append({"id": str(n), "query": ch["query"], "now": float(ch["end"]),
                      "span": max(2.0, float(ch["end"]) - float(ch["start"])), "history": c["own"], "line": c["line"],
                      "frames": frames})
    if items and not a.no_scene:
        jargs = types.SimpleNamespace(model=a.scene_model, provider=a.provider, reasoning="", max_tokens=900, workers=a.workers)
        for c, j in zip(look, judge.judge_items(items, jargs)):
            c["scene"] = j["verdict"]

    def reward(c):
        if not c["ok"]:
            return R_MALFORMED
        if not c["speak"]:
            return R_SILENT_MISSED if c["kind"] == "due" else R_SILENT_OK
        if c["repeat"]:
            return R_REPEAT
        if c["kind"] == "due":
            return R_DUE + (R_STEP if c.get("same_step") else R_WRONG if c.get("scene") == "wrong" else 0.0)
        if c["kind"] == "early":
            return R_EARLY + (R_EARLY_STEP if c.get("same_step") else 0.0)
        return R_EXTRA

    groups, meta, stats = [], [], collections.Counter()
    per = collections.defaultdict(list)
    for c in cands:
        c["reward"] = reward(c)
        per[c["key"]].append(c)
    for key, cs in per.items():
        greedy = cs[0]
        rest = sorted(cs[1:], key=lambda c: -c["reward"])
        # the greedy answer, the best answer with the other decision, then answers whose reward is not in the group yet
        pick = [greedy] + [c for c in rest if c["speak"] != greedy["speak"] and c["ok"]][:1]
        for c in rest:
            if len(pick) < a.group_size and c not in pick and c["reward"] not in {p["reward"] for p in pick}:
                pick.append(c)
        for c in rest:
            if len(pick) < a.group_size and c not in pick:
                pick.append(c)
        stats["decisions"] += 1
        stats["kind_" + greedy["kind"]] += 1
        if len({c["reward"] for c in pick}) < 2:
            stats["dropped_all_tied"] += 1
            continue
        best = max(c["reward"] for c in pick)
        stats["greedy_is_best"] += greedy["reward"] == best
        stats["greedy_speaks"] += greedy["speak"]
        stats["best_speaks"] += max(pick, key=lambda c: c["reward"])["speak"]
        groups.append({"prompt": recs_of[key]["prompt"],
                       "completions": [[{"role": "assistant", "content": [{"type": "text", "text": c["text"]}]}] for c in pick],
                       "rewards": [c["reward"] for c in pick]})
        meta.append({"video_id": key[0], "chunk": key[1], "kind": greedy["kind"], "ref": greedy["ref"],
                     "answers": [{k: c.get(k) for k in ("src", "text", "reward", "speak", "repeat", "same_step", "scene")} for c in pick]})
    order = list(range(len(groups)))
    random.Random(0).shuffle(order)
    if a.max_groups:  # the groups where the greedy answer is not the best one teach the most: keep those first
        order.sort(key=lambda i: groups[i]["rewards"][0] == max(groups[i]["rewards"]))
        order = order[:a.max_groups]
        random.Random(0).shuffle(order)
    with open(a.out, "w") as f, open(a.out.replace(".jsonl", ".meta.jsonl"), "w") as m:
        for i in order:
            f.write(json.dumps(groups[i], ensure_ascii=False) + "\n")
            m.write(json.dumps(meta[i], ensure_ascii=False) + "\n")
    kept = [groups[i] for i in order]
    stats.update(groups_built=len(groups), groups_written=len(kept), answers_written=sum(len(g["rewards"]) for g in kept),
                 written_greedy_is_best=sum(g["rewards"][0] == max(g["rewards"]) for g in kept),
                 answers=len(cands), malformed=sum(not c["ok"] for c in cands),
                 spoken=sum(c["speak"] for c in cands), repeats=sum(c["repeat"] for c in cands),
                 step_asked=len(ask), step_same=sum(bool(c.get("same_step")) for c in ask),
                 scene_asked=len(look), scene_wrong=sum(c.get("scene") == "wrong" for c in look),
                 text_judge_calls=text_router.calls)
    stats["reward_counts"] = dict(collections.Counter(r for g in kept for r in g["rewards"]).most_common())
    print(json.dumps(stats, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("step_check")
    s.add_argument("--map", required=True, help="rewrite_lines.py's map: each reference line with its rewording")
    s.add_argument("--model", default="Qwen/Qwen3.8-27B")
    s.add_argument("--provider", default="nebius")
    s.add_argument("--n", type=int, default=150)
    s.add_argument("--show", action="store_true")
    b = sub.add_parser("build")
    b.add_argument("--samples", required=True)
    b.add_argument("--chunks", required=True)
    b.add_argument("--frames_root", required=True, help="the local folder that stands for --volume_root in image paths")
    b.add_argument("--volume_root", default="/mnt/halo/data")
    b.add_argument("--step_model", default="Qwen/Qwen3.8-27B")
    b.add_argument("--scene_model", default="meta-models/muse-spark-open")
    b.add_argument("--provider", default="nebius")
    b.add_argument("--no_scene", action="store_true")
    b.add_argument("--group_size", type=int, default=4)
    b.add_argument("--max_groups", type=int, default=0)
    b.add_argument("--workers", type=int, default=12)
    b.add_argument("--out", required=True)
    a = ap.parse_args()
    step_check(a) if a.cmd == "step_check" else build(a)


if __name__ == "__main__":
    main()
