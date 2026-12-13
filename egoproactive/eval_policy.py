"""Score a served model on EgoProactive decisions: speak or stay silent after each segment, and what it says.

The model is any OpenAI-compatible chat endpoint (vLLM serving the base model and a LoRA adapter under two names).
It needs no key for a local server and calls no other service: every metric here is computed from the model's own
outputs and the reference labels.

Modes
  tf    teacher-forced: the lines shown as "what you already said" are the reference lines. Every decision is an
        independent request.
  free  free-running: the lines shown are the model's OWN earlier lines in that video. This is how it would run live.

Metrics (per mode)
  macro_f1            mean of F1(speak) and F1(silent) at the exact segment (the EgoProactive challenge metric)
  macro_f1_window     the same with a strict reply window: a model line also counts for a reference line one
                      segment LATER (it came up to one segment early), never for an earlier one
  speak_rate, precision, recall, lines_per_min, repeat_rate (a line that repeats one of its own earlier lines),
  and the same metrics for label-free baselines on the same rows (always speak, always silent, speak every other).

    python egoproactive/eval_policy.py --base_url http://localhost:8000/v1 --model ep \
        --chunks /mnt/halo/data/ep_chunks.jsonl --frames_root /mnt/halo/data/frames_ep --split eval \
        --mode free --seed 0 --out /mnt/halo/eval/ep_free_s0
"""

import argparse
import base64
import difflib
import json
import math
import os
import random
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_rows  # noqa: E402
from build_rows import build_row  # noqa: E402

REPEAT_RATIO = 0.8


def norm(s):
    return " ".join("".join(c.lower() if c.isalnum() else " " for c in s).split())


def is_repeat(text, prior):
    t = norm(text)
    return any(difflib.SequenceMatcher(None, t, norm(p)).ratio() >= REPEAT_RATIO for p in prior)


def parse(text):
    """(speaks, line, well_formed). The decision is the last line that starts with $silent$ or $interrupt$, so a
    $see$ line before it is skipped. Anything that is not a well-formed interrupt counts as silence."""
    lines = [ln.strip() for ln in (text or "").strip().split("\n") if ln.strip()]
    decisions = [ln for ln in lines if ln.startswith(("$silent$", "$interrupt$"))]
    t = decisions[-1] if decisions else (lines[0] if lines else "")
    if t.startswith("$interrupt$"):
        line = t[len("$interrupt$"):].strip()
        if line:
            return 1, line[:300], True
    return 0, "", t == "$silent$"


def parse_seen(text):
    """The observation of a round-3 answer: the text after $see$ on its line, or an empty string."""
    for ln in (text or "").split("\n"):
        if ln.strip().startswith("$see$"):
            return ln.strip()[len("$see$"):].strip()[:300]
    return ""


def to_request(row):
    msgs = []
    for m in row["messages"][:-1]:
        parts = []
        for p in m["content"]:
            if p["type"] == "image":
                with open(p["image"], "rb") as fh:
                    b64 = base64.b64encode(fh.read()).decode()
                parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
            else:
                parts.append({"type": "text", "text": p["text"]})
        msgs.append({"role": m["role"], "content": parts})
    return msgs


class Client:
    def __init__(self, base_url, model, temperature, max_tokens, api_key):
        self.url, self.model, self.temperature, self.max_tokens = base_url.rstrip("/") + "/chat/completions", model, temperature, max_tokens
        self.headers = {"Content-Type": "application/json"}
        if api_key:
            self.headers["Authorization"] = f"Bearer {api_key}"
        self.lock, self.calls, self.seconds, self.prompt_tokens, self.completion_tokens = threading.Lock(), 0, 0.0, 0, 0

    def chat(self, messages, seed, prefill=None):
        """(text, per-token log-probs). ``prefill`` starts the answer with that text and lets the model continue it."""
        req = {"model": self.model, "messages": messages, "temperature": self.temperature,
               "max_tokens": self.max_tokens, "seed": seed, "logprobs": True, "top_logprobs": 10}
        if prefill:
            req["messages"] = messages + [{"role": "assistant", "content": prefill}]
            req.update(continue_final_message=True, add_generation_prompt=False)
        body = json.dumps(req).encode()
        err = None
        for attempt in range(4):
            try:
                t0 = time.time()
                req = urllib.request.Request(self.url, data=body, headers=self.headers)
                with urllib.request.urlopen(req, timeout=300) as resp:
                    out = json.loads(resp.read())
                with self.lock:
                    self.calls += 1
                    self.seconds += time.time() - t0
                    self.prompt_tokens += out.get("usage", {}).get("prompt_tokens", 0)
                    self.completion_tokens += out.get("usage", {}).get("completion_tokens", 0)
                choice = out["choices"][0]
                return (prefill or "") + (choice["message"]["content"] or ""), (choice.get("logprobs") or {}).get("content")
            except Exception as e:  # noqa: BLE001
                err = e
                time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"request failed after retries: {err}")

    def sample(self, messages, seed, n, temperature, prefill=None):
        """n answers drawn at ``temperature`` in one request (for groups of answers to one decision)."""
        req = {"model": self.model, "messages": messages, "temperature": temperature, "max_tokens": self.max_tokens,
               "seed": seed, "n": n}
        if prefill:
            req["messages"] = messages + [{"role": "assistant", "content": prefill}]
            req.update(continue_final_message=True, add_generation_prompt=False)
        body = json.dumps(req).encode()
        err = None
        for attempt in range(4):
            try:
                with urllib.request.urlopen(urllib.request.Request(self.url, data=body, headers=self.headers), timeout=300) as resp:
                    out = json.loads(resp.read())
                with self.lock:
                    self.calls += 1
                return [(prefill or "") + (c["message"]["content"] or "") for c in out["choices"]]
            except Exception as e:  # noqa: BLE001
                err = e
                time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"request failed after retries: {err}")


def _kind(line):
    """Which decision a partly written line can still become: 'int', 'sil', 'both' or None."""
    s = line.lstrip()
    is_int = "$interrupt$".startswith(s) or s.startswith("$interrupt$")
    is_sil = "$silent$".startswith(s) or s.startswith("$silent$")
    return "both" if is_int and is_sil else "int" if is_int else "sil" if is_sil else None


def p_interrupt(logprobs):
    """P(speak) at the token where the answer commits to $interrupt$ or $silent$, from the top alternatives there.
    None when the answer never reaches a decision line."""
    line = ""
    for tok in logprobs or []:
        cands = {c["token"]: math.exp(c["logprob"]) for c in tok.get("top_logprobs") or []}
        cands.setdefault(tok["token"], math.exp(tok["logprob"]))
        if _kind(line) == "both" and _kind(line + tok["token"]) in ("int", "sil"):
            p_int = sum(p for c, p in cands.items() if _kind(line + c) == "int")
            p_sil = sum(p for c, p in cands.items() if _kind(line + c) == "sil")
            return p_int / (p_int + p_sil)
        line = tok["token"].rsplit("\n", 1)[1] if "\n" in tok["token"] else line + tok["token"]
    return None


def check_top(logprobs):
    """The alternatives at the first two tokens of the $check$ status, [{token: probability}, ...]: shows whether a
    status loses at its first word (two statuses that start with the same word pool their probability there)."""
    line, out = "", []
    for tok in logprobs or []:
        if line.strip() == "$check$" or (out and len(out) < 2):
            cands = {c["token"]: round(math.exp(c["logprob"]), 4) for c in tok.get("top_logprobs") or []}
            cands.setdefault(tok["token"], round(math.exp(tok["logprob"]), 4))
            out.append(cands)
            if len(out) == 2:
                return out
        line = tok["token"].rsplit("\n", 1)[1] if "\n" in tok["token"] else line + tok["token"]
    return out


def auc(scores, labels):
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


CHECK_STATUS = {"followed": "followed", "underway": "underway", "not yet": "not_yet", "not followed": "not_followed",
                "moved on": "moved_on", "waiting": "not_yet", "off task": "not_followed",
                "nothing pending": "nothing_pending", "all done": "all_done"}


def parse_check(text):
    """(status, reason) of a round-6 answer's $check$ line; status is "" when there is none or it names no label."""
    for ln in (text or "").split("\n"):
        if ln.strip().startswith("$check$"):
            body = ln.strip()[len("$check$"):].strip()
            head, _, reason = body.partition(":")
            return CHECK_STATUS.get(head.strip().lower(), ""), reason.strip()[:200]
    return "", ""


def before_decision(text):
    """The lines of an answer that come before its decision line, to keep when the decision is replaced."""
    lines = (text or "").strip().split("\n")
    for i in range(len(lines) - 1, -1, -1):
        if lines[i].strip().startswith(("$silent$", "$interrupt$")):
            return "".join(ln + "\n" for ln in lines[:i])
    return "".join(ln + "\n" for ln in lines if ln.strip().startswith(("$see$", "$check$")))


CHASE_GAP_S = 9.0


def is_chase(check_status, now, said):
    """True when a line now would chase the previous one: the model spoke at the last decision (within 9 s) and its
    own check says the user has not got to that line yet. The user gets one segment to respond."""
    return bool(said and now - said[-1]["t"] <= CHASE_GAP_S and check_status in ("not_followed", "not_yet"))


def f1_counts(tp, fp, fn, tn):
    f_pos = 2 * tp / max(1, 2 * tp + fp + fn)
    f_neg = 2 * tn / max(1, 2 * tn + fp + fn)
    return (f_pos + f_neg) / 2


def exact_counts(labels, preds):
    tp = sum(1 for y, p in zip(labels, preds) if y and p)
    fp = sum(1 for y, p in zip(labels, preds) if not y and p)
    fn = sum(1 for y, p in zip(labels, preds) if y and not p)
    return tp, fp, fn, len(labels) - tp - fp - fn


def window_counts(labels, preds):
    """Strict window for one video: a model line at segment m counts for the reference line at m or at m + 1
    (it came on time or up to one segment early), one-to-one, reference lines in time order."""
    refs = [k for k, y in enumerate(labels) if y]
    mods = [k for k, p in enumerate(preds) if p]
    used, hit = set(), 0
    for r in refs:
        for m in (r, r - 1):
            if m in mods and m not in used:
                used.add(m)
                hit += 1
                break
    tn = sum(1 for y, p in zip(labels, preds) if not y and not p)
    return hit, len(mods) - hit, len(refs) - hit, tn


def score(by_video, pred_of):
    ex, win, n, n_speak = [0, 0, 0, 0], [0, 0, 0, 0], 0, 0
    for recs in by_video.values():
        labels, preds = [r["label"] for r in recs], [int(pred_of(r)) for r in recs]
        ex = [a + b for a, b in zip(ex, exact_counts(labels, preds))]
        win = [a + b for a, b in zip(win, window_counts(labels, preds))]
        n += len(recs)
        n_speak += sum(preds)
    tp, fp, fn, _ = ex
    return {"macro_f1": round(f1_counts(*ex), 4), "macro_f1_window": round(f1_counts(*win), 4),
            "speak_rate": round(n_speak / max(1, n), 4), "precision": round(tp / max(1, tp + fp), 4),
            "recall": round(tp / max(1, tp + fn), 4)}


def bootstrap(by_video, key, n=1000, seed=0):
    vids, rng, vals = sorted(by_video), random.Random(seed), []
    for _ in range(n):
        smp = {i: by_video[rng.choice(vids)] for i in range(len(vids))}
        vals.append(score(smp, lambda r: r["pred"])[key])
    vals.sort()
    return [vals[int(0.025 * n)], vals[int(0.975 * n) - 1]]


def summarize(recs, mode, minutes):
    by_video = {}
    for r in sorted(recs, key=lambda r: (r["video_id"], r["chunk"])):
        by_video.setdefault(r["video_id"], []).append(r)
    out = score(by_video, lambda r: r["pred"])
    out["macro_f1_ci95"] = bootstrap(by_video, "macro_f1")
    out["macro_f1_window_ci95"] = bootstrap(by_video, "macro_f1_window")
    spoke = [r for r in recs if r["pred"]]
    out["lines_per_min"] = round(len(spoke) / max(1e-9, minutes), 3)
    out["repeat_rate"] = round(sum(r["repeat"] for r in spoke) / max(1, len(spoke)), 4)
    out["malformed"] = sum(not r["well_formed"] for r in recs)
    out["suppressed"] = sum(bool(r.get("suppressed")) for r in recs)
    if any("seen" in r for r in recs):
        out["no_observation"] = sum(not r.get("seen") for r in recs)
    if any("check" in r for r in recs):
        by = {}
        for r in recs:
            by.setdefault(r["check"] or "none", []).append(r)
        out["checks"] = {k: {"n": len(v), "speaks": round(sum(r["pred"] for r in v) / len(v), 3)} for k, v in sorted(by.items())}
        ref = [r for r in recs if r.get("check_ref")]
        if ref:  # against the teacher's labels, which only fit when the history is the reference coach's (tf)
            out["check_agreement"] = round(sum(r["check"] == r["check_ref"] for r in ref) / len(ref), 4)
            nf = [r for r in ref if r["check_ref"] == "not_followed"]
            said = [r for r in ref if r["check"] == "not_followed"]
            out["check_not_followed"] = {"labelled": len(nf), "found": sum(r["check"] == "not_followed" for r in nf),
                                         "claimed": len(said)}
    out["n"], out["videos"], out["label_speak_rate"] = len(recs), len(by_video), round(sum(r["label"] for r in recs) / len(recs), 4)
    for d in sorted({r["domain"] for r in recs}):
        sub = {v: rs for v, rs in by_video.items() if rs[0]["domain"] == d}
        out[f"macro_f1_{d}"] = score(sub, lambda r: r["pred"])["macro_f1"]
    scored = [r for r in recs if r.get("p_interrupt") is not None]
    out["no_probability"] = len(recs) - len(scored)
    if scored and mode == "tf":
        # Teacher-forced decisions do not depend on each other, so a speak threshold can be read off these rows.
        # The best one is tuned on these very rows: apply it to another split before quoting its score.
        out["auc"] = round(auc([r["p_interrupt"] for r in scored], [r["label"] for r in scored]) or 0.0, 4)
        best = max(((score(by_video, lambda r, th=th / 100: (r.get("p_interrupt") or 0.0) >= th)["macro_f1"], th / 100)
                    for th in range(2, 99, 2)))
        out["best_threshold"], out["macro_f1_best_threshold"] = best[1], best[0]
        out["speak_rate_best_threshold"] = round(sum((r.get("p_interrupt") or 0.0) >= best[1] for r in recs) / len(recs), 4)
    out["baselines"] = {"always_speak": score(by_video, lambda r: 1), "always_silent": score(by_video, lambda r: 0),
                        "every_other": score(by_video, lambda r: r["chunk"] % 2 == 0)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_url", default="http://localhost:8000/v1")
    ap.add_argument("--model", required=True, help="the served model name: the base's, or the adapter's")
    ap.add_argument("--api_key", default=os.environ.get("VLLM_API_KEY", ""))
    ap.add_argument("--chunks", required=True)
    ap.add_argument("--frames_root", required=True)
    ap.add_argument("--split", default="eval")
    ap.add_argument("--mode", default="free", choices=["tf", "free"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max_tokens", type=int, default=128)
    ap.add_argument("--see", action="store_true",
                    help="the round-3 format: the model writes $see$<what it sees> before its decision, and the "
                         "prompt shows the earlier observations (its own when free-running)")
    ap.add_argument("--check", action="store_true",
                    help="the round-6 format: a $check$ line on the most recent line between $see$ and the decision")
    ap.add_argument("--follow", action="store_true",
                    help="the round-7 prompt: --check with a \"moved on\" status, where the model follows the user "
                         "onto the step they chose")
    ap.add_argument("--force_remark", type=int, default=0,
                    help="at a silent decision with no remark: sample this many endings to estimate how likely a "
                         "remark is, and have the model write one")
    ap.add_argument("--remark", action="store_true",
                    help="the round-9 prompt: a silent answer may add a $remark$ line (scored as silence)")
    ap.add_argument("--done", action="store_true",
                    help="the round-8 prompt (round 7 plus an \"all done\" check); implies --check")
    ap.add_argument("--follow2", action="store_true",
                    help="the round-8 prompt: --follow with the statuses \"waiting\" and \"off task\"")
    ap.add_argument("--hold_chase", action="store_true",
                    help="free mode with --check: stay silent when the model spoke at the previous decision and its "
                         "check says the line is not followed or not yet reached (one segment of grace)")
    ap.add_argument("--swap_last_line", action="store_true",
                    help="tf mode, the adjust test: replace the most recent line with a step two lines ahead")
    ap.add_argument("--check_labels", default="",
                    help="label_checks.py labels for this split's reference lines: in tf mode, score the model's checks")
    ap.add_argument("--narrations", default="",
                    help="with --see in tf mode: the reference observations shown for the earlier decisions")
    ap.add_argument("--n_frames", type=int, default=8)
    ap.add_argument("--span_s", type=float, default=8.0)
    ap.add_argument("--max_history", type=int, default=50,
                    help="earlier lines shown; match what the model was trained with (round 1: 4)")
    ap.add_argument("--limit_videos", type=int, default=0)
    ap.add_argument("--videos_file", default="", help="score only the video ids listed in this file, one a line")
    ap.add_argument("--sample_groups", type=int, default=0,
                    help="free mode: at every decision also draw this many answers at --sample_temp and one with the "
                         "opposite decision, and keep the prompt, for offline GRPO groups (grpo_groups.py)")
    ap.add_argument("--sample_temp", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--suppress_repeats", action="store_true",
                    help="free mode: a line that repeats one of the model's own earlier lines is held back (silence)")
    ap.add_argument("--frames_from", default="own", choices=["own", "other"],
                    help="other: show frames from a far moment of the same video (how much does the model use them?)")
    ap.add_argument("--threshold", type=float, default=None,
                    help="speak when P(speak) at the decision token is at least this, in place of the greedy choice")
    ap.add_argument("--threshold_from", default="",
                    help="read the threshold from the best_threshold of this summary (a tf run on a tuning split)")
    ap.add_argument("--out", required=True, help="path prefix: OUT.jsonl and OUT.summary.json")
    a = ap.parse_args()
    if a.threshold_from:
        a.threshold = json.load(open(a.threshold_from))["best_threshold"]

    rows = [r for r in map(json.loads, open(a.chunks)) if r["split"] == a.split]
    rows = [r for r in rows if os.path.exists(os.path.join(a.frames_root, r["video_id"], ".done"))]
    by_video = {}
    for r in rows:
        by_video.setdefault(r["video_id"], []).append(r)
    vids = sorted(by_video)[: a.limit_videos] if a.limit_videos else sorted(by_video)
    if a.videos_file:
        wanted = {ln.strip() for ln in open(a.videos_file) if ln.strip()}
        vids = [v for v in vids if v in wanted]
    for v in vids:
        by_video[v].sort(key=lambda r: r["chunk"])
    if not vids:
        sys.exit(f"no {a.split} videos with frames under {a.frames_root}")
    minutes = sum(by_video[v][-1]["end"] for v in vids) / 60
    client = Client(a.base_url, a.model, a.temperature, a.max_tokens, a.api_key)
    kw = dict(frames_root=a.frames_root, image_root=a.frames_root, n_frames=a.n_frames, span_s=a.span_s,
              max_history=a.max_history)

    def record(r, text, shown):
        pred, line, ok = parse(text)
        return {"video_id": r["video_id"], "chunk": r["chunk"], "t": r["end"], "label": r["label"],
                "domain": r["domain"], "reference": r["answer"], "out": text, "pred": pred, "line": line,
                "well_formed": ok, "n_shown": len(shown)}

    narr = {}
    if a.see and a.narrations:
        narr = {(d["video_id"], d["chunk"]): d["narration"] for d in map(json.loads, open(a.narrations))}
    a.done = a.done or a.remark
    a.check = a.check or a.follow or a.follow2 or a.done
    if a.follow:
        build_rows.CHECK_PROMPT = build_rows.SYSTEM_PROMPT_FOLLOW
    if a.follow2:
        build_rows.CHECK_PROMPT = build_rows.SYSTEM_PROMPT_FOLLOW2
    if a.done:
        build_rows.CHECK_PROMPT = build_rows.SYSTEM_PROMPT_DONE
    if a.remark:
        build_rows.CHECK_PROMPT = build_rows.SYSTEM_PROMPT_REMARK
    a.see = a.see or a.check
    check_labels = {}
    if a.check_labels:
        check_labels = {(d["video_id"], d["chunk"]): d["status"].replace("no_action", "nothing_pending")
                        for d in map(json.loads, open(a.check_labels)) if "status" in d}
    if a.see and a.narrations and not narr:
        narr = {(d["video_id"], d["chunk"]): d["narration"] for d in map(json.loads, open(a.narrations))}
    if a.see and a.mode == "tf" and not narr:
        sys.exit("--see in tf mode needs --narrations for the earlier observations")

    def run_video(v):
        own, own_seen, recs = [], [], []
        for r in by_video[v]:
            hist = r["history"] if a.mode == "tf" else own
            swapped = False
            if a.swap_last_line and hist:
                # the adjust test: the most recent line becomes a step the user has not reached (the reference
                # coach's second line after now), so on screen it is not being followed
                ahead = [x["answer"] for x in by_video[v] if x["label"] and x["chunk"] > r["chunk"]]
                if len(ahead) >= 2:
                    hist, swapped = [dict(h) for h in hist], True
                    hist[-1]["text"] = ahead[1]
            see = {}
            if a.see:
                ref_seen = [{"t": x["end"], "text": narr.get((v, x["chunk"]), "")} for x in by_video[v] if x["chunk"] < r["chunk"]]
                see = {"seen": ref_seen if a.mode == "tf" else list(own_seen), "obs": ""}
                if a.check:
                    see["check"] = ""
            row = build_row(r, history=list(hist), **kw, **see)
            if a.frames_from == "other":
                rows_v = by_video[v]
                far = build_row(rows_v[(r["chunk"] + max(3, len(rows_v) // 2)) % len(rows_v)], history=[], **kw)
                images = [p for p in far["messages"][1]["content"] if p["type"] == "image"]
                row["messages"][1]["content"] = images + [p for p in row["messages"][1]["content"] if p["type"] != "image"]
            request = to_request(row)
            text, logprobs = client.chat(request, seed=a.seed)
            p = p_interrupt(logprobs)
            if a.threshold is not None and p is not None and (p >= a.threshold) != bool(parse(text)[0]):
                kept = before_decision(text) if a.see else ""
                if p >= a.threshold:  # the threshold says speak where the greedy answer was silence: get the line
                    text, _ = client.chat(request, seed=a.seed, prefill=kept + "$interrupt$")
                else:
                    text = kept + "$silent$"
            rec = record(r, text, hist)
            rec["p_interrupt"] = None if p is None else round(p, 4)
            if a.sample_groups:
                # The greedy answer decides how the session goes on; the others are what else the model could have
                # answered here. One of them has the opposite decision, written by the model after the same
                # observation and check, so every group can compare speaking with staying silent.
                cands = [{"src": "greedy", "text": text}]
                cands += [{"src": "sample", "text": t} for t in client.sample(request, a.seed, a.sample_groups, a.sample_temp)]
                kept = before_decision(text) if a.see else ""
                if parse(text)[0]:
                    cands.append({"src": "forced", "text": kept + "$silent$"})
                elif not any(parse(c["text"])[0] for c in cands):
                    cands.append({"src": "forced", "text": client.sample(request, a.seed, 1, 0.7, prefill=kept + "$interrupt$")[0]})
                rec["prompt"], rec["cands"] = row["messages"][:-1], cands
            if a.force_remark and not rec["pred"] and "$remark$" not in text:
                # How likely a remark is after this silence (the share of sampled continuations that write one), and
                # the remark the model writes when it is made to: greedy decoding shows neither while "no remark"
                # is the likelier ending.
                kept = (before_decision(text) if a.see else "") + "$silent$"
                drawn = client.sample(request, a.seed, a.force_remark, 1.0, prefill=kept)
                rec["remark_p"] = round(sum("$remark$" in t for t in drawn) / len(drawn), 3)
                forced = client.chat(request, seed=a.seed, prefill=kept + "\n$remark$")[0]
                rec["remark_forced"] = forced.split("$remark$")[-1].strip().split("\n")[0][:160]
            if a.swap_last_line:
                rec["swapped"] = swapped
            if a.see:
                rec["seen"] = parse_seen(text)
                own_seen.append({"t": r["end"], "text": rec["seen"]})
            if a.check:
                rec["check"], rec["check_reason"] = parse_check(text)
                rec["check_top"] = check_top(logprobs)
                if a.mode == "tf" and check_labels:
                    rec["check_ref"] = check_labels.get((v, r["chunk"]), "")
            rec["repeat"] = bool(rec["pred"] and is_repeat(rec["line"], [d["text"] for d in own]))
            rec["suppressed"] = bool(a.suppress_repeats and rec["repeat"])
            rec["chase_held"] = bool(a.hold_chase and rec["pred"] and is_chase(rec.get("check"), r["end"], own))
            rec["suppressed"] = rec["suppressed"] or rec["chase_held"]
            if rec["suppressed"]:
                rec["pred"], rec["repeat"] = 0, False
            recs.append(rec)
            if rec["pred"]:
                own.append({"t": r["end"], "text": rec["line"]})
        return recs

    t0, recs = time.time(), []
    with ThreadPoolExecutor(a.workers) as pool:
        futs = [pool.submit(run_video, v) for v in vids]
        for i, f in enumerate(as_completed(futs)):
            recs += f.result()
            if (i + 1) % 10 == 0 or i + 1 == len(futs):
                print(f"[{i + 1}/{len(futs)}] videos, {client.calls} calls, {time.time() - t0:.0f}s", flush=True)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out + ".jsonl", "w") as fh:
        for r in sorted(recs, key=lambda r: (r["video_id"], r["chunk"])):
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    summ = summarize(recs, a.mode, minutes)
    summ.update(model=a.model, mode=a.mode, split=a.split, seed=a.seed, temperature=a.temperature, threshold=a.threshold,
                wall_seconds=round(time.time() - t0, 1), mean_latency_s=round(client.seconds / max(1, client.calls), 3),
                mean_prompt_tokens=round(client.prompt_tokens / max(1, client.calls), 1))
    json.dump(summ, open(a.out + ".summary.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in summ.items() if k != "baselines"}))
    print("baselines", json.dumps(summ["baselines"]))


if __name__ == "__main__":
    main()
