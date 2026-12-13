"""EgoProactive decision rows for Halo's image SFT.

One row per decision: the assistant has watched a segment of first-person video (about 8 s) and now either stays
silent or says one line. The row is a conversation Halo's VLM path renders as is:

    system     the coach's instructions (short: every row repeats them)
    user       the last frames (image parts, oldest first), the user's request, the time, the lines said so far
    assistant  "$silent$"  or  "$interrupt$<line>"

Input: chunk rows (one per segment of a video, with the reference decision and the reference lines said earlier)
and a frame store (<frames_root>/<video_id>/<k:05d>.jpg at a fixed fps, with a .done marker holding the fps).
Image parts carry the path the TRAINING job reads, so --image_root names where the frames sit there.

    python egoproactive/build_rows.py --chunks ep_chunks.jsonl --frames_root data/frames_ep \
        --image_root /mnt/halo/data/frames_ep --split train --out rows/ep_train.jsonl
"""

import argparse
import collections
import json
import os
import re

SYSTEM_PROMPT = (
    "You are a proactive coach on smart glasses. You watch the user's first-person video while they do a hands-on "
    "task. After each short segment you either stay silent or say one short, concrete sentence about what to do "
    "next. Speak when a step ends or the next one is about to start, when a tip helps the current step, or when "
    "something is going wrong. Never repeat what you already said.\n"
    "Answer with exactly one line: $silent$ or $interrupt$<your sentence>"
)


# Round 3 format: the model first states what it sees in the current frames, then decides. The observation is a
# target that only the frames can give, and the earlier observations in the prompt are its record of the task so far.
SYSTEM_PROMPT_SEE = (
    "You are a proactive coach on smart glasses. You watch the user's first-person video while they do a hands-on "
    "task. After each short segment, first say in one sentence what the user is doing in the latest frames. Then "
    "either stay silent or say one short, concrete sentence about what to do next. Speak when a step ends or the "
    "next one is about to start, when a tip helps the current step, or when something is going wrong. Never repeat "
    "what you already said.\n"
    "Answer with exactly two lines:\n$see$<what the user is doing now>\n$silent$ or $interrupt$<your sentence>"
)


# Round 6 format: between what it sees and what it decides, the model checks its most recent line against the
# frames. The check is what lets it notice a line that was not followed and answer it.
SYSTEM_PROMPT_CHECK = (
    "You are a proactive coach on smart glasses. You watch the user's first-person video while they do a hands-on "
    "task. After each short segment, write three lines. First, what the user is doing in the latest frames. Second, "
    "a check of your most recent line against that: followed, underway, not yet (they are still on an earlier "
    "step), not followed (they are doing something else) or nothing pending. Third, stay silent or say one short, "
    "concrete sentence. Speak when a step ends or the next one is about to start, when a tip helps the current "
    "step, or when something is going wrong. If your line was not followed, say what to do to get back to the "
    "step. Do not repeat a step that is done or underway.\n"
    "Answer with exactly three lines:\n$see$<what the user is doing now>\n"
    "$check$<followed | underway | not yet | not followed | nothing pending>: <why>\n"
    "$silent$ or $interrupt$<your sentence>"
)
SYSTEM_PROMPT_FOLLOW = (
    "You are a proactive coach on smart glasses. You watch the user's first-person video while they do a hands-on "
    "task. After each short segment, write three lines. First, what the user is doing in the latest frames. Second, "
    "a check of your most recent line against that: followed, underway, moved on (they are working on another step "
    "of the task), not yet (they have not started anything), not followed (they have left the task) or nothing "
    "pending. Third, stay silent or say one short, concrete sentence. Speak when a step ends or the next one is "
    "about to start, when a tip helps the current step, or when something is going wrong. If they have moved on to "
    "another step, follow them at once: say what helps with that step and what comes after it. If your line was not "
    "followed, say what to do to get back to the task. Do not repeat a step that is done or underway.\n"
    "Answer with exactly three lines:\n$see$<what the user is doing now>\n"
    "$check$<followed | underway | moved on | not yet | not followed | nothing pending>: <why>\n"
    "$silent$ or $interrupt$<your sentence>"
)
# Round 8 (rewrite_lines.py): a seventh status for a finished task, so the model has something to write there other
# than "followed" and an old step.
SYSTEM_PROMPT_DONE = SYSTEM_PROMPT_FOLLOW.replace(
    "not followed (they have left the task) or nothing pending.",
    "not followed (they have left the task), all done (your last step is finished and nothing is left) or nothing "
    "pending.").replace("not followed | nothing pending>", "not followed | all done | nothing pending>")
assert SYSTEM_PROMPT_DONE.count("all done") == 2

# Round 9 (remark_rows.py): a silent answer may carry a fourth line, a short remark. The decision line is unchanged,
# so everything that scores or thresholds it reads a remark as silence.
SYSTEM_PROMPT_REMARK = SYSTEM_PROMPT_DONE.replace(
    "Do not repeat a step that is done or underway.\n",
    "Do not repeat a step that is done or underway. If they have moved on to a step that is a valid part of the "
    "task, you may first tell them that it is fine. When you stay silent you may add a fourth line, a remark of a "
    "few words, only when there is something specific and useful to say about what the user is doing right now: a "
    "tip, a caution, how it is going, praise for a step they just finished, or that a different valid step is fine. "
    "A remark never gives the next step.\n").replace(
    "$silent$ or $interrupt$<your sentence>", "$silent$ or $interrupt$<your sentence>\n"
    "and, only after $silent$ and only when it is worth saying:\n$remark$<a few words>")
assert "$remark$" in SYSTEM_PROMPT_REMARK and "fourth line" in SYSTEM_PROMPT_REMARK

# Round 8: every status starts with its own word. "not yet" and "not followed" shared their first word, so their
# probability pooled there and "moved on" was never written.
SYSTEM_PROMPT_FOLLOW2 = (
    SYSTEM_PROMPT_FOLLOW
    .replace("not yet (they have not started anything), not followed (they have left the task)",
             "waiting (they have not started anything), off task (they have left the task)")
    .replace("If your line was not followed, say", "If they are off task, say")
    .replace("moved on | not yet | not followed | nothing pending", "moved on | waiting | off task | nothing pending")
)
assert "not yet" not in SYSTEM_PROMPT_FOLLOW2 and "off task | nothing" in SYSTEM_PROMPT_FOLLOW2
CHECK_PROMPT = SYSTEM_PROMPT_CHECK  # main() switches it to SYSTEM_PROMPT_FOLLOW for round-7 rows
CHECK_WORDS = {"followed": "followed", "underway": "underway", "not_yet": "not yet", "not_followed": "not followed",
               "no_action": "nothing pending", "nothing_pending": "nothing pending", "moved_on": "moved on"}
CHECK_WORDS2 = dict(CHECK_WORDS, not_yet="waiting", not_followed="off task")


def check_text(status, reason):
    return f"{CHECK_WORDS[status]}: {' '.join((reason or '').split())}".rstrip(": ") if reason else CHECK_WORDS[status]


def frame_info(frames_root, video_id):
    meta = json.load(open(os.path.join(frames_root, video_id, ".done")))
    return float(meta["fps"]), int(meta["n_frames"])


def recent_frames(fps, n_frames, now, n, span_s):
    """Indices of up to n frames in (now - span_s, now], evenly spaced and always ending on the latest frame. Never a
    frame after ``now``."""
    last = min(int(now * fps + 1e-6), n_frames - 1)
    first = max(int((now - span_s) * fps + 1e-6), 0)
    idx = list(range(first, last + 1))
    if len(idx) <= n:
        return idx
    step = (len(idx) - 1) / (n - 1)
    return [idx[round(i * step)] for i in range(n)]


def user_text(row, history, first_t):
    lines = [f"User's request: {row['query']}"]
    lines.append(f"Current time: {row['end']:.0f}s. The frames above cover {first_t:.0f}s-{row['end']:.0f}s (oldest first).")
    if history:
        lines.append("What you already said (most recent last):")
        lines += [f"- t={h['t']:.0f}s: {h['text']}" for h in history]
    else:
        lines.append("You have not said anything yet.")
    lines.append("Decide now: $silent$ or $interrupt$<sentence>.")
    return "\n".join(lines)


def user_text_see(row, history, seen, first_t, max_history, check=False):
    """The round-3 user text: one entry per earlier decision, what was seen and, where a line was said, the line."""
    said = {round(h["t"], 1): h["text"] for h in history}
    entries = []
    for s in seen:
        line = said.pop(round(s["t"], 1), None)
        entries.append((s["t"], f"- t={s['t']:.0f}s: saw: {s['text']}" + (f" | said: {line}" if line else "")))
    entries += [(t, f"- t={t:.0f}s: said: {x}") for t, x in said.items()]  # a line with no observation beside it
    entries = [e for _, e in sorted(entries, key=lambda e: e[0])][-max_history:] if max_history else []
    lines = [f"User's request: {row['query']}"]
    lines.append(f"Current time: {row['end']:.0f}s. The frames above cover {first_t:.0f}s-{row['end']:.0f}s (oldest first).")
    if entries:
        lines.append("So far, what you saw and what you said (most recent last):")
        lines += entries
    else:
        lines.append("Nothing has happened yet: this is your first look.")
    if check:
        lines.append("Now write $see$ and what the user is doing, then $check$ and how they responded to your most "
                     "recent line, then $silent$ or $interrupt$<sentence>, each on its own line.")
    else:
        lines.append("Now write $see$ and what the user is doing, then on a new line $silent$ or $interrupt$<sentence>.")
    return "\n".join(lines)


STOPWORDS = set("a an and are as at be but by do for from get go got grab have in into is it its just let lets make "
                "now of on or so some take that the then there this those time to up with you your youre".split())


def stems(text):
    """Content words of a line as 4-letter stems: enough to tell that two lines name the same step."""
    words = "".join(c.lower() if c.isalnum() else " " for c in text.replace("'", "").replace("\u2019", "")).split()
    return {w[:4] for w in words if w not in STOPWORDS and len(w) > 2}


def already_said(line, earlier, threshold=0.4, min_shared=3):
    """True when one of the earlier lines shares at least ``min_shared`` content stems with the line, and at least
    ``threshold`` of the shorter line's. Two lines that only name the same object do not match."""
    a = stems(line)
    for e in earlier:
        b = stems(e)
        shared = len(a & b)
        if shared >= min_shared and shared / min(len(a), len(b)) >= threshold:
            return True
    return False


GRACE_S = 9.0  # a line said at the previous decision is not chased yet: the user gets one segment to respond


NEED_SECOND = False  # --need_second: a not-followed label counts only when a second model has looked at the row


def second_look(status, reason, second):
    """A second model looked at a not-followed row again: where it disagrees, its label stands. With --need_second
    a not-followed row it has not looked at gets no status (None), and is dropped."""
    if status == "not_followed" and second and second.get("status") in CHECK_WORDS and second["status"] != "not_followed":
        return second["status"], second.get("reason") or reason
    if status == "not_followed" and NEED_SECOND and not (second and second.get("status") in CHECK_WORDS):
        return None, reason
    return status, reason


def answer_not_followed(row, check, second):
    """The target for a decision whose most recent line was not followed. A line said only just now is not chased:
    the reference coach's decision stands, which is mostly silence, so the user gets a segment to respond (round 6
    dropped these rows and the model nagged). Otherwise the reference coach's line if it speaks, else the second
    model's, or None (drop the row)."""
    if row["label"] or row["end"] - (check.get("last_t") or 0.0) <= GRACE_S:
        return row
    if not (second and second.get("line")):
        return None
    return dict(row, label=1, answer=second["line"])


def moved_on(status, follow, said):
    """The line that follows the user onto the step they chose (round 7), or "": the teacher found them working on
    another step of the task that no line so far covers. There is no grace period: the coach follows at once."""
    if status == "not_yet" and follow and follow.get("status") == "moved_on" and follow.get("line"):
        said_part = re.split(r",? but |, they | and they ", follow.get("reason", ""))[0]
        if not stems(said_part) & stems(follow.get("last_line", "")):
            return ""  # the reason quotes some other line than the most recent one: not a row to learn from
        return "" if already_said(follow["line"], said) else follow["line"]
    return ""


def after_done(status, follow, target, said):
    """The user has done the line and is on something no line covers (follow pass), and the reference coach says
    nothing new here: the row speaks the line written for that moment."""
    line = (follow or {}).get("next_line") or ""
    if status == "followed" and (follow or {}).get("status") == "followed" and line and not target["label"] \
            and not already_said(line, said):
        return dict(target, label=1, answer=line)
    return target


def follow_status(status, reason, follow):
    """The follow pass also corrects a "not yet" whose user is in fact doing the line (underway) or past it
    (followed)."""
    if status == "not_yet" and follow and follow.get("status") in ("underway", "followed"):
        return follow["status"], follow.get("reason") or reason
    return status, reason


def checked_ref_row(row, check, second, kw, seen, obs, follow=None):
    """A round-6 row with the reference coach's lines as history, or None to drop it."""
    status, reason = second_look(check["status"], check.get("reason", ""), second)
    target = answer_not_followed(row, check, second) if status == "not_followed" else row
    if target is None or status is None:
        return None
    status, reason = follow_status(status, reason, follow)
    line = moved_on(status, follow, [h["text"] for h in row["history"]])
    if line:  # the reference coach's own line stands when it speaks here: it is its answer to the same moment
        status, reason = "moved_on", follow.get("reason") or reason
        target = row if row["label"] else dict(row, label=1, answer=line)
    target = after_done(status, follow, target, [h["text"] for h in row["history"]])
    out = build_row(target, seen=seen, obs=obs, check=check_text(status, reason), **kw)
    out["target_changed"], out["check_status"] = target is not row, status
    return out


def checked_own_row(row, own, own_check, ref_check, second, kw, seen, obs, follow=None):
    """A round-6 own-history row, or None when no line can be given for a line that was not followed.

    ``own_check`` is the teacher's label for the model's most recent line, ``ref_check`` its label at the same
    moment for the reference coach's most recent line, ``second`` a second model's look at a not-followed row.
    "Not followed" needs both first labels to agree that the user has left the task, and the second model too:
    when the user is doing what the reference coach asked, the model's own line was early, which is "not yet".
    A line that was not followed is answered, unless it was said only at the previous decision: with the reference
    coach's line if it speaks now, else with the second model's. A reference line the model already said is not
    said again; only a line that was not followed is repeated, as a correction."""
    status, reason = own_check["status"], own_check.get("reason", "")
    if status == "not_followed" and (ref_check or {}).get("status") != "not_followed":
        status = "not_yet"
    status, reason = second_look(status, reason, second)
    if status is None:
        return None
    status, reason = follow_status(status, reason, follow)
    target, changed = row, False
    line = moved_on(status, follow, [h["text"] for h in own])
    if line:  # the user is on another step of the task: say the line written for that step, at once
        status, reason = "moved_on", follow.get("reason") or reason
        target, changed = dict(row, label=1, answer=line), True
    elif status == "not_followed":
        target = answer_not_followed(row, own_check, second)
        if target is None:
            return None
        changed = target is not row
    elif row["label"] and status != "nothing_pending" and already_said(row["answer"], [h["text"] for h in own]):
        # a line the model has said is not said again while the user is on it, done with it, or not there yet
        target, changed = dict(row, label=0, answer=""), True
    if after_done(status, follow, target, [h["text"] for h in own]) is not target:
        target, changed = after_done(status, follow, target, [h["text"] for h in own]), True
    out = build_row(target, history=own, seen=seen, obs=obs, check=check_text(status, reason), **kw)
    out["history_source"], out["target_changed"], out["check_status"] = "own", changed, status
    return out


def own_history_row(row, own, frames_root, image_root, n_frames, span_s, max_history, seen=None, obs=None):
    """A row whose "what you already said" lines are the model's OWN lines from a free-running rollout, not the
    reference's. The target stays the reference decision for this moment, except that a reference line the model
    already said (in any earlier line of its rollout) becomes silence: it must not say a step twice, and when its
    own lines ran ahead of the video it has to go by the frames."""
    repeat = bool(row["label"] and already_said(row["answer"], [h["text"] for h in own]))
    target = dict(row, label=0, answer="") if repeat else row
    out = build_row(target, frames_root, image_root, n_frames, span_s, max_history, history=own, seen=seen, obs=obs)
    out["history_source"], out["target_changed"] = "own", repeat
    return out


def build_row(row, frames_root, image_root, n_frames, span_s, max_history, history=None, seen=None, obs=None,
              check=None):
    """``seen`` (the observations at the earlier decisions, [{t, text}]) switches the row to the round-3 format, where
    the answer starts with ``$see$<obs>``: what the user is doing in these frames. ``check`` (the text after
    ``$check$``) adds the round-6 line between the two."""
    fps, n = frame_info(frames_root, row["video_id"])
    idx = recent_frames(fps, n, row["end"], n_frames, span_s)
    history = row["history"] if history is None else history
    images = [{"type": "image", "image": os.path.join(image_root, row["video_id"], f"{k:05d}.jpg")} for k in idx]
    answer = f"$interrupt${row['answer']}" if row["label"] else "$silent$"
    if seen is None:
        system = SYSTEM_PROMPT
        text = user_text(row, history[-max_history:] if max_history else [], idx[0] / fps)
    else:
        system = SYSTEM_PROMPT_SEE if check is None else CHECK_PROMPT
        text = user_text_see(row, history, seen, idx[0] / fps, max_history, check=check is not None)
        answer = f"$see${obs or ''}\n" + (f"$check${check}\n" if check is not None and obs is not None else "") + answer
    return {
        "messages": [
            {"role": "system", "content": [{"type": "text", "text": system}]},
            {"role": "user", "content": images + [{"type": "text", "text": text}]},
            {"role": "assistant", "content": [{"type": "text", "text": answer}]},
        ],
        "video_id": row["video_id"],
        "chunk": row["chunk"],
        "t": row["end"],
        "label": row["label"],
        "domain": row["domain"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", required=True)
    ap.add_argument("--frames_root", required=True, help="where the frames are now, to read each video's fps")
    ap.add_argument("--image_root", required=True, help="where the training job reads the frames")
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_frames", type=int, default=8)
    ap.add_argument("--span_s", type=float, default=8.0)
    ap.add_argument("--max_history", type=int, default=50,
                    help="earlier lines shown, most recent last (round 1 trained with 4)")
    ap.add_argument("--limit_videos", type=int, default=0)
    ap.add_argument("--frame_list", default=None, help="also write the frame files the rows use, one per line")
    ap.add_argument("--rollouts", nargs="*", default=[],
                    help="free-running outputs of eval_policy.py on this split: write rows with the model's own "
                         "lines as the history instead of the reference's (one set of rows per file)")
    ap.add_argument("--narrations", default="",
                    help="one-sentence narrations per segment (narrate.py): write round-3 rows, which state what is "
                         "seen before deciding and show the earlier observations")
    ap.add_argument("--own_notes", action="store_true",
                    help="with --rollouts and --narrations: the earlier observations in the prompt are the rollout's "
                         "own $see$ notes, which can be stale or wrong, not the narrations. The observation to write "
                         "now stays the narration, so the frames decide and not the notes")
    ap.add_argument("--checks", default="",
                    help="label_checks.py labels for the reference coach's lines: write round-6 rows, which check the "
                         "most recent line against the frames before deciding")
    ap.add_argument("--own_checks", nargs="*", default=[], help="with --rollouts: the labels for each rollout's own lines")
    ap.add_argument("--second", nargs="*", default=[], help="with --rollouts: label_checks.py confirm output per rollout")
    ap.add_argument("--ref_second", default="", help="label_checks.py confirm output for the --checks labels")
    ap.add_argument("--follow", nargs="*", default=[],
                    help="with --rollouts: label_checks.py follow output per rollout; writes round-7 rows, where a "
                         "not-yet row whose user is on another step becomes \"moved on\" with a line for that step")
    ap.add_argument("--ref_follow", default="", help="label_checks.py follow output for the --checks labels")
    ap.add_argument("--distinct_words", action="store_true",
                    help="round 8: write \"waiting\" for not yet and \"off task\" for not followed")
    ap.add_argument("--need_second", action="store_true",
                    help="drop a not-followed row that the second model has not looked at")
    ap.add_argument("--repeat_not_followed", type=int, default=1, help="write each not-followed row this many times")
    a = ap.parse_args()
    global NEED_SECOND, CHECK_PROMPT
    NEED_SECOND = a.need_second
    if a.follow or a.ref_follow:
        CHECK_PROMPT = SYSTEM_PROMPT_FOLLOW
    if a.distinct_words:
        CHECK_PROMPT = SYSTEM_PROMPT_FOLLOW2
        CHECK_WORDS.update(CHECK_WORDS2)

    rows = [r for r in map(json.loads, open(a.chunks)) if r["split"] == a.split]
    rows = [r for r in rows if os.path.exists(os.path.join(a.frames_root, r["video_id"], ".done"))]
    vids = sorted({r["video_id"] for r in rows})
    if a.limit_videos:
        vids = vids[: a.limit_videos]
        rows = [r for r in rows if r["video_id"] in set(vids)]
    rows.sort(key=lambda r: (r["video_id"], r["chunk"]))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    used, n_speak, n_changed, n_out = set(), 0, 0, 0
    statuses, dropped = collections.Counter(), collections.Counter()
    kw = dict(frames_root=a.frames_root, image_root=a.image_root, n_frames=a.n_frames, span_s=a.span_s,
              max_history=a.max_history)
    with open(a.out, "w") as fh:
        def emit(out):
            nonlocal n_speak, n_changed, n_out
            n_speak += out["label"]
            n_changed += bool(out.pop("target_changed", False))  # every rows file keeps the same columns
            out.pop("history_source", None)
            if a.checks:
                statuses[out.setdefault("check_status", "")] += 1
            n_out += 1
            for part in out["messages"][1]["content"]:
                if part["type"] == "image":
                    used.add(os.path.relpath(part["image"], a.image_root))
            fh.write(json.dumps(out, ensure_ascii=False) + "\n")

        narr, times = {}, {}
        if a.narrations:
            narr = {(d["video_id"], d["chunk"]): d["narration"] for d in map(json.loads, open(a.narrations)) if d.get("narration")}
            rows = [r for r in rows if (r["video_id"], r["chunk"]) in narr]
            for r in rows:
                times.setdefault(r["video_id"], []).append((r["chunk"], r["end"]))

        def see(r):
            """The observations at this video's earlier decisions, and this moment's."""
            if not a.narrations:
                return {}
            seen = [{"t": t, "text": narr[(r["video_id"], k)]} for k, t in times[r["video_id"]] if k < r["chunk"]]
            return {"seen": seen, "obs": narr[(r["video_id"], r["chunk"])]}

        def load(path):
            return {(d["video_id"], d["chunk"]): d for d in map(json.loads, open(path)) if "status" in d}

        def emit_n(out):
            for _ in range(a.repeat_not_followed if out.get("check_status") == "not_followed" else 1):
                emit(dict(out))

        checks = load(a.checks) if a.checks else {}
        ref_second = load(a.ref_second) if a.ref_second else {}
        ref_follow = load(a.ref_follow) if a.ref_follow else {}
        if a.checks and not a.narrations:
            raise SystemExit("--checks needs --narrations: a round-6 row states what it sees before the check")
        if not a.rollouts and a.checks:
            for r in rows:
                c = checks.get((r["video_id"], r["chunk"]))
                key = (r["video_id"], r["chunk"])
                out = c and checked_ref_row(r, c, ref_second.get(key), kw, **see(r), follow=ref_follow.get(key))
                if not out:  # the reference coach waits in silence there: no example of answering the line
                    dropped[("no label" if c is None else "not followed, no line to say")] += 1
                    continue
                emit_n(out)
        elif not a.rollouts:
            for r in rows:
                emit(build_row(r, **kw, **see(r)))
        for path in a.rollouts:
            said, notes = {}, {}
            for d in map(json.loads, open(path)):
                if d["pred"]:
                    said.setdefault(d["video_id"], []).append({"chunk": d["chunk"], "t": d["t"], "text": d["line"]})
                if d.get("seen"):
                    notes.setdefault(d["video_id"], []).append({"chunk": d["chunk"], "t": d["t"], "text": d["seen"]})
            i = a.rollouts.index(path)
            own_labels = load(a.own_checks[i]) if a.checks else {}
            second = load(a.second[i]) if a.checks and len(a.second) > i else {}
            follow = load(a.follow[i]) if a.checks and len(a.follow) > i else {}
            if a.own_notes and not (a.narrations and notes):
                raise SystemExit(f"--own_notes needs --narrations and a rollout with $see$ notes: {path}")
            for r in rows:
                own = [{"t": s["t"], "text": s["text"]} for s in said.get(r["video_id"], []) if s["chunk"] < r["chunk"]]
                ctx = see(r)
                if a.own_notes:
                    ctx["seen"] = [{"t": s["t"], "text": s["text"]} for s in sorted(notes.get(r["video_id"], []), key=lambda s: s["chunk"])
                                   if s["chunk"] < r["chunk"]]
                if not a.checks:
                    emit(own_history_row(r, own, **kw, **ctx))
                    continue
                key = (r["video_id"], r["chunk"])
                if key not in own_labels:
                    dropped["no label"] += 1  # the own lines were labelled for some of the videos only
                    continue
                out = checked_own_row(r, own, own_labels[key], checks.get(key), second.get(key), kw, ctx["seen"], ctx["obs"],
                                      follow=follow.get(key))
                if out is None:
                    dropped["not followed, no line to say"] += 1
                    continue
                emit_n(out)
    if a.frame_list:
        with open(a.frame_list, "w") as fh:
            fh.write("\n".join(sorted(used)) + "\n")
    print(f"{a.split}: {len(vids)} videos, {n_out} rows, {n_speak / max(1, n_out):.1%} speak, "
          f"{n_changed} targets changed (already said, or a line added where one was not followed), "
          f"{len(used)} frames -> {a.out}")
    if a.checks:
        print(f"checks: {dict(statuses.most_common())}; dropped: {dict(dropped)}")


if __name__ == "__main__":
    main()
