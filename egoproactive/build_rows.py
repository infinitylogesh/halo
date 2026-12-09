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
import json
import os

SYSTEM_PROMPT = (
    "You are a proactive coach on smart glasses. You watch the user's first-person video while they do a hands-on "
    "task. After each short segment you either stay silent or say one short, concrete sentence about what to do "
    "next. Speak when a step ends or the next one is about to start, when a tip helps the current step, or when "
    "something is going wrong. Never repeat what you already said.\n"
    "Answer with exactly one line: $silent$ or $interrupt$<your sentence>"
)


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


def own_history_row(row, own, frames_root, image_root, n_frames, span_s, max_history):
    """A row whose "what you already said" lines are the model's OWN lines from a free-running rollout, not the
    reference's. The target stays the reference decision for this moment, except that a reference line the model
    already said (in any earlier line of its rollout) becomes silence: it must not say a step twice, and when its
    own lines ran ahead of the video it has to go by the frames."""
    out = build_row(row, frames_root, image_root, n_frames, span_s, max_history, history=own)
    repeat = bool(row["label"] and already_said(row["answer"], [h["text"] for h in own]))
    if repeat:
        out["messages"][-1]["content"][0]["text"] = "$silent$"
        out["label"] = 0
    out["history_source"], out["target_changed"] = "own", repeat
    return out


def build_row(row, frames_root, image_root, n_frames, span_s, max_history, history=None):
    fps, n = frame_info(frames_root, row["video_id"])
    idx = recent_frames(fps, n, row["end"], n_frames, span_s)
    history = (row["history"] if history is None else history)[-max_history:] if max_history else []
    images = [{"type": "image", "image": os.path.join(image_root, row["video_id"], f"{k:05d}.jpg")} for k in idx]
    text = user_text(row, history, idx[0] / fps)
    answer = f"$interrupt${row['answer']}" if row["label"] else "$silent$"
    return {
        "messages": [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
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
    a = ap.parse_args()

    rows = [r for r in map(json.loads, open(a.chunks)) if r["split"] == a.split]
    rows = [r for r in rows if os.path.exists(os.path.join(a.frames_root, r["video_id"], ".done"))]
    vids = sorted({r["video_id"] for r in rows})
    if a.limit_videos:
        vids = vids[: a.limit_videos]
        rows = [r for r in rows if r["video_id"] in set(vids)]
    rows.sort(key=lambda r: (r["video_id"], r["chunk"]))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    used, n_speak, n_changed, n_out = set(), 0, 0, 0
    kw = dict(frames_root=a.frames_root, image_root=a.image_root, n_frames=a.n_frames, span_s=a.span_s,
              max_history=a.max_history)
    with open(a.out, "w") as fh:
        def emit(out):
            nonlocal n_speak, n_changed, n_out
            n_speak += out["label"]
            n_changed += bool(out.pop("target_changed", False))  # every rows file keeps the same columns
            out.pop("history_source", None)
            n_out += 1
            for part in out["messages"][1]["content"]:
                if part["type"] == "image":
                    used.add(os.path.relpath(part["image"], a.image_root))
            fh.write(json.dumps(out, ensure_ascii=False) + "\n")

        if not a.rollouts:
            for r in rows:
                emit(build_row(r, **kw))
        for path in a.rollouts:
            said = {}
            for d in map(json.loads, open(path)):
                if d["pred"]:
                    said.setdefault(d["video_id"], []).append({"chunk": d["chunk"], "t": d["t"], "text": d["line"]})
            for r in rows:
                own = [{"t": s["t"], "text": s["text"]} for s in said.get(r["video_id"], []) if s["chunk"] < r["chunk"]]
                emit(own_history_row(r, own, **kw))
    if a.frame_list:
        with open(a.frame_list, "w") as fh:
            fh.write("\n".join(sorted(used)) + "\n")
    print(f"{a.split}: {len(vids)} videos, {n_out} rows, {n_speak / max(1, n_out):.1%} speak, "
          f"{n_changed} targets made silent as already said, {len(used)} frames -> {a.out}")


if __name__ == "__main__":
    main()
