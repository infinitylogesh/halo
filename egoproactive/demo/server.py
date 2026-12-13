"""Local server for the live demo: serves the page, builds each decision's prompt exactly as training did, and asks
the model deployed on Modal (egoproactive/modal_app.py, class Policy) with your own Modal credentials.

    modal deploy egoproactive/modal_app.py
    python egoproactive/demo/server.py --adapter /mnt/halo/checkpoints/<run>/checkpoint-<n> \
        --videos <folder of held-out .mp4 files> --chunks <ep_chunks.jsonl> --port 8770

Open http://localhost:8770. The page streams a video file or the camera, keeps the last seconds of frames, and at
each tick posts 8 frames with the request and the lines said so far. Nothing is stored.
"""

import argparse
import base64
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from build_rows import (SYSTEM_PROMPT, SYSTEM_PROMPT_CHECK, SYSTEM_PROMPT_DONE, SYSTEM_PROMPT_REMARK, SYSTEM_PROMPT_FOLLOW, SYSTEM_PROMPT_FOLLOW2,  # noqa: E402
                        SYSTEM_PROMPT_SEE, user_text, user_text_see)
from build_rows import already_said, stems  # noqa: E402
from eval_policy import before_decision, is_chase, is_repeat, p_interrupt, parse, parse_check, parse_seen  # noqa: E402

ARGS = None
POLICY = {}


def policy(adapter):
    import modal

    if adapter not in POLICY:
        extra = {"base_model": ARGS.base_model} if ARGS.base_model else {}
        POLICY[adapter] = modal.Cls.from_name("halo-egoproactive", "Policy")(adapter=adapter, **extra)
    return POLICY[adapter]


PATIENCE_S = 8.0   # the eagerness rule counts silence in units of one trained segment
THRESHOLD_FLOOR = 0.12


def speak_threshold(payload, now):
    """The P(speak) the model must reach at this decision, or None to take its own answer. ``threshold`` is the bar
    right after a line; ``patience`` lowers it for every further 8 s of silence, so a coach that has said nothing for
    a while needs less to give the next step."""
    if payload.get("threshold") is None:
        return None
    said = payload.get("history", [])
    silent_for = max(0.0, (now - said[-1]["t"]) / PATIENCE_S - 1.0) if said else 0.0
    return max(THRESHOLD_FLOOR, float(payload["threshold"]) - float(payload.get("patience") or 0.0) * silent_for)


def talk_seconds(line):
    """Roughly how long the page's voice needs for a line (about three words a second)."""
    return min(6.0, max(3.0, len(line.split()) / 3.0))


def held_line(said, check_status, now, history, min_step_s=8.0):
    """Why a line the model wants to say is held back, or "". A repeat: it matches a line of this session and adds
    fewer than two new content words (two lines of the same shape about different things are not a repeat). A chase:
    it restates the line said at the previous decision before the user could respond; a line about something else,
    which follows the user onto another step, goes through. Early: the next step ("followed") sooner than
    min_step_s after the last line. The model learned from decisions about 8 s apart, so it never saw a step judged
    followed 2 to 6 s after it was given; asked every 2 s, the round-8 model did that for 12 of 57 lines (round 7:
    1 of 52), e.g. "let it sit for a minute" and 5 s later "slice it into wedges". The line is asked for again at
    the next decision, so it comes a few seconds later; corrections and a first line are not delayed."""
    texts = [h["text"] for h in history]
    # Deciding every 2 s, a second line can arrive while the first is still being spoken (three lines in 4.4 s in
    # one session). It is held, not lost: the model is asked again at the next decision.
    if history and now - history[-1]["t"] < talk_seconds(texts[-1]):
        return "talking"
    if history and check_status == "followed" and now - history[-1]["t"] < min_step_s:
        return "early"
    if any(is_repeat(said, [p]) and len(stems(said) - stems(p)) < 2 for p in texts):
        return "repeat"
    if check_status is not None and is_chase(check_status, now, history) and already_said(said, texts[-1:]):
        return "chase"
    return ""


def parse_remark(text):
    """The remark of a silent answer: its $remark$ line, if it comes after the $silent$ decision."""
    lines = [ln.strip() for ln in (text or "").strip().split("\n") if ln.strip()]
    if len(lines) >= 2 and lines[-2] == "$silent$" and lines[-1].startswith("$remark$"):
        return lines[-1][len("$remark$"):].strip()[:120]
    return ""


def held_remark(remark, now, history, remarks, gap_s=6.0):
    """(remark to say, remark held back). A remark waits while a line is still being spoken, comes no sooner than
    gap_s after the last remark, and is said once: asked every 2 s, the model writes the same one again while the
    scene holds."""
    if not remark:
        return "", ""
    if history and now - history[-1]["t"] < talk_seconds(history[-1]["text"]):
        return "", remark
    if remarks and now - remarks[-1]["t"] < gap_s:
        return "", remark
    if is_repeat(remark, [r["text"] for r in remarks]):
        return "", remark
    return remark, ""


CAUGHT_UP = {"followed", "moved_on", "nothing_pending", "all_done"}


def may_push(status, ahead, silent_s, settle_s):
    """Whether the eagerness bar may make a silent model speak. A line pushed out while its own check says the
    current step is still underway is the NEXT step, so every such line puts the coach one step further ahead of
    the person. With only the bar, which drops with silence, one came every 16 s and the coach reached "you're
    all set" while the person was still on step three. One step ahead is what the reference coach does; once
    there, the next pushed line waits settle_s since the last line unless a check says the person caught up.
    (In the sessions that felt right the pushed lines came 32 to 40 s apart; in the one that ran away, 16 s.)"""
    return status != "underway" or ahead < 1 or silent_s >= settle_s


def decide(payload):
    """payload: frames (JPEG data URLs, oldest first), query, now (s), first_t (s), history [{t, text}], model."""
    frames = payload["frames"][-ARGS.n_frames:]
    row = {"query": payload["query"], "end": float(payload["now"])}
    first_t = float(payload.get("first_t", max(0.0, row["end"] - 8.0)))
    if ARGS.see:  # round-3 format: what was seen and said at every earlier decision
        text = user_text_see(row, payload.get("history", []), payload.get("seen", []), first_t, ARGS.max_history,
                             check=ARGS.check)
    else:
        text = user_text(row, payload.get("history", [])[-ARGS.max_history:], first_t)
    messages = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT_REMARK if ARGS.remark else SYSTEM_PROMPT_DONE if ARGS.done else SYSTEM_PROMPT_FOLLOW2 if ARGS.follow2 else SYSTEM_PROMPT_FOLLOW if ARGS.follow else SYSTEM_PROMPT_CHECK if ARGS.check else SYSTEM_PROMPT_SEE if ARGS.see else SYSTEM_PROMPT}]},
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": f}} for f in frames]
         + [{"type": "text", "text": text}]},
    ]
    t0 = time.time()
    call = lambda **kw: policy(ARGS.adapter).decide.remote(  # noqa: E731
        messages, model=payload.get("model", "ep"), max_tokens=224 if ARGS.remark else 192 if ARGS.check else 128, **kw)
    bar = speak_threshold(payload, row["end"])
    line_temp = float(payload.get("line_temp") or 0.0)
    out = call(logprobs=bar is not None)
    first_text = out["text"]  # a remark is read from the model's own answer, never from one the bar rewrote
    p = p_interrupt(out.get("logprobs")) if bar is not None else None
    speak, said, _ = parse(out["text"])
    speak = bool(speak)
    status = parse_check(out["text"])[0] if ARGS.check else None
    ahead = 0 if status in CAUGHT_UP else int(payload.get("ahead") or 0)
    said_before = payload.get("history", [])
    silent_s = row["end"] - said_before[-1]["t"] if said_before else 1e9
    capped = (p is not None and p >= bar and not speak
              and not may_push(status, ahead, silent_s, float(payload.get("settle_s", 24))))
    if p is not None and (p >= bar) != speak and not capped:  # the bar overrides the model's own (most likely) answer
        kept = before_decision(out["text"]) if ARGS.see else ""
        if p >= bar:  # silent by itself, but likely enough to speak: have it write the line
            more = call(prefill=kept + "$interrupt$", temperature=line_temp)
            out = dict(out, text=more["text"], server_seconds=out["server_seconds"] + more["server_seconds"])
        else:
            out = dict(out, text=kept + "$silent$")
        speak, said, _ = parse(out["text"])
        speak = bool(speak)
    elif speak and line_temp > 0 and ARGS.see:
        # The decision stays the most likely one; only the words of the line are sampled. Always taking the most
        # likely words turns the commonest opener into a tic ("Time to" opens 18% of the lines the model learned
        # from and opened 51% of the lines it said live).
        more = call(prefill=before_decision(out["text"]) + "$interrupt$", temperature=line_temp)
        if parse(more["text"])[1]:
            out = dict(out, text=more["text"], server_seconds=out["server_seconds"] + more["server_seconds"])
            said = parse(out["text"])[1]
    # A line the model already said is held back (checked against everything said in this session, not only the
    # last lines the prompt shows), and so is one that restates the line said at the previous decision.
    why = held_line(said, status, row["end"], payload.get("history", []),
                    float(payload.get("min_step_s", 8))) if speak and payload.get("hold_repeats", True) else ""
    held = bool(why)
    if held:
        speak = False
    if speak and status == "underway":  # the next step, given before this one is finished
        ahead += 1
    remark, remark_held = "", ""
    if ARGS.remark and not speak and not held and out["text"] == first_text:
        hist, remarks, gap = payload.get("history", []), payload.get("remarks", []), float(payload.get("remark_gap_s", 6))
        cand = parse_remark(first_text)
        # The remark bar. After a silence "no remark" is nearly always the likelier ending (round 9b gives a remark
        # 17% while a step is underway and wrote none in 168 most-likely answers), so the most likely answer hides
        # what the model learned. Here its own chance decides: one ending is drawn at temperature 1, and if that
        # ending is a remark, the model writes its most likely remark. Not asked while a remark could not be said.
        if not cand and payload.get("remark_draw", True) and held_remark("x", row["end"], hist, [dict(r, text="") for r in remarks], gap)[0]:
            kept = before_decision(first_text) + "$silent$"
            drawn = call(prefill=kept, temperature=1.0)
            extra = drawn["server_seconds"]
            if parse_remark(drawn["text"]):
                more = call(prefill=kept + "\n$remark$")
                cand, extra = parse_remark(more["text"]), extra + more["server_seconds"]
            out = dict(out, server_seconds=out["server_seconds"] + extra)
        remark, remark_held = held_remark(cand, row["end"], hist, remarks, gap)
    return {"speak": speak, "line": said if speak else "", "held_back": said if held else "", "held_why": why,
            "ahead": ahead, "capped": capped, "remark": remark, "remark_held": remark_held,
            "p_speak": None if p is None else round(p, 3), "bar": None if bar is None else round(bar, 3),
            "raw": out["text"],
            "seen": parse_seen(out["text"]) if ARGS.see else None,
            "check": ": ".join(x for x in parse_check(out["text"]) if x).replace("_", " ") if ARGS.check else None,
            "model": out["model"], "seconds": round(time.time() - t0, 2), "server_seconds": out["server_seconds"],
            "prompt_tokens": out.get("prompt_tokens")}


def log_decision(payload, out):
    """One line per decision in data/ep_review/demo_sessions.jsonl (not in git), without the frames, so a session
    run in the page can be read back afterwards."""
    try:
        path = os.path.join(HERE, "..", "..", "data", "ep_review", "demo_sessions.jsonl")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        rec = {"wall": round(time.time(), 1), "adapter": ARGS.adapter, "video": payload.get("video"),
               "query": payload.get("query"), "now": payload.get("now"), "history": payload.get("history", [])[-3:],
               **{k: out.get(k) for k in ("speak", "line", "held_back", "held_why", "p_speak", "bar", "ahead", "capped",
                                          "seen", "check", "seconds", "remark", "remark_held")},
               "threshold": payload.get("threshold"), "patience": payload.get("patience"),
               "settle_s": payload.get("settle_s"), "line_temp": payload.get("line_temp"),
               "min_step_s": payload.get("min_step_s")}
        try:  # the newest frame of this decision, to compare what the camera showed with what the model wrote
            frame = payload["frames"][-1].split(",", 1)[1]
            rec["frame"] = f"demo_frames/{int(rec['wall'] * 10)}.jpg"
            os.makedirs(os.path.join(os.path.dirname(path), "demo_frames"), exist_ok=True)
            with open(os.path.join(os.path.dirname(path), rec["frame"]), "wb") as fh:
                fh.write(base64.b64decode(frame))
        except Exception:  # noqa: BLE001
            rec.pop("frame", None)
        with open(path, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
    except Exception:  # noqa: BLE001  logging must never break a decision
        pass


def video_index():
    """Held-out videos the page can replay, with the user's request and the reference lines for comparison."""
    out = []
    if not (ARGS.videos and ARGS.chunks and os.path.exists(ARGS.chunks)):
        return out
    by_video = {}
    for r in map(json.loads, open(ARGS.chunks)):
        by_video.setdefault(r["video_id"], []).append(r)
    for name in sorted(os.listdir(ARGS.videos)):
        vid = name[:-4]
        if name.endswith(".mp4") and vid in by_video:
            rows = sorted(by_video[vid], key=lambda r: r["chunk"])
            out.append({"id": vid, "file": f"/videos/{name}", "task": rows[0].get("task", ""), "query": rows[0]["query"],
                        "split": rows[0]["split"],
                        "reference": [{"t": r["end"], "text": r["answer"]} for r in rows if r["label"]],
                        "segments": [r["end"] for r in rows]})
    return out


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            return self._send(200, open(os.path.join(HERE, "index.html"), "rb").read(), "text/html; charset=utf-8")
        if self.path == "/videos.json":
            return self._send(200, video_index())
        if self.path.startswith("/videos/") and ARGS.videos:
            path = os.path.join(ARGS.videos, os.path.basename(self.path))
            if os.path.exists(path):
                size = os.path.getsize(path)
                rng = self.headers.get("Range")
                start, end = 0, size - 1
                if rng and rng.startswith("bytes="):
                    a, _, b = rng[6:].partition("-")
                    start, end = int(a or 0), int(b) if b else size - 1
                    # A ranged answer carries at most 1 MB: the player asks again for the rest. Sending a whole
                    # full-resolution video per request kept this process too busy to pass decisions on in time.
                    end = min(end, size - 1, start + (1 << 20) - 1)
                self.send_response(206 if rng else 200)
                self.send_header("Content-Type", "video/mp4")
                self.send_header("Accept-Ranges", "bytes")
                if rng:
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.send_header("Content-Length", str(end - start + 1))
                self.end_headers()
                with open(path, "rb") as fh:
                    fh.seek(start)
                    left = end - start + 1
                    while left > 0:
                        data = fh.read(min(left, 1 << 16))
                        if not data:
                            break
                        try:
                            self.wfile.write(data)
                        except (BrokenPipeError, ConnectionResetError):  # the player dropped this request
                            break
                        left -= len(data)
                return None
        self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path == "/warm":  # one tiny request, so the page starts the video only once the model answers
            try:
                t0 = time.time()
                policy(ARGS.adapter).decide.remote(
                    [{"role": "user", "content": [{"type": "text", "text": "Reply with the word ready."}]}],
                    model="base", max_tokens=4)
                return self._send(200, {"seconds": round(time.time() - t0, 1)})
            except Exception as e:  # noqa: BLE001
                return self._send(500, {"error": f"{type(e).__name__}: {e}"[:400]})
        if self.path != "/decide":
            return self._send(404, {"error": "not found"})
        try:
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            out = decide(payload)
            self._send(200, out)
            log_decision(payload, out)
        except Exception as e:  # noqa: BLE001
            self._send(500, {"error": f"{type(e).__name__}: {e}"[:400]})


def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="", help="checkpoint folder on the Modal volume; empty serves the base only")
    ap.add_argument("--videos", default="", help="folder of held-out H.264 .mp4 files named <video_id>.mp4")
    ap.add_argument("--chunks", default="", help="ep_chunks.jsonl, for each video's request and reference lines")
    ap.add_argument("--n_frames", type=int, default=8)
    ap.add_argument("--max_history", type=int, default=50, help="earlier lines shown (round 1 was trained with 4)")
    ap.add_argument("--follow", action="store_true", help="the round-7 prompt (a \"moved on\" check); implies --check")
    ap.add_argument("--done", action="store_true", help="the round-8 prompt (an \"all done\" check); implies --check")
    ap.add_argument("--remark", action="store_true", help="the round-9 prompt (a silent answer may add a short remark); implies --done")
    ap.add_argument("--follow2", action="store_true", help="the round-8 prompt (statuses waiting, off task); implies --check")
    ap.add_argument("--base_model", default="", help="the model the adapter was trained on, when it is not the E4B")
    ap.add_argument("--see", action="store_true", help="the adapter writes $see$<what it sees> before deciding (round 3)")
    ap.add_argument("--check", action="store_true", help="and a $check$ of its most recent line (round 6); implies --see")
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 lets other devices on the same network open the page")
    ap.add_argument("--cert", default="", help="certificate file: also serve https on --https_port")
    ap.add_argument("--key", default="")
    ap.add_argument("--https_port", type=int, default=8443)
    ARGS = ap.parse_args()
    ARGS.done = ARGS.done or ARGS.remark
    ARGS.check = ARGS.check or ARGS.follow or ARGS.follow2 or ARGS.done
    ARGS.see = ARGS.see or ARGS.check
    print(f"demo on http://localhost:{ARGS.port}  (adapter: {ARGS.adapter or 'none, base model only'})", flush=True)
    if ARGS.cert:  # a phone's browser gives the camera only to an https page: a second, encrypted port
        import ssl
        import threading

        tls = ThreadingHTTPServer((ARGS.host, ARGS.https_port), Handler)
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(ARGS.cert, ARGS.key)
        tls.socket = ctx.wrap_socket(tls.socket, server_side=True)
        threading.Thread(target=tls.serve_forever, daemon=True).start()
        print(f"also on https://{ARGS.host}:{ARGS.https_port} (self-signed)", flush=True)
    ThreadingHTTPServer((ARGS.host, ARGS.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
