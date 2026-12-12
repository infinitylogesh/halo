"""A page to label coach answers by hand, to measure a judge against (judge.py agree).

    items     pick answers from logged demo sessions: every spoken line, lines held as a repeat, and a sample of
              silent decisions; each with the frames of the last four decisions
    serve     the labelling page; every click is appended to the labels file

    python egoproactive/judge_review.py items --sessions data/ep_review/demo_sessions.jsonl --adapter v8 \
        --out data/ep_review/judge_items.jsonl
    python egoproactive/judge_review.py serve --items data/ep_review/judge_items.jsonl \
        --labels data/ep_review/judge_labels.jsonl --root data/ep_review
"""

import argparse
import json
import os
import random
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PAGE = r"""<!doctype html><meta charset="utf-8"><title>Coach answers to label</title>
<style>
body{font:15px/1.5 -apple-system,Segoe UI,sans-serif;background:#fff;color:#1a1a1a;margin:0}
main{max-width:1060px;margin:0 auto;padding:18px 20px 60px}
.top{display:flex;justify-content:space-between;align-items:center;color:#666;font-size:13px}
.frames{display:flex;gap:8px;margin:12px 0}.frames figure{margin:0;flex:1;min-width:0}
.frames img{width:100%;border-radius:6px;display:block;background:#eee}.frames figcaption{font-size:12px;color:#777;text-align:center}
.said{font-size:13px;color:#555;margin:6px 0 12px;padding-left:0;list-style:none}.said li{padding:1px 0}
.said b{font-weight:500;color:#888;display:inline-block;width:72px}
.cand{border:1px solid #c9d7ee;background:#f3f7fd;border-radius:8px;padding:12px 14px;font-size:17px;margin:10px 0 14px}
.cand small{display:block;font-size:12px;color:#5b6f8f;margin-bottom:3px}
.btns{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:8px}
button{font:inherit;text-align:left;border:1px solid #ccc;background:#fff;border-radius:8px;padding:9px 12px;cursor:pointer}
button:hover{background:#f5f5f5}button.on{border-color:#2563eb;background:#eaf1ff}
button b{font-weight:600}button span{display:block;font-size:12px;color:#666}
.nav{display:flex;gap:8px;margin-top:14px}.nav button{width:auto}
h1{font-size:16px;margin:10px 0 2px;font-weight:600}
</style><main>
<div class="top"><span id="prog"></span><span>keys: 1-4 answer, s skip, left/right move</span></div>
<h1 id="q"></h1><ul class="said" id="said"></ul>
<div class="frames" id="frames"></div>
<div class="cand"><small id="when"></small><span id="cand"></span></div>
<div class="btns" id="btns"></div>
<div class="nav"><button id="prev">Back</button><button id="skip">Skip (cannot tell)</button><button id="next">Next unlabelled</button></div>
</main><script>
const LINE=[["good","Good","right thing to say now"],["early","Too early","they are still on the last step, or had no time to start it"],["repeat","Repeat","already said, no reason to say it again"],["wrong","Wrong","does not fit the scene: wrong object, already done, or corrects someone on task"]];
const SIL=[["good","Good silence","nothing needs saying now"],["missed","Should have spoken","step finished, idle, off task, or no first step yet"]];
let items=[],i=0;const $=id=>document.getElementById(id);
function show(){const it=items[i];if(!it)return;const done=items.filter(x=>x.label).length;
 $("prog").textContent=`item ${i+1} of ${items.length} · ${done} labelled`;$("q").textContent=it.query;
 $("said").innerHTML=(it.history.slice(-5).map(h=>`<li><b>${Math.round(it.now-h.t)} s ago</b>${h.text.replace(/</g,"&lt;")}</li>`).join(""))||"<li><b>so far</b>the coach has said nothing</li>";
 $("frames").innerHTML=it.frames.map((f,k)=>`<figure><img src="/f/${f.split("/").pop()}"><figcaption>${k==it.frames.length-1?"now":Math.round(it.now-it.frame_t[k])+" s ago"}</figcaption></figure>`).join("");
 $("when").textContent=it.line?"Now the coach says":"Now the coach";$("cand").textContent=it.line||"stays silent";
 $("btns").innerHTML="";(it.line?LINE:SIL).forEach(([k,t,d],n)=>{const b=document.createElement("button");b.innerHTML=`<b>${n+1}. ${t}</b><span>${d}</span>`;if(it.label===k)b.className="on";b.onclick=()=>label(k);$("btns").appendChild(b)})}
async function label(k){const it=items[i];it.label=k;await fetch("/label",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({id:it.id,label:k})});if(i<items.length-1){i++}show()}
$("prev").onclick=()=>{if(i>0)i--;show()};$("skip").onclick=()=>label("skip");
$("next").onclick=()=>{const n=items.findIndex(x=>!x.label);if(n>=0)i=n;show()};
document.onkeydown=e=>{const it=items[i];if(!it)return;const o=it.line?LINE:SIL;if(e.key>="1"&&e.key<=String(o.length))label(o[+e.key-1][0]);else if(e.key==="s")label("skip");else if(e.key==="ArrowLeft"){if(i>0)i--;show()}else if(e.key==="ArrowRight"){if(i<items.length-1)i++;show()}};
fetch("/items").then(r=>r.json()).then(d=>{items=d;const n=items.findIndex(x=>!x.label);i=n<0?0:n;show()});
</script>"""


def sessions(recs):
    out = []
    for r in recs:
        if not out or r["query"] != out[-1][-1]["query"] or r["now"] < out[-1][-1]["now"] or r["wall"] - out[-1][-1]["wall"] > 120:
            out.append([])
        out[-1].append(r)
    return out


def build_items(a):
    rng = random.Random(a.seed)
    recs = [json.loads(l) for l in open(a.sessions)]
    recs = [r for r in recs if a.adapter in str(r.get("adapter"))]
    lines, silences = [], []
    for n, s in enumerate(x for x in sessions(recs) if len(x) > 20):
        for k, r in enumerate(s):
            near = [x for x in s[max(0, k - 3):k + 1] if x.get("frame") and r["now"] - x["now"] <= 9]
            if len(near) < 2 or not r.get("frame"):
                continue
            item = {"id": f"s{n}:{r['now']:.1f}", "session": n, "query": r["query"], "now": r["now"],
                    "span": max(2.0, r["now"] - near[0]["now"] + 2.0),
                    "history": [{"t": x["now"], "text": x["line"]} for x in s[:k] if x["speak"]],
                    "frames": [x["frame"] for x in near], "frame_t": [x["now"] for x in near],
                    "model_check": r.get("check"), "p_speak": r.get("p_speak")}
            if r["speak"]:
                lines.append(dict(item, line=r["line"], how="said"))
            elif r.get("held_why") in ("repeat", "chase", "early"):
                lines.append(dict(item, line=r["held_back"], how="held:" + r["held_why"]))
            elif not r.get("held_why"):
                silences.append(dict(item, line=None, how="silent"))
    rng.shuffle(silences)
    likely = [x for x in silences if (x["p_speak"] or 0) >= 0.35][:a.silences // 2]  # the model nearly spoke
    rest = [x for x in silences if (x["p_speak"] or 0) < 0.35][:a.silences - len(likely)]
    items = lines + likely + rest
    rng.shuffle(items)  # sessions and kinds mixed, so a label does not lean on the item before it
    open(a.out, "w").write("".join(json.dumps(x) + "\n" for x in items))
    print(json.dumps({"items": len(items), "lines_said": sum(x["how"] == "said" for x in items),
                      "lines_held": sum(x["how"].startswith("held") for x in items),
                      "silences": len(likely) + len(rest), "sessions": len({x["session"] for x in items})}))


def serve(a):
    items = [json.loads(l) for l in open(a.items)]

    class H(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send(self, body, kind="application/json", code=200):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                return self.send(PAGE.encode(), "text/html; charset=utf-8")
            if self.path == "/items":
                done = {}
                if os.path.exists(a.labels):
                    for l in open(a.labels):
                        r = json.loads(l)
                        done[r["id"]] = r["label"]
                return self.send(json.dumps([dict(x, label=done.get(x["id"])) for x in items]).encode())
            if self.path.startswith("/f/"):
                p = os.path.join(a.root, "demo_frames", os.path.basename(self.path[3:]))
                if os.path.isfile(p):
                    return self.send(open(p, "rb").read(), "image/jpeg")
            self.send(b"not found", "text/plain", 404)

        def do_POST(self):
            if self.path != "/label":
                return self.send(b"not found", "text/plain", 404)
            r = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            if r.get("id") in {x["id"] for x in items} and r.get("label") in ("good", "early", "repeat", "wrong", "missed", "skip"):
                with open(a.labels, "a") as f:
                    f.write(json.dumps({"id": r["id"], "label": r["label"], "wall": time.time()}) + "\n")
                return self.send(b"{}")
            self.send(b"bad label", "text/plain", 400)

    print(f"labelling page on http://localhost:{a.port}  ({len(items)} items, labels to {a.labels})", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("items")
    i.add_argument("--sessions", required=True)
    i.add_argument("--adapter", default="v8", help="only decisions whose adapter path contains this")
    i.add_argument("--silences", type=int, default=30)
    i.add_argument("--seed", type=int, default=0)
    i.add_argument("--out", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--items", required=True)
    s.add_argument("--labels", required=True)
    s.add_argument("--root", required=True, help="folder that holds demo_frames/")
    s.add_argument("--port", type=int, default=8772)
    a = ap.parse_args()
    build_items(a) if a.cmd == "items" else serve(a)


if __name__ == "__main__":
    main()
