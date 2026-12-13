"""Render a replay (replay.py output) as a standalone video: the source clip, the user's request above it, and
each coach line shown under it and spoken aloud at the second the demo loop said it.

    python egoproactive/demo/render_demo.py --video V.mp4 --replay V.ep.jsonl --query "How do I ...?" \
        --label "Gemma 4 26B, fine-tuned" --out V.demo.mp4

The voice is macOS `say`, or pre-made files with --audio_dir DIR (DIR/0.wav is the first spoken line, DIR/1.wav
the second, ...; any text-to-speech can make them). Pass --voice "" with no --audio_dir to render captions only. Nothing is retimed: a caption appears at the
line's own t and stays until the voice has finished (at least --min_show seconds) or the next line starts.
"""

import argparse
import json
import os
import subprocess
import tempfile
import textwrap

from PIL import Image, ImageDraw, ImageFont

FONT = "/System/Library/Fonts/Helvetica.ttc"
INK, PAPER, MUTED, ACCENT = (24, 24, 27), (250, 250, 247), (120, 120, 128), (28, 110, 84)


def probe(path, entry):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", entry, "-of",
                          "csv=p=0", path], capture_output=True, text=True, check=True).stdout.strip()
    return out.split("\n")[0]


def duration(path):
    return float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                 path], capture_output=True, text=True, check=True).stdout.strip())


def panel(width, height, lines, sizes, colors, pad=28):
    im = Image.new("RGB", (width, height), PAPER)
    d, y = ImageDraw.Draw(im), pad
    for text, size, color in zip(lines, sizes, colors):
        font = ImageFont.truetype(FONT, size)
        for row in textwrap.wrap(text, int((width - 2 * pad) / (size * 0.5))) or [""]:
            d.text((pad, y), row, fill=color, font=font)
            y += int(size * 1.32)
        y += 6
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--replay", required=True)
    ap.add_argument("--query", required=True)
    ap.add_argument("--label", default="Fine-tuned coach")
    ap.add_argument("--out", required=True)
    ap.add_argument("--voice", default="Samantha")
    ap.add_argument("--rate", type=int, default=185)
    ap.add_argument("--audio_dir", default="", help="one spoken file per line, named by its index")
    ap.add_argument("--min_show", type=float, default=4.0)
    ap.add_argument("--source_volume", type=float, default=0.25)
    a = ap.parse_args()

    said = [r for r in map(json.loads, open(a.replay)) if r["speak"]]
    w, h = (int(x) for x in probe(a.video, "stream=width,height").split(","))
    w -= w % 2
    top_h, cap_h, end = 96, 196, duration(a.video)
    has_audio = bool(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries",
                                     "stream=index", "-of", "csv=p=0", a.video], capture_output=True,
                                    text=True).stdout.strip())
    with tempfile.TemporaryDirectory() as tmp:
        panel(w, top_h, [a.query, a.label], [30, 20], [INK, MUTED], pad=20).save(f"{tmp}/top.png")
        panel(w, cap_h, ["watching"], [22], [(190, 190, 196)]).save(f"{tmp}/idle.png")
        inputs = ["-i", a.video, "-i", f"{tmp}/top.png", "-i", f"{tmp}/idle.png"]
        graph = [f"[0:v]scale={w}:-2,pad={w}:ih+{top_h + cap_h}:0:{top_h}:color=white[v0]",
                 "[v0][1:v]overlay=0:0[v1]", f"[v1][2:v]overlay=0:H-{cap_h}[b]"]
        last, clips, n = "b", [], 3
        for i, r in enumerate(said):
            spoken = 0.0
            if a.audio_dir:
                clips.append(os.path.join(a.audio_dir, f"{i}.wav"))
            elif a.voice:
                clips.append(f"{tmp}/s{i}.aiff")
                subprocess.run(["say", "-v", a.voice, "-r", str(a.rate), "-o", clips[-1], r["line"]], check=True)
            if clips:
                spoken = duration(clips[-1])
            until = min(max(r["t"] + max(a.min_show, spoken + 0.6), 0), said[i + 1]["t"] if i + 1 < len(said) else end)
            panel(w, cap_h, [f"coach  {int(r['t'] // 60)}:{int(r['t'] % 60):02d}", r["line"]], [18, 28],
                  [ACCENT, INK]).save(f"{tmp}/c{i}.png")
            inputs += ["-i", f"{tmp}/c{i}.png"]
            graph.append(f"[{last}][{n}:v]overlay=0:H-{cap_h}:enable='between(t,{r['t']:.2f},{until:.2f})'[o{i}]")
            last, n = f"o{i}", n + 1
        mix = []
        if has_audio:
            graph.append(f"[0:a]volume={a.source_volume}[src]")
            mix.append("[src]")
        if clips:
            for i, r in enumerate(said):
                inputs += ["-i", clips[i]]
                ms = int(r["t"] * 1000)
                graph.append(f"[{n}:a]adelay={ms}|{ms}[a{i}]")
                mix.append(f"[a{i}]")
                n += 1
        cmd = ["ffmpeg", "-v", "error", "-y", *inputs]
        if mix:
            graph.append(f"{''.join(mix)}amix=inputs={len(mix)}:normalize=0:duration=longest[aout]")
        cmd += ["-filter_complex", ";".join(graph), "-map", f"[{last}]"]
        if mix:
            cmd += ["-map", "[aout]", "-c:a", "aac", "-b:a", "128k"]
        cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", "23", "-pix_fmt", "yuv420p", "-t", f"{end:.2f}",
                "-movflags", "+faststart", a.out]
        subprocess.run(cmd, check=True)
    print(a.out, f"{len(said)} lines, {end:.0f}s, {os.path.getsize(a.out) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
