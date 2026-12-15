#!/usr/bin/env python3
"""Builds Tlav ad 02, a 40-second silent trailer from public-domain Prelinger footage.

    python3 build02.py <films_dir> <out_dir> [16x9|9x16]

It opens cold on 1950s footage (a rocket, a tube computer, radar operators), cuts like a trailer with big type on the beat, and ends
on the same pixel card as ad 01 (endcard.html). No audio track. See CREDITS.md for every source.
"""
import json, os, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
FILMS, OUT = sys.argv[1], sys.argv[2]
FMT = sys.argv[3] if len(sys.argv) > 3 else "16x9"
V = FMT == "9x16"
W, H = (2160, 3840) if V else (3840, 2160)   # 4K
K = W / 1080 if V else W / 1920             # scale from the 1080p layout
FPS, CARD = 24, 8.6

# Footage: (film id, start s, length s, 16:9 crop x:y on the 640x480 source, 9:16 crop x)
MONTAGE = [("OnGuard1956", 560.0, 1.05, (0, 60), 185), ("OnGuard1956", 126.5, 1.05, (0, 60), 250),
           ("Consumer1960", 584.0, 1.05, (0, 60), 230), ("logic_by_machine_1", 126.5, 1.05, (0, 60), 300)]

# Scenes in order. "film" scenes lay a title layer over footage; "card" and "leader" are titles alone.
SCENES = [
    {"type": "montage", "shots": [("OnGuard1956", 8.6, 1.0, (0, 60), 200), ("OnGuard1956", 145.0, 1.0, (0, 60), 230),
                                  ("OnGuard1956", 295.5, 1.0, (0, 60), 200)], "lines": []},
    {"type": "montage", "lines": ["Every few years,", "someone tells you", "the same thing."], "at": [0.15, 1.5, 1.8], "size": 64},
    {"type": "card", "dur": 3.0, "lines": ["Your computer", "is too old."], "at": [0.2, 0.75], "size": 92},
    {"type": "film", "shot": ("YourFami1948", 266.2, 2.4, (0, 60), 190), "lines": ["Too slow."], "at": [0.2], "size": 96},
    {"type": "film", "shot": ("SocialSe1962", 465.0, 2.4, (0, 120), 200), "lines": ["Not enough", "memory."], "at": [0.2, 0.45], "size": 92},
    {"type": "film", "shot": ("Consumer1960", 23.0, 2.4, (0, 60), 160), "lines": ["Time for", "a new one."], "at": [0.2, 0.45], "size": 92},
    {"type": "card", "dur": 1.8, "lines": ["No."], "at": [0.55], "size": 200, "shake": True},
    # The answer, in colour: real Tlav runs from docs/media, sped up and framed on dark film.
    {"type": "demo", "src": "setup.mp4", "ss": 0.0, "src_dur": 12.6, "speed": 3.5, "pan": (2.0, 10.0),
     "lines": ["Your old PC can run AI."], "at": [0.1], "size": 64},
    {"type": "demo", "src": "chat.mp4", "ss": 8.0, "src_dur": 12.6, "speed": 3.5, "pan": None,
     "lines": ["Private and offline."], "at": [0.1], "size": 64},
    {"type": "demo", "src": "cluster.mp4", "ss": 0.0, "src_dur": 19.5, "speed": 4.6, "pan": (5.0, 14.0),
     "lines": ["More old PCs? Pool them."], "at": [0.1], "size": 64},
    {"type": "film", "shot": ("YourFami1948", 570.0, 2.8, (0, 60), 190), "lines": ["Free."], "at": [0.15], "size": 110},
    {"type": "film", "shot": ("OnGuard1956", 321.4, 2.3, (0, 60), 185), "lines": []},
]

GRADE = ("hue=s=0,curves=all='0/0.05 0.5/0.5 1/0.95',colorchannelmixer=rr=1.07:gg=0.97:bb=0.82,"
         "eq=contrast=1.08:brightness='0.012*sin(n*2.1)':eval=frame,noise=alls=7:allf=t,vignette=PI/5")


def run(*a):
    subprocess.run(a, check=True)


def ff(*a):
    run("ffmpeg", "-nostdin", "-loglevel", "error", "-y", *a)


def footage_vf(shot, drift, dim=False, still=False):
    fid, ss, d, (cx, cy), vx = shot
    crop = f"crop=270:480:{vx}:0" if V else f"crop=640:360:{cx}:{cy}"
    sw, sh = int(W * 1.08) // 2 * 2, int(H * 1.08) // 2 * 2
    xexp = ("iw-ow" if drift > 0 else "0") if still else (f"(iw-ow)*(t/{d})" if drift > 0 else f"(iw-ow)*(1-t/{d})")
    grade = GRADE.replace("sin(n*2.1)", "0") if still else GRADE
    vf = f"{crop},scale={sw}:{sh}:flags=lanczos,crop={W}:{H}:'{xexp}':(ih-oh)/2,setsar=1,fps={FPS},{grade}"
    if dim:
        vf += ",eq=brightness=-0.07:contrast=0.95"
    return vf


DOCS = os.path.join(HERE, "..", "docs", "media")


def demo_filter(sc):
    """A terminal recording, sped up, panned to follow its output, framed on the card."""
    sp = sc["speed"]
    if V:
        cw, ch, bw, bh, bx, by = 960, 1056, 1000, 1100, 40, 600
    else:
        cw, ch, bw, bh, bx, by = 1600, 900, 1440, 810, 240, 205
    bw, bh, bx, by = (round(v * K) for v in (bw, bh, bx, by))
    if sc["pan"]:
        a, b = sc["pan"][0] / sp, sc["pan"][1] / sp
        yexp = f"(ih-oh)*min(1,max(0,(t-{a:.3f})/{b - a:.3f}))"
    else:
        yexp = "ih-oh"
    br = max(2, round(W / 960))
    return (f"[1:v]setpts=PTS/{sp},fps={FPS},crop={cw}:{ch}:0:'{yexp}',scale={bw}:{bh}:flags=lanczos,setsar=1[t];"
            f"[0:v]drawbox=x={bx + round(14 * K)}:y={by + round(18 * K)}:w={bw}:h={bh}:color=black@0.45:t=fill[b];"
            f"[b][t]overlay={bx}:{by}:shortest=1,"
            f"drawbox=x={bx - br}:y={by - br}:w={bw + 2 * br}:h={bh + 2 * br}:color=0xF3F6EE@0.22:t={br},format=yuv420p[v]")


def main():
    work = tempfile.mkdtemp()
    # 1. Title layers, one per scene (the montage's layer spans all four of its shots).
    spec = []
    for sc in SCENES:
        if sc["type"] == "demo":
            d = sc["src_dur"] / sc["speed"]
            spec.append({"type": "card", "dur": d, "y": .2 if V else .1, **{k: sc[k] for k in ("lines", "at", "size")}})
            continue
        d = sc.get("dur") or (sum(m[2] for m in sc.get("shots", MONTAGE)) if sc["type"] == "montage" else sc["shot"][2])
        spec.append({"type": "over" if sc["type"] in ("film", "montage") else sc["type"], "dur": d,
                     **{k: sc[k] for k in ("lines", "at", "size", "shake") if k in sc}})
    json.dump(spec, open(os.path.join(work, "scenes.json"), "w"))
    titles = os.path.join(work, "titles")
    run("node", os.path.join(HERE, "render_titles.cjs"), str(W), str(H), os.path.join(work, "scenes.json"), titles, str(FPS))

    # 2. Each scene as a clip: footage graded and drifting, its title layer on top.
    clips, drift = [], 1
    enc = ["-c:v", "libx264", "-preset", "medium", "-crf", "12", "-pix_fmt", "yuv420p", "-an"]
    for i, sc in enumerate(SCENES):
        out = os.path.join(work, f"clip{i:02d}.mp4")
        layer = os.path.join(titles, f"s{i}", "f%04d.png")
        if sc["type"] in ("leader", "card"):
            ff("-framerate", str(FPS), "-i", layer, *enc, out)
        elif sc["type"] == "demo":
            ff("-framerate", str(FPS), "-i", layer, "-ss", str(sc["ss"]), "-t", str(sc["src_dur"]),
               "-i", os.path.join(DOCS, sc["src"]), "-filter_complex", demo_filter(sc), "-map", "[v]", *enc, out)
        else:
            shots = sc.get("shots", MONTAGE) if sc["type"] == "montage" else [sc["shot"]]
            parts = []
            for j, shot in enumerate(shots):
                p = os.path.join(work, f"clip{i:02d}_{j}.mp4")
                ff("-ss", str(shot[1]), "-t", str(shot[2]), "-i", os.path.join(FILMS, f"{shot[0]}.mp4"),
                   "-vf", footage_vf(shot, drift, dim=bool(sc.get("lines"))), *enc, p)
                parts.append(p); drift = -drift
            lst = os.path.join(work, f"clip{i:02d}.txt")
            open(lst, "w").write("".join(f"file '{p}'\n" for p in parts))
            base = os.path.join(work, f"clip{i:02d}_base.mp4")
            ff("-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", base)
            ff("-i", base, "-framerate", str(FPS), "-i", layer, "-filter_complex", "[0][1]overlay=format=auto:shortest=1,format=yuv420p", *enc, out)
        clips.append(out)

    # 3. The pixel end card, starting from the radar's last frame.
    last_shot = SCENES[-1]["shot"]
    last = os.path.join(work, "last.png")
    ff("-ss", f"{last_shot[1] + last_shot[2] - 1 / FPS:.3f}", "-i", os.path.join(FILMS, f"{last_shot[0]}.mp4"),
       "-frames:v", "1", "-vf", footage_vf(last_shot, -drift, still=True), last)
    frames = os.path.join(work, "card")
    run("node", os.path.join(HERE, "render_endcard.cjs"), str(W), str(H), last, frames, str(CARD), str(FPS))
    card = os.path.join(work, "card.mp4")
    ff("-framerate", str(FPS), "-i", os.path.join(frames, "f%04d.png"), *enc[:-1], card)
    clips.append(card)

    # 4. Join everything; silent, no audio track.
    lst = os.path.join(work, "all.txt")
    open(lst, "w").write("".join(f"file '{c}'\n" for c in clips))
    name = os.path.join(OUT, f"tlav-ad-02-{FMT}.mp4")
    ff("-f", "concat", "-safe", "0", "-i", lst, "-an", "-c:v", "libx264", "-preset", "slow", "-crf", "16",
       "-maxrate", "60M", "-bufsize", "120M", "-profile:v", "high", "-level", "5.1", "-pix_fmt", "yuv420p", "-movflags", "+faststart", name)
    total = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", name]))
    print(f"{name}  ({total:.1f} s)")


main()
