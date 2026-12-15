#!/usr/bin/env python3
"""Builds Tlav ad 01, a 36-second retro launch film from public-domain Prelinger footage.

    python3 build.py <films_dir> <out_dir> [16x9|9x16]

films_dir holds the 480p h.264 mp4 of each film in SHOTS, downloaded from
https://archive.org/download/<id>/<id>.mp4. Needs ffmpeg 6.1+, Python 3 with numpy and Pillow,
Node with Playwright (for the end card). See CREDITS.md for every source.
"""
import json, os, subprocess, sys, tempfile
from PIL import ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
FILMS, OUT = sys.argv[1], sys.argv[2]
FMT = sys.argv[3] if len(sys.argv) > 3 else "16x9"
V = FMT == "9x16"
W, H = (1080, 1920) if V else (1920, 1080)
FPS = 24
CARD = 8.6
FONT = os.path.join(HERE, "fonts", "InterTight-600.ttf")

# id, start s, length s, 16:9 crop (x, y on the 640x480 source), 9:16 crop x, drift direction, line
SHOTS = [
    ("OnGuard1956",    437.0, 3.9, (0, 60),  300, +1, "In 1951, a thinking machine filled a whole room."),
    ("SocialSe1962",   616.5, 3.9, (0, 60),  170, -1, "It hummed. It blinked. It cost a fortune."),
    ("Century21964",   600.0, 3.9, (40, 72), 150, +1, "Today, a stronger machine sits on your desk."),
    ("YourFami1948",   266.2, 3.9, (0, 60),  190, -1, "Maybe it's old. Maybe it's slow."),
    ("basic_typing_1", 571.4, 3.9, (0, 112), 190, +1, "Give it one command, and it learns to answer."),
    ("OurChang1957",   352.0, 3.7, (0, 60),  250, -1, "Every question stays inside your own home."),
    ("Nationat1951",   325.4, 3.9, (0, 60),  170, +1, "No line to the outside. No monthly bill."),
]

# One warm monochrome grade, so colour and black-and-white films read as one print.
GRADE = ("hue=s=0,curves=all='0/0.05 0.5/0.5 1/0.95',colorchannelmixer=rr=1.07:gg=0.97:bb=0.82,"
         "eq=contrast=1.08:brightness='0.012*sin(n*2.1)':eval=frame,noise=alls=7:allf=t,vignette=PI/5")


def run(*a):
    subprocess.run(a, check=True)


def ff(*a):
    run("ffmpeg", "-nostdin", "-loglevel", "error", "-y", *a)


def dur(f):
    return float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", f]))


def captions(line, work, n, d):
    """Word-by-word caption with an orange pixel marker, as drawtext/drawbox filters."""
    size = 64 if V else 52
    font = ImageFont.truetype(FONT, size)
    space = font.getlength(" ")
    maxw = W - 160
    lines, cur = [], []
    for w in line.split():
        if cur and font.getlength(" ".join(cur + [w])) > maxw:
            lines.append(cur); cur = []
        cur.append(w)
    lines.append(cur)
    lh = int(size * 1.32)
    base = (H * 0.74 if V else H - 150) - (len(lines) - 1) * lh
    sq, gap = int(size * .22), int(size * .38)
    fs, k = [], 0
    for li, words in enumerate(lines):
        total = font.getlength(" ".join(words))
        x = (W - total) / 2 + (sq + gap) / 2 if li == 0 else (W - total) / 2
        y = int(base + li * lh)
        if li == 0:
            fs.append(f"drawbox=x={int(x - gap - sq)}:y={int(y + size * .38)}:w={sq}:h={sq}:color=0xFF6D3A:t=fill:enable='between(t,0.18,{d - .2:.2f})'")
        for w in words:
            k += 1
            path = os.path.join(work, f"w{n}_{k}.txt")
            open(path, "w").write(w)
            a0 = 0.25 + (k - 1) * 0.075
            alpha = f"min(1,max(0,(t-{a0:.3f})/0.22))*min(1,max(0,({d:.2f}-t)/0.2))"
            fs.append(f"drawtext=fontfile='{FONT}':textfile='{path}':fontsize={size}:y_align=font:fontcolor=0xF3F6EE:"
                      f"x={int(x)}:y='{y}+4*(1-min(1,max(0,(t-{a0:.3f})/0.3)))':alpha='{alpha}':"
                      f"borderw=2:bordercolor=black@0.45:shadowcolor=black@0.7:shadowx=0:shadowy=3")
            x += font.getlength(w) + space
    return ",".join(fs)


def main():
    work = tempfile.mkdtemp()
    shots = []
    for i, (fid, ss, d, (cx, cy), vx, drift, line) in enumerate(SHOTS, 1):
        crop = f"crop=270:480:{vx}:0" if V else f"crop=640:360:{cx}:{cy}"
        # slow camera drift: scale 8% over size and slide across the frame
        sw, sh = int(W * 1.08) // 2 * 2, int(H * 1.08) // 2 * 2
        xexp = f"(iw-ow)*(t/{d})" if drift > 0 else f"(iw-ow)*(1-t/{d})"
        vf = (f"{crop},scale={sw}:{sh}:flags=lanczos,crop={W}:{H}:'{xexp}':(ih-oh)/2,setsar=1,fps={FPS},"
              f"{GRADE},format=yuv420p,{captions(line, work, i, d)}")
        if i == 1:
            vf += ",fade=t=in:st=0:d=0.5"
        out = os.path.join(work, f"shot{i}.mp4")
        ff("-ss", str(ss), "-t", str(d), "-i", os.path.join(FILMS, f"{fid}.mp4"), "-an", "-vf", vf,
           "-c:v", "libx264", "-preset", "medium", "-crf", "16", out)
        shots.append(out)

    # The end card starts from the film's last frame, clean (no caption), and breaks it into pixels.
    fid, ss, d, (cx, cy), vx, drift, _ = SHOTS[-1]
    crop = f"crop=270:480:{vx}:0" if V else f"crop=640:360:{cx}:{cy}"
    sw, sh = int(W * 1.08) // 2 * 2, int(H * 1.08) // 2 * 2
    last = os.path.join(work, "last.png")
    ff("-ss", f"{ss + d - 1 / FPS:.3f}", "-i", os.path.join(FILMS, f"{fid}.mp4"), "-frames:v", "1", "-vf",
       f"{crop},scale={sw}:{sh}:flags=lanczos,crop={W}:{H}:{'iw-ow' if drift > 0 else 0}:(ih-oh)/2,setsar=1,{GRADE.replace('sin(n*2.1)', '0')}", last)
    frames = os.path.join(work, "card")
    run("node", os.path.join(HERE, "render_endcard.cjs"), str(W), str(H), last, frames, str(CARD), str(FPS))
    card = os.path.join(work, "card.mp4")
    ff("-framerate", str(FPS), "-i", os.path.join(frames, "f%04d.png"), "-vf", "format=yuv420p",
       "-c:v", "libx264", "-preset", "medium", "-crf", "14", card)

    lst = os.path.join(work, "list.txt")
    open(lst, "w").write("".join(f"file '{f}'\n" for f in shots + [card]))
    video = os.path.join(work, "video.mp4")
    ff("-f", "concat", "-safe", "0", "-i", lst, "-c:v", "libx264", "-preset", "slow", "-crf", "20",
       "-maxrate", "10M", "-bufsize", "20M", "-pix_fmt", "yuv420p", video)

    film_len = sum(dur(f) for f in shots)
    total = dur(video)
    run(sys.executable, os.path.join(HERE, "music.py"), f"{film_len:.3f}", f"{total:.3f}", work)
    # Sound: the old part plays like a worn optical track with a projector running; it clicks
    # off as the film turns to pixels, and the new part is clean and wide.
    audio = os.path.join(work, "audio.m4a")
    cut = film_len + 0.9
    ff("-i", os.path.join(work, "film.wav"), "-i", os.path.join(work, "pixel.wav"),
       "-f", "lavfi", "-i", f"anoisesrc=c=pink:a=0.5:d={total}:r=48000",
       "-f", "lavfi", "-i", f"anoisesrc=c=brown:a=0.6:d={total}:r=48000",
       "-filter_complex",
       f"[0]highpass=f=160,lowpass=f=3400,vibrato=f=0.6:d=0.04,volume=0.9,afade=t=out:st={cut - .5:.2f}:d=0.9[old];"
       f"[1]volume=1.0,aecho=0.8:0.5:60:0.18[new];"
       f"[2]highpass=f=900,lowpass=f=5000,tremolo=f=24:d=0.9,volume=0.10[clack];"
       f"[3]lowpass=f=180,volume=0.18[hum];"
       f"[clack][hum]amix=inputs=2:normalize=0,afade=t=in:d=0.4,afade=t=out:st={cut - .25:.2f}:d=0.25[proj];"
       f"[old][new][proj]amix=inputs=3:normalize=0,afade=t=out:st={total - 1.2:.2f}:d=1.2,"
       f"loudnorm=I=-16:TP=-1.5:LRA=11,aformat=channel_layouts=stereo[a]",
       "-map", "[a]", "-ar", "48000", "-c:a", "aac", "-b:a", "192k", audio)

    name = os.path.join(OUT, f"tlav-ad-01-{FMT}.mp4")
    ff("-i", video, "-i", audio, "-map", "0:v", "-map", "1:a", "-c", "copy", "-shortest", "-movflags", "+faststart", name)
    print(f"{name}  ({total:.1f} s)")


main()
