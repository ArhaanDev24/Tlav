# Tlav ad 01: "Old PCs. New minds."

A 36-second retro launch film. Seven public-domain films from the Internet Archive's Prelinger
Archives tell the story, then the last frame breaks into pixels that fly together into the Tlav
wordmark. The Tlav pet (the logo square from the web chat) hops in and lands on the "T", and pixels
shimmer in the corners. It comes in 16:9 (1920×1080) and 9:16 (1080×1920, for Reels, Shorts and TikTok), both H.264 at 24 fps.

The score is original and synthesized in `music.py`, with no samples. The old part sounds like a worn
optical soundtrack with a projector running. It clicks off as the film turns to pixels, and a clean chiptune takes over.

## Build

```bash
python3 build.py <films_dir> <out_dir> 16x9
```

```bash
python3 build.py <films_dir> <out_dir> 9x16
```

Needs ffmpeg 6.1+, Python 3 with numpy and Pillow, and Node with Playwright (the end card is
`endcard.html`, rendered frame by frame by `render_endcard.cjs`). `films_dir` holds each film's
480p mp4 from `https://archive.org/download/<id>/<id>.mp4`. The rendered mp4s are not committed.

Fonts in `fonts/` are the site's own: Space Grotesk, Inter Tight and JetBrains Mono (SIL Open Font License).

## Script (60 words)

| # | Line | Shot |
|---|------|------|
| 1 | In 1951, a thinking machine filled a whole room. | Rows of computer cabinets |
| 2 | It hummed. It blinked. It cost a fortune. | Tape reels spinning |
| 3 | Today, a stronger machine sits on your desk. | A woman at her desk at home |
| 4 | Maybe it's old. Maybe it's slow. | A clock, its hands sweeping round |
| 5 | Give it one command, and it learns to answer. | Hands at a typewriter keyboard |
| 6 | Every question stays inside your own home. | A family at the table under a lamp |
| 7 | No line to the outside. No monthly bill. | Switchboard cords being plugged in |
| 8 | Tlav. Old PCs. New minds. | The film breaks into pixels: end card |

## Sources

Every film is in the Prelinger Archives on archive.org and is marked Public Domain
(http://creativecommons.org/licenses/publicdomain/). Only seconds are used, with the original audio removed.

| # | Film | Year | Used (s) | Link |
|---|------|------|----------|------|
| 1 | On Guard! The Story of SAGE | 1956 | 437.0–440.9 | https://archive.org/details/OnGuard1956 |
| 2 | The Social Security Story | 1962 | 616.5–620.4 | https://archive.org/details/SocialSe1962 |
| 3 | Century 21 Calling | 1964 | 600.0–603.9 | https://archive.org/details/Century21964 |
| 4 | Your Family | 1948 | 266.2–270.1 | https://archive.org/details/YourFami1948 |
| 5 | Basic Typing, Part I: Methods (Part I) | 1944 | 571.4–575.3 | https://archive.org/details/basic_typing_1 |
| 6 | Our Changing Family Life | 1957 | 352.0–355.7 | https://archive.org/details/OurChang1957 |
| 7 | The Nation at Your Fingertips | 1951 | 325.4–329.3 | https://archive.org/details/Nationat1951 |

Suggested credit line: *Footage: Prelinger Archives, via the Internet Archive (public domain).*

## Before running it as a paid ad

- Shots were chosen to keep company logos out of frame (IBM, Bell System). The 9:16 version
  shows the maker's name on the 1940s typewriter in shot 5, small, at the top.
- Public-domain marks on archive.org are the uploader's claim, not a legal guarantee. The people on
  screen are real people from the 1940s–60s. For paid placement, a quick rights check is worth it. This is not legal advice.
- Workflow: Artem Novitckii's guide "Make a retro launch video with Claude and the Internet Archive".

---

# Tlav ad 02: the trailer (44 s, silent)

A cold open on 1950s footage (a rocket, a tube computer, radar operators), then trailer-style cuts
with big Space Grotesk type: "Your computer is too old." / "Too slow." / "Not enough memory." /
"Time for a new one." / "No.". Then the answer in colour: real Tlav runs from `docs/media`
(setup, chat, cluster), sped up and framed, under "Your old PC can run AI." / "Private and offline." /
"More old PCs? Pool them.", then "Free.". A radar scope breaks into pixels and lands on the same end card as ad 01. It has no audio track.

```bash
python3 build02.py <films_dir> <out_dir> 16x9
```

It is 4K (3840×2160 and 2160×3840), H.264 High profile; the 480p films and 1600 px terminal
recordings are upscaled, while the titles, pixel transition and end card are drawn natively in 4K.
Titles use Space Grotesk Medium, drawn by `titles.html` and rendered by `render_titles.cjs`. Every shot is from the
Prelinger Archives, marked Public Domain:

| Scene | Film | Year | Used (s) | Link |
|-------|------|------|----------|------|
| Cold open | On Guard! The Story of SAGE | 1956 | 8.6–9.6, 145.0–146.0, 295.5–296.5 | https://archive.org/details/OnGuard1956 |
| Montage | On Guard! The Story of SAGE | 1956 | 560.0–561.05, 126.5–127.55 | https://archive.org/details/OnGuard1956 |
| Montage | Consumers Want to Know (Part I) | 1960 | 584.0–585.05 | https://archive.org/details/Consumer1960 |
| Montage | Logic By Machine (Part I) | n.d. | 126.5–127.55 | https://archive.org/details/logic_by_machine_1 |
| Too slow | Your Family | 1948 | 266.2–268.6 | https://archive.org/details/YourFami1948 |
| Not enough memory | The Social Security Story | 1962 | 465.0–467.4 | https://archive.org/details/SocialSe1962 |
| Time for a new one | Consumers Want to Know (Part I) | 1960 | 23.0–25.4 | https://archive.org/details/Consumer1960 |
| Your old PC can run AI | Tlav setup, real run (`docs/media/setup.mp4`) | 2026 | all, 3.5× | — |
| Private and offline | Tlav chat, real run (`docs/media/chat.mp4`) | 2026 | 8.0–20.6, 3.5× | — |
| More old PCs? Pool them | Tlav cluster, real run (`docs/media/cluster.mp4`) | 2026 | all, 4.6× | — |
| Free | Your Family | 1948 | 570.0–572.8 | https://archive.org/details/YourFami1948 |
| Into pixels | On Guard! The Story of SAGE | 1956 | 321.4–323.7 | https://archive.org/details/OnGuard1956 |

The cold-open rocket is a 1950s military launch, and the store shot shows a shop's name on its
window, small. The same rights note as ad 01 applies.

---

# Tlav LLIB ad (30 s, HD, silent)

Old film in LLIB's cool black and white says the idea: "Every model is good at something." / "One
knows maths." / "One knows code." / "LLIB wires the good parts into one." Then a "Measured, not
promised." card types the real run from tlav.online/llib (4 processor cores: maths 2/6 to 6/6, code and
general held, one 0.4 GB model, a model that drifted too far skipped). "Teach it your own documents." /
"Train it across your PCs.", and the last frame breaks into pixels that form the LLIB end card:
"LLIB. Build your own model." / `$ tlav llib` / tlav.online/llib. 1920×1080 and 1080×1920, no audio.

```bash
python3 build_llib.py <films_dir> <out_dir> 16x9
```

Type is IBM Plex Sans and Mono, as on the LLIB page (`fonts/`, SIL Open Font License). The end card is
`endcard.html` with `llib_theme.json`. Every shot is from the Prelinger Archives, marked Public Domain:

| Scene | Film | Year | Used (s) | Link |
|-------|------|------|----------|------|
| Cold open | On Guard! The Story of SAGE | 1956 | 145.0–146.2, 599.0–600.2 | https://archive.org/details/OnGuard1956 |
| Every model is good at something | Logic By Machine (Part I) | n.d. | 188.5–191.3 | https://archive.org/details/logic_by_machine_1 |
| One knows maths | Logic By Machine (Part I) | n.d. | 541.4–543.8 | https://archive.org/details/logic_by_machine_1 |
| One knows code | On Guard! The Story of SAGE | 1956 | 162.2–164.6 | https://archive.org/details/OnGuard1956 |
| LLIB wires the good parts into one | On Guard! The Story of SAGE | 1956 | 287.2–290.2 | https://archive.org/details/OnGuard1956 |
| Teach it your own documents | Basic Typing, Part I: Methods (Part I) | 1944 | 824.0–826.4 | https://archive.org/details/basic_typing_1 |
| Train it across your PCs | On Guard! The Story of SAGE | 1956 | 295.5–297.9 | https://archive.org/details/OnGuard1956 |
