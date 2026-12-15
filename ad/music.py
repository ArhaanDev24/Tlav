"""Original score for Tlav ad 01, synthesized from scratch (no samples, no third-party audio).

    python3 music.py <film_seconds> <total_seconds> <out_dir>

Writes three stems as 48 kHz WAV files:
  film.wav  warm felt-piano arpeggios over the old footage (C, Am, F, G at 80 BPM)
  pixel.wav the turn: a chiptune sweep as the film breaks into pixels, a chime when the
            wordmark lands, a clean resolving chord, and the Tlav pet's hops
  (the pet's hops each get a blip). The build dulls film.wav like an old optical soundtrack and leaves pixel.wav clean.
"""
import sys, wave
import numpy as np

SR = 48000
FILM, TOTAL, OUT = float(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
N = int(TOTAL * SR) + SR
BEAT = 60 / 80

def hz(n): return 440 * 2 ** ((n - 69) / 12)

def piano(f, dur, vel=1.0):
    t = np.arange(int(dur * SR)) / SR
    out = np.zeros_like(t)
    for k, a in enumerate([1, .55, .32, .18, .1, .05], start=1):
        det = 1 + (k - 1) * .0007
        out += a * np.sin(2 * np.pi * f * k * det * t) * np.exp(-t * (1.6 + k * 1.1))
    att = np.minimum(1, t / .006)
    return out * att * vel

def pulse(f, dur, vel=1.0, duty_harm=9):
    # band-limited square: odd harmonics only, soft decay
    t = np.arange(int(dur * SR)) / SR
    out = np.zeros_like(t)
    for k in range(1, duty_harm * 2, 2):
        if f * k > 9000: break
        out += np.sin(2 * np.pi * f * k * t) / k
    env = np.minimum(1, t / .004) * np.exp(-t * 7)
    return out * env * vel * .6

def bell(f, dur, vel=1.0):
    t = np.arange(int(dur * SR)) / SR
    out = sum(a * np.sin(2 * np.pi * f * r * t) * np.exp(-t * d) for r, a, d in [(1, 1, 2.2), (2.76, .5, 4), (5.4, .25, 7), (2, .3, 3)])
    return out * np.minimum(1, t / .002) * vel

def put(buf, sig, at):
    i = int(at * SR)
    j = min(len(buf), i + len(sig))
    if i < len(buf): buf[i:j] += sig[: j - i]

film = np.zeros(N)
pixel = np.zeros(N)

# --- the old part: arpeggios, a bass note per bar -----------------------------------
chords = [[48, 55, 64, 67], [45, 52, 60, 64], [41, 48, 57, 60], [43, 50, 59, 62]]  # C Am F G
bar, t0 = 0, 0.4
while t0 < FILM - .2:
    ch = chords[bar % 4]
    put(film, piano(hz(ch[0] - 12), 3.5, .55) + piano(hz(ch[0]), 3.5, .25), t0)
    pattern = [1, 2, 3, 2, 1, 2, 3, 2] if bar % 2 == 0 else [1, 2, 3, 2, 3, 2, 1, 3]
    for e, idx in enumerate(pattern):
        at = t0 + e * BEAT / 2
        if at > FILM - .3: break
        note = ch[idx] + (12 if (e == 6 and bar % 4 == 3) else 0)
        put(film, piano(hz(note), 1.8, .32 if e % 2 == 0 else .24), at)
    bar += 1
    t0 += 4 * BEAT
# a little lift into the turn
put(film, piano(hz(67), 2.5, .3), FILM - .55)

# --- the turn: the film becomes pixels ---------------------------------------------
P = FILM  # card start
sweep = [60, 64, 67, 72, 76, 79, 84, 88, 91, 96]
for i, n in enumerate(sweep):
    put(pixel, pulse(hz(n), .16, .22 + i * .015), P + .9 + i * .085)
# chime as the crisp wordmark lands, and a clean C major chord under it
LAND = P + 2.55
put(pixel, bell(hz(84), 3.5, .55), LAND)
put(pixel, bell(hz(91), 3.0, .25), LAND)
for n, v in [(36, .5), (48, .45), (55, .3), (64, .3), (67, .25), (72, .22)]:
    put(pixel, piano(hz(n), 6.0, v), LAND)
# a quiet chiptune pattern while the card holds
arp = [72, 76, 79, 84, 79, 76]
for i in range(int((TOTAL - LAND - 1.2) / (BEAT / 2))):
    put(pixel, pulse(hz(arp[i % len(arp)]), .12, .06), LAND + .75 + i * BEAT / 2)
put(pixel, piano(hz(53), 4.0, .25) + piano(hz(57), 4.0, .2) + piano(hz(60), 4.0, .2), LAND + 3.0)   # F
put(pixel, piano(hz(48), 4.0, .3) + piano(hz(55), 4.0, .2) + piano(hz(64), 4.0, .2), LAND + 5.0)   # back home
# the Tlav pet: a small square-wave blip on every landing, climbing as it hops (times match endcard.html)
for at, n, v in [(3.75, 72, .07), (4.2, 74, .07), (4.65, 76, .07), (5.1, 79, .08), (5.95, 84, .11),
                 (6.6, 88, .07), (6.95, 91, .07), (8.3, 84, .07)]:
    put(pixel, pulse(hz(n), .09, v * 1.6), P + at)
    put(pixel, pulse(hz(n + 12), .05, v * .5), P + at)
# the leap onto the logo: a quick rising swoop
t = np.arange(int(.6 * SR)) / SR
f = np.linspace(hz(67), hz(91), len(t))
put(pixel, np.sin(2 * np.pi * np.cumsum(f) / SR) * np.sin(np.pi * t / .6) * .05, P + 5.3)
# its orange corner circling while it thinks: soft ticks
for i in range(4):
    put(pixel, pulse(hz([84, 88, 91, 96][i]), .05, .05), P + 7.1 + i * .16)

def write(name, x):
    x = x[: int(TOTAL * SR)]
    x = x / max(1e-9, np.abs(x).max()) * .7
    with wave.open(f"{OUT}/{name}", "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((x * 32767).astype(np.int16).tobytes())

write("film.wav", film)
write("pixel.wav", pixel)
print("stems written")
