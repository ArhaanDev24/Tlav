#!/usr/bin/env bash
# Builds Tlav's first ad: a 31-second retro launch film cut from public-domain
# Prelinger Archives footage (archive.org). See CREDITS.md for every source.
#
#   ./build.sh [films_dir] [out_dir] [16x9|9x16]
#
# films_dir must hold the 480p h.264 mp4 of each film named in SHOTS below,
# downloaded from https://archive.org/download/<id>/<id>.mp4
set -euo pipefail

FILMS=${1:-./films}
OUT=${2:-.}
FMT=${3:-16x9}
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

SANS_BOLD=$(fc-match -f '%{file}' 'Inter Display:style=SemiBold')
SANS_BLACK=$(fc-match -f '%{file}' 'Inter Display:style=Black')
MONO=$(fc-match -f '%{file}' 'JetBrains Mono:style=Medium')

if [ "$FMT" = 9x16 ]; then W=1080; H=1920; SUB_Y=1380; SUB_SIZE=64; else W=1920; H=1080; SUB_Y=900; SUB_SIZE=58; fi

# id | start (s) | length (s) | 16:9 crop x:y on the 640x480 source | 9:16 crop x | line
SHOTS=$(cat <<'EOF'
OnGuard1956|437.0|3.6|0:60|300|In 1951, a thinking machine filled a whole room.
SocialSe1962|616.5|3.4|0:60|170|It hummed. It blinked. It cost a fortune.
Century21964|600.0|3.6|40:72|150|Today, a stronger machine sits on your desk.
YourFami1948|266.3|3.0|0:60|190|Maybe it's old. Maybe it's slow.
basic_typing_1|571.4|3.8|0:112|190|Give it one command, and it learns to answer.
OurChang1957|352.0|3.6|0:60|250|Every question stays inside your own home.
Nationat1951|325.5|4.0|0:60|170|No line to the outside. No monthly bill.
Century21964|812.0|1.6|0:60|200|
EOF
)

# Warm one-colour grade, so colour and black-and-white films read as one film.
GRADE="hue=s=0,curves=all='0/0.06 0.5/0.5 1/0.94',colorchannelmixer=rr=1.07:gg=0.97:bb=0.82,eq=contrast=1.08:brightness='0.012*sin(n*2.1)':eval=frame,noise=alls=7:allf=t,vignette=PI/5"

i=0
while IFS='|' read -r id ss dur crop vx line; do
  i=$((i+1)); n=$(printf %02d $i)
  if [ "$FMT" = 9x16 ]; then CROP="crop=270:480:${vx}:0"; else CROP="crop=640:360:${crop}"; fi
  if [ "$FMT" = 9x16 ]; then
    python3 -c 'import sys,textwrap; print("\n".join(textwrap.wrap(sys.argv[1], 24)), end="")' "$line" > "$WORK/line$n.txt"
  else
    printf '%s' "$line" > "$WORK/line$n.txt"
  fi
  TEXT=""
  if [ -n "$line" ]; then
    TEXT=",drawtext=fontfile='$SANS_BOLD':textfile='$WORK/line$n.txt':fontsize=$SUB_SIZE:fontcolor=0xEEF3E8:x=(w-text_w)/2:y=$SUB_Y:text_align=C:line_spacing=14:borderw=2:bordercolor=black@0.55:shadowcolor=black@0.75:shadowx=0:shadowy=3:alpha='min(1,(t-0.15)/0.25)'"
  fi
  ffmpeg -nostdin -loglevel error -y -ss "$ss" -t "$dur" -i "$FILMS/$id.mp4" -an \
    -vf "$CROP,scale=$W:$H:flags=lanczos,setsar=1,fps=24,$GRADE,format=yuv420p$TEXT" \
    -c:v libx264 -preset medium -crf 16 "$WORK/shot$n.mp4"
done <<< "$SHOTS"

# End card: Tlav's own colours and type.
CARD_DUR=4.5
printf 'Tlav.' > "$WORK/c1.txt"
printf 'Old computers. New minds.' > "$WORK/c2.txt"
printf 'tlav.online' > "$WORK/c3.txt"
printf 'Free · Private · Runs offline' > "$WORK/c4.txt"
if [ "$FMT" = 9x16 ]; then BIG=260; MID=64; SMALL=44; CY=700; else BIG=230; MID=62; SMALL=40; CY=300; fi
ffmpeg -nostdin -loglevel error -y -f lavfi -i "color=c=0x1D3826:s=${W}x${H}:r=24:d=$CARD_DUR" -vf "\
drawtext=fontfile='$SANS_BLACK':textfile='$WORK/c1.txt':fontsize=$BIG:fontcolor=0xEEF3E8:x=(w-text_w)/2:y=$CY:alpha='min(1,t/0.4)',\
drawbox=x=(iw-260)/2:y=$CY+$BIG+30:w=260:h=8:color=0xF26B3A:t=fill:enable='gte(t,0.3)',\
drawtext=fontfile='$SANS_BOLD':textfile='$WORK/c2.txt':fontsize=$MID:fontcolor=0xEEF3E8:x=(w-text_w)/2:y=$CY+$BIG+80:alpha='min(1,max(0,(t-0.5)/0.4))',\
drawtext=fontfile='$MONO':textfile='$WORK/c3.txt':fontsize=$((MID-4)):fontcolor=0xF26B3A:x=(w-text_w)/2:y=$CY+$BIG+200:alpha='min(1,max(0,(t-1.1)/0.4))',\
drawtext=fontfile='$SANS_BOLD':textfile='$WORK/c4.txt':fontsize=$SMALL:fontcolor=0x9FB59F:x=(w-text_w)/2:y=$CY+$BIG+290:alpha='min(1,max(0,(t-1.4)/0.4))',\
noise=alls=6:allf=t,vignette=PI/6,format=yuv420p" -c:v libx264 -preset medium -crf 16 "$WORK/shot99.mp4"

# Join: hard cuts between shots (old films cut fast), a short dissolve into the card.
ls "$WORK"/shot0*.mp4 | sed "s/^/file '/; s/$/'/" > "$WORK/list.txt"
ffmpeg -nostdin -loglevel error -y -f concat -safe 0 -i "$WORK/list.txt" -c copy "$WORK/body.mp4"
BODY=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$WORK/body.mp4")
OFF=$(python3 -c "print(round($BODY-0.6,3))")
ffmpeg -nostdin -loglevel error -y -i "$WORK/body.mp4" -i "$WORK/shot99.mp4" \
  -filter_complex "[0:v][1:v]xfade=transition=fade:duration=0.6:offset=$OFF,format=yuv420p[v]" -map "[v]" \
  -c:v libx264 -preset slow -crf 22 -maxrate 9M -bufsize 18M "$WORK/video.mp4"
TOTAL=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$WORK/video.mp4")

# Sound: a 16mm projector, made from filtered noise (no third-party audio), fading out on the card.
ffmpeg -nostdin -loglevel error -y \
  -f lavfi -i "anoisesrc=c=pink:a=0.5:d=$TOTAL:r=48000" \
  -f lavfi -i "anoisesrc=c=brown:a=0.6:d=$TOTAL:r=48000" \
  -filter_complex "[0]highpass=f=900,lowpass=f=5000,tremolo=f=24:d=0.9,volume=0.22[clack];[1]lowpass=f=180,volume=0.35[hum];[clack][hum]amix=inputs=2:normalize=0,afade=t=in:d=0.3,afade=t=out:st=$(python3 -c "print($TOTAL-2.5)"):d=2.5,alimiter=limit=0.7[a]" \
  -map "[a]" -c:a aac -b:a 192k "$WORK/audio.m4a"

NAME=tlav-ad-01-$FMT.mp4
ffmpeg -nostdin -loglevel error -y -i "$WORK/video.mp4" -i "$WORK/audio.m4a" -map 0:v -map 1:a -c:v copy -c:a copy -shortest -movflags +faststart "$OUT/$NAME"
echo "$OUT/$NAME  ($(python3 -c "print(round($TOTAL,1))") s)"
