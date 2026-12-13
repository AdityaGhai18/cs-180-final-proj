#!/usr/bin/env bash
# Turn a GIF or screen recording into a small, web-friendly MP4 plus a poster JPG.
#
#   website/scripts/to_mp4.sh input.gif website/site/media/gallery/mug [max_width]
#
# Writes <out>.mp4 (H.264, no audio, starts playing before it finishes loading) and <out>.jpg
# (the first frame, shown while the video loads). max_width defaults to 960 px; the height
# follows the aspect ratio. Needs ffmpeg (brew install ffmpeg).
set -euo pipefail

if [[ $# -lt 2 ]]; then
  sed -n '2,8p' "$0"
  exit 1
fi

in="$1"
out="$2"
width="${3:-960}"
mkdir -p "$(dirname "$out")"

# scale down only (never up), even dimensions for H.264, 30 fps cap
vf="scale='min(${width},iw)':-2:flags=lanczos,fps=30,format=yuv420p"

ffmpeg -hide_banner -loglevel error -y -i "$in" -an -vf "$vf" \
  -c:v libx264 -preset slow -crf 26 -movflags +faststart "${out}.mp4"
ffmpeg -hide_banner -loglevel error -y -i "${out}.mp4" -frames:v 1 -q:v 3 "${out}.jpg"

ls -lh "${out}.mp4" "${out}.jpg" | awk '{print $5, $9}'
