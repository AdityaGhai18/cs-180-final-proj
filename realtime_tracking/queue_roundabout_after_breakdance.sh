#!/bin/bash
# Wait for the currently running breakdance benchmark before starting roundabout.
set -eu
cd /Users/adityaghai/Desktop/cs-180-final-proj
breakdance_pid=9514
breakdance_out=realtime_tracking/outputs/breakdance_flare_comparison/breakdance-flare_obj1
roundabout_out=realtime_tracking/outputs/roundabout_refined_prompt/car-roundabout_obj1
echo "Waiting for breakdance process $breakdance_pid"
while kill -0 "$breakdance_pid" 2>/dev/null; do
    sleep 30
done
for file in summary.json results.csv over_time.png viewer_delay.png side_by_side.mp4 side_by_side_textured.mp4; do
    if [ ! -s "$breakdance_out/$file" ]; then
        echo "Breakdance output $file is missing; not starting roundabout."
        exit 1
    fi
done
if [ -e "$roundabout_out" ]; then
    echo "Roundabout output already exists; refusing to overwrite it."
    exit 1
fi
echo "Breakdance finished and outputs exist; starting roundabout."
exec .venv/bin/python realtime_tracking/tracking/evaluate.py \
    --video car-roundabout --object 1 \
    --prompt "the dark gray car in the foreground turning around the roundabout" \
    --methods A B C-async2 D E-DIS@5 E-DIS@10 E-DIS@20 \
    F-KLT@5 F-KLT@10 F-KLT@20 G-DIS-RANSAC@5 G-DIS-RANSAC@10 G-DIS-RANSAC@20 \
    --offline --out realtime_tracking/outputs/roundabout_refined_prompt
