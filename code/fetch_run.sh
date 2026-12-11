#!/bin/bash
# Copy a run from the robot to ~/robot_runs/<run>/ and, if it was a full
# recording, build videos from the saved frames with their real timing.
#
#   ./fetch_run.sh                     # newest run
#   ./fetch_run.sh midterm_20261204-...# a specific run
#
# Output:  ~/robot_runs/<run>/{events.log,trace.csv,frames/...}
#          ~/robot_runs/<run>/annotated.mp4   overlay + info panel
#          ~/robot_runs/<run>/raw.mp4         camera as the robot saw it
set -euo pipefail
HOST="${JETBOT_HOST:-jetbot@<robot-ip>}"   # set JETBOT_HOST=jetbot@<address>
CONTAINER=jetbot_jupyter
SSH="ssh -o ConnectTimeout=10 -o LogLevel=ERROR"

RUN=${1:-$($SSH $HOST "docker exec $CONTAINER sh -c 'ls -td /root/runs/midterm_* | head -1'")}
RUN=$(basename "$RUN")
DEST=~/robot_runs
mkdir -p "$DEST"
echo "fetching $RUN ..."
$SSH $HOST "docker exec $CONTAINER tar -C /root/runs -cf - $RUN" | tar -C "$DEST" -xf -
OUT="$DEST/$RUN"
echo "  $(find "$OUT" -type f | wc -l | tr -d ' ') files, $(du -sh "$OUT" | cut -f1)"
# The run saved the code it ran with in code/ (since 2026-12-04); record
# which local commit matches it, if any.
if [ -d "$OUT/code" ]; then
    REPO="$(cd "$(dirname "$0")" && pwd)"
    for c in $(git -C "$REPO" rev-list --all 2>/dev/null); do
        if git -C "$REPO" show "$c:jetbot_line_follower.py" 2>/dev/null | cmp -s - "$OUT/code/jetbot_line_follower.py"; then
            echo "$c $(git -C "$REPO" log -1 --format=%s "$c")" > "$OUT/code/COMMIT"
            break
        fi
    done
    echo "  code: $OUT/code ($(cat "$OUT/code/COMMIT" 2>/dev/null | cut -c1-7 || echo 'uncommitted'))"
fi

make_video() {   # <frames dir> <output.mp4>
    local dir=$1 out=$2 list
    [ -d "$dir" ] || return 0
    list=$(mktemp)
    # concat list: each frame shown until the next one's timestamp
    ls "$dir" | grep '\.jpg$' | sort -n | awk -v d="$dir" '
        { t = substr($0, 1, length($0) - 4) + 0
          if (NR > 1) printf "file %c%s/%s%c\nduration %.3f\n", 39, d, prev, 39, t - pt
          prev = $0; pt = t }
        END { if (NR) printf "file %c%s/%s%c\nduration 0.033\nfile %c%s/%s%c\n", 39, d, prev, 39, 39, d, prev, 39 }' > "$list"
    ffmpeg -loglevel error -y -f concat -safe 0 -i "$list" -fps_mode vfr \
        -c:v libx264 -pix_fmt yuv420p -crf 20 "$out"
    rm -f "$list"
    echo "  video: $out"
}
if command -v ffmpeg >/dev/null; then
    make_video "$OUT/frames/all" "$OUT/annotated.mp4"
    make_video "$OUT/frames/raw" "$OUT/raw.mp4"
fi
echo "done: $OUT"
