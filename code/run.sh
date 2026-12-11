#!/bin/bash
# run.sh -- deploy the current robot_project into the jetbot_jupyter
# container and run the line-follower. Safe to run again any time.
#
# Usage:
#   ./run.sh              # run until Ctrl-C
#   ./run.sh 20           # run for 20 seconds then stop
#
# Logs + sampled frames land in /root/runs/midterm_<timestamp>/ inside the
# container. Pull them out with:
#   docker cp jetbot_jupyter:/root/runs/midterm_<timestamp> /tmp/myrun

set -e
SRC="$(cd "$(dirname "$0")" && pwd)"
DEST="/workspace/robot_project"

echo "==> deploying code from $SRC into container ..."
docker cp "$SRC/." jetbot_jupyter:"$DEST/"
# flush to disk before driving: a brownout mid-run otherwise leaves the
# just-copied files as 0-byte (happened 2026-12-03)
sync

# A run left waiting (e.g. at STOP_LINE) still holds the camera: the new
# one then dies with "Could not initialize camera" (2026-12-03). Stop it.
if docker exec jetbot_jupyter pgrep -f "python3 jetbot_line_follower.py" >/dev/null; then
    echo "==> a previous run is still going; stopping it first"
    "$SRC/stop.sh"
    sleep 1
fi

DUR="${1:-}"
echo "==> running jetbot_line_follower.py ${DUR:+for ${DUR}s}"
if [ -n "$DUR" ]; then
    docker exec -w "$DEST" -e PYTHONIOENCODING=utf-8 jetbot_jupyter \
        timeout --signal=INT --kill-after=3 "$DUR" python3 jetbot_line_follower.py
else
    docker exec -w "$DEST" -e PYTHONIOENCODING=utf-8 jetbot_jupyter \
        python3 jetbot_line_follower.py
fi
