#!/bin/bash
# stop.sh -- stop the robot. Safe to run any time.
# 1. SIGINT: jetbot_line_follower.py stops its motors, flushes trace/events and the
#    flight recorder, and exits on its own (normally well under 1 s).
# 2. Anything still alive after 2 s is killed hard.
# 3. Motors are zeroed directly, whatever happened above.
docker exec jetbot_jupyter sh -c '
    pkill -INT -f jetbot_line_follower 2>/dev/null; pkill -INT -f main.py 2>/dev/null
    for i in 1 2 3 4 5 6 7 8 9 10; do
        pgrep -f "python3 jetbot_line_follower|python3 main.py" >/dev/null || break
        sleep 0.2
    done
    pkill -9 -f jetbot_line_follower 2>/dev/null; pkill -9 -f main.py 2>/dev/null; true'
docker exec jetbot_jupyter python3 -c \
    'from jetbot import Robot; Robot().stop(); print("motors stopped")'
