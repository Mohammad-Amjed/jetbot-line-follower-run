# JetBot autonomous line follower (ENGR-UH 3530, Fall 2026)

Team: Ahmed Abu Eisa (aka8023), Mohammad Amjed (maa9511)

- `jetbot_line_follower.py` - the complete robot program (perception, PD steering,
  finite-state machine, camera thread, safety supervisor/watchdog, gated motors,
  flight recorder). Runs inside the `jetbot_jupyter` container on the JetBot.
- `run.sh` - copy the code into the container and run it (`./run.sh` or `./run.sh 120` for 120 s).
  Gains can be overridden: `KP=0.002 KD=0.008 ./run.sh`.
- `stop.sh` - safe stop: SIGINT, then SIGKILL, then motors to zero.
- `fetch_run.sh` - copy the newest run's logs and frames back and build the annotated/raw videos.

Each run writes `trace.csv` (one row per 30 Hz control tick), `events.log`
(state changes and decisions) and every camera frame, raw and annotated.
See the final report for the design, parameters and results.
