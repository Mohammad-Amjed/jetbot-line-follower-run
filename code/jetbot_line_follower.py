"""Midterm port + closed-loop intersection handling.

Line-following core preserved from the tuned midterm (kp=0.002, kd=0.008,
5-frame MA, morph-bridged gap mask, momentum coast). What's new:

  * Green marker detection + 3-frame debounce before committing direction
  * APPROACH state: continues line-following at reduced speed until the
    intersection is reached (time-bounded OR line_width signals a T-junction)
  * TURN state: closed-loop pivot. Exits when the correct branch appears as
    a vertical line centered in the bottom ROI (2-frame debounce). Hard
    TURN_MAX_SECONDS timeout as a safety.
  * REACQUIRE state: verifies stable line detection for 3 frames before
    returning to FOLLOW_LINE. Prevents snapping onto a transient contour.
  * U-turn uses the same TURN logic with a minimum rotation guard so we
    don't exit at 10 degrees.

Nothing time-based for the turn itself -- the sensor tells us when we are
done. Battery voltage, floor friction, and wheel wear no longer determine
the result.
"""
import collections
import os
import queue
import shutil
import signal
import sys
import threading
import time
from enum import Enum, auto

import cv2
import numpy as np

from jetbot import Robot, Camera


FRAME_SAMPLE_PERIOD_SEC = 0.6
FRAME_SAMPLE_KEEP = 20   # sliding window; older frames auto-deleted

# Flight recorder: event-triggered frame capture (see FlightRecorder).
SNAP_CX_JUMP_PX = 60         # line jump between consecutive ticks = event
SNAP_PRE_FRAMES = 8          # ~0.27 s held in RAM, saved when an event fires
SNAP_POST_FRAMES = 12        # ~0.40 s saved after the event (incl. trigger)
SNAP_MAX_PER_REASON = 15     # per trigger type, so gaps can't starve jumps
SNAP_QUEUE_MAX = 64          # writer backlog; beyond this frames are dropped
# Full recording: EVERY tick saved twice -- frames/raw/<t>.jpg (camera as
# seen, for re-analysis) and frames/all/<t>.jpg (overlay + info panel with
# the tick's numbers and decision). Event clips and the periodic window are
# off in this mode (everything is already saved); events still logged.
FULL_RECORD = True
FULL_RECORD_QUEUE_MAX = 300  # ~10 s of backlog before frames are dropped


FRAME_CENTER = 160
BASE_SPEED = 0.10
MAX_SPEED = 0.15
CONTROL_HZ = 30
RUN_DIR = os.path.expanduser("~/runs")

# Gap handling
GAP_MOMENTUM_SECONDS = 1.5
GAP_SPEED_FACTOR = 0.7
# Momentum (keep the last correction, fading, when the line is lost) only
# if the line had been tracked steadily first. A brief false sighting in a
# gap must not set the steering: run 175716 @ 7.2 s, a 0.13 s far-band
# blip at cx~245 was carried as +0.34 for 1 s and spun the robot right in
# the middle of the large gap. Otherwise coast straight (what be9c71d did).
MOMENTUM_MIN_TRACK_TICKS = 10      # ~0.33 s at 30 Hz
# FAR_BANDS fallback (added in 5646d06) picks up dark arcs near the top of
# the image when the near bands are empty, i.e. exactly inside gaps.
# be9c71d had no fallback and crossed the large gap straight.
USE_FAR_FALLBACK = False

# Turn handling
GREEN_LOWER = np.array([25, 20, 20])
GREEN_UPPER = np.array([95, 255, 255])
# Loose detection threshold -- visualizes small blobs in debug output.
GREEN_AREA_MIN = 80
# Validation (stricter) requires 200 before a marker can vote. Rejects noise.
GREEN_AREA_VALID = 200
# Reject green blobs further than this (as fraction of frame width) from the
# nearest point on the line -- unless we're at a T junction where line is wide.
GREEN_MAX_DIST_FRAC = 0.30
# Sides of the line treated as "right of line" / "left of line" for classify.
GREEN_SIDE_MARGIN_FRAC = 0.08
MIN_VOTES_TO_TURN = 2

APPROACH_MAX_SECONDS = 0.7
APPROACH_SPEED = BASE_SPEED * 0.7
# Steering cap in APPROACH. Uncapped, the PD followed the branch we were
# about to turn onto and made most of the turn already, then TURN pivoted
# another ~90 deg into a U-turn (run 180158 @ 12.5-14.1 s: corr hit -0.17).
# Small corrections keep us aligned; the turn itself is TURN's job.
APPROACH_MAX_CORR = 0.03
T_JUNCTION_WIDTH_FRAC = 0.40    # line width above this = we're at a T

TURN_SPEED = 0.12
# Minimum rotation time before the "line centered" exit check can fire --
# prevents a false exit on frame 1 while the chassis hasn't moved yet.
TURN_MIN_SECONDS_90 = 0.3
TURN_MIN_SECONDS_UTURN = 0.8
# Hard upper bound on pivot duration. Matches reference solution's proven
# fixed-pivot numbers (turn_90_time = 0.7 s at turn_speed = 0.12). Our
# closed-loop sensor exit fires earlier if the line centers cleanly;
# otherwise the cap keeps us from over-rotating past the branch.
TURN_MAX_SECONDS_90 = 0.7
TURN_MAX_SECONDS_UTURN = 1.5
TURN_EXIT_CX_TOL = 22           # px from center = "line is ahead"
TURN_EXIT_HOLD_FRAMES = 2

REACQUIRE_HOLD_FRAMES = 3
REACQUIRE_MAX_SECONDS = 1.5
POST_TURN_COOLDOWN = 1.0         # no new marker decisions until past intersection


class State(Enum):
    FOLLOW_LINE = auto()
    APPROACH = auto()
    TURN = auto()
    REACQUIRE = auto()
    STOP_LINE = auto()


# Stop-line (end-of-field) detection
# Per spec 1.1 the marker is reflective silver tape. The real track also
# uses a red strip; reference solution handles both so we do too.
STOP_Y_START_RATIO = 0.70
STOP_Y_END_RATIO = 0.95
STOP_MIN_WIDTH_FRAC = 0.25     # must span >=25% of frame width
STOP_DEBOUNCE_FRAMES = 3       # reject 1-2 frame glints from floor reflections


class PID:
    """PD(+I) on the line error. Gains are in per-nominal-tick units (the
    kp/kd tuned at 30 Hz), but the derivative is computed over the *actual*
    time since the previous update, so a 60 ms tick doesn't produce a 2x
    D-term (12-18% of ticks ran > 45 ms in runs on 2026-12-03, with
    1.2-1.9x larger error steps). The first update after construction or
    reset() has no derivative: there is no previous error to difference
    against (previously a phantom step from 0 kicked the motors on tick 1).
    """
    DT_MIN, DT_MAX = 0.5, 3.0   # clamp, in nominal ticks (stalls, bursts)

    def __init__(self, kp, ki, kd, nominal_period=1.0 / 30):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.nominal_period = nominal_period
        self.reset()

    def update(self, error, now=None):
        """`now`: time.monotonic() of the measurement. Without it every
        update counts as exactly one nominal tick (old behaviour)."""
        if now is None or self._last_t is None:
            dt = 1.0
        else:
            dt = (now - self._last_t) / self.nominal_period
            dt = min(self.DT_MAX, max(self.DT_MIN, dt))
        self._last_t = now
        self.integral += error * dt
        if self._first:
            derivative = 0.0
            self._first = False
        else:
            derivative = (error - self.previous_error) / dt
        output = self.kp * error + self.ki * self.integral + self.kd * derivative
        self.previous_error = error
        return output

    def reset(self):
        self.previous_error = 0
        self.integral = 0
        self._first = True
        self._last_t = None


class Debouncer:
    def __init__(self, n):
        self.n = n
        self._last = None
        self._count = 0

    def update(self, value):
        if value == self._last:
            self._count += 1
        else:
            self._last = value
            self._count = 1
        return self._last if self._count >= self.n else None

    def reset(self):
        self._last = None
        self._count = 0


# --------------------------------------------------------------------------
# Vision
# --------------------------------------------------------------------------

def gap_mask(image):
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 60, 255, cv2.THRESH_BINARY_INV)
    margin = max(10, int(w * .05))
    cutoff = int(h * .88)
    mask[:, :margin] = 0
    mask[:, w - margin:] = 0
    mask[cutoff:] = 0
    small = max(1, int(round(w / 640.0 * 3)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                            np.ones((small, small), np.uint8))
    join_w = max(3, int(round(w * .025))) | 1
    # 20% vertical close bridges the spec's 20 cm gaps before the band
    # detector sees them.
    join_h = max(5, int(round(h * .20))) | 1
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_RECT,
                                                      (join_w, join_h)))
    mask[:, :margin] = 0
    mask[:, w - margin:] = 0
    mask[cutoff:] = 0
    return mask


def _band_candidates(mask, h, w, lo, hi):
    """Every line-like blob in one horizontal band:
    (x, y, width, area, height)."""
    y0, y1 = int(h * lo), int(h * hi)
    contours, _ = cv2.findContours(mask[y0:y1], cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < max(8, 80 * (w / 640.0) ** 2):
            continue
        _, _, cw, ch = cv2.boundingRect(c)
        if cw < max(3, int(w * .0125)):
            continue
        m = cv2.moments(c)
        if not m['m00']:
            continue
        out.append((m['m10'] / m['m00'], y0 + m['m01'] / m['m00'], cw, area,
                    ch))
    return out


def _detect_in_bands(mask, h, w, bands, tracker=None, now=0.0, debug=None):
    """One sample per band. Without a tracker: the largest blob (original
    behaviour). With one: the blob the tracker associates with our line,
    or nothing for that band. `debug` (a list) receives, per band,
    (lo, hi, candidates, pick, ref_x, gate_px) for the overlay."""
    samples = []
    for lo, hi, weight in bands:
        cands = _band_candidates(mask, h, w, lo, hi)
        if tracker is None:
            pick = max(cands, key=lambda c: c[3]) if cands else None
            ref = gate = None
        else:
            pick, ref, gate = tracker.choose((lo, hi), cands, now)
        if debug is not None:
            debug.append((lo, hi, cands, pick, ref, gate))
        if pick is not None:
            # (x, y, width, weight, blob_height, band_height, band_cands)
            samples.append((pick[0], pick[1], pick[2], weight, pick[4],
                            int(h * hi) - int(h * lo), cands))
    return samples


# A blob covering less than this fraction of its band's height is a spot,
# not a line passing through the band (lines cross bands top to bottom).
LONE_SPOT_SPAN_FRAC = 0.6


def _outvote_lone_bottom(samples, w, debug=None):
    """Stop a stray spot in the lowest band from overriding the line.

    detect_line_gaps anchors on the lowest band's pick and throws away
    picks more than 0.28w from it. Run midterm_20261203-174644 @ 8.57 s
    (and the 8.66 s / 5.6 s glitches in earlier runs): at a sharp left
    corner the line had left the bottom band, whose only blob was a
    67 px^2 spot at the right edge; the middle and top bands agreed on the
    line at x~91/57; the spot won and the robot steered right.

    Acts ONLY when all three near bands have a pick, the bottom pick is
    cut off from the middle one while middle and top agree (so normal
    curves, which chain bottom-middle-top, are untouched), and the bottom
    pick is a spot rather than a line crossing the band (so a real line
    segment, e.g. approaching a 90 deg corner, keeps the old behaviour).
    The bottom band then re-picks its blob that connects to the middle
    pick, or contributes nothing.
    """
    if len(samples) < 3:
        return samples
    s0, s1, s2 = samples[0], samples[1], samples[2]
    tol = w * .28
    if abs(s0[0] - s1[0]) <= tol or abs(s1[0] - s2[0]) > tol:
        return samples
    near = [c for c in s0[6] if abs(c[0] - s1[0]) <= tol]
    if not near and s0[4] >= LONE_SPOT_SPAN_FRAC * s0[5]:
        return samples          # a real line segment, nothing better: keep
    if near:
        c = min(near, key=lambda c: abs(c[0] - s1[0]))
        new0 = (c[0], c[1], c[2], s0[3], c[4], s0[5], s0[6])
        out = [new0] + list(samples[1:])
    else:
        c = None
        out = list(samples[1:])
    if debug:                                  # keep the overlay truthful
        lo, hi, cands, _pick, ref, gate = debug[0]
        debug[0] = (lo, hi, cands, c, ref, gate)
    return out


NEAR_BANDS = ((.75, .88, .65), (.50, .75, .25), (.30, .50, .10))
FAR_BANDS = ((.20, .35, 1.0),)

# Line tracking (gated nearest-neighbour association, see LineTracker).
# Tuned from run midterm_20261203-171736: real per-tick line motion was
# p99 17 px / max 53 px; the false switches to a second line were 140-200 px.
# OFF since run midterm_20261203-174122: per-band tracking let bands hold
# different branches at a junction and steered the wrong way. Off = the
# committed largest-blob detector, bit-identical. Redesign before enabling.
USE_LINE_TRACKER = False
LINE_GATE_PX = 50            # accept a blob this close to the band's last fix
LINE_GATE_GROW_PX_S = 300    # ...widened by this much per second without one
LINE_LOCK_TIMEOUT_S = 0.6    # no fix for this long: forget, re-acquire


class LineTracker:
    """Keeps each detection band on *our* line when other dark lines
    (a neighbouring track, lens vignette) are also in view.

    Per band it remembers where it last accepted the line, and next tick
    takes the candidate nearest that position -- but only inside a gate of
    LINE_GATE_PX + LINE_GATE_GROW_PX_S * (time since that fix). Nothing
    inside the gate means the band reports nothing this tick: the robot
    sees "no line" (handled by gap-coast / momentum) rather than a wrong
    line. Because the gate widens with time and the lock expires after
    LINE_LOCK_TIMEOUT_S, it can never stay stuck on a stale position.
    With no lock (start, after reset, after expiry) it acquires the
    largest blob, exactly like the untracked detector.

    Time-based rather than tick-based so loop overruns and bands that are
    only evaluated sometimes (FAR_BANDS) are handled the same way.

    The FSM must call reset() whenever the line is expected to jump in the
    image: main() holds it reset for every TURN tick.
    """

    def __init__(self):
        self._lock = {}            # band key -> (x, t_of_fix)
        self.gated_out = 0         # ticks*bands with candidates, none in gate
        self.expired = 0           # locks that timed out

    def reset(self):
        self._lock.clear()

    def choose(self, band, cands, now):
        """-> (pick or None, ref_x or None, gate_px or None)."""
        lock = self._lock.get(band)
        if lock is not None and now - lock[1] > LINE_LOCK_TIMEOUT_S:
            del self._lock[band]
            self.expired += 1
            lock = None
        if lock is None:
            if not cands:
                return None, None, None
            pick = max(cands, key=lambda c: c[3])
            self._lock[band] = (pick[0], now)
            return pick, None, None
        ref, t_fix = lock
        gate = LINE_GATE_PX + LINE_GATE_GROW_PX_S * (now - t_fix)
        if cands:
            pick = min(cands, key=lambda c: abs(c[0] - ref))
            if abs(pick[0] - ref) <= gate:
                self._lock[band] = (pick[0], now)
                return pick, ref, gate
            self.gated_out += 1
        return None, ref, gate


def turn_exit_line_ok(vision, w):
    """A centred cx only ends a pivot if it is a real line: the bottom
    pick crosses its band (not a sliver at the band edge), or the middle
    band also has a blob near centre (the line continues ahead).
    Run 193329 @ 58.53 s: a sliver at the bottom edge of the image ended
    the unmarked-T pivot early and the robot lost the line."""
    near_keys = [(lo, hi) for lo, hi, _ in NEAR_BANDS]
    bands = {(v[0], v[1]): v for v in vision if (v[0], v[1]) in near_keys}
    bottom = bands.get(near_keys[0])
    if bottom is not None and bottom[3] is not None:
        band_h = int(240 * bottom[1]) - int(240 * bottom[0])
        if bottom[3][4] >= LONE_SPOT_SPAN_FRAC * band_h:
            return True
    mid = bands.get(near_keys[1])
    if mid is not None and any(abs(c[0] - w / 2.0) < 2 * TURN_EXIT_CX_TOL
                               for c in mid[2]):
        return True
    return False


def detect_line_gaps(image, tracker=None, now=0.0, debug=None,
                     consensus=True):
    h, w = image.shape[:2]
    mask = gap_mask(image)
    samples = _detect_in_bands(mask, h, w, NEAR_BANDS, tracker, now, debug)
    if consensus:
        samples = _outvote_lone_bottom(samples, w, debug)
    if not samples:
        if not USE_FAR_FALLBACK:
            return None, None, 0
        samples = _detect_in_bands(mask, h, w, FAR_BANDS, tracker, now, debug)
        if not samples:
            return None, None, 0
        samples = [s for s in samples if abs(s[0] - w / 2) <= w * .30]
        if not samples:
            return None, None, 0
    anchor = samples[0][0]
    accepted = [p for p in samples if abs(p[0] - anchor) <= w * .28]
    total = sum(p[3] for p in accepted)
    return (int(sum(p[0] * p[3] for p in accepted) / total),
            int(sum(p[1] * p[3] for p in accepted) / total),
            samples[0][2])


def get_line_x_at_y(image, target_y, line_threshold=60):
    """Find the x of the line at a specific row, within ±20 px window.
    Used to reject green markers that are far from the actual line position.
    """
    h, w = image.shape[:2]
    y_start = max(0, target_y - 20)
    y_end = min(h, target_y + 20)
    x_margin = 10
    roi = image[y_start:y_end, x_margin:w - x_margin]
    if roi.size == 0:
        return None
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, line_threshold, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    m = cv2.moments(c)
    if m["m00"] == 0:
        return None
    return int(m["m10"] / m["m00"]) + x_margin


def is_green_blocked_by_line(image, green_y_bottom, line_threshold=60):
    """True if there is black line below the green marker -- signals the marker
    is a "dead end" branch indicator rather than a real turn direction.
    """
    h, w = image.shape[:2]
    if green_y_bottom >= h - 15:
        return True
    roi = image[int(green_y_bottom):h, 10:w - 10]
    if roi.size == 0:
        return True
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, line_threshold, 255, cv2.THRESH_BINARY_INV)
    row_sums = np.sum(binary, axis=1)
    return bool(np.any(row_sums > (w * 0.35) * 255))


def detect_green_sides(image, y_start_ratio=0.80, y_end_ratio=1.0):
    """Return list of (gx, gy, area) for green blobs in the bottom ROI."""
    h, w = image.shape[:2]
    y0 = int(h * y_start_ratio)
    y1 = int(h * y_end_ratio)
    x_margin = 10
    roi = image[y0:y1, x_margin:w - x_margin]
    if roi.size == 0:
        return []
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, GREEN_LOWER, GREEN_UPPER)
    # OPEN small (3x3) removes salt-grain false positives.
    # CLOSE bigger (5x5) stitches fragmented green pixels into one blob so
    # a shadowed marker still passes the area threshold.
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < GREEN_AREA_MIN:
            continue
        m = cv2.moments(c)
        if m['m00'] == 0:
            continue
        gx = int(m['m10'] / m['m00']) + x_margin
        gy = int(m['m01'] / m['m00']) + y0
        out.append((gx, gy, area))
    return out


def _annotate_frame(frame, cx, cy, state_name, l_cmd, r_cmd, latched,
                    vision=None, info=None):
    """Draw detection overlays + green mask tint so we can see what the
    perception pipeline sees. Runs on the FlightRecorder writer thread,
    never on the control loop.

    `vision` is the per-band debug list detect_line_gaps() filled on the
    control loop for this exact frame, so the overlay shows what the
    controller used (incl. the FAR_BANDS fallback and the tracker gate).
    Without it, the untracked detector is re-run here."""
    img = frame.copy()
    h, w = img.shape[:2]
    if vision is None:
        vision = []
        detect_line_gaps(frame, debug=vision)
    margin = max(10, int(w * .05))
    for lo, hi, cands, pick, ref, gate in vision:
        y0, y1 = int(h * lo), int(h * hi)
        far = (lo, hi) in ((b[0], b[1]) for b in FAR_BANDS)
        cv2.rectangle(img, (margin, y0), (w - margin, y1),
                      (0, 140, 255) if far else (0, 255, 255), 1)
        ym = (y0 + y1) // 2
        if ref is not None:      # tracker gate: cyan bar, tick at last fix
            g0, g1 = int(ref - gate), int(ref + gate)
            cv2.line(img, (max(0, g0), ym), (min(w - 1, g1), ym),
                     (255, 255, 0), 1)
            cv2.line(img, (int(ref), ym - 4), (int(ref), ym + 4),
                     (255, 255, 0), 1)
        for c in cands:          # every candidate blob: grey ring
            cv2.circle(img, (int(c[0]), int(c[1])), 4, (150, 150, 150), 1)
        if pick is not None:     # the one used: filled yellow
            cv2.circle(img, (int(pick[0]), int(pick[1])), 3,
                       (0, 255, 255), -1)
    # Green-marker ROI (detect_green_sides defaults: bottom 20%, 10 px margin).
    # No green in the overlay and no fill over green pixels, so saved
    # frames can be re-run through the marker detector afterwards.
    cv2.rectangle(img, (10, int(h * 0.80)), (w - 10, h - 1),
                  (200, 200, 200), 1)
    # Outline (magenta) of every pixel region the detector reads as green.
    hsv_full = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    gmask = cv2.inRange(hsv_full, GREEN_LOWER, GREEN_UPPER)
    found = cv2.findContours(gmask, cv2.RETR_EXTERNAL,
                             cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img, found[0] if len(found) == 2 else found[1], -1,
                     (255, 0, 255), 1)
    # Detected greens in the actual detector's ROI: blue box + area.
    for gx, gy, area in detect_green_sides(frame):
        cv2.rectangle(img, (gx - 12, gy - 12), (gx + 12, gy + 12),
                      (255, 0, 0), 1)
        cv2.putText(img, f"a={int(area)}", (gx - 18, gy - 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 0, 0), 1)
    if cx is not None:
        cv2.circle(img, (cx, cy), 5, (0, 0, 255), -1)
    cv2.line(img, (w // 2, 0), (w // 2, h - 1), (160, 160, 160), 1)
    label = (f"{state_name} L={l_cmd:+.2f} R={r_cmd:+.2f} "
             f"cx={cx if cx is not None else '-'} latched={latched or '-'}")
    cv2.putText(img, label, (6, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                (0, 0, 0), 3)
    cv2.putText(img, label, (6, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                (255, 255, 255), 1)
    if info is not None:
        img = _info_panel(img, info)
    return img


def _info_panel(img, info):
    """Black panel under the image with this tick's numbers + decision.
    Fixed 7 lines so every frame has the same size (video-friendly)."""
    w = img.shape[1]
    font, scale = cv2.FONT_HERSHEY_SIMPLEX, 0.33

    def fits(text):
        return cv2.getTextSize(text, font, scale, 1)[0][0] <= w - 8

    def wrap(text, n):
        out, cur = [], ""
        for word in text.split(" "):
            cand = (cur + " " + word).strip()
            if fits(cand):
                cur = cand
            else:
                out.append(cur)
                cur = word
        out.append(cur)
        return out[:n]

    lines = [
        f"t={info['t']:7.3f}s  {info['state']} for {info['tis']:.2f}s",
        f"cx={info['cx']}  lw={info['lw']}  err={info['err']:+.0f}"
        f"  corr={info['corr']:+.3f}",
        f"L={info['L']:+.3f} R={info['R']:+.3f}  loop={info['loop_ms']:.1f}ms",
        f"votes L/R/U={info['votes']}  turn dir={info['latched'] or '-'}",
        f"decision: {info['decision'] or '-'}",
    ] + wrap(f"green: {info['green'] or '-'}", 2)
    lines = (lines + [""] * 7)[:7]
    panel = np.zeros((14 * 7 + 6, w, 3), np.uint8)
    for i, text in enumerate(lines):
        while text and not fits(text):
            text = text[:-1]
        cv2.putText(panel, text, (4, 13 + 14 * i), font, scale,
                    (255, 255, 255), 1)
    return np.vstack([img, panel])


class FlightRecorder:
    """Black-box recorder for annotated camera frames.

    Two outputs under frames/:
      * p_<t>.jpg -- one frame every FRAME_SAMPLE_PERIOD_SEC, sliding window
        of the newest FRAME_SAMPLE_KEEP (what we had before).
      * eNN_<reason>_<t>/<t>.jpg -- event clips: the SNAP_PRE_FRAMES ticks
        before a trigger plus SNAP_POST_FRAMES ticks from it on. Triggers
        during an open clip extend it instead of opening a new one.
    Every <t> is seconds since run start, the same clock as events.log, and
    each trigger writes a "snap" line there.

    Triggers (first match wins):
      stop  -- any transition into STOP_LINE; never capped
      state -- other FSM transitions; capped per target state
      lost  -- line lost;               jump -- cx moved > SNAP_CX_JUMP_PX
      gated -- LineTracker rejected a blob outside its gate (a second line)
      green -- green appeared in the marker ROI (rising edge)
    Caps are SNAP_MAX_PER_REASON per cap key, so routine events can't use
    up the budget of rarer ones.

    Real-time split: tick() runs on the control loop and only stores array
    references and enqueues jobs (O(1), no I/O). Annotation, JPEG encoding
    and file writes run on a daemon thread. The queue is bounded: if the
    writer falls behind, frames are dropped and counted, never waited on.
    """

    def __init__(self, frames_path, log_event, full=False):
        self._frames_path = frames_path
        self._log_event = log_event            # callable(str), main thread
        self._full = full
        if full:
            os.makedirs(os.path.join(frames_path, "all"), exist_ok=True)
            os.makedirs(os.path.join(frames_path, "raw"), exist_ok=True)
        self._pre = collections.deque(maxlen=SNAP_PRE_FRAMES)
        self._jobs = queue.Queue(maxsize=FULL_RECORD_QUEUE_MAX if full
                                 else SNAP_QUEUE_MAX)
        self._thread = threading.Thread(target=self._run,
                                        name="flight-recorder", daemon=True)
        self._periodic = collections.deque()   # writer thread only
        self._last_periodic = -1e9
        self._prev_cx = None
        self._prev_state = None
        self._prev_gated = False
        self._prev_green = False
        self._clip_dir = None
        self._post_left = 0
        self._per_reason = collections.Counter()
        self.clips = 0
        self.dropped = 0
        self.write_errors = 0

    def start(self):
        self._thread.start()

    def tick(self, t, frame, cx, cy, state_name, l_cmd, r_cmd, latched,
             vision=None, green=False, info=None):
        """Call once per control tick, after motor commands are decided.
        `frame` and `vision` must not be modified after this call (the loop
        makes new ones every tick, so this holds)."""
        snap = (t, frame, cx, cy, state_name, l_cmd, r_cmd, latched, vision,
                info)
        # "gated": the tracker ignored a blob outside its gate in some band,
        # i.e. something other than our line is in view (whether or not our
        # line was also found). Clip on the rising edge only.
        gated = any(ref is not None
                    and any(abs(c[0] - ref) > g for c in cands)
                    for _lo, _hi, cands, _pick, ref, g in (vision or ()))
        trig = self._trigger(cx, state_name, gated, green)
        self._prev_gated = gated
        self._prev_green = green
        if trig is not None:
            self._on_trigger(t, *trig)
        if self._full:
            self._push("all", snap)
            self._prev_cx = cx
            self._prev_state = state_name
            return
        if self._post_left > 0:
            self._push(self._clip_dir, snap)
            self._post_left -= 1
            if self._post_left == 0:
                self._clip_dir = None
        self._pre.append(snap)
        if t - self._last_periodic >= FRAME_SAMPLE_PERIOD_SEC:
            self._last_periodic = t
            self._push(None, snap)
        self._prev_cx = cx
        self._prev_state = state_name

    def stop(self, timeout=3.0):
        """Flush what is queued (bounded wait) and log a summary."""
        try:
            self._jobs.put(None, timeout=timeout)
        except queue.Full:
            pass
        self._thread.join(timeout)
        self._log_event(f"recorder  clips={self.clips} "
                        f"dropped={self.dropped} "
                        f"write_errors={self.write_errors}")

    # -- control-loop side ------------------------------------------------
    def _trigger(self, cx, state_name, gated, green=False):
        """-> (reason, detail, cap_key or None for uncapped) or None."""
        prev_cx, prev_state = self._prev_cx, self._prev_state
        if prev_state is None:                 # first tick: nothing to diff
            return None
        if state_name != prev_state:
            detail = f"{prev_state}->{state_name}"
            if state_name == "STOP_LINE":
                return "stop", detail, None
            return "state", detail, f"state:{state_name}"
        if cx is None and prev_cx is not None:
            return "lost", f"last_cx={prev_cx}", "lost"
        if (cx is not None and prev_cx is not None
                and abs(cx - prev_cx) > SNAP_CX_JUMP_PX):
            return "jump", f"cx {prev_cx}->{cx}", "jump"
        if gated and not self._prev_gated:     # rising edge only
            return "gated", f"cx={cx}", "gated"
        if green and not self._prev_green:     # marker entered the ROI
            return "green", f"cx={cx}", "green"
        return None

    def _on_trigger(self, t, reason, detail, cap_key):
        if self._full:                         # every frame saved anyway
            self._log_event(f"{t:8.3f}  snap  {reason} {detail} "
                            f"-> frames/all/{t:07.3f}.jpg")
            return
        if self._clip_dir is not None:         # clip open: extend it
            self._post_left = SNAP_POST_FRAMES
            self._log_event(f"{t:8.3f}  snap  {reason} {detail} "
                            f"(extends {self._clip_dir})")
            return
        if (cap_key is not None
                and self._per_reason[cap_key] >= SNAP_MAX_PER_REASON):
            self._log_event(f"{t:8.3f}  snap  {reason} {detail} "
                            f"(cap reached, not saved)")
            return
        if cap_key is not None:
            self._per_reason[cap_key] += 1
        self.clips += 1
        self._clip_dir = f"e{self.clips:02d}_{reason}_{t:07.3f}"
        self._log_event(f"{t:8.3f}  snap  {reason} {detail} "
                        f"-> frames/{self._clip_dir}/")
        for snap in self._pre:                 # ticks before the trigger
            self._push(self._clip_dir, snap)
        self._post_left = SNAP_POST_FRAMES

    def _push(self, clip_dir, snap):
        try:
            self._jobs.put_nowait((clip_dir, snap))
        except queue.Full:
            self.dropped += 1

    # -- writer thread ----------------------------------------------------
    def _run(self):
        while True:
            job = self._jobs.get()
            if job is None:
                return
            try:
                self._write(*job)
            except Exception:
                self.write_errors += 1

    def _write(self, clip_dir, snap):
        t, frame, cx, cy, state_name, l_cmd, r_cmd, latched, vision, info = snap
        if clip_dir == "all":
            ok, buf = cv2.imencode(".jpg", frame,
                                   [cv2.IMWRITE_JPEG_QUALITY, 90])
            if ok:
                with open(os.path.join(self._frames_path, "raw",
                                       f"{t:07.3f}.jpg"), "wb") as f:
                    f.write(buf.tobytes())
            else:
                self.write_errors += 1
        img = _annotate_frame(frame, cx, cy, state_name, l_cmd, r_cmd,
                              latched, vision, info)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 65])
        if not ok:
            self.write_errors += 1
            return
        if clip_dir is None:
            path = os.path.join(self._frames_path, f"p_{t:07.3f}.jpg")
        elif clip_dir == "all":
            path = os.path.join(self._frames_path, "all", f"{t:07.3f}.jpg")
        else:
            d = os.path.join(self._frames_path, clip_dir)
            os.makedirs(d, exist_ok=True)
            path = os.path.join(d, f"{t:07.3f}.jpg")
        with open(path, "wb") as f:
            f.write(buf.tobytes())
        if clip_dir is None:
            self._periodic.append(path)
            while len(self._periodic) > FRAME_SAMPLE_KEEP:
                try:
                    os.remove(self._periodic.popleft())
                except OSError:
                    pass


def validated_markers(image, greens, cx, line_width, frame_w, why=None):
    """Port of the reference solution's validator. Each kept marker is
    (gx, gy, area, local_line_x).

    Rejects:
      - area < GREEN_AREA_VALID
      - too far from the line (unless we're at a wide T-junction)
      - another black line continues below the marker (dead-end indicator)
    """
    valid = []
    is_t_junction = line_width > frame_w * 0.40
    for gx, gy, area in greens:
        tag = f"{int(gx)}/{int(gy)}/{int(area)}"
        if area < GREEN_AREA_VALID:
            if why is not None: why.append(tag + ":small")
            continue
        local_line_x = get_line_x_at_y(image, gy)
        if local_line_x is None:
            local_line_x = cx if cx is not None else frame_w // 2
        dist = abs(gx - local_line_x)
        if (not is_t_junction) and dist > frame_w * GREEN_MAX_DIST_FRAC:
            if why is not None: why.append(f"{tag}:far(lx{int(local_line_x)})")
            continue
        if is_green_blocked_by_line(image, gy + 15):
            if why is not None: why.append(f"{tag}:blocked(lx{int(local_line_x)})")
            continue
        if why is not None: why.append(f"{tag}:ok(lx{int(local_line_x)})")
        valid.append((gx, gy, area, local_line_x))
    return valid


def detect_stop_line(image):
    """Reflective silver (spec 1.1) OR red strip (this field's choice).

    Silver: low HSV saturation + high value + specular (Laplacian variance),
    spanning at least STOP_MIN_WIDTH_FRAC of frame width in some row.
    Red: two HSV ranges to cover the hue wrap at 0/180, same width check.
    """
    h, w = image.shape[:2]
    y0 = int(h * STOP_Y_START_RATIO)
    y1 = int(h * STOP_Y_END_RATIO)
    x_margin = 10
    roi = image[y0:y1, x_margin:w - x_margin]
    if roi.size == 0:
        return False
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    # --- silver ---
    silver_detected = False
    if np.mean(hsv[:, :, 1]) <= 25:
        silver_mask = cv2.inRange(hsv, np.array([0, 0, 220]),
                                  np.array([180, 30, 255]))
        lap_var = float(cv2.Laplacian(silver_mask, cv2.CV_64F).var())
        row_cov = np.sum(silver_mask > 0, axis=1)
        silver_detected = (lap_var >= 15 and
                           np.any(row_cov > w * STOP_MIN_WIDTH_FRAC))

    # --- red (two ranges: hue 0-10 and 170-180) ---
    red_mask = (cv2.inRange(hsv, np.array([0, 120, 70]),
                            np.array([10, 255, 255])) |
                cv2.inRange(hsv, np.array([170, 120, 70]),
                            np.array([180, 255, 255])))
    red_row_cov = np.sum(red_mask > 0, axis=1)
    red_detected = bool(np.any(red_row_cov > w * STOP_MIN_WIDTH_FRAC))

    return silver_detected or red_detected


def classify_markers(valid_greens, frame_w):
    """Combine validated markers into a turn direction.

    left-of-line + right-of-line  -> 'uturn'
    left only                      -> 'left'
    right only                     -> 'right'
    """
    if not valid_greens:
        return None
    margin = frame_w * GREEN_SIDE_MARGIN_FRAC
    left_seen = any(gx < lx - margin for gx, gy, area, lx in valid_greens)
    right_seen = any(gx > lx + margin for gx, gy, area, lx in valid_greens)
    if left_seen and right_seen:
        return 'uturn'
    if right_seen:
        return 'right'
    if left_seen:
        return 'left'
    return None


# --------------------------------------------------------------------------
# Controller
# --------------------------------------------------------------------------

# --------------------------------------------------------------------------
# Embedded-systems infrastructure
# --------------------------------------------------------------------------

class CameraThread(threading.Thread):
    """Grab frames in a dedicated thread; downstream readers get the
    latest snapshot without blocking. Decouples the camera's internal
    cadence from the control loop so a slow grab can't stall control.
    """
    daemon = True

    def __init__(self, width=640, height=480):
        super().__init__()
        self._camera = Camera.instance(width=width, height=height)
        self._lock = threading.Lock()
        self._frame = None
        self._seq = 0
        self._stop = threading.Event()

    def latest(self):
        with self._lock:
            return self._frame, self._seq

    def run(self):
        while not self._stop.is_set():
            img = self._camera.value
            if img is None:
                time.sleep(0.005)
                continue
            with self._lock:
                self._frame = img
                self._seq += 1
            time.sleep(0.01)

    def stop(self):
        self._stop.set()
        try:
            self._camera.stop()
        except Exception:
            pass


class SafetySupervisor(threading.Thread):
    """Watchdog + motor gate. Final authority on motor commands.

    Trip conditions:
      - control loop hasn't called .pet() within watchdog_timeout seconds
      - .trip(reason) called explicitly (e.g. vision detects obstacle)
      - .fatal(reason) called (unrecoverable fault)

    When tripped, motors are zeroed and stay zero until .clear() is called
    (not fatal) or process restart (fatal).
    """
    daemon = True

    def __init__(self, robot, watchdog_timeout=0.2):
        super().__init__()
        self._robot = robot
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._last_pet = time.monotonic()
        self._timeout = watchdog_timeout
        self._tripped = False
        self._fatal = False
        self._reason = ""

    def pet(self):
        with self._lock:
            self._last_pet = time.monotonic()

    def trip(self, reason):
        with self._lock:
            self._tripped = True
            self._reason = reason
        self._robot.stop()

    def clear(self):
        with self._lock:
            if not self._fatal:
                self._tripped = False
                self._reason = ""

    def fatal(self, reason):
        with self._lock:
            self._fatal = True
            self._tripped = True
            self._reason = reason
        self._robot.stop()

    def ok(self):
        with self._lock:
            return not self._tripped and not self._fatal

    def reason(self):
        with self._lock:
            return self._reason

    def run(self):
        # Reset _last_pet at thread start -- the control loop may not have
        # pet()'d yet, but the construction timestamp is stale by now
        # (camera warmup etc). Without this, we trip at frame 0.
        with self._lock:
            self._last_pet = time.monotonic()
        while not self._stop.is_set():
            now = time.monotonic()
            with self._lock:
                stale = (now - self._last_pet) > self._timeout
                if stale and not self._tripped:
                    self._tripped = True
                    self._reason = "control watchdog timeout"
                    self._robot.stop()
            time.sleep(0.02)

    def stop(self):
        self._stop.set()


class GatedMotors:
    """Wraps robot.set_motors through the safety supervisor. Every motor
    command passes through here; if the gate is closed, commands are
    silently zeroed (robot.stop()) and the last actual (l,r) is remembered
    for logging.
    """
    def __init__(self, robot, supervisor):
        self._robot = robot
        self._sup = supervisor
        self._last = (0.0, 0.0)

    def set(self, left, right):
        if self._sup.ok():
            self._robot.set_motors(left, right)
            self._last = (float(left), float(right))
        else:
            self._robot.stop()
            self._last = (0.0, 0.0)

    def stop(self):
        self._robot.stop()
        self._last = (0.0, 0.0)

    def last(self):
        return self._last


# --------------------------------------------------------------------------
# Vision obstacle detection (fallback when no ultrasonic is wired)
# --------------------------------------------------------------------------

OBSTACLE_DARK_FRAC = 0.55     # bottom-center ROI dark pixel fraction
OBSTACLE_LOST_FRAMES = 6      # ... AND line has been lost this many frames
OBSTACLE_CLEAR_FRAMES = 15    # frames of clean floor before un-tripping


def vision_obstacle(frame):
    """True when the bottom-center of the frame is dense dark pixels --
    suggests an obstacle is blocking the floor view directly in front of
    the robot. Used only when the line detector has also failed, since a
    normal line in the bottom-center is also dark.
    """
    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    roi = gray[int(h * 0.55):int(h * 0.85), int(w * 0.30):int(w * 0.70)]
    _, dark = cv2.threshold(roi, 60, 255, cv2.THRESH_BINARY_INV)
    frac = float(dark.sum()) / (255.0 * dark.size + 1e-9)
    return frac > OBSTACLE_DARK_FRAC


def main():
    ts = time.strftime("%Y%m%d-%H%M%S")
    run_path = os.path.join(RUN_DIR, f"midterm_{ts}")
    os.makedirs(run_path, exist_ok=True)
    frames_path = os.path.join(run_path, "frames")
    os.makedirs(frames_path, exist_ok=True)
    # Snapshot of the code this run used, next to its logs.
    code_path = os.path.join(run_path, "code")
    os.makedirs(code_path, exist_ok=True)
    src_dir = os.path.dirname(os.path.abspath(__file__))
    for name in sorted(os.listdir(src_dir)):
        if name.endswith((".py", ".sh")):
            try:
                shutil.copy2(os.path.join(src_dir, name), code_path)
            except OSError:
                pass
    csv_path = os.path.join(run_path, "trace.csv")
    events_path = os.path.join(run_path, "events.log")
    csv = open(csv_path, "w", buffering=1)   # line-buffered: survives a hard kill
    csv.write("t,state,cx,heading,err,corr,L,R,latched,obstacle_cm,loop_ms,"
              "green,t_rel,lw,votes,decision\n")
    events = open(events_path, "w")
    t0 = time.monotonic()
    kp_val = float(os.environ.get("KP", "0.002"))
    kd_val = float(os.environ.get("KD", "0.008"))
    events.write(f"{0.0:8.3f}  config  kp={kp_val} kd={kd_val} base_speed=0.10 (midterm port + closed-loop turns)\n")
    # trace.csv `t` is raw time.monotonic(); subtract this to get the
    # events.log / frame-filename clock.
    events.write(f"{0.0:8.3f}  clock  t0_monotonic={t0:.3f}\n")
    events.write(f"{time.monotonic()-t0:8.3f}  start  \n")
    events.flush()

    def log_event(line):
        events.write(line + "\n")
        events.flush()

    # The recorder's writer thread runs Python code (annotation); with the
    # default 5 ms GIL switch interval the control loop could wait up to
    # 5 ms for the GIL. 1 ms brought worst-case tick time back to the
    # no-recorder baseline in bench tests on the Nano (15.1 vs 15.2 ms).
    sys.setswitchinterval(0.001)
    recorder = FlightRecorder(frames_path, log_event, full=FULL_RECORD)
    log_event(f"{time.monotonic()-t0:8.3f}  config  full_record={FULL_RECORD}")
    recorder.start()

    raw_robot = Robot()
    supervisor = SafetySupervisor(raw_robot, watchdog_timeout=0.2)
    motors = GatedMotors(raw_robot, supervisor)
    camera_thread = CameraThread(width=640, height=480)
    time.sleep(1.5)   # camera warmup
    camera_thread.start()
    supervisor.start()

    pid = PID(kp=kp_val, ki=0.0, kd=kd_val, nominal_period=1.0 / CONTROL_HZ)
    history = collections.deque(maxlen=5)   # was list + pop(0), now O(1)
    # Vision obstacle state (trip only when line also lost for N frames)
    line_lost_frames = 0
    obstacle_clear_frames = 0
    line_run = 0               # consecutive FOLLOW_LINE ticks with a line
    momentum_ok = False        # last correction came from a steady track

    state = State.FOLLOW_LINE
    state_entered = time.monotonic()
    prev_state_name = ""
    last_corr = 0.0
    last_corr_time = 0.0
    turn_direction = None
    turn_exit_hold = 0
    last_turn_time = -1e9
    reacquire_hold = 0
    # Reference-style voting: accumulate votes while a valid green is in
    # frame, only commit the decision when the green disappears (i.e. the
    # marker has physically passed the robot).
    green_votes = {"left": 0, "right": 0, "uturn": 0}
    green_was_visible = False
    # End-of-field: require STOP_DEBOUNCE_FRAMES consecutive detections
    # before committing. Only checked during nav states (not mid-turn where
    # red/silver could sweep through the FOV spuriously).
    stop_debounce = 0
    tracker = LineTracker()

    stop_flag = [False]
    def _sig(*_):
        stop_flag[0] = True
    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)

    period = 1.0 / CONTROL_HZ
    next_tick = time.monotonic()

    def log_state_change(new_state, extra=""):
        nonlocal prev_state_name
        name = new_state.name
        if name != prev_state_name:
            events.write(f"{time.monotonic()-t0:8.3f}  state  to={name} {extra}\n")
            events.flush()
            prev_state_name = name

    log_state_change(state)

    def info_now():
        """This tick's numbers for the full-record info panel."""
        return {
            "t": now - t0, "state": state.name, "tis": now - state_entered,
            "loop_ms": (time.monotonic() - tick_start) * 1000.0,
            "cx": cx, "lw": line_width, "err": err, "corr": corr,
            "L": l_cmd, "R": r_cmd, "latched": turn_direction,
            "votes": "%d/%d/%d" % (green_votes["left"], green_votes["right"],
                                   green_votes["uturn"]),
            "decision": decision, "green": gdbg,
        }

    try:
        while not stop_flag[0]:
            tick_start = time.monotonic()
            img, _seq = camera_thread.latest()
            if img is None:
                time.sleep(0.03)
                supervisor.pet()   # don't let the watchdog trip during startup
                continue
            frame = cv2.resize(img, (320, 240), interpolation=cv2.INTER_AREA)
            now = time.monotonic()
            # While pivoting the line is *supposed* to sweep across the
            # image, so hold the tracker reset and use the untracked
            # (largest-blob) detector, exactly as before. It re-acquires on
            # the first REACQUIRE tick and gates from there.
            vision = []
            if state is State.TURN or not USE_LINE_TRACKER:
                tracker.reset()
                # consensus off in TURN: the exit check needs the plain
                # detector while the line sweeps across the image
                cx, cy, line_width = detect_line_gaps(
                    frame, debug=vision, consensus=state is not State.TURN)
            else:
                cx, cy, line_width = detect_line_gaps(frame, tracker, now,
                                                      vision)
            time_in_state = now - state_entered
            l_cmd = r_cmd = 0.0
            err = 0.0
            corr = 0.0
            latched_log = ""
            gdbg = ""                  # marker decision this tick (trace)
            decision = ""              # what the controller did and why
            green_seen = False         # any green in the marker ROI (recorder)
            # Pet watchdog early so our own work can't trip us mid-tick.
            supervisor.pet()

            # Vision obstacle detection (fallback -- no ultrasonic wired).
            # Only trips when line is also lost, so a normal line in the
            # bottom-center doesn't look like an obstacle to us.
            if cx is None:
                line_lost_frames += 1
            else:
                line_lost_frames = 0
            if (line_lost_frames >= OBSTACLE_LOST_FRAMES
                    and vision_obstacle(frame) and supervisor.ok()):
                supervisor.trip(f"vision obstacle (line lost {line_lost_frames}f)")
                motors.stop()
                log_state_change(State.STOP_LINE, extra="obstacle")
                state = State.STOP_LINE
                state_entered = now
                recorder.tick(now - t0, frame, cx, cy, state.name,
                              0.0, 0.0, turn_direction, vision,
                              info=info_now())
                continue
            # Clear vision-obstacle trip once we've seen clear floor for a
            # while (lets a human lift the obstacle and the robot resumes).
            if supervisor.reason().startswith("vision obstacle"):
                if cx is not None and not vision_obstacle(frame):
                    obstacle_clear_frames += 1
                    if obstacle_clear_frames >= OBSTACLE_CLEAR_FRAMES:
                        supervisor.clear()
                        obstacle_clear_frames = 0
                        pid.reset()
                        history.clear()
                        state = State.FOLLOW_LINE
                        state_entered = now
                        log_state_change(state, extra="obstacle_cleared")
                else:
                    obstacle_clear_frames = 0

            # Stop-line: evaluated only in nav states. During TURN, colored
            # surfaces sweep through the FOV and would trigger spuriously.
            if state in (State.FOLLOW_LINE, State.APPROACH, State.REACQUIRE):
                if detect_stop_line(frame):
                    stop_debounce += 1
                    if stop_debounce >= STOP_DEBOUNCE_FRAMES:
                        motors.stop()
                        state = State.STOP_LINE
                        state_entered = now
                        log_state_change(state, extra="end_of_field")
                        recorder.tick(now - t0, frame, cx, cy, state.name,
                                      0.0, 0.0, turn_direction, vision,
                              info=info_now())
                        continue
                else:
                    stop_debounce = 0

            if state is State.STOP_LINE:
                # Permanent stop (end-of-field) OR obstacle stop.
                # Only operator intervention leaves this state, unless the
                # obstacle clears (handled above).
                motors.stop()
                l_cmd = r_cmd = 0.0
                loop_ms = (time.monotonic() - tick_start) * 1000.0
                csv.write(f"{time.monotonic():.3f},{state.name},"
                          f"{cx if cx is not None else ''},"
                          f",0.00,0.0000,0.000,0.000,,inf,{loop_ms:.2f},,"
                          f"{now-t0:.3f},{line_width},,obstacle\n")
                recorder.tick(now - t0, frame, cx, cy, state.name,
                              0.0, 0.0, turn_direction, vision,
                              info=info_now())
                next_tick += period
                delay = next_tick - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
                else:
                    next_tick = time.monotonic()
                continue

            if state is State.FOLLOW_LINE:
                committed = None
                if now - last_turn_time > POST_TURN_COOLDOWN:
                    greens = detect_green_sides(frame)
                    why = []
                    valid = validated_markers(frame, greens, cx,
                                              line_width, 320, why)
                    direction = classify_markers(valid, 320)
                    green_seen = bool(greens)
                    if greens:
                        gdbg = (f"dir={direction} " + " ".join(why)
                                + " votes=%d/%d/%d" % (green_votes["left"],
                                   green_votes["right"], green_votes["uturn"]))
                    if direction is not None:
                        green_votes[direction] += 1
                        green_was_visible = True
                        decision = f"marker vote {direction}"
                    elif green_was_visible:
                        # Green was visible, now gone -- marker passed us.
                        winner = max(green_votes, key=green_votes.get)
                        if green_votes[winner] >= MIN_VOTES_TO_TURN:
                            committed = winner
                            vcount = green_votes[winner]
                            decision = f"marker passed: turn {winner}"
                            green_votes = {"left": 0, "right": 0, "uturn": 0}
                            green_was_visible = False
                        else:
                            # Not enough votes -- probably a false flash
                            decision = "marker passed: too few votes, ignored"
                            log_event(f"{now-t0:8.3f}  green  ignored "
                                      f"votes l/r/u={green_votes['left']}/"
                                      f"{green_votes['right']}/"
                                      f"{green_votes['uturn']} "
                                      f"(need {MIN_VOTES_TO_TURN})")
                            green_votes = {"left": 0, "right": 0, "uturn": 0}
                            green_was_visible = False
                else:
                    green_votes = {"left": 0, "right": 0, "uturn": 0}
                    green_was_visible = False

                if committed is not None:
                    turn_direction = committed
                    pid.reset()
                    history.clear()   # keep the maxlen=5 deque (was `= []`,
                                      # which made the MA unbounded post-turn)
                    state = State.APPROACH
                    state_entered = now
                    log_state_change(state, extra=f"dir={turn_direction} votes={vcount}")
                    recorder.tick(now - t0, frame, cx, cy, state.name,
                                  l_cmd, r_cmd, turn_direction, vision,
                              info=info_now())
                    continue

                # Regular line-following (gap handling preserved).
                if cx is None:
                    if line_run > 0:
                        log_event(f"{now-t0:8.3f}  gap  line lost after "
                                  f"{line_run} ticks: " + (
                                      f"momentum corr={last_corr:+.3f}"
                                      if momentum_ok else "coast straight"))
                    line_run = 0
                    age = now - last_corr_time
                    if momentum_ok and age < GAP_MOMENTUM_SECONDS:
                        decay = 1.0 - (age / GAP_MOMENTUM_SECONDS)
                        corr = last_corr * decay
                        decision = decision or f"gap: momentum x{decay:.2f}"
                    else:
                        corr = 0.0
                        decision = decision or "gap: coast straight"
                    gap_base = BASE_SPEED * GAP_SPEED_FACTOR
                    l_cmd = max(-MAX_SPEED, min(MAX_SPEED, gap_base + corr))
                    r_cmd = max(-MAX_SPEED, min(MAX_SPEED, gap_base - corr))
                else:
                    err = cx - FRAME_CENTER
                    history.append(err)
                    corr = pid.update(sum(history) / len(history), now)
                    line_run += 1
                    momentum_ok = line_run >= MOMENTUM_MIN_TRACK_TICKS
                    decision = decision or "follow: PD on line"
                    last_corr = corr
                    last_corr_time = now
                    l_cmd = max(-MAX_SPEED, min(MAX_SPEED, BASE_SPEED + corr))
                    r_cmd = max(-MAX_SPEED, min(MAX_SPEED, BASE_SPEED - corr))

            elif state is State.APPROACH:
                # Continue line-following at reduced speed. Exit on time
                # OR when a wide T contour (line_width > 40% of frame) shows
                # we're at the junction.
                if cx is not None:
                    err = cx - FRAME_CENTER
                    history.append(err)
                    corr = pid.update(sum(history) / len(history), now)
                    corr = max(-APPROACH_MAX_CORR, min(APPROACH_MAX_CORR, corr))
                    decision = "approach: PD capped"
                    l_cmd = max(-MAX_SPEED, min(MAX_SPEED, APPROACH_SPEED + corr))
                    r_cmd = max(-MAX_SPEED, min(MAX_SPEED, APPROACH_SPEED - corr))
                else:
                    l_cmd = r_cmd = APPROACH_SPEED

                at_junction = (line_width > 320 * T_JUNCTION_WIDTH_FRAC)
                if time_in_state > APPROACH_MAX_SECONDS or at_junction:
                    turn_exit_hold = 0
                    state = State.TURN
                    state_entered = now
                    log_state_change(state, extra=f"dir={turn_direction}")

            elif state is State.TURN:
                # Closed-loop pivot. Monitor cx until line comes centered.
                if turn_direction == 'left':
                    l_cmd = -TURN_SPEED * 0.9
                    r_cmd = TURN_SPEED
                elif turn_direction == 'right':
                    l_cmd = TURN_SPEED
                    r_cmd = -TURN_SPEED * 0.9
                else:   # uturn - symmetric pivot, more torque
                    l_cmd = TURN_SPEED
                    r_cmd = -TURN_SPEED

                # Exit evaluation -- minimum rotation gate prevents frame-1
                # false exit (old line still centered before chassis rotates).
                min_rot = (TURN_MIN_SECONDS_UTURN
                           if turn_direction == 'uturn'
                           else TURN_MIN_SECONDS_90)
                can_check_exit = time_in_state >= min_rot

                if (can_check_exit and cx is not None
                        and abs(cx - FRAME_CENTER) < TURN_EXIT_CX_TOL
                        and turn_exit_line_ok(vision, 320)):
                    turn_exit_hold += 1
                    if turn_exit_hold >= TURN_EXIT_HOLD_FRAMES:
                        l_cmd = r_cmd = 0.0
                        motors.stop()
                        reacquire_hold = 0
                        pid.reset()
                        history.clear()
                        state = State.REACQUIRE
                        state_entered = now
                        log_state_change(state)
                else:
                    turn_exit_hold = 0

                max_rot = (TURN_MAX_SECONDS_UTURN
                           if turn_direction == 'uturn'
                           else TURN_MAX_SECONDS_90)
                if time_in_state > max_rot:
                    # Timed out -- sensor exit never fired. Stop pivot now
                    # so we don't over-rotate past the branch; REACQUIRE
                    # will take over and straighten us on whatever line is
                    # in front.
                    motors.stop()
                    reacquire_hold = 0
                    pid.reset()
                    history.clear()
                    state = State.REACQUIRE
                    state_entered = now
                    log_state_change(state, extra="timeout")

            elif state is State.REACQUIRE:
                # Verify stable line detection for N frames before returning
                # to FOLLOW_LINE. During verification, gentle forward motion
                # with proportional nudge only (no D term kick).
                if cx is not None:
                    reacquire_hold += 1
                    err = cx - FRAME_CENTER
                    corr = 0.5 * pid.kp * err   # half-strength P only
                    nudge = BASE_SPEED * 0.6
                    l_cmd = max(-MAX_SPEED, min(MAX_SPEED, nudge + corr))
                    r_cmd = max(-MAX_SPEED, min(MAX_SPEED, nudge - corr))
                    if reacquire_hold >= REACQUIRE_HOLD_FRAMES:
                        last_turn_time = now
                        turn_direction = None
                        pid.reset()
                        history.clear()
                        state = State.FOLLOW_LINE
                        state_entered = now
                        log_state_change(state)
                else:
                    reacquire_hold = 0
                    l_cmd = r_cmd = BASE_SPEED * 0.5

                if time_in_state > REACQUIRE_MAX_SECONDS:
                    # Didn't find the line -- fall back to normal follow
                    # and let gap-coast handle it.
                    last_turn_time = now
                    turn_direction = None
                    pid.reset()
                    history.clear()
                    state = State.FOLLOW_LINE
                    state_entered = now
                    log_state_change(state, extra="reacquire_timeout")

            latched_log = turn_direction or ""
            motors.set(l_cmd, r_cmd)
            loop_ms = (time.monotonic() - tick_start) * 1000.0
            csv.write(f"{time.monotonic():.3f},{state.name},"
                      f"{cx if cx is not None else ''},"
                      f",{err:.2f},{corr:.4f},{l_cmd:.3f},{r_cmd:.3f},"
                      f"{latched_log},inf,{loop_ms:.2f},{gdbg},"
                      f"{now-t0:.3f},{line_width},"
                      f"{green_votes['left']}/{green_votes['right']}/"
                      f"{green_votes['uturn']},{decision}\n")

            # Periodic + event-triggered frames; I/O happens off this thread.
            recorder.tick(now - t0, frame, cx, cy, state.name,
                          l_cmd, r_cmd, turn_direction, vision,
                          green=green_seen, info=info_now())

            next_tick += period
            delay = next_tick - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                next_tick = time.monotonic()
    finally:
        motors.stop()
        raw_robot.stop()
        events.write(f"{time.monotonic()-t0:8.3f}  stop  reason=operator\n")
        events.write(f"{time.monotonic()-t0:8.3f}  tracker  "
                     f"gated_out={tracker.gated_out} "
                     f"expired={tracker.expired}\n")
        recorder.stop()          # after motors are off: flush queued frames
        events.close()
        csv.flush()
        csv.close()
        supervisor.stop()
        camera_thread.stop()


if __name__ == "__main__":
    main()
