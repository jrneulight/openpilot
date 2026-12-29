# ---- plain-English guide ----
# Synthetic radar lead for Ford TRON alpha longitudinal. The camera signs ACCDATA (0x186), so openpilot can't command
# an acceleration itself. It adds a made-up car to the front radar's detections instead, and moves it so that Ford's
# own ACC answers with the acceleration openpilot wants. This is a feed-forward (Ford's following law, solved for the
# lead's relative speed) plus a small integral trim on what Ford actually asks for.
# Same controller as the upstream draft (commaai/opendbc#4134's lean version).
# ---------------------------------
from typing import NamedTuple

import numpy as np

from opendbc.car import DT_CTRL, rate_limit

MIN_SPEED = 8.0  # m/s, the camera doesn't pick up a new radar-only target slower than this

# Ford's ACC is close to: accel = GAP_GAIN * gap_error + (RATE_GAIN + TTC_GAIN / range) * range_rate
TIME_GAP = {1: 0.8, 2: 1.2, 3: 1.6, 4: 2.1}  # following time by distance bars (s)
GAP_GAIN = 1.1  # acceleration per unit of relative gap error (m/s^2)
RATE_GAIN = 0.2  # acceleration per relative speed (1/s)
TTC_GAIN = 4.5  # extra acceleration per relative speed when close (m/s)

# The integral corrects for what the model above misses
KI = 0.7  # integral gain (1/s)
MAX_TRIM = 1.0  # clamp on the integral (m/s^2)

# clamps on the lead, inside the safety layer's limits
MIN_RANGE, MAX_RANGE = 3.0, 110.0  # distance (m)
MIN_RANGE_RATE, MAX_RANGE_RATE = -14.0, 4.5  # relative speed (m/s)
MAX_AZIMUTH = 0.32  # bearing (rad)

MAX_LEAD_ACCEL = 2.5  # rate limit on opening, the camera drops targets that jump (m/s^2)
MAX_LEAD_DECEL = 5.0  # rate limit on closing (m/s^2)
MAX_RANGE_STEP = 4.0 * DT_CTRL  # how fast a tight bend pulls the lead in (m per 100 Hz frame)


class Lead(NamedTuple):
  range: float  # distance ahead (m)
  range_rate: float  # relative speed, negative closing (m/s)
  azimuth: float  # bearing along the car's path (rad)
  trim: float  # integral correction (m/s^2)


# ---- plain-English guide ----
# One 100 Hz step. Inactive (cruise off, or the driver on the gas), the lead just stays at the driver's following gap
# so that it's ready to follow when openpilot engages.
# ---------------------------------
def update_lead(last: Lead | None, active: bool, accel: float, ford_accel: float, v_ego: float, yaw_rate: float, gap: int) -> Lead | None:
  follow_range = 6.0 + TIME_GAP[gap] * v_ego  # Ford's own following distance at this speed (m)
  if last is None:  # no lead yet: start one at the following distance, standing still relative to the car
    return Lead(follow_range, 0.0, 0.0, 0.0) if v_ego > MIN_SPEED else None

  # stay on the car's path: the bearing to a point on an arc is half of the heading change (1/m, m)
  half_curvature = 0.5 * yaw_rate / max(v_ego, 1.5)
  rng = last.range + last.range_rate * DT_CTRL
  rng = max(min(rng, MAX_AZIMUTH / max(abs(half_curvature), 1e-3)), rng - MAX_RANGE_STEP, MIN_RANGE)

  # solve Ford's following law for the relative speed that gives the wanted acceleration (m/s^2, m/s)
  accel = accel if active else 0.0
  gap_accel = GAP_GAIN * (rng / follow_range - 1.0)
  desired_rate = (accel + last.trim - gap_accel) / (RATE_GAIN + TTC_GAIN / rng)

  # clamp: don't reach the ends of the range in less than a second, or drive the lead backwards (m/s)
  min_rate = max(MIN_RANGE_RATE, -v_ego, MIN_RANGE - rng)
  # open slower at low speed (m/s), where Ford's ACC pulls away too hard
  max_rate = min(MAX_RANGE_RATE, 1.0 + 0.15 * v_ego, max(min(2.0 * follow_range, MAX_RANGE) - rng, 0.0))
  # Ford's ACC brakes harder the closer a stopped lead is, so stop the lead early to finish a stop (m/s, m/s^2)
  if active and v_ego < min(4.0, -2.5 * accel):
    max_rate = min_rate
  target_rate = float(np.clip(desired_rate, min_rate, max_rate))
  # integrate the error between the request and Ford's answer, or start over when inactive or clamped (m/s^2)
  trim = 0.0
  if active and target_rate == desired_rate:
    trim = float(np.clip(last.trim + KI * (accel - ford_accel) * DT_CTRL, -MAX_TRIM, MAX_TRIM))

  range_rate = rate_limit(target_rate, last.range_rate, -MAX_LEAD_DECEL * DT_CTRL, MAX_LEAD_ACCEL * DT_CTRL)
  if not active:
    range_rate = max(range_rate, 0.0)  # the safety mode only lets the lead close in when engaged
  return Lead(rng, range_rate, float(np.clip(half_curvature * rng, -MAX_AZIMUTH, MAX_AZIMUTH)), trim)
