import unittest

from opendbc.car import DT_CTRL
from opendbc.car.ford.lead import GAP_GAIN, MAX_AZIMUTH, MIN_RANGE, MIN_SPEED, RATE_GAIN, TIME_GAP, TTC_GAIN, update_lead


class Drive:
  """A truck whose ACC follows the lead by the same law as the controller, off by a constant, 0.15 s late."""
  def __init__(self, v_ego, gap=2, offset=0.0):
    self.v_ego, self.gap, self.offset = v_ego, gap, offset
    self.lead, self.ford_accel, self.sent = None, 0.0, []

  def run(self, seconds, accel, active=True, yaw_rate=0.0):
    for _ in range(round(seconds / DT_CTRL)):
      self.lead = update_lead(self.lead, active, accel, self.ford_accel, self.v_ego, yaw_rate, self.gap)
      if self.lead is None:
        continue
      self.sent.append(self.lead)
      lead = self.sent[max(0, len(self.sent) - 16)]
      follow = 6.0 + TIME_GAP[self.gap] * self.v_ego
      target = GAP_GAIN * min(lead.range / follow - 1.0, 1.0) + (RATE_GAIN + TTC_GAIN / max(lead.range, 5.0)) * lead.range_rate + self.offset
      self.ford_accel = self.ford_accel + (target - self.ford_accel) * DT_CTRL / 0.25 if active else 0.0
      self.v_ego = max(0.0, self.v_ego + (self.ford_accel if active else accel) * DT_CTRL)
    return self.ford_accel


class TestFordLead(unittest.TestCase):
  def test_birth_speed(self):
    self.assertIsNone(update_lead(None, False, 0.0, 0.0, MIN_SPEED, 0.0, 2))
    self.assertIsNotNone(update_lead(None, False, 0.0, 0.0, MIN_SPEED + 0.1, 0.0, 2))

  def test_tracks_request_at_every_gap(self):
    for gap in TIME_GAP:
      for offset in (-0.3, 0.0, 0.3):  # a car that answers differently needs no table of its own
        with self.subTest(gap=gap, offset=offset):
          drive = Drive(20.0, gap, offset)
          for accel in (0.0, -1.0, 0.5):
            self.assertAlmostEqual(accel, drive.run(5, accel), delta=0.25)

  def test_stop(self):
    drive = Drive(15.0)
    drive.run(20, -1.0)
    self.assertLess(drive.v_ego, 0.5)
    self.assertGreaterEqual(drive.lead.range, MIN_RANGE)

  def test_slow_engage_after_braking(self):
    # the lead stays where it was while the driver brakes, so engaging slowly starts with a short, mild pull
    drive = Drive(20.0)
    drive.run(5, -3.0, active=False)
    self.assertLess(drive.v_ego, MIN_SPEED)
    v_engage = drive.v_ego
    for _ in range(30):
      self.assertLess(abs(drive.run(0.1, 0.0)), 0.8)
    self.assertLess(drive.v_ego - v_engage, 0.4)

  def test_tight_turn(self):
    drive = Drive(9.0)
    drive.run(4, -1.0)
    drive.run(3, 0.0, yaw_rate=0.5)
    self.assertLessEqual(abs(drive.lead.azimuth), MAX_AZIMUTH)
    self.assertLess(abs(0.5 * 0.5 / drive.v_ego * drive.lead.range), MAX_AZIMUTH + 0.02)  # pulled in, still on the path


if __name__ == "__main__":
  unittest.main()
