"""Offline regression checks. Run with python -m unittest test_return_path."""

import math
import unittest
from unittest.mock import Mock, patch

from crazyflie_il.return_path import Pose, PoseStream, ReturnPath


class ReturnPathTests(unittest.TestCase):
    def test_follows_dogleg_at_nonzero_heading_and_changes_height(self):
        route = ReturnPath()
        start = (2.0, -1.0, 0.5)
        positions = [(2.0 + i / 20, -1.0, 0.5) for i in range(11)]
        positions += [(2.5, -1.0 + i / 20, 0.5 + i / 50) for i in range(1, 11)]
        for i, xyz in enumerate(positions):
            route.record(Pose(xyz, 90, i * 0.05))

        actual = list(positions[-1])
        clock = 1.0
        history = []
        def read_pose():
            return Pose(tuple(actual), 90, clock)

        def advance(vx, vy, vz, yaw_rate):
            # At yaw +90 degrees forward points along world +Y, left along -X.
            self.assertLessEqual(math.hypot(vx, vy, vz), 0.200001)
            self.assertEqual(yaw_rate, 0.0)
            for axis, speed in enumerate((-vy, vx, vz)):
                actual[axis] += 0.05 * speed
            history.append(tuple(actual))

        def tick(seconds):
            nonlocal clock
            clock += seconds

        motion = Mock()
        motion.start_linear_motion.side_effect = advance
        with patch("crazyflie_il.return_path.monotonic", lambda: clock), patch("crazyflie_il.return_path.sleep", tick):
            self.assertIn("Reached", route.retrace(motion, read_pose, lambda: False))
        self.assertLessEqual(math.dist(actual, start), 0.05)
        corner = (2.5, -1.0, 0.5)
        self.assertLess(min(math.dist(p, corner) for p in history), 0.09)
        self.assertTrue(all(x > 2.40 or y < -0.90 for x, y, z in history))

    def test_refuses_discontinuous_or_empty_outbound_history(self):
        motion = Mock()
        route = ReturnPath()
        with self.assertRaisesRegex(RuntimeError, "Missing start"):
            route.retrace(motion, Mock(), lambda: False)
        route.record(Pose((0, 0, 0.5), 0, 0))
        route.record(Pose((1, 0, 0.5), 0, 1))
        with self.assertRaisesRegex(RuntimeError, "Gap or jump"):
            route.retrace(motion, Mock(), lambda: False)
        motion.start_linear_motion.assert_not_called()

    def test_abort_and_waypoint_timeout(self):
        route = ReturnPath()
        route.record(Pose((0, 0, 0.5), 0, 0))
        end = Pose((0.12, 0, 0.5), 0, 0.1)
        route.record(end)
        motion = Mock()
        self.assertIn("cancelled", route.retrace(motion, lambda: end, lambda: True))
        motion.start_linear_motion.assert_not_called()
        with patch("crazyflie_il.return_path.monotonic", side_effect=[1, 1, 1, 6]):
            with self.assertRaisesRegex(RuntimeError, "timed out"):
                route.retrace(motion, lambda: end, lambda: False)

    def test_stale_and_nonfinite_pose(self):
        stream = PoseStream()
        with patch("crazyflie_il.return_path.monotonic", return_value=5):
            for pose in [None, Pose((0, 0, 0), 0, 4), Pose((0, 0, 0), math.nan, 5)]:
                stream.latest = pose
                with self.assertRaisesRegex(RuntimeError, "position and yaw"):
                    stream.read()


if __name__ == "__main__":
    unittest.main()
