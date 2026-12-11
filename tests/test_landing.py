"""Exercise the collection landing controls without opening a camera or radio."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from crazyflie_il.collection_ui import Connection, Console
from crazyflie_il.flight_motion import FlightMotionCommander
from crazyflie_il.keyboard_control_IL import ImitationLearningDataCollector, KeyboardDroneWithLogging, collection_loop
from crazyflie_il.return_path import Pose


class FlightControlsTests(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(TemporaryDirectory())
        self.enterContext(patch("crazyflie_il.keyboard_control_IL.ARM_SETTLE_SECONDS", 0))
        self.enterContext(patch("crazyflie_il.keyboard_control_IL.HOVER_SETTLE_SECONDS", 0))
        camera = self.enterContext(patch("cv2.VideoCapture")).return_value
        camera.read.return_value = True, np.zeros((480, 640, 3), np.uint8)
        self.rec = ImitationLearningDataCollector(tmp, 1)
        self.addCleanup(self.rec.cleanup)
        self.mc = Mock(_thread=None)
        self.cf = Mock()
        self.calls = []
        self.flying, self.landing = Event(), Event()

        def take_off(*args, **kwargs):
            self.mc._thread = Mock()

        def land():
            self.calls.append("descend")
            self.landing.set()

        self.mc.take_off.side_effect = take_off
        self.mc.start_linear_motion.side_effect = lambda *args: self.flying.set()
        self.mc.land.side_effect = land
        self.mc.stop.side_effect = lambda: self.calls.append("stop")
        self.cf.platform.send_arming_request.side_effect = lambda armed: self.calls.append("arm" if armed else "disarm")
        self.cf.commander.send_stop_setpoint.side_effect = lambda: self.calls.append("cut")
        self.poses = Mock()
        self.poses.read.side_effect = lambda: Pose((0, 0, .5), 0, monotonic())
        self.saved = []

        def save(demo):
            demo.save()
            self.saved.append(demo)
            self.calls.append("saved")

        self.pilot = KeyboardDroneWithLogging(self.mc, self.cf, self.rec, self.poses,
                                              auto_record=False, on_demo=save)
        self.conn = Connection(Path(tmp), 1, 0, 0, save)
        self.conn.controller = self.pilot
        self.conn.recorder = self.rec
        self.ui = Console.__new__(Console)
        self.ui.conn, self.ui.root = self.conn, Mock()
        self.ui.held, self.ui.pending_releases = set(), {}
        self.pool = self.enterContext(ThreadPoolExecutor(max_workers=2))
        self.addCleanup(self.conn.close)

    def launch(self):
        self.pilot.press("u")
        self.task = self.pool.submit(self.pilot.run, self.conn)

    def test_land_during_arming_skips_climb(self):
        self.cf.platform.send_arming_request.side_effect = lambda armed: self.ui.action("l") if armed else None
        self.launch()
        self.task.result(2)
        self.mc.take_off.assert_not_called()
        self.mc.land.assert_not_called()
        self.assertFalse(self.pilot.armed)

    def test_stalled_camera_read_cannot_enable_takeoff_or_log_a_frame(self):
        self.rec.preview = True
        self.rec.start_session()
        self.rec.last_capture_time = 0
        frame = self.rec.cap.read.return_value[1]
        with patch("time.monotonic") as clock:
            clock.return_value = 10
            self.rec.latest_frame = (10, frame)
            self.assertTrue(self.ui.ready_to_fly())
            def stalled_read():
                clock.return_value = 12
                return True, frame
            self.rec.cap.read.side_effect = stalled_read
            self.assertFalse(self.rec.try_capture_timestep())
            self.ui.action("u")
            self.assertFalse(self.pilot.takeoff_requested.is_set())
            self.assertEqual(self.rec.frame_count, 0)
            self.rec.last_capture_time = 0
            self.rec.cap.read.side_effect = None
            self.assertTrue(self.rec.try_capture_timestep())
            self.assertTrue(self.ui.ready_to_fly())

    def test_unexpected_receiver_format_disables_takeoff(self):
        self.rec.preview = True
        self.rec.try_capture_timestep()
        self.assertTrue(self.ui.ready_to_fly())
        self.rec.last_capture_time = 0
        self.rec.cap.read.return_value = True, np.zeros((240, 320, 3), np.uint8)
        collection_loop(self.rec)
        self.assertIn("receiver frame", self.rec.capture_error)
        self.assertFalse(self.ui.ready_to_fly())
        self.ui.action("u")
        self.assertFalse(self.pilot.takeoff_requested.is_set())

    def test_land_while_jpeg_is_writing(self):
        self.pilot.record_wanted.set()
        self.launch()
        self.assertTrue(self.flying.wait(2))
        self.rec.last_capture_time = 0
        writing, release = Event(), Event()

        def slow_write(*args):
            writing.set()
            return release.wait(3)

        with patch("cv2.imwrite", side_effect=slow_write):
            capture = self.pool.submit(self.rec.try_capture_timestep)
            try:
                self.assertTrue(writing.wait(2))
                self.pilot.record_wanted.clear()
                deadline = monotonic() + 1
                while self.rec.collecting and monotonic() < deadline:
                    self.pilot.land_requested.wait(.01)
                self.assertFalse(self.rec.collecting)
                self.ui.key_down(SimpleNamespace(keysym="L"))
                self.ui.action("l")
                self.assertTrue(self.landing.wait(1), "Landing waited for the JPEG write")
            finally:
                release.set()
            self.assertTrue(capture.result(2))
        self.task.result(2)
        self.assertEqual(self.calls, ["arm", "stop", "descend", "disarm", "saved"])
        self.assertEqual(len(self.saved[0].entries), 1)

    def test_land_overrides_return(self):
        backward = Event()
        def motion(vx, vy, vz, yaw):
            self.flying.set()
            if vx < 0:
                backward.set()
        self.mc.start_linear_motion.side_effect = motion
        self.launch()
        self.assertTrue(self.flying.wait(2))
        self.poses.read.side_effect = lambda: Pose((.15, 0, .5), 0, monotonic())
        self.ui.action("r")
        self.assertTrue(backward.wait(1))
        self.ui.action("l")
        self.task.result(2)
        self.mc.land.assert_called_once()
        self.assertEqual(self.calls[-3:], ["stop", "descend", "disarm"])

    def test_window_close_lands(self):
        self.launch()
        self.assertTrue(self.flying.wait(2))
        self.ui.close()
        self.task.result(2)
        self.assertEqual(self.calls, ["arm", "stop", "descend", "disarm"])

    def test_disarm_error_preserves_the_completed_demo(self):
        self.pilot.record_wanted.set()
        self.launch()
        self.assertTrue(self.flying.wait(2))
        self.rec.last_capture_time = 0
        self.assertTrue(self.rec.try_capture_timestep())
        self.cf.platform.send_arming_request.side_effect = OSError("radio unavailable")
        self.ui.action("l")
        with self.assertRaisesRegex(OSError, "radio unavailable"):
            self.task.result(2)
        self.mc.land.assert_called_once()
        self.assertTrue((self.saved[0].directory / "metadata.json").is_file())
        self.assertNotEqual(self.pilot.phase, "Landed")

    def test_lost_heartbeat_lands(self):
        self.launch()
        self.assertTrue(self.flying.wait(2))
        self.conn.heartbeat -= 2
        with self.assertRaisesRegex(RuntimeError, "listener stopped"):
            self.task.result(2)
        self.assertEqual(self.calls[-3:], ["stop", "descend", "disarm"])

    def test_stale_video_during_settling_hover_lands(self):
        self.rec.preview = True
        self.rec.latest_frame = (monotonic(), None)
        def lose_feed(*args, **kwargs):
            self.mc._thread = Mock()
            self.rec.latest_frame = (monotonic() - 2, None)
        self.mc.take_off.side_effect = lose_feed
        self.launch()
        with self.assertRaisesRegex(RuntimeError, "Camera feed stopped"):
            self.task.result(2)
        self.assertEqual(self.calls[-3:], ["stop", "descend", "disarm"])
        self.mc.start_linear_motion.assert_not_called()

    def test_escape_cuts_motors(self):
        self.launch()
        self.assertTrue(self.flying.wait(2))
        self.ui.action("escape")
        self.task.result(2)
        self.assertIn("cut", self.calls)
        self.assertEqual(self.calls[0:2], ["arm", "disarm"])
        self.mc.land.assert_not_called()
        self.mc._thread.stop.assert_called_once()

    def test_escape_during_descent_disarms_before_descent_returns(self):
        release = Event()
        def descending():
            self.landing.set()
            release.wait(2)
        self.mc.land.side_effect = descending
        self.launch()
        self.assertTrue(self.flying.wait(2))
        self.ui.action("l")
        try:
            self.assertTrue(self.landing.wait(1))
            self.ui.action("escape")
            self.assertEqual(self.calls[-2:], ["disarm", "cut"])
        finally:
            release.set()
        self.task.result(2)


class MotionCommanderTests(unittest.TestCase):
    def test_interrupted_preflight_cleanup(self):
        cf = Mock()
        mc = FlightMotionCommander(cf)
        with patch.object(mc, "_reset_position_estimator", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                mc.take_off(.5)
        mc.land()
        cf.commander.send_hover_setpoint.assert_not_called()
        self.assertFalse(mc._is_flying)

    def test_land_during_estimator_reset_never_climbs(self):
        cf, cancel = Mock(), Event()
        mc = FlightMotionCommander(cf)
        with patch.object(mc, "_reset_position_estimator", side_effect=cancel.set):
            mc.take_off(.5, cancelled=cancel.is_set)
        mc.land()
        self.assertTrue(all(c.args[3] == 0 for c in cf.commander.send_hover_setpoint.call_args_list))
        cf.commander.send_stop_setpoint.assert_called_once()
        self.assertIsNone(mc._thread)

    def test_cancel_in_mid_climb_then_descend_in_place(self):
        cf, cancel = Mock(), Event()
        def observe(x, y, yaw, height):
            if height >= .025:
                cancel.set()
        cf.commander.send_hover_setpoint.side_effect = observe
        mc = FlightMotionCommander(cf)
        with patch.object(mc, "_reset_position_estimator"):
            try:
                mc.take_off(.5, cancelled=cancel.is_set)
            finally:
                mc.land()
        self.assertTrue(cancel.is_set())
        commands = [c.args for c in cf.commander.send_hover_setpoint.call_args_list]
        self.assertTrue(all(x == y == yaw == 0 for x, y, yaw, height in commands))
        heights = [c[3] for c in commands]
        self.assertLess(max(heights), .25)
        self.assertLess(heights[-1], max(heights) - .02)
        cf.commander.send_stop_setpoint.assert_called_once()
        cf.commander.send_notify_setpoint_stop.assert_called_once()


if __name__ == "__main__":
    unittest.main()
