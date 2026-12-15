"""Exercise the live runner with simulated receiver frames, radio and estimator."""
import unittest
from unittest.mock import Mock, call, patch

import numpy as np

from crazyflie_il import run_policy as runner
from crazyflie_il.return_path import Pose


class ReceiverTests(unittest.TestCase):
    def test_lost_and_repeated_pictures_cannot_refresh_deadline(self):
        camera = runner.CameraPredictions(0, None, {"crop_top": 110})
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        with patch.object(runner, "predict", return_value=[.2, 0., 0., 0.]) as predict:
            camera._observe(frame, 1.)
            self.assertFalse(camera.ready.is_set())
            frame[110:, :320] = (160, 80, 40)
            frame[110:, 320:] = (30, 180, 120)
            camera._observe(frame, 2.)
            self.assertTrue(camera.ready.is_set())
            frame[:110] = 255  # Changes to the discarded overlay are irrelevant.
            camera._observe(frame, 2.1)
            with patch.object(runner, "monotonic", return_value=2.2):
                self.assertEqual(camera.action(), [0.] * 4)
                with self.assertRaises(RuntimeError):
                    camera.action(preflight=True)
            camera._observe(np.zeros_like(frame), 2.45)
            with patch.object(runner, "monotonic", return_value=2.5):
                self.assertEqual(camera.action(), [0.] * 4)
                with self.assertRaisesRegex(RuntimeError, "fresh"):
                    camera.action(preflight=True)
            predict.assert_called_once()
            frame[150, 10] = 120
            camera._observe(frame, 2.6)
            with patch.object(runner, "monotonic", return_value=2.65):
                self.assertEqual(camera.action(preflight=True), [.2, 0., 0., 0.])

    def test_failed_read_and_stalled_camera_hover_then_resume(self):
        camera = runner.CameraPredictions(0, None, {"crop_top": 110})
        command = [.2, -.2, 0., 0.]
        camera.latest = (1., command)
        with patch.object(runner, "monotonic", return_value=1.51):
            self.assertEqual(camera.action(), [0.] * 4)
        frame = np.zeros((480, 640, 3), np.uint8)
        frame[110:, :320] = (160, 80, 40)
        with patch.object(runner, "predict", return_value=command), patch.object(runner.cv2, "VideoCapture") as cap:
            def read_again():
                if cap.return_value.read.call_count == 1:
                    return False, None
                self.assertIsNone(camera.latest)
                self.assertEqual(camera.action(), [0.] * 4)
                camera.stop.set()
                return True, frame

            cap.return_value.read.side_effect = read_again
            camera._run()
            self.assertIsNone(camera.error)
            self.assertEqual(camera.action(), command)

    def test_device_failure_releases_capture_and_wakes_waiter(self):
        camera = runner.CameraPredictions(0, None, {})
        with patch.object(runner.cv2, "VideoCapture") as capture:
            capture.return_value.isOpened.return_value = False
            camera._run()
            capture.return_value.release.assert_called_once()
        self.assertTrue(camera.ready.is_set())
        with self.assertRaisesRegex(RuntimeError, "prediction failed"):
            camera.action()


class FlightTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("builtins.input", return_value=""))
        self.enterContext(patch.object(runner, "sleep"))
        self.enterContext(patch("cflib.crtp.init_drivers"))
        self.enterContext(patch("cflib.crazyflie.Crazyflie"))
        self.enterContext(patch("crazyflie_il.keyboard_control_IL.set_PID_controller"))
        sync = self.enterContext(patch("cflib.crazyflie.syncCrazyflie.SyncCrazyflie"))
        self.scf = sync.return_value.__enter__.return_value
        self.log = self.enterContext(patch("cflib.crazyflie.log.LogConfig")).return_value
        self.motion = self.enterContext(patch("crazyflie_il.flight_motion.FlightMotionCommander")).return_value
        self.poses = self.enterContext(patch.object(runner, "PoseStream")).return_value
        self.poses.read.return_value = Pose((0, 0, .5), 0, 1)
        self.camera = Mock()
        self.camera.action.return_value = [.2, -.2, 0., 0.]
        self.events = Mock()
        self.events.attach_mock(self.scf.cf.platform.send_arming_request, "arm")
        self.events.attach_mock(self.motion.land, "land")
        self.events.attach_mock(self.log.stop, "end_log")

    def assert_landed(self):
        self.assertEqual(self.events.mock_calls, [call.arm(True), call.land(), call.arm(False), call.end_log()])

    def test_bad_preflight_never_arms(self):
        self.camera.action.side_effect = RuntimeError("frozen")
        with self.assertRaisesRegex(RuntimeError, "frozen"):
            runner.fly(self.camera, 1, 1., 30)
        self.assertEqual(self.events.mock_calls, [call.end_log()])

    def test_model_failure_on_climb_requests_descent(self):
        self.camera.action.side_effect = [[0.] * 4, [0.] * 4, RuntimeError("stale")]
        self.motion.take_off.side_effect = lambda *args, cancelled, **kwargs: cancelled()
        with self.assertRaisesRegex(RuntimeError, "stale"):
            runner.fly(self.camera, 1, 1., 30)
        self.motion.start_linear_motion.assert_not_called()
        self.assert_landed()

    def test_interruption_during_policy_requests_descent(self):
        self.motion.start_linear_motion.side_effect = KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            runner.fly(self.camera, 1, 1., 30)
        self.motion.start_linear_motion.assert_called_once_with(.2, -.2, 0., 0.)
        self.assert_landed()

    def test_goal_relative_to_hover_and_no_extra_command(self):
        current = iter([4., 4.2, 5.])
        rc = runner.follow_course(self.motion, self.camera, current.__next__, 1., 30)
        self.assertEqual(rc, runner.GOAL_REACHED)
        self.motion.start_linear_motion.assert_called_once_with(.2, -.2, 0., 0.)

    def test_missing_video_hovers_and_recovery_resumes_before_deadline(self):
        camera = runner.CameraPredictions(0, None, {})
        clock = [0.]
        camera.latest = (0., [.2, 0., 0., 0.])

        def advance(seconds):
            clock[0] += seconds
            if len(self.motion.start_linear_motion.call_args_list) == 1:
                camera.latest = None
            if clock[0] >= .65:
                camera.latest = (clock[0], [.2, -.2, 0., 0.])

        with patch.object(runner, "monotonic", lambda: clock[0]), patch.object(runner, "sleep", advance):
            result = runner.follow_course(self.motion, camera, lambda: 0., 3., .8)
        self.assertEqual(result, "Reached the flight time limit")
        commands = [v.args for v in self.motion.start_linear_motion.call_args_list]
        self.assertEqual(commands[0], (.2, 0., 0., 0.))
        self.assertTrue(all(cmd == (0., 0., 0., 0.) for cmd in commands[1:13]))
        self.assertEqual(commands[-1], (.2, -.2, 0., 0.))
        self.assertLess(clock[0], .86)

    def test_pose_failure_during_policy_lands(self):
        self.motion.start_linear_motion.side_effect = lambda *args: setattr(
            self.poses.read, "side_effect", RuntimeError("stale pose"))
        with self.assertRaisesRegex(RuntimeError, "stale pose"):
            runner.fly(self.camera, 1, 1., 30)
        self.assert_landed()

    def test_timeout_lands_without_return(self):
        with patch.object(runner, "monotonic", side_effect=[0., 31.]), patch.object(runner, "ReturnPath") as path:
            runner.fly(self.camera, 1, 1., 30, return_home=True)
            path.return_value.retrace.assert_not_called()
        self.motion.start_linear_motion.assert_not_called()
        self.assert_landed()
