"""Replay a trial or preview live camera predictions. Hardware flight requires --fly."""

import argparse
import json
import math
from pathlib import Path
from threading import Event, Thread
from time import monotonic, sleep

import cv2
import numpy as np
import torch

from crazyflie_il.audit_demos import camera_loss
from crazyflie_il.dataloader import preprocess_frame
from crazyflie_il.policy import load_policy
from crazyflie_il.return_path import PoseStream, ReturnPath

RATE_HZ = 20
MAX_SAMPLE_AGE = 0.5
GOAL_REACHED = "Reached the goal distance"
DEFAULT_CHECKPOINT = Path(__file__).resolve().parents[1] / "checkpoints/combined74/bc_all74/final.pt"


@torch.inference_mode()
def predict(model, stats, raw_bgr):
    if raw_bgr.shape != (480, 640, 3):
        raise ValueError(f"Expected raw 640x480 receiver video, got {raw_bgr.shape}")
    image = preprocess_frame(raw_bgr, stats["crop_top"], tuple(stats["image_size"]))
    logits = model(image)
    if not torch.isfinite(logits).all():
        raise ValueError("Non-finite policy output")
    return stats["action_set"][logits.argmax(1).item()]


def replay(model, stats, trial):
    metadata = json.loads((trial / "metadata.json").read_text())
    log = json.loads((trial / "data_log.json").read_text())
    crop = metadata["crop_top"]
    if not log or not 0 <= crop <= stats["crop_top"] < 480:
        raise ValueError("Replay needs a nonempty trial with a compatible recorded crop.")
    raw = np.zeros((480, 640, 3), dtype=np.uint8)
    correct = 0
    start = monotonic()
    for entry in log:
        frame = cv2.imread(str(trial / entry["image_path"]))
        if frame is None or frame.shape != raw[crop:].shape:
            raise ValueError(f"Missing or incorrectly sized frame {entry['image_path']}")
        # The removed rows will be discarded again by the live preprocessing path.
        raw[crop:] = frame
        action = predict(model, stats, raw)
        correct += int(np.allclose(action, entry["action"], atol=0.0005, rtol=0))
    elapsed = monotonic() - start
    print(f"{trial.name}: matched {correct}/{len(log)} recorded commands (including idle); "
          f"{1000 * elapsed / len(log):.1f} ms/frame including JPEG read and preprocessing")


class CameraPredictions:
    """Keep camera reads and inference off the control thread so it can always check timeouts."""

    def __init__(self, camera, model, stats):
        self.camera = camera
        self.model = model
        self.stats = stats
        self.latest = None
        self.previous_image = None
        self.holding = False
        self.error = None
        self.ready = Event()
        self.stop = Event()
        self.worker = Thread(target=self._run, daemon=True)

    def _observe(self, frame, started):
        if frame is None or frame.shape != (480, 640, 3):
            self.latest = None
            return
        image = frame[self.stats["crop_top"]:]
        lost, _ = camera_loss(image)
        if lost or np.array_equal(image, self.previous_image):
            self.latest = None
            return
        self.previous_image = image.copy()
        self.latest = (started, predict(self.model, self.stats, frame))
        self.ready.set()

    def _run(self):
        cap = None
        try:
            cap = cv2.VideoCapture(self.camera)
            if not cap.isOpened():
                raise RuntimeError(f"Could not open camera {self.camera}")
            while not self.stop.is_set():
                start = monotonic()
                try:
                    ok, frame = cap.read()
                except cv2.error:
                    ok, frame = False, None
                # Check the native size before accepting this device as a receiver.
                if ok and frame is not None and not self.ready.is_set() and frame.shape != (480, 640, 3):
                    raise RuntimeError("Select the 640x480 receiver camera in the collection console")
                self._observe(frame if ok else None, start)
                self.stop.wait(max(0, 1 / RATE_HZ - (monotonic() - start)))
        except Exception as exc:
            self.error = exc
        finally:
            self.ready.set()
            if cap is not None:
                cap.release()

    def action(self, *, preflight=False):
        if self.error is not None:
            raise RuntimeError("Camera prediction failed") from self.error
        sample = self.latest
        unavailable = sample is None or monotonic() - sample[0] >= MAX_SAMPLE_AGE
        if unavailable and preflight:
            raise RuntimeError("A fresh receiver picture is required before takeoff")
        if unavailable != self.holding:
            print("Video unavailable. Requesting hover." if unavailable else "Video restored. Resuming predictions.")
            self.holding = unavailable
        if unavailable:
            return [0., 0., 0., 0.]
        return sample[1]


def follow_course(motion, predictions, position, goal, seconds):
    origin = position()
    deadline = monotonic() + seconds
    while monotonic() < deadline:
        start = monotonic()
        if position() - origin >= goal:
            return GOAL_REACHED
        motion.start_linear_motion(*predictions.action())
        sleep(max(0, 1 / RATE_HZ - (monotonic() - start)))
    return "Reached the flight time limit"


def fly(predictions, channel, goal, seconds, return_home=False):
    import cflib.crtp
    from cflib.crazyflie import Crazyflie
    from cflib.crazyflie.log import LogConfig
    from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
    from crazyflie_il.flight_motion import FlightMotionCommander
    from crazyflie_il.keyboard_control_IL import set_PID_controller, TAKEOFF_HEIGHT, VELOCITY

    poses = PoseStream()
    route = ReturnPath() if return_home else None

    def check_inputs():
        # Raising here interrupts FlightMotionCommander's cancellable climb.
        poses.read()
        predictions.action()
        return False

    def outbound_x():
        pose = poses.read()
        if route is not None:
            route.record(pose)
        return pose.xyz[0]

    cflib.crtp.init_drivers()
    with SyncCrazyflie(f"radio://0/{channel}/2M", cf=Crazyflie(rw_cache="./cache")) as scf:
        set_PID_controller(scf)
        log = LogConfig(name="Goal position", period_in_ms=50)
        for variable in ("stateEstimate.x", "stateEstimate.y", "stateEstimate.z", "stabilizer.yaw"):
            log.add_variable(variable, "float")
        scf.cf.log.add_config(log)
        log.data_received_cb.add_callback(poses.update)
        log.start()
        try:
            input(f"Goal {goal:.2f} m, time limit {seconds:g} s. Enter to take off; Ctrl-C to cancel or land: ")
            poses.read()
            predictions.action(preflight=True)
            motion = FlightMotionCommander(scf)
            try:
                scf.cf.platform.send_arming_request(True)
                sleep(1)
                poses.read()
                predictions.action(preflight=True)
                motion.take_off(TAKEOFF_HEIGHT, velocity=VELOCITY, cancelled=check_inputs)
                # Match the three-second hover while watching camera and telemetry.
                for _ in range(3 * RATE_HZ):
                    check_inputs()
                    sleep(1 / RATE_HZ)
                result = follow_course(motion, predictions, outbound_x, goal, seconds)
                print(result)
                if result == GOAL_REACHED and route is not None:
                    print("Retracing to the start hover. Ctrl-C to land here.")
                    print(route.retrace(motion, poses.read, lambda: False))
            finally:
                try:
                    motion.land()
                finally:
                    scf.cf.platform.send_arming_request(False)
        finally:
            log.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT,
                        help="Policy weights, defaults to the compact classifier fitted on all 74 flights")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--trial", type=Path, help="Replay a saved trial without hardware")
    source.add_argument("--camera", type=int, help="Receiver index; defaults to prediction-only operation")
    parser.add_argument("--fly", action="store_true")
    parser.add_argument("--return-home", action="store_true", help="Retrace and land at the start after reaching the goal")
    parser.add_argument("--group", type=int, help="Drone radio channel for flight")
    parser.add_argument("--goal-distance", type=float, help="Forward metres from the start hover; defaults to the goal distance saved in the checkpoint")
    parser.add_argument("--max-seconds", type=float, default=30, help="Maximum policy control time after the hover")
    args = parser.parse_args()
    if args.return_home and not args.fly:
        parser.error("--return-home requires --fly")
    if args.fly and (args.camera is None or args.group is None or not 0 <= args.group <= 125):
        parser.error("--fly requires --camera and a --group radio channel from 0 to 125")
    if not 0 < args.max_seconds < math.inf:
        parser.error("--max-seconds must be positive and finite")
    if not args.checkpoint.is_file():
        parser.error(f"Missing weights at {args.checkpoint}. Supply --checkpoint with a local .pt file.")
    print(f"Using {args.checkpoint}")
    model, saved = load_policy(args.checkpoint)
    stats = saved["stats"]
    if args.trial is not None:
        replay(model, stats, args.trial)
        return
    goal = saved["goal_distance_m"] if args.goal_distance is None else args.goal_distance
    if args.fly and not 0 < goal < math.inf:
        parser.error("Set --goal-distance to the measured forward distance to the goal in metres")
    predictions = CameraPredictions(args.camera, model, stats)
    predictions.worker.start()
    try:
        if not predictions.ready.wait(10):
            raise RuntimeError("Timed out waiting for the first receiver frame")
        predictions.action(preflight=True)
        if args.fly:
            fly(predictions, args.group, goal, args.max_seconds, args.return_home)
        else:
            print("Ground preview. Commands are printed as [vx, vy, vz, yaw_rate]. Ctrl-C to finish.")
            deadline = monotonic() + args.max_seconds
            while monotonic() < deadline:
                print(predictions.action(), flush=True)
                sleep(0.2)
    except KeyboardInterrupt:
        print("Stopped by operator")
    finally:
        predictions.stop.set()
        predictions.worker.join(timeout=1)


if __name__ == "__main__":
    main()
