"""
Keyboard-controlled Crazyflie drone with data logging for imitation learning.
Captures: camera images, drone state estimates, and actions at each timestep.
Created for MAE345

Adapted from F2024-dev for the F2026 Crazyflie 2.1 Brushless + Skydroid 5.8G camera:
  - the drone is ARMED before takeoff (cf.platform.send_arming_request) -- without it
    the brushless motors silently never spin -- and disarmed after landing
  - PID controller + Kalman reset + wait-for-estimator before flying, as in the F2026 labs
  - recording starts automatically after the 3 s post-takeoff hover and stops when you
    land or start the return; 'l' saves, 'n' discards, 'r' retraces and saves
  - 'esc' = emergency stop (disarm + cut motors)
  - group / camera / crop / rate can be set on the command line (run with --help)

Run from a terminal (not Jupyter), with the mae345 env active:
    python -m crazyflie_il.keyboard_control_IL --group <radio channel> --camera <index>
"""

import argparse
import logging
import time
import cv2
import numpy as np
import json
import shutil
from datetime import datetime
from pathlib import Path
from threading import Event, Lock, Thread
from contextlib import contextmanager
from dataclasses import dataclass

from crazyflie_il.return_path import PoseStream, ReturnPath

import cflib.crtp
from cflib.crazyflie import Crazyflie
from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
from cflib.crazyflie.log import LogConfig
from collections import deque
from crazyflie_il.flight_motion import FlightMotionCommander

# Configuration (defaults -- each can be overridden on the command line, see parse_args)
# Values below are from the course camera setup.
group_number = 1  # Your drone's radio channel (--group)
CROP_SIZE = 80  # Rows cropped off the top of each frame (receiver overlay) (--crop)
camera_index = 0  # Skydroid receiver's index (--camera). macOS can renumber cameras when
                  # devices are plugged/unplugged -- the startup check below catches that.
RECEIVER_FRAME_SIZE = (640, 480)  # (width, height) the Skydroid receiver delivers
MAX_FRAME_AGE = 1.0  # seconds since the receiver read began
CONTROL_RATE_HZ = 20  # Adjust if needed
VELOCITY = 0.2
TAKEOFF_HEIGHT = 0.5
ARM_SETTLE_SECONDS = 1.0
HOVER_SETTLE_SECONDS = 3.0
NUM_TRIALS = 99  # Highest trial number accepted (folders are trial_01 ... trial_99)
DATA_DIR = Path('data/recordings')
URI = None  # Set in main() from group_number

# Only output errors from the logging framework
logging.basicConfig(level=logging.ERROR)


@dataclass
class RecordedDemo:
    directory: Path
    entries: list
    metadata: dict

    def save(self):
        # Publish metadata last so a half-written trial never appears as saved.
        for name, contents in [('data_log', self.entries), ('metadata', self.metadata)]:
            tmp = self.directory / f'{name}.tmp'
            with tmp.open('w') as f:
                json.dump(contents, f, indent=2)
            tmp.replace(self.directory / f'{name}.json')


class ImitationLearningDataCollector:
    """Collects state/action pairs with camera images for imitation learning."""

    def __init__(self, output_dir=DATA_DIR, trial_number=None, *, camera=None, crop=None, preview=False):
        self.camera_index = camera_index if camera is None else camera
        self.crop = CROP_SIZE if crop is None else crop
        self.preview = preview
        self.latest_frame = None
        self.capture_error = None
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.session_dir = None
        self.saved_dir = None  # set once a demo is saved, for the analysis after landing
        self.data_log = []
        self.frame_count = 0
        self.start_time = None
        self.trial_number = trial_number

        # Current state and action - these get updated asynchronously
        self.current_state = {
            'x': 0.0, 'y': 0.0, 'z': 0.0,
            'vx': 0.0, 'vy': 0.0, 'vz': 0.0,
            'roll': 0.0, 'pitch': 0.0, 'yaw': 0.0
        }
        self.current_action = [0.0, 0.0, 0.0, 0.0]  # [vx, vy, vz, yaw_rate]

        # For synchronized collection
        self.collecting = False
        self.capture_lock = Lock()
        self.capture_end = None
        self.image_shape = None
        self.last_capture_time = 0
        self.capture_period = 1.0 / CONTROL_RATE_HZ

        # For collection thread control
        self.thread_running = True  # separate flag for thread lifecycle

        # Camera setup
        self.cap = cv2.VideoCapture(self.camera_index)
        if not self.cap.isOpened():
            raise RuntimeError("Could not open camera")

        # Make sure this is the receiver and not the Mac's built-in camera: check the
        # native frame size before forcing 640x480 below (the built-in one is 1920x1080).
        ret, frame = self.cap.read()
        if not ret or frame is None:
            self.cap.release()
            raise RuntimeError(f"Camera {self.camera_index} opened but gave no frame -- is the receiver plugged in?")
        native_size = (frame.shape[1], frame.shape[0])
        if native_size != RECEIVER_FRAME_SIZE:
            self.cap.release()
            raise RuntimeError(
                f"Camera {self.camera_index} gives {native_size[0]}x{native_size[1]}, but the receiver gives "
                f"{RECEIVER_FRAME_SIZE[0]}x{RECEIVER_FRAME_SIZE[1]} -- this is probably the Mac's built-in camera. "
                f"Use Refresh in the collection window and pass the receiver's index with --camera."
            )
        print(f"Camera {self.camera_index}: {native_size[0]}x{native_size[1]} (receiver)")

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        print("Data collector initialized")
        print(f"Collection rate: {CONTROL_RATE_HZ} Hz")

    def start_session(self):
        """Start a new data collection session."""
        if self.trial_number is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            new_dir = self.output_dir / f"session_{timestamp}"
        else:
            new_dir = self.output_dir / f"trial_{self.trial_number:02d}"

        new_dir.mkdir(parents=True, exist_ok=False)
        self.session_dir = new_dir

        # Create subdirectories
        (self.session_dir / "images").mkdir(exist_ok=True)

        self.start_time = time.time()
        self.capture_end = None
        self.last_capture_time = self.start_time
        self.frame_count = 0
        self.data_log = []
        self.collecting = True

        print(f"Started data collection session: {self.session_dir}")
        print(f"Recording at {CONTROL_RATE_HZ} Hz (synchronized state-action-observation)")

    def update_state(self, state_dict):
        """Update the current state estimate from drone sensors."""
        self.current_state = state_dict.copy()

    def update_action(self, vx, vy, vz, yaw_rate):
        """Update the current action being sent to the drone."""
        self.current_action = [vx, vy, vz, yaw_rate]

    def has_fresh_frame(self):
        sample = self.latest_frame
        return (self.capture_error is None and sample is not None
                and time.monotonic() - sample[0] < MAX_FRAME_AGE)

    def try_capture_timestep(self):
        """
        Try to capture a timestep if enough time has elapsed.
        This ensures fixed-rate synchronized capture of state-action-observation.
        Returns True if captured, False otherwise.
        """
        session = self.session_dir if self.collecting else None
        if session is None and not self.preview:
            return False

        current_time = time.time()

        # Only capture if enough time has elapsed since last capture
        if current_time - self.last_capture_time < self.capture_period:
            return False

        self.last_capture_time = current_time
        state = self.current_state.copy()
        action = self.current_action.copy()
        # Use the start of the read so a stalled receiver cannot renew the
        # preview with an old frame or pair it with an earlier command.
        read_started = time.monotonic()
        ret, frame = self.cap.read()
        if not ret or frame is None:
            print("Warning: Failed to capture frame")
            return False
        if time.monotonic() - read_started >= MAX_FRAME_AGE:
            return False
        width, height = RECEIVER_FRAME_SIZE
        if frame.shape != (height, width, 3):
            raise ValueError(f"Expected a {width}x{height} color receiver frame, got {frame.shape}")

        # Crop top portion to remove camera overlay (battery/frequency display)
        crop_top = self.crop
        if frame.shape[0] > crop_top:
            frame = frame[crop_top:, :, :]
        if self.preview:
            self.latest_frame = (read_started, frame)
        if session is None:
            return False
        with self.capture_lock:
            # A keypress may have ended the outbound run while cap.read() blocked.
            if not self.collecting or self.session_dir is not session:
                return False
            filename = f"images/frame_{self.frame_count:06d}.jpg"
            if not cv2.imwrite(str(self.session_dir / filename), frame):
                raise OSError(f"Could not write {self.session_dir / filename}")
            self.image_shape = list(frame.shape)
            self.data_log.append({
                'timestep': self.frame_count, 'timestamp': current_time - self.start_time,
                'image_path': filename, 'state': state, 'action': action,
            })
            self.frame_count += 1
        if self.frame_count % 50 == 0:
            print(f"Collected {self.frame_count} timesteps")
        return True

    def finish_capture(self):
        """Freeze the outbound log so saving after touchdown excludes the return."""
        # Only the flight-control thread changes session state. A JPEG already
        # being written belongs to the outbound run; join it when publishing.
        if self.collecting:
            self.collecting = False
            self.capture_end = time.time()

    def draw_overlay(self, frame):
        """Draw state and action information on the frame."""
        y_offset = 30
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        color = (0, 255, 0)
        thickness = 1

        # Display trial number
        if self.trial_number is not None:
            cv2.putText(frame, f"Trial: {self.trial_number}", (10, y_offset),
                        font, font_scale, color, thickness)
            y_offset += 20

        # Display frame count
        cv2.putText(frame, f"Frame: {self.frame_count}", (10, y_offset),
                    font, font_scale, color, thickness)
        y_offset += 20

        # Display action
        action_str = f"Action: vx={self.current_action[0]:.2f}, vy={self.current_action[1]:.2f}, vz={self.current_action[2]:.2f}, yaw={self.current_action[3]:.2f}"
        cv2.putText(frame, action_str, (10, y_offset),
                    font, font_scale, color, thickness)
        y_offset += 20

        # Display key state info if available
        if 'x' in self.current_state:
            pos_str = f"Pos: x={self.current_state['x']:.2f}, y={self.current_state['y']:.2f}, z={self.current_state['z']:.2f}"
            cv2.putText(frame, pos_str, (10, y_offset),
                        font, font_scale, color, thickness)

    def completed_demo(self):
        self.finish_capture()
        # No new writer can pass the session check once capture is frozen.
        with self.capture_lock:
            pass
        if self.session_dir is None or not self.data_log:
            return None
        # Save metadata
        metadata = {
            'session_name': self.session_dir.name,
            'trial_number': self.trial_number,
            'total_timesteps': self.frame_count,
            'duration': self.capture_end - self.start_time,
            'collection_rate_hz': 1.0 / self.capture_period,
            'camera_index': self.camera_index,
            'crop_top': self.crop,
            'image_shape': self.image_shape,  # [height, width, channels] after crop
            'state_variables': list(self.current_state.keys()),
            'action_format': ['vx', 'vy', 'vz', 'yaw_rate'],
            'data_format': 'Each entry contains synchronized state, action, and observation (image) at a fixed timestep'
        }

        return RecordedDemo(self.session_dir, self.data_log, metadata)

    def save_session(self):
        demo = self.completed_demo()
        if demo is not None:
            demo.save()
            self.saved_dir = demo.directory
            print(f"Saved {len(demo.entries)} frames to {demo.directory}")

    def discard_session(self):
        """Stop collecting and delete this session's folder (images included)."""
        self.finish_capture()

        with self.capture_lock:
            if self.session_dir is None or not self.session_dir.exists():
                return
            shutil.rmtree(self.session_dir)
            print(f"Deleted {self.session_dir} ({self.frame_count} timesteps)")
        self.data_log = []

    def stop_thread(self):
        """Signal the collection thread to stop."""
        self.thread_running = False

    def cleanup(self):
        """Release camera resources."""
        self.cap.release()


class KeyboardDroneWithLogging:
    """Keyboard control with integrated data logging."""

    def __init__(self, motion_commander, cf, data_collector, poses, *, auto_record=True, on_demo=None):
        self.mc = motion_commander
        self.cf = cf
        self.data_collector = data_collector
        self.poses = poses
        self.auto_record = auto_record
        self.on_demo = on_demo
        self.phase = 'Ready'
        self.record_wanted = Event()
        self.takeoff_requested = Event()
        self.velocity = VELOCITY
        self.pressed_keys = set()
        self.return_requested = Event()
        self.land_requested = Event()
        self.emergency = Event()
        self.discard = False
        self.arm_lock = Lock()
        self.armed = False

    def press(self, char):
        if char == 'escape':
            self.emergency.set()
            self.land_requested.set()
            # Disarm immediately, including during blocking cflib takeoff/landing.
            with self.arm_lock:
                if self.armed:
                    self.cf.platform.send_arming_request(False)
                    self.cf.commander.send_stop_setpoint()
        elif char == 'u':
            self.takeoff_requested.set()
        elif char in ('l', 'n', 'r'):
            if self.land_requested.is_set():
                return
            if not self.takeoff_requested.is_set():
                print(f"'{char}' received on the ground. Press 'u' to take off.")
            elif char == 'r':
                self.return_requested.set()
            else:
                self.discard = char == 'n' and not self.return_requested.is_set()
                self.land_requested.set()
        elif char in ('w', 's', 'a', 'd', 'q', 'e', 'c', 'space'):
            self.pressed_keys.add(char)

    def on_press(self, key):
        from pynput import keyboard
        char = {keyboard.Key.space: 'space', keyboard.Key.esc: 'escape'}.get(key, getattr(key, 'char', None))
        self.press(char)

    def on_release(self, key):
        from pynput import keyboard
        self.pressed_keys.discard('space' if key == keyboard.Key.space else getattr(key, 'char', None))

    def finish_demo(self, *, wait=True):
        """Detach a finished clip; the UI writes it off the flight-control thread."""
        self.data_collector.finish_capture()
        if not wait and self.data_collector.capture_lock.locked():
            return
        demo = self.data_collector.completed_demo()
        if demo is not None:
            self.on_demo(demo)
        elif self.data_collector.session_dir is not None:
            self.data_collector.discard_session()
        self.data_collector.session_dir = None

    def run(self, listener):
        # The listener handles inputs and emergency disarm. Only this thread
        # issues velocity commands, so teleop and retrace cannot fight each other.
        while not self.takeoff_requested.wait(0.05):
            if self.emergency.is_set():
                return
            if not listener.is_alive():
                raise RuntimeError("Keyboard listener stopped")
        route = ReturnPath()

        def landing_requested():
            if self.land_requested.is_set():
                return True
            if not listener.is_alive():
                raise RuntimeError("Control window or keyboard listener stopped; landing")
            if self.data_collector.capture_error:
                raise RuntimeError(self.data_collector.capture_error)
            if self.data_collector.preview and not self.data_collector.has_fresh_frame():
                raise RuntimeError("Camera feed stopped; landing")
            return False

        def settle(seconds):
            deadline = time.monotonic() + seconds
            while not landing_requested():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return True
                self.land_requested.wait(min(remaining, 1.0 / CONTROL_RATE_HZ))
            return False

        try:
            with self.arm_lock:
                if landing_requested():
                    return
                self.phase = "Taking off"
                self.cf.platform.send_arming_request(True)
                self.armed = True
            if not settle(ARM_SETTLE_SECONDS):
                return
            self.mc.take_off(TAKEOFF_HEIGHT, velocity=VELOCITY, cancelled=landing_requested)
            if not settle(HOVER_SETTLE_SECONDS):
                return
            if self.auto_record:
                self.data_collector.start_session()
            self.phase = "Flying"
            print("Flight controls active. 'r' to retrace and save, 'l' to land and save, 'n' to discard.")
            while not landing_requested():
                try:
                    route.record(self.poses.read())
                except RuntimeError as exc:
                    # Keep manual control available, but do not bridge a blind gap.
                    route.error = str(exc)
                if self.return_requested.is_set():
                    self.phase = "Returning"
                    self.mc.stop()
                    self.data_collector.finish_capture()
                    print("Returning along this flight's path. Press 'l' to land here.")
                    print(route.retrace(self.mc, self.poses.read, landing_requested))
                    break
                if not self.auto_record:
                    rec = self.data_collector
                    if rec.session_dir is not None and (not self.record_wanted.is_set() or not rec.collecting):
                        self.finish_demo(wait=False)
                    elif self.record_wanted.is_set() and rec.session_dir is None:
                        used = get_existing_trials(self.data_collector.output_dir)
                        used += get_existing_trials(self.data_collector.output_dir / ".deleted")
                        self.data_collector.trial_number = max(used, default=0) + 1
                        self.data_collector.start_session()

                if self.land_requested.is_set():
                    break
                self.update_velocity_from_keys()
                self.mc.start_linear_motion(self.vx, self.vy, self.vz, self.yaw_rate)
                self.data_collector.update_action(self.vx, self.vy, self.vz, self.yaw_rate)
                self.land_requested.wait(1.0 / CONTROL_RATE_HZ)
        finally:
            try:
                self.end_flight()
            finally:
                if self.data_collector.session_dir is not None:
                    if self.discard:
                        self.data_collector.discard_session()
                    elif self.on_demo is not None:
                        self.finish_demo()
                    else:
                        self.data_collector.save_session()

    def end_flight(self):
        self.phase = "Landing"
        thread = self.mc._thread
        try:
            try:
                self.data_collector.finish_capture()
                if thread is not None and not self.emergency.is_set():
                    self.mc.stop()
            finally:
                if thread is not None:
                    if self.emergency.is_set():
                        thread.stop()
                    else:
                        self.mc.land()
        finally:
            with self.arm_lock:
                if self.armed:
                    self.cf.platform.send_arming_request(False)
                    self.armed = False
        self.phase = "Motor cut requested" if self.emergency.is_set() else "Landed"

    def update_velocity_from_keys(self):
        """Update velocity commands based on currently pressed keys."""
        self.vx = 0.0
        self.vy = 0.0
        self.vz = 0.0
        self.yaw_rate = 0.0

        if 'w' in self.pressed_keys:
            self.vx = self.velocity
        if 's' in self.pressed_keys:
            self.vx = -self.velocity
        if 'a' in self.pressed_keys:
            self.vy = self.velocity
        if 'd' in self.pressed_keys:
            self.vy = -self.velocity
        if 'space' in self.pressed_keys:
            self.vz = self.velocity
        if 'c' in self.pressed_keys:
            self.vz = -self.velocity
        if 'q' in self.pressed_keys:
            self.yaw_rate = 45  # degrees/sec
        if 'e' in self.pressed_keys:
            self.yaw_rate = -45

# Determine initial position (same as the F2026 Lab 2 / Lab 5 flight cells):
def wait_for_position_estimator(scf, cancelled=None):
    """Wait for ten stable variance samples, with a way to cancel from the UI."""
    history = deque(maxlen=10)
    stable = Event()
    config = LogConfig(name='Kalman Variance', period_in_ms=500)
    names = ['kalman.varPX', 'kalman.varPY', 'kalman.varPZ']
    for name in names:
        config.add_variable(name, 'float')

    def update(timestamp, data, logconf):
        history.append(tuple(data[name] for name in names))
        if len(history) == 10 and all(max(v) - min(v) < 0.001 for v in zip(*history)):
            stable.set()

    scf.cf.log.add_config(config)
    config.data_received_cb.add_callback(update)
    config.start()
    deadline = time.monotonic() + 45
    try:
        while not stable.wait(0.1):
            if cancelled is not None and cancelled.is_set():
                raise RuntimeError("Connection cancelled")
            if time.monotonic() >= deadline or not scf.cf.is_connected():
                raise RuntimeError("Position estimator unavailable. Keep the drone flat and reconnect.")
    finally:
        config.stop()


# Initialize controller (same as the F2026 labs):
def set_PID_controller(scf, cancelled=None):
    print('Initializing PID Controller')
    scf.cf.param.set_value('stabilizer.controller', '1')
    scf.cf.param.set_value('kalman.resetEstimation', '1')
    time.sleep(0.1)
    scf.cf.param.set_value('kalman.resetEstimation', '0')

    wait_for_position_estimator(scf, cancelled)
    time.sleep(0.1)
    print('Estimator converged')


def state_callback(timestamp, data, logconf, data_collector):
    """Callback to update state from drone logs."""
    # Update state variables as they come in
    for key, value in data.items():
        # Remove group prefix (e.g., 'stateEstimate.x' -> 'x')
        simple_key = key.split('.')[-1]
        data_collector.current_state[simple_key] = value


def collection_loop(data_collector):
    """
    Background thread that tries to capture data at fixed intervals.
    This ensures synchronized state-action-observation pairs.
    """
    print("Collection loop started")
    while data_collector.thread_running:  # FIXED: Use thread_running flag
        # Try to capture a timestep (will only succeed if collecting=True)
        try:
            data_collector.try_capture_timestep()
        except Exception as exc:
            data_collector.capture_error = f"Camera recorder failed: {exc}"
            print(data_collector.capture_error)
            return

        # Small sleep to prevent busy waiting
        time.sleep(0.01)  # 10ms sleep, allows up to 100Hz checking

    print("Collection loop stopped")


def get_existing_trials(output_dir=DATA_DIR):
    """Get list of existing trial numbers."""
    output_path = Path(output_dir)
    if not output_path.exists():
        return []

    trials = []
    for item in output_path.iterdir():
        if item.is_dir() and item.name.startswith("trial_"):
            try:
                trial_num = int(item.name.split("_")[1])
                trials.append(trial_num)
            except (IndexError, ValueError):
                continue

    return sorted(trials)


def prompt_trial_number(output_dir=DATA_DIR, max_trials=NUM_TRIALS):
    """Prompt user for trial number with validation and overwrite checking."""
    existing_trials = get_existing_trials(output_dir)

    print("\n" + "="*50)
    print("TRIAL DATA COLLECTION")
    print("="*50)

    if existing_trials:
        print(f"\nExisting trials ({len(existing_trials)}): {existing_trials}")
        next_free = next(i for i in range(1, max_trials + 2) if i not in existing_trials)
        print(f"Next free trial number: {next_free}")
    else:
        print(f"\nNo existing trials found. Start with trial 1.")

    while True:
        try:
            trial_input = input(f"\nEnter trial number (1-{max_trials}): ").strip()
            trial_number = int(trial_input)

            if trial_number < 1 or trial_number > max_trials:
                print(f"Error: Trial number must be between 1 and {max_trials}")
                continue

            # Check if trial already exists
            trial_path = Path(output_dir) / f"trial_{trial_number:02d}"
            if trial_path.exists():
                print(f"\n⚠️  WARNING: Trial {trial_number} already exists!")
                print(f"Location: {trial_path}")

                # Check if it has data
                data_file = trial_path / "data_log.json"
                if data_file.exists():
                    with open(data_file, 'r') as f:
                        data = json.load(f)
                    print(f"Existing data: {len(data)} frames")

                overwrite = input("Do you want to OVERWRITE this trial? (yes/no): ").strip().lower()

                if overwrite in ['yes', 'y']:
                    # Remove existing data
                    shutil.rmtree(trial_path)
                    print(f"✓ Trial {trial_number} will be overwritten")
                    return trial_number
                else:
                    print("Please choose a different trial number.")
                    continue
            else:
                print(f"✓ Trial {trial_number} selected (new trial)")
                return trial_number

        except ValueError:
            print("Error: Please enter a valid number")
        except KeyboardInterrupt:
            print("\n\nOperation cancelled by user")
            exit(0)


def parse_args():
    parser = argparse.ArgumentParser(description="Keyboard-fly the Crazyflie and record IL trajectories.")
    parser.add_argument('--group', type=int, default=group_number,
                        help=f"Drone radio channel (default {group_number})")
    parser.add_argument('--camera', type=int, default=camera_index,
                        help=f"Video receiver index from the collection window (default {camera_index})")
    parser.add_argument('--crop', type=int, default=CROP_SIZE,
                        help=f"Rows to crop off the top of each frame (default {CROP_SIZE})")
    parser.add_argument('--rate', type=float, default=CONTROL_RATE_HZ,
                        help=f"Control + recording rate in Hz (default {CONTROL_RATE_HZ})")
    parser.add_argument('--no-analysis', action='store_true',
                        help="Don't run analyze_il_data.py on the demo after saving it")
    parser.add_argument('--out', type=str, default=str(DATA_DIR),
                        help=f"Folder to save trials in (default {DATA_DIR})")
    args = parser.parse_args()
    if args.group is None or not 0 <= args.group <= 125:
        parser.error("--group must be a radio channel from 0 to 125")
    if not 0 <= args.crop < RECEIVER_FRAME_SIZE[1]:
        parser.error("--crop must leave at least one of the 480 image rows")
    if not np.isfinite(args.rate) or not 0 < args.rate <= 100:
        parser.error("--rate must be positive and at most 100 Hz (the radio log interval is at least 10 ms)")
    return args


@contextmanager
def flight_telemetry(scf, data_collector):
    log_period_ms = int(1000 / CONTROL_RATE_HZ)
    log_conf_pos = LogConfig(name='Position', period_in_ms=log_period_ms)
    log_conf_pos.add_variable('stateEstimate.x', 'float')
    log_conf_pos.add_variable('stateEstimate.y', 'float')
    log_conf_pos.add_variable('stateEstimate.z', 'float')
    log_conf_pos.add_variable('stabilizer.yaw', 'float')

    # Remaining state for the demonstration log.
    log_conf_att = LogConfig(name='Attitude', period_in_ms=log_period_ms)
    log_conf_att.add_variable('stabilizer.roll', 'float')
    log_conf_att.add_variable('stabilizer.pitch', 'float')
    for axis in ("vx", "vy", "vz"):
        log_conf_att.add_variable(f"stateEstimate.{axis}", "float")
    scf.cf.log.add_config(log_conf_pos)
    scf.cf.log.add_config(log_conf_att)
    # Set up callbacks to update state
    log_conf_pos.data_received_cb.add_callback(
        lambda ts, data, logconf: state_callback(ts, data, logconf, data_collector)
    )
    log_conf_att.data_received_cb.add_callback(
        lambda ts, data, logconf: state_callback(ts, data, logconf, data_collector)
    )

    poses = PoseStream()
    log_conf_pos.data_received_cb.add_callback(poses.update)
    log_conf_pos.start()
    try:
        log_conf_att.start()
        try:
            yield poses
        finally:
            log_conf_att.stop()
    finally:
        log_conf_pos.stop()


def main():
    global group_number, camera_index, CROP_SIZE, CONTROL_RATE_HZ, URI, DATA_DIR
    args = parse_args()
    group_number = args.group
    camera_index = args.camera
    CROP_SIZE = args.crop
    CONTROL_RATE_HZ = args.rate
    DATA_DIR = Path(args.out).expanduser().resolve()
    URI = f'radio://0/{group_number}/2M'
    print(f"Drone: {URI} | camera index: {camera_index} | crop: {CROP_SIZE} rows | rate: {CONTROL_RATE_HZ} Hz")
    print(f"Saving to: {DATA_DIR}")

    # Prompt for trial number
    trial_number = prompt_trial_number(output_dir=DATA_DIR, max_trials=NUM_TRIALS)

    print("\nInitializing...")

    # Initialize data collector with trial number
    data_collector = ImitationLearningDataCollector(output_dir=DATA_DIR, trial_number=trial_number)

    # Initialize Crazyflie drivers
    cflib.crtp.init_drivers(enable_debug_driver=False)

    print("Connecting to Crazyflie...")

    # Start collection loop in background thread
    from threading import Thread
    collection_thread = Thread(target=collection_loop, args=(data_collector,), daemon=True)
    collection_thread.start()

    try:
        with SyncCrazyflie(URI, cf=Crazyflie(rw_cache='./cache')) as scf:
            print("Connected!")

            from pynput import keyboard

            # PID controller + Kalman reset, as in the F2026 labs. Drone must be
            # sitting flat and still on the ground while this runs.
            set_PID_controller(scf)

            with flight_telemetry(scf, data_collector) as poses:
                # Create motion commander
                mc = FlightMotionCommander(scf)

                # Create keyboard controller
                drone = KeyboardDroneWithLogging(mc, scf.cf, data_collector, poses)

                print("\n" + "="*50)
                print("Ready to fly! Press 'u' to arm and take off.")
                print("Recording starts automatically after the 3 s hover.")
                print("W/S forward/back, A/D left/right, Space/C up/down, Q/E yaw.")
                print("'r' = save + retrace, 'l' = save + land, 'n' = discard + land, 'esc' = cut motors.")
                print(f"Data is collected at {CONTROL_RATE_HZ:g} Hz with synchronized")
                print("state-action-observation pairs.")
                print("="*50)

                # Start keyboard listener
                with keyboard.Listener(on_press=drone.on_press, on_release=drone.on_release) as listener:
                    try:
                        drone.run(listener)
                    except KeyboardInterrupt:
                        print("Stopped by operator")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

    finally:
        # Stop the collection thread
        data_collector.stop_thread()
        collection_thread.join(timeout=2.0)

        # Cleanup
        data_collector.cleanup()
        print("Done!")

    # Check the demo right away: plots + a video of what the camera recorded
    if data_collector.saved_dir is not None and not args.no_analysis:
        run_analysis(data_collector.saved_dir)


def run_analysis(trial_dir):
    """Run analyze_il_data.py on a just-saved demo and point to its outputs."""
    import matplotlib
    matplotlib.use('Agg')  # write the plots to files, no windows
    from crazyflie_il.analyze_il_data import analyze_trial

    print(f"\nAnalyzing {trial_dir} ...")
    try:
        analyze_trial(trial_dir)
    except Exception as e:
        print(f"Analysis failed ({e}); the demo itself is saved. "
              f"Re-run it with: python -m crazyflie_il.analyze_il_data {trial_dir}")
        return
    print(f"\nOutputs in {trial_dir}:")
    for name, what in [('trajectory.mp4', "video of the camera images (what the policy will see)"),
                       ('trajectory_analysis.png', 'flight path and state over time'),
                       ('action_analysis.png', 'the commands you sent'),
                       ('image_samples.png', 'sample frames: check there is no overlay text or static')]:
        print(f"  {name:24} {what}")
    print(f"Watch the video:  open {Path(trial_dir) / 'trajectory.mp4'}")


if __name__ == '__main__':
    main()
