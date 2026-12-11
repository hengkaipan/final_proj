"""Retrace the current flight in the Crazyflie's local estimator frame."""

import math
from dataclasses import dataclass
from time import monotonic, sleep


@dataclass(frozen=True)
class Pose:
    xyz: tuple
    yaw: float
    received: float


class PoseStream:
    """Position and yaw from a single radio log packet, in metres and degrees."""

    def __init__(self):
        self.latest = None

    def update(self, timestamp, data, logconf):
        xyz = tuple(data["stateEstimate." + axis] for axis in "xyz")
        self.latest = Pose(xyz, data["stabilizer.yaw"], monotonic())

    def read(self):
        pose = self.latest
        if (pose is None or monotonic() - pose.received > 0.5
                or not all(math.isfinite(v) for v in (*pose.xyz, pose.yaw))):
            raise RuntimeError("No fresh, finite position and yaw estimate")
        return pose


class ReturnPath:
    """Record the start hover and successive outbound waypoints about 10 cm apart."""

    def __init__(self):
        self.points = []
        self.previous = None
        self.error = None

    def _check_continuity(self, pose):
        if self.previous is not None:
            if pose.received - self.previous.received > 0.5 or math.dist(pose.xyz, self.previous.xyz) > 0.25:
                self.error = "Gap or jump in position estimates"
        self.previous = pose

    def record(self, pose):
        self._check_continuity(pose)
        if not self.points or math.dist(pose.xyz, self.points[-1]) >= 0.10:
            self.points.append(pose.xyz)

    def retrace(self, motion, read_pose, cancelled):
        """One command source throughout. The caller lands on every exit."""
        motion.stop()
        if self.error or not self.points:
            raise RuntimeError(self.error or "Missing start hover")
        # Check the handover as well as the outbound history before following it.
        self.record(read_pose())
        if self.error:
            raise RuntimeError(self.error)
        deadline = monotonic() + 120
        for target in reversed(self.points):
            waypoint_deadline = min(monotonic() + 4, deadline)
            while not cancelled():
                pose = read_pose()
                self._check_continuity(pose)
                if self.error:
                    raise RuntimeError(self.error)
                dx, dy, dz = (a - b for a, b in zip(target, pose.xyz))
                distance = math.dist(target, pose.xyz)
                if distance <= 0.05:
                    break
                if distance > 0.4 or monotonic() >= waypoint_deadline:
                    raise RuntimeError("Return waypoint out of reach or timed out")
                # Invert the heading rotation: world XYZ -> forward, left, up.
                angle = math.radians(pose.yaw)
                c, s = math.cos(angle), math.sin(angle)
                gain = min(2.0, 0.20 / distance)
                forward = c * dx + s * dy
                left = -s * dx + c * dy
                motion.start_linear_motion(gain * forward, gain * left, gain * dz, 0.0)
                sleep(0.05)
            else:
                return "Return cancelled"
        return "Reached the estimated start hover"
