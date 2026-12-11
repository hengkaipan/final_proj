"""Crazyflie motion primitives used by the course flight controllers."""

from time import monotonic, sleep

from cflib.positioning.motion_commander import MotionCommander


class FlightMotionCommander(MotionCommander):
    """Keep cflib's setpoint owner and landing sequence; allow a pilot to cancel the climb."""

    def take_off(self, height=None, velocity=MotionCommander.VELOCITY, *, cancelled=None):
        self._cancel_climb = cancelled
        try:
            super().take_off(height, velocity)
        finally:
            self._cancel_climb = None

    def up(self, distance_m, velocity=MotionCommander.VELOCITY):
        # cflib calls up() after resetting the estimator and starting its
        # setpoint thread. A Land request can arrive while that reset runs.
        cancelled = getattr(self, "_cancel_climb", None)
        if cancelled is None:
            return super().up(distance_m, velocity)
        if cancelled():
            return
        self.start_up(velocity)
        try:
            deadline = monotonic() + distance_m / velocity
            while not cancelled():
                remaining = deadline - monotonic()
                if remaining <= 0:
                    break
                sleep(min(0.05, remaining))
        finally:
            self.stop()

    def down(self, distance_m, velocity=MotionCommander.VELOCITY):
        # land() uses the commanded height as its descent distance. An aborted
        # takeoff can leave this at zero; a negative distance would command a climb.
        if distance_m > 0:
            super().down(distance_m, velocity)

    def land(self, velocity=MotionCommander.VELOCITY):
        # Ctrl-C during cflib's pre-ascent reset can occur before a setpoint
        # thread exists. No ascent has been commanded in that case.
        if self._thread is None:
            self._is_flying = False
            return
        super().land(velocity)
