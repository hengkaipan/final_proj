"""Collection format and demo-library regressions. No camera, radio, or Tk window needed."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
import unittest
from unittest.mock import patch

import numpy as np

from crazyflie_il.collection_ui import delete_demo, demos_in
from crazyflie_il.keyboard_control_IL import ImitationLearningDataCollector


class CollectionTests(unittest.TestCase):
    def test_recording_boundary_and_recoverable_deletion(self):
        with TemporaryDirectory() as tmp, patch("cv2.VideoCapture") as video:
            root = Path(tmp)
            camera = video.return_value
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            camera.read.return_value = True, frame
            rec = ImitationLearningDataCollector(root, 1, camera=2, crop=110, preview=True)
            try:
                # A preview frame alone must never create a demonstration.
                self.assertFalse(rec.try_capture_timestep())
                self.assertIsNotNone(rec.latest_frame)
                self.assertEqual(demos_in(root), [])

                rec.start_session()
                rec.last_capture_time = 0
                rec.update_action(.2, -.2, 0, 0)
                self.assertTrue(rec.try_capture_timestep())
                reading, release = Event(), Event()

                def slow_read():
                    reading.set()
                    release.wait(2)
                    return True, frame

                camera.read.side_effect = slow_read
                rec.last_capture_time = 0
                worker = Thread(target=rec.try_capture_timestep)
                worker.start()
                self.assertTrue(reading.wait(2))
                first = rec.completed_demo()
                rec.trial_number = 2
                rec.start_session()
                release.set()
                worker.join(2)
                self.assertFalse(worker.is_alive())
                self.assertEqual(rec.frame_count, 0)

                first.save()
                self.assertEqual(len(demos_in(root)), 1)
                entries = json.loads((first.directory / "data_log.json").read_text())
                self.assertEqual([row["action"] for row in entries], [[.2, -.2, 0, 0]])
                self.assertEqual(first.metadata["image_shape"], [370, 640, 3])
                self.assertEqual(first.metadata["camera_index"], 2)
                self.assertEqual(len(list((first.directory / "images").iterdir())), 1)

                delete_demo(root, "trial_01")
                self.assertEqual(demos_in(root), [])
                self.assertTrue((root / ".deleted/trial_01/metadata.json").is_file())
                with self.assertRaises(ValueError):
                    delete_demo(root, "../trial_02")
            finally:
                rec.cleanup()

    def test_existing_directory_is_never_claimed(self):
        with TemporaryDirectory() as tmp, patch("cv2.VideoCapture") as video:
            video.return_value.read.return_value = True, np.zeros((480, 640, 3), np.uint8)
            rec = ImitationLearningDataCollector(tmp, 1)
            try:
                existing = Path(tmp) / "trial_01"
                existing.mkdir()
                with self.assertRaises(FileExistsError):
                    rec.start_session()
                self.assertIsNone(rec.session_dir)
                self.assertTrue(existing.is_dir())
            finally:
                rec.cleanup()


if __name__ == "__main__":
    unittest.main()
