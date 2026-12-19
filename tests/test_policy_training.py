"""Offline regressions for signal loss, cleaning and the conditional flow decoder."""
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch

from crazyflie_il.audit_demos import audit_trial, camera_loss
from crazyflie_il.dataloader import create_dataloaders
from crazyflie_il.evaluate_policies import evaluate, summarize
from crazyflie_il.policy import CameraPolicy, FlowPolicy, load_policy, make_policy


class TrainingTests(unittest.TestCase):
    def test_turn_and_extra_turn_denominators(self):
        actions = np.array([[.2, 0, 0, 0], [0, 0, 0, 0], [.2, .2, 0, 0]])
        confusion = np.array([[6, 0, 2], [1, 0, 1], [2, 0, 3]])
        result = summarize(confusion, actions)
        self.assertAlmostEqual(result["turn_direction_accuracy"], 3 / 5)
        self.assertAlmostEqual(result["lateral_on_nonlateral"], 3 / 10)
        self.assertIsNone(summarize(np.diag([0, 0, 1]), actions)["lateral_on_nonlateral"])
        self.assertIsNone(summarize(np.diag([1, 0, 0]), actions)["turn_direction_accuracy"])

    def test_replay_uses_saved_training_ids_and_cannot_be_called_validation(self):
        example = Path(__file__).resolve().parents[1] / "examples/replay"
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "trial_11").symlink_to(example, target_is_directory=True)
            manifest = root / "audit.json"
            manifest.write_text(json.dumps({"version": 1, "trials": {"trial_11": audit_trial(example)}}))
            train, _ = create_dataloaders(root, all_trials=True, quality_manifest=manifest, num_workers=0)
            stats = train.dataset.get_stats()
            model = CameraPolicy(len(stats["action_set"])).eval()
            saved = {"stats": stats, "train_trials": [11], "val_trials": [], "epoch": 1,
                     "quality_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()}
            args = dict(checkpoints=[root / "test/final.pt"], data=root, manifest=manifest,
                        device="cpu", batch_size=8)
            with patch("crazyflie_il.evaluate_policies.load_policy", return_value=(model, saved)):
                result = evaluate(split="training_replay", **args)
                self.assertEqual(result["split"], "training_replay")
                self.assertEqual(result["results"]["test"]["frames"], len(train.dataset))
                with self.assertRaisesRegex(ValueError, "No flights"):
                    evaluate(split="validation", **args)
                with self.assertRaisesRegex(ValueError, "complete saved split"):
                    evaluate(split="training_replay", trial_numbers=[11], **args)
                saved["quality_manifest_sha256"] = "different audit"
                with self.assertRaisesRegex(ValueError, "original audit"):
                    evaluate(split="training_replay", **args)

    def test_lost_signal_and_repeats_have_priority_over_pauses(self):
        rng = np.random.default_rng(1)
        scene = np.zeros((50, 80, 3), np.uint8)
        scene[:, :40] = [150, 80, 25]
        scene[:, 40:] = [40, 190, 150]
        snow = np.zeros_like(scene)
        snow[rng.random(scene.shape[:2]) < .08] = 255
        self.assertTrue(camera_loss(snow)[0])
        self.assertFalse(camera_loss(scene)[0])
        with TemporaryDirectory() as directory:
            trial = Path(directory)
            (trial/'images').mkdir()
            rows = []
            for i in range(16):
                frame = scene.copy()
                frame[10:20, i:i+4] = [20, 250, 10]
                if i == 4:
                    frame = last
                if i == 14:
                    frame = snow
                path = f'images/{i:03}.jpg'
                if i != 12:
                    cv2.imwrite(str(trial/path), frame)
                last = frame
                state = dict.fromkeys(('x','y','z','vx','vy','vz','roll','pitch','yaw'),0.)
                state['vx'] = .12 if i == 6 else 0.
                rows.append(dict(image_path=path,timestep=i+7,timestamp=.1*i,state=state,
                                 action=[.2 if i in (2,3,4,13,14) else 0.,0.,0.,0.]))
            (trial/'data_log.json').write_text(json.dumps(rows))
            (trial/'metadata.json').write_text(json.dumps(dict(total_timesteps=16,image_shape=list(scene.shape))))
            audit = audit_trial(trial)
            masks = audit['excluded_ranges_inclusive']
            self.assertEqual(masks['lost_picture'], [[14,14]])
            self.assertEqual(masks['repeated_image'], [[4,4]])
            self.assertEqual(masks['unreadable_or_wrong_shape'], [[12,12]])
            self.assertEqual(masks['stationary_pause'], [[8,11]])
            self.assertEqual(masks['endpoint_idle'], [[0,1],[15,15]])
            self.assertEqual(audit['kept'], 6)
            flagged = rows[3]['image_path']
            digest = hashlib.sha256((trial / flagged).read_bytes()).hexdigest()
            updated = audit_trial(trial, {flagged: digest})
            self.assertEqual(updated['excluded_ranges_inclusive']['reviewed_severe_tearing'], [[3,3]])
            self.assertEqual(updated['kept'], 5)
            with self.assertRaisesRegex(ValueError, 'has changed'):
                audit_trial(trial, {flagged: 'wrong digest'})

    def test_flow_fit_decode_and_checkpoint_roundtrip(self):
        actions = [[.2,-.2,0.,0.],[.2,0.,0.,0.],[0.,.2,0.,0.]]
        model = FlowPolicy(actions)
        x = torch.randn(3,3,48,64)
        loss = model.matching_loss(model.encoder(x), torch.tensor(actions))
        loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
        self.assertEqual(model.axes.tolist(), [0,1])
        with TemporaryDirectory() as directory, torch.no_grad():
            path = Path(directory)/'model.pt'
            for m, fields in [(model, {'policy_type':'flow'}), (CameraPolicy(len(actions)), {})]:
                torch.save({'model':m.state_dict(),'stats':{'action_set':actions},**fields},path)
                restored, _ = load_policy(path)
                torch.testing.assert_close(restored(x), m(x))
                torch.testing.assert_close(restored(x[:1]), restored(x)[:1], atol=2e-5, rtol=2e-5)
            torch.testing.assert_close(model(x).exp().sum(1), torch.ones(3))
            self.assertTrue(torch.equal(model(x),model(x)))

    def test_resnet_checkpoint_replays_without_network_or_original_weights(self):
        actions = [[.2, 0., 0., 0.], [.2, .2, 0., 0.]]
        model = make_policy("resnet18", actions).eval()
        image = torch.randn(1, 3, 144, 256)
        with TemporaryDirectory() as directory, torch.inference_mode():
            path = Path(directory) / "resnet.pt"
            torch.save({"policy_type": "resnet18", "model": model.state_dict(),
                        "stats": {"action_set": actions}, "config": {"imagenet": True}}, path)
            with patch("torch.hub.download_url_to_file", side_effect=AssertionError("Network access")):
                restored, _ = load_policy(path)
                self.assertEqual(restored(image).shape, (1, len(actions)))
                torch.testing.assert_close(restored(image), model(image))

    def test_heldout_only_action_is_scored_outside_training_vocabulary(self):
        scene = np.zeros((370,640,3), np.uint8)
        scene[:, :320] = (160,80,40)
        scene[:, 320:] = (30,180,120)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            audited = {}
            for number, vx in [(1, .2), (2, -.2)]:
                trial = root / f'trial_{number:02}'
                (trial/'images').mkdir(parents=True)
                cv2.imwrite(str(trial/'images/sample.jpg'), scene)
                state = dict.fromkeys(('x','y','z','vx','vy','vz','roll','pitch','yaw'), 0.)
                row = dict(timestamp=0., timestep=0, action=[vx,0.,0.,0.], state=state,
                           image_path='images/sample.jpg')
                (trial/'data_log.json').write_text(json.dumps([row]))
                (trial/'metadata.json').write_text(json.dumps(dict(total_timesteps=1, crop_top=110,
                                                                  image_shape=list(scene.shape))))
                audited[trial.name] = audit_trial(trial)
            manifest = root/'quality.json'
            manifest.write_text(json.dumps({'version':1, 'trials':audited}))
            train, val = create_dataloaders(root, [1], [2], quality_manifest=manifest, num_workers=0)
            self.assertEqual(len(train.dataset.action_set), 1)
            self.assertEqual(val.dataset[0]['action_class'].item(), 1)
            self.assertEqual(train.dataset.action_set, val.dataset.action_set)
            full, validation = create_dataloaders(root, all_trials=True, quality_manifest=manifest, num_workers=0)
            self.assertIsNone(validation)
            self.assertEqual(len(full.dataset), 2)
            self.assertEqual(len(full.dataset.action_set), 2)
            with self.assertRaisesRegex(ValueError, "all_trials"):
                create_dataloaders(root, [1], [2], all_trials=True)



if __name__ == '__main__':
    unittest.main()
