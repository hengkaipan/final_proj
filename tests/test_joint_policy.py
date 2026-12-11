"""Offline regressions for joint training, reflected actions and transition scoring."""
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch
from torch import nn

from crazyflie_il.dataloader import group_sampler
from crazyflie_il.evaluate_policies import pilot_turn_windows, turn_window_counts
from crazyflie_il.policy import AveragedPolicy, CameraGridPool, load_policy, make_policy, mirror_permutation
from crazyflie_il.select_joint_policy import choose, export
from crazyflie_il.train_policy import steering_weights


class JointPolicyTests(unittest.TestCase):
    @unittest.skipUnless(torch.backends.mps.is_available(), 'requires Metal')
    def test_metal_spatial_pool_matches_cpu_forward_and_gradient(self):
        x = torch.randn(2, 4, 9, 16, requires_grad=True)
        metal = x.detach().to('mps').requires_grad_(True)
        expected = nn.AdaptiveAvgPool2d((4, 8))(x)
        result = CameraGridPool((4, 8))(metal)
        grad = torch.randn_like(expected)
        expected.backward(grad)
        result.backward(grad.to('mps'))
        torch.testing.assert_close(result.cpu(), expected)
        torch.testing.assert_close(metal.grad.cpu(), x.grad)

    def test_selection_keeps_the_clean_guard_and_prefers_cheaper_close_scores(self):
        scores = {}
        for condition in ('clean','red','green','dim','blur','red_dim'):
            scores[condition] = {}
            for name, exact, balanced in [('joint', .75, .60), ('weighted', .74, .68),
                                          ('spatial', .65, .80), ('ensemble_mirror', .75, .685)]:
                scores[condition][name] = {g:{'accuracy':exact,'balanced_direction':balanced}
                                            for g in ('personal','staff')}
        winner, ranking = choose(scores, ['joint','weighted','spatial'])
        self.assertEqual(winner, 'weighted')
        self.assertFalse(ranking['spatial']['eligible'])

    def test_source_sampler_assigns_uniform_mass_then_equal_flight_mass(self):
        ds = SimpleNamespace(trials=[{'trial_number': n} for n in (1,2,39)],
                             samples=[(0,0),(0,1),(1,0),(2,0),(2,1),(2,2)])
        sampler = group_sampler(ds, {1:'staff',2:'staff',39:'personal'})
        p = sampler.weights / sampler.weights.sum()
        np.testing.assert_allclose([p[:2].sum(), p[2], p[3:].sum()], [.25,.25,.5])

    def test_steering_weights_account_for_mirroring(self):
        actions = np.array([[.2,0,0,0]]*8 + [[.2,.2,0,0]]*2)
        ds = SimpleNamespace(augment=True, all_actions=lambda: actions,
                             action_set=[[.2,-.2,0,0],[.2,0,0,0],[.2,.2,0,0]])
        weights = steering_weights(ds).numpy()
        self.assertAlmostEqual(weights[0], weights[2])
        self.assertGreater(weights[0], weights[1])
        self.assertAlmostEqual(float(weights @ np.array([.1,.8,.1])), 1., places=6)

    def test_mirroring_is_equivariant_for_lateral_velocity_and_yaw(self):
        actions = [[.2,0,0,0],[.2,.2,0,30],[.2,-.2,0,-30]]
        members = [nn.Sequential(nn.Flatten(),nn.Linear(12,3)) for _ in range(2)]
        model = AveragedPolicy(members, actions, True)
        x = torch.randn(4,3,2,2)
        flip = mirror_permutation(actions)
        self.assertEqual(flip.tolist(), [0,2,1])
        torch.testing.assert_close(model(x), model(x.flip([-1]))[:,flip])
        torch.testing.assert_close(model(x).exp().sum(1), torch.ones(4))
        with self.assertRaises(ValueError):
            mirror_permutation(actions[:2])

    def test_event_scoring_breaks_at_missing_frames_and_rejects_single_correct_frame(self):
        times = np.arange(10)*.05
        numbers = np.arange(10)
        groups = np.ones(10, dtype=int)
        directions = np.array([0,0,1,1,1,1,1,1,1,0])
        windows = pilot_turn_windows(groups, numbers, times, directions)
        self.assertEqual(len(windows), 1)
        guess = np.zeros(10)
        guess[3]=1
        self.assertEqual(turn_window_counts(windows,guess)['1']['correct_within_250ms'], 0)
        guess[4]=1
        self.assertEqual(turn_window_counts(windows,guess)['1']['correct_within_250ms'], 1)
        numbers[5:]+=2
        self.assertEqual(pilot_turn_windows(groups,numbers,times,directions), [])

    def test_export_loads_as_a_single_file_and_keeps_reference_goal(self):
        actions = [[.2,0,0,0],[0,.2,0,0],[0,-.2,0,0]]
        stats = {'action_set':actions, 'image_size':[144,256], 'crop_top':110}
        x = torch.randn(2,3,48,64)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            paths, members = [], []
            for k in ('classifier','spatial'):
                path = root/k/'best.pt'
                path.parent.mkdir()
                m = make_policy(k, actions).eval()
                saved = {'model':m.state_dict(), 'stats':stats, 'policy_type':k, 'epoch':2,
                         'train_trials':[1,2], 'val_trials':[3], 'quality_manifest_sha256':'audited',
                         'goal_distance_m':3.}
                torch.save(saved,path)
                paths.append(path)
                members.append(m)
            ref = root/'reference.pt'
            torch.save({**saved,'goal_distance_m':2.7},ref)
            target = root/'selected'/'best.pt'
            export(paths, 'ensemble_mirror', ref, target)
            model, meta = load_policy(target)
            self.assertEqual(meta['goal_distance_m'],2.7)
            self.assertEqual(meta['training_mean_forward_m'],3.)
            with torch.no_grad():
                expected = torch.stack([m(x).softmax(-1) for m in members] +
                                       [m(x.flip([-1])).softmax(-1)[:,[0,2,1]] for m in members]).mean(0)
                torch.testing.assert_close(model(x).exp(), expected)


if __name__ == '__main__':
    unittest.main()
