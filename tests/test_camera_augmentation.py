"""Offline checks for camera augmentation and paired color evaluation."""

import unittest

import cv2
import numpy as np
import torch

from crazyflie_il.camera_augmentation import AUGMENTATION_PROFILES, appearance_views, recolor_poles
from crazyflie_il.dataloader import _image_transform
from crazyflie_il.evaluate_policies import EvaluationViews


class CameraAugmentationTest(unittest.TestCase):
    def setUp(self):
        self.rgb = np.full((144, 256, 3), [135, 142, 135], dtype=np.uint8)
        self.rgb[15:119, 40:55] = [20, 56, 185]
        self.rgb[15:119, 55:70] = [155, 48, 117]
        self.rgb[62:66] = 30  # A guard in front of both poles.
        self.rgb[122:130, 120:210] = [20, 56, 185]  # Horizontal receiver artifact.

    def test_red_poles_preserve_boundaries_and_shading(self):
        original = self.rgb.copy()
        red, mask = recolor_poles(self.rgb, 0)
        self.assertTrue(mask[44, 47] and mask[48, 60])
        self.assertFalse(mask[63, 47] or mask[125, 160] or mask[0, 0])
        np.testing.assert_array_equal(original, self.rgb)
        np.testing.assert_array_equal(red[~mask], self.rgb[~mask])
        hsv_red, hsv_source = [cv2.cvtColor(im, cv2.COLOR_RGB2HSV) for im in (red, self.rgb)]
        np.testing.assert_array_equal(hsv_red[..., 0][mask], 0)
        np.testing.assert_allclose(hsv_red[..., 1:][mask], hsv_source[..., 1:][mask], atol=1)

    def test_synthetic_views_and_clean_deployment_input(self):
        size = (144, 256)
        views, changed = EvaluationViews(size)(self.rgb)
        expected = _image_transform(size)(self.rgb)
        self.assertTrue(torch.equal(views['clean'], expected))
        self.assertFalse(changed['clean'])
        self.assertTrue(changed['red'])
        for profile in AUGMENTATION_PROFILES:
            self.assertTrue(torch.equal(_image_transform(size, False, profile)(self.rgb), expected))
            torch.manual_seed(74)
            image = _image_transform(size, True, profile)(self.rgb)
            self.assertEqual(image.shape, expected.shape)
            self.assertTrue(torch.isfinite(image).all())
        first, second = appearance_views(self.rgb), appearance_views(self.rgb)
        for name in first:
            np.testing.assert_array_equal(first[name], second[name])

    def test_no_candidate_does_not_manufacture_an_obstacle(self):
        background = np.full(self.rgb.shape, [160, 165, 160], dtype=np.uint8)
        views, changed = EvaluationViews((144, 256))(background)
        self.assertTrue(torch.equal(views['red'], views['clean']))
        self.assertFalse(changed['red'] or changed['green'])

    def test_two_separated_poles_can_have_distinct_colors_across_a_guard(self):
        image = self.rgb.copy()
        image[15:119, 88:103] = [20, 56, 185]
        image[62:66] = 30
        mixed, mask = recolor_poles(image, [0, 60], separate=True)
        hue = cv2.cvtColor(mixed, cv2.COLOR_RGB2HSV)[:, :, 0]
        self.assertEqual((hue[45, 45], hue[80, 45]), (0, 0))
        self.assertEqual((hue[45, 95], hue[80, 95]), (60, 60))
        np.testing.assert_array_equal(mixed[~mask], image[~mask])


if __name__ == '__main__':
    unittest.main()
