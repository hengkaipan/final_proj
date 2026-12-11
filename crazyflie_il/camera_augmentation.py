"""Appearance-only augmentation of the fixed-camera indoor pole course, in RGB."""
import cv2
import numpy as np
from PIL import Image
import torch

AUGMENTATION_PROFILES = ("standard", "wide_hue", "pole_color", "pole_camera", "pole_mixed")


def pole_mask(hsv):
    """Approximate vertical blue, teal, purple and pink/red poles in resized images."""
    h, s, v = cv2.split(hsv)
    height, width = h.shape
    # A dark horizontal prop guard can interrupt a pole. Link only vertical gaps.
    k = max(3, int(round(height * .055)) | 1)
    mask = np.zeros(h.shape, dtype=bool)
    # Separate hue families so a blue pole touching a pink wall stays distinct.
    for family in ((h >= 83) & (h <= 134), (h > 134) | (h <= 8)):
        color = (family & (s >= 43) & (v >= 28)).astype(np.uint8)
        candidates = cv2.morphologyEx(color, cv2.MORPH_CLOSE, np.ones((k, 1), np.uint8))
        candidates = cv2.morphologyEx(candidates, cv2.MORPH_OPEN, np.ones((3, 1), np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(candidates, connectivity=8)
        keep = np.zeros(count, dtype=bool)
        for i in range(1, count):
            _, _, w, tall, area = stats[i]
            keep[i] = (tall >= .12 * height and w >= 2 and w <= .48 * width
                       and tall >= 1.25 * w and area >= .22 * tall * w)
        mask |= keep[labels] & color.astype(bool)
    return mask


def recolor_poles(rgb, target_hue, *, separate=False):
    """Set hue of candidate pole pixels; keep their saturation/value and other RGB pixels."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask = pole_mask(hsv)
    if separate:
        # Fragments above and below a horizontal guard share the same color.
        # Poles overlapping in horizontal projection also share one color.
        columns = mask.any(axis=0)
        groups = np.cumsum(columns & ~np.r_[False, columns[:-1]])
        hues = np.asarray(target_hue, dtype=np.uint8).reshape(-1)
        if not len(hues):
            raise ValueError("Specify at least one pole hue")
        column_hue = hues[(groups - 1) % len(hues)]
        hsv[:, :, 0][mask] = np.broadcast_to(column_hue, mask.shape)[mask]
    else:
        hsv[:, :, 0][mask] = target_hue
    result = rgb.copy()
    result[mask] = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[mask]
    return result, mask


def change_exposure(rgb, gamma):
    lut = np.round(255 * (np.arange(256) / 255.) ** gamma).astype(np.uint8)
    return cv2.LUT(rgb, lut)


class RandomPoleColor:
    def __init__(self, mixed=False):
        self.mixed = mixed

    def __call__(self, image):
        if torch.rand(()).item() >= .65:
            return image
        separate = self.mixed and torch.rand(()).item() < .5
        hue = torch.randint(180, (image.width,)).numpy() if separate else torch.randint(180, ()).item()
        rgb, _ = recolor_poles(np.asarray(image), hue, separate=separate)
        return Image.fromarray(rgb)


class RandomCameraAppearance:
    def __call__(self, image):
        rgb = np.asarray(image)
        if torch.rand(()).item() < .45:
            rgb = change_exposure(rgb, torch.empty(()).uniform_(.65, 1.65).item())
        if torch.rand(()).item() < .20:
            sigma = torch.empty(()).uniform_(.4, 1.2).item()
            rgb = cv2.GaussianBlur(rgb, (5, 5), sigma)
        if torch.rand(()).item() < .15:
            rgb = cv2.cvtColor(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
        return Image.fromarray(rgb)


def appearance_views(rgb, include_mixed=False):
    """Fixed paired camera conditions, all sharing the same pixel geometry."""
    red, mask = recolor_poles(rgb, 0)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hsv[:, :, 0][mask] = 60
    green = rgb.copy()
    green[mask] = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[mask]
    views = {
        "clean": rgb, "red": red, "green": green, "dim": change_exposure(rgb, 1.6),
        "blur": cv2.GaussianBlur(rgb, (5, 5), 1.1), "red_dim": change_exposure(red, 1.6),
    }
    if include_mixed:
        views["mixed"] = recolor_poles(rgb, [0, 60, 115], separate=True)[0]
    return views
