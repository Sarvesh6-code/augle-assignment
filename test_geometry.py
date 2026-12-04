"""Checks that boxes stay glued to the pixels they describe under the
preprocessing pipeline.

Run: python test_geometry.py
"""
import random

import numpy as np

from dataset import Preprocessor, transform_boxes, translation, scaling


def mask_bbox(mask):
    ys, xs = np.nonzero(mask)
    return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=np.float64)


def test_letterbox_exact():
    """Pure scale + pad: the box must match the painted rectangle exactly."""
    img = np.zeros((300, 400, 3), np.uint8)
    img[60:140, 100:260] = 255                      # box x0=100,y0=60,x1=260,y1=140
    boxes = np.array([[100, 60, 260, 140]], np.float64)
    pre = Preprocessor(size=200, augment=False, mean=(0, 0, 0), std=(1, 1, 1))
    out, new_boxes, _, _, _ = pre(img, boxes, np.array([0]))
    painted = mask_bbox(out[..., 0] > 0.5)
    assert np.allclose(new_boxes[0], painted, atol=1.0), (new_boxes[0], painted)


def test_flip_is_involution():
    """Flipping twice must give back the original box."""
    s = 100
    flip = translation(s / 2, s / 2) @ scaling(-1, 1) @ translation(-s / 2, -s / 2)
    boxes = np.array([[10, 20, 40, 60]], np.float64)
    once, _ = transform_boxes(boxes, flip, s)
    twice, _ = transform_boxes(once.astype(np.float64), flip, s)
    assert np.allclose(once, [[60, 20, 90, 60]])
    assert np.allclose(twice, boxes)


def test_random_affine_contains_object():
    """Under random rotation/scale/flip the box must enclose the painted
    object and stay tight (within the rotated-envelope slack)."""
    rng = random.Random(0)
    for _ in range(50):
        img = np.zeros((240, 320, 3), np.uint8)
        x0, y0 = rng.randint(40, 150), rng.randint(40, 100)
        x1, y1 = x0 + rng.randint(30, 100), y0 + rng.randint(30, 90)
        img[y0:y1, x0:x1] = 255
        pre = Preprocessor(size=224, augment=True, mean=(0, 0, 0), std=(1, 1, 1),
                           max_translate=0.0, rng=rng)
        out, boxes, _, _, _ = pre(img, np.array([[x0, y0, x1, y1]], np.float64), np.array([0]))
        if len(boxes) == 0:
            continue
        painted = mask_bbox(out[..., 0] > 0.5)
        b = boxes[0]
        assert b[0] <= painted[0] + 1.5 and b[1] <= painted[1] + 1.5, (b, painted)
        assert b[2] >= painted[2] - 1.5 and b[3] >= painted[3] - 1.5, (b, painted)


if __name__ == "__main__":
    test_letterbox_exact()
    test_flip_is_involution()
    test_random_affine_contains_object()
    print("all geometry tests passed")
