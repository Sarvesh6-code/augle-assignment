"""PyTorch Dataset over a COCO JSON file, with an OpenCV preprocessing pipeline.

Geometry approach
-----------------
Every spatial step (letterbox resize, scale, rotation, translation, flip) is
a 3x3 affine matrix in *continuous* image coordinates, where pixel i covers
[i, i+1). The matrices are multiplied into one matrix M, so:

  * the image is resampled exactly once (one interpolation, less blur), and
  * boxes and polygons are moved with the same M, so they cannot drift
    away from the pixels they describe.

cv2.warpAffine works in pixel-*index* coordinates (pixel centre at i, not
i + 0.5), so the matrix passed to OpenCV is T(-0.5) @ M @ T(+0.5). Skipping
this shifts every box by up to half a pixel per transform.
"""
import math
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from coco_utils import load_coco

PAD_VALUE = (114, 114, 114)


# --------------------------------------------------------------------------
# Affine helpers (continuous coordinates, 3x3 homogeneous matrices)
# --------------------------------------------------------------------------
def translation(tx, ty):
    return np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]], dtype=np.float64)


def scaling(sx, sy):
    return np.array([[sx, 0, 0], [0, sy, 0], [0, 0, 1]], dtype=np.float64)


def rotation(deg):
    """Counter-clockwise rotation as seen on screen (y axis points down)."""
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]], dtype=np.float64)


def to_opencv_matrix(m):
    """Convert a continuous-coordinate matrix to cv2.warpAffine's 2x3 form."""
    return (translation(-0.5, -0.5) @ m @ translation(0.5, 0.5))[:2]


def transform_points(points, m):
    """Apply 3x3 matrix m to an (N, 2) array of continuous coordinates."""
    if len(points) == 0:
        return points.reshape(0, 2)
    homo = np.hstack([points, np.ones((len(points), 1))])
    return (homo @ m.T)[:, :2]


def transform_boxes(boxes, m, size, min_visible=0.25, min_side=2.0):
    """Move xyxy boxes through m, then clip to the output canvas.

    All four corners are transformed and the tightest axis-aligned box around
    them is taken: under rotation a box's corners stop being its extremes.
    Boxes mostly pushed off the canvas (< min_visible of their area left)
    or squashed below min_side pixels are dropped. Returns (boxes, keep_mask).
    """
    if len(boxes) == 0:
        return boxes.reshape(0, 4), np.zeros(0, dtype=bool)
    x0, y0, x1, y1 = boxes.T
    corners = np.stack([np.stack([x0, y0], 1), np.stack([x1, y0], 1),
                        np.stack([x1, y1], 1), np.stack([x0, y1], 1)], 1)  # (N, 4, 2)
    moved = transform_points(corners.reshape(-1, 2), m).reshape(-1, 4, 2)
    out = np.concatenate([moved.min(1), moved.max(1)], 1)  # (N, 4) xyxy
    area_before = (out[:, 2] - out[:, 0]) * (out[:, 3] - out[:, 1])
    out[:, 0::2] = out[:, 0::2].clip(0, size)
    out[:, 1::2] = out[:, 1::2].clip(0, size)
    w, h = out[:, 2] - out[:, 0], out[:, 3] - out[:, 1]
    keep = (w >= min_side) & (h >= min_side) & (w * h >= min_visible * area_before)
    return out[keep].astype(np.float32), keep


# --------------------------------------------------------------------------
# Preprocessing pipeline
# --------------------------------------------------------------------------
class Preprocessor:
    """Letterbox resize + optional random affine + normalisation.

    Letterboxing keeps the aspect ratio (no stretching), which matters for
    box geometry: a stretched chip would not look like a chip any more.
    """

    def __init__(self, size=224, augment=False, mean=(0.5, 0.5, 0.5), std=(0.25, 0.25, 0.25),
                 max_rotation=15.0, scale_range=(0.85, 1.15), max_translate=0.08,
                 flip_prob=0.5, rng=None):
        self.size = size
        self.augment = augment
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)
        self.max_rotation = max_rotation
        self.scale_range = scale_range
        self.max_translate = max_translate
        self.flip_prob = flip_prob
        self.rng = rng or random.Random()

    def letterbox_matrix(self, w, h):
        s = self.size / max(w, h)
        pad_x = (self.size - w * s) / 2
        pad_y = (self.size - h * s) / 2
        return translation(pad_x, pad_y) @ scaling(s, s)

    def augment_matrix(self):
        """Random flip/rotate/scale about the canvas centre, then translate."""
        c = self.size / 2
        angle = self.rng.uniform(-self.max_rotation, self.max_rotation)
        scale = self.rng.uniform(*self.scale_range)
        tx = self.rng.uniform(-self.max_translate, self.max_translate) * self.size
        ty = self.rng.uniform(-self.max_translate, self.max_translate) * self.size
        flip = scaling(-1, 1) if self.rng.random() < self.flip_prob else np.eye(3)
        return (translation(c + tx, c + ty) @ rotation(angle) @ scaling(scale, scale)
                @ flip @ translation(-c, -c))

    def build_matrix(self, w, h):
        m = self.letterbox_matrix(w, h)
        if self.augment:
            m = self.augment_matrix() @ m
        return m

    def normalize(self, img_rgb_uint8):
        img = img_rgb_uint8.astype(np.float32) / 255.0
        return (img - self.mean) / self.std

    def __call__(self, img, boxes, labels, polygons=None):
        """img: HxWx3 RGB uint8, boxes: (N,4) xyxy, labels: (N,).

        polygons: optional list (one entry per box) of lists of flat
        [x0, y0, x1, y1, ...] COCO polygons; moved with the same matrix.
        """
        h, w = img.shape[:2]
        m = self.build_matrix(w, h)
        warped = cv2.warpAffine(img, to_opencv_matrix(m), (self.size, self.size),
                                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                                borderValue=PAD_VALUE)
        new_boxes, keep = transform_boxes(boxes, m, self.size)
        new_labels = labels[keep]
        new_polys = None
        if polygons is not None:
            new_polys = []
            for poly_list, k in zip(polygons, keep):
                if not k:
                    continue
                new_polys.append([
                    transform_points(np.asarray(p, np.float64).reshape(-1, 2), m)
                    .clip(0, self.size).reshape(-1).tolist()
                    for p in poly_list])
        return self.normalize(warped), new_boxes, new_labels, new_polys, m


# --------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------
class CocoDetectionDataset(Dataset):
    """Reads a COCO JSON file and yields (image_tensor, target_dict).

    target_dict has:
        boxes   float32 (N, 4) xyxy in pixels of the output canvas
        labels  int64 (N,) contiguous class indices 0..C-1
        image_id
    """

    def __init__(self, ann_file, image_dir, image_ids=None, preprocessor=None):
        self.coco = load_coco(ann_file)  # schema is validated on load
        self.image_dir = Path(image_dir)
        self.images = {img["id"]: img for img in self.coco["images"]}
        self.cat_ids = sorted(c["id"] for c in self.coco["categories"])
        self.cat_to_idx = {cid: i for i, cid in enumerate(self.cat_ids)}
        self.class_names = [c["name"] for c in sorted(self.coco["categories"],
                                                      key=lambda c: c["id"])]
        self.anns = defaultdict(list)
        for ann in self.coco["annotations"]:
            self.anns[ann["image_id"]].append(ann)
        self.ids = list(image_ids) if image_ids is not None else sorted(self.images)
        self.pre = preprocessor or Preprocessor()

    @property
    def num_classes(self):
        return len(self.cat_ids)

    def __len__(self):
        return len(self.ids)

    def load_raw(self, image_id):
        """Return the RGB image plus xyxy boxes and class indices, untransformed."""
        info = self.images[image_id]
        path = self.image_dir / info["file_name"]
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        anns = self.anns[image_id]
        boxes = np.array([[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2],
                           a["bbox"][1] + a["bbox"][3]] for a in anns],
                         dtype=np.float64).reshape(-1, 4)
        labels = np.array([self.cat_to_idx[a["category_id"]] for a in anns], dtype=np.int64)
        polygons = None
        if anns and all(isinstance(a.get("segmentation"), list) and a["segmentation"]
                        for a in anns):
            polygons = [a["segmentation"] for a in anns]
        return img, boxes, labels, polygons

    def __getitem__(self, idx):
        image_id = self.ids[idx]
        img, boxes, labels, polygons = self.load_raw(image_id)
        img, boxes, labels, _, _ = self.pre(img, boxes, labels, polygons)
        tensor = torch.from_numpy(img.transpose(2, 0, 1).copy())  # HWC -> CHW
        target = {"boxes": torch.from_numpy(boxes).float(),
                  "labels": torch.from_numpy(labels).long(),
                  "image_id": image_id}
        return tensor, target


def collate_fn(batch):
    """Images share a size and are stacked; targets vary in length so stay a list."""
    images, targets = zip(*batch)
    return torch.stack(images), list(targets)


def compute_channel_stats(dataset):
    """Per-channel mean/std over letterboxed, un-augmented images.

    The model is trained from scratch, so ImageNet statistics have no special
    meaning here; we normalise with this dataset's own statistics instead.
    Padding pixels are excluded.
    """
    pre = Preprocessor(size=dataset.pre.size, augment=False, mean=(0, 0, 0), std=(1, 1, 1))
    total, total_sq, count = np.zeros(3), np.zeros(3), 0
    for image_id in dataset.ids:
        img, boxes, labels, _ = dataset.load_raw(image_id)
        h, w = img.shape[:2]
        warped = cv2.warpAffine(img, to_opencv_matrix(pre.letterbox_matrix(w, h)),
                                (pre.size, pre.size), borderValue=PAD_VALUE)
        mask = cv2.warpAffine(np.ones((h, w), np.uint8), to_opencv_matrix(pre.letterbox_matrix(w, h)),
                              (pre.size, pre.size), flags=cv2.INTER_NEAREST) > 0
        px = warped[mask].astype(np.float64) / 255.0
        total += px.sum(0)
        total_sq += (px ** 2).sum(0)
        count += len(px)
    mean = total / count
    std = np.sqrt(np.maximum(total_sq / count - mean ** 2, 1e-12))
    return tuple(mean.tolist()), tuple(std.tolist())


def denormalize(tensor, mean, std):
    """CHW normalised tensor -> HWC uint8 RGB array (for visualisation)."""
    img = tensor.detach().cpu().numpy().transpose(1, 2, 0)
    img = img * np.asarray(std, np.float32) + np.asarray(mean, np.float32)
    return (img.clip(0, 1) * 255).astype(np.uint8)


def draw_boxes(img_rgb, boxes, labels, class_names):
    """Draw xyxy boxes on a copy of an RGB uint8 image."""
    colors = [(255, 80, 80), (80, 200, 80), (80, 120, 255), (240, 200, 40)]
    out = np.ascontiguousarray(img_rgb.copy())
    for box, label in zip(boxes, labels):
        x0, y0, x1, y1 = [int(round(float(v))) for v in box]
        color = colors[int(label) % len(colors)]
        cv2.rectangle(out, (x0, y0), (x1, y1), color, 1)
        cv2.putText(out, class_names[int(label)], (x0, max(y0 - 2, 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1, cv2.LINE_AA)
    return out
