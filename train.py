"""Phase 2: train a custom CNN on the auto-labelled COCO dataset.

Task: given an image, the network predicts
  1. which classes are present (multi-label classification), and
  2. the box of the largest object in the image (single-box regression).

This makes the network learn both "what" and "where" while still training
reliably on ~150 images. A full multi-object detector needs far more data.

Usage:
    python train.py --epochs 40
    tensorboard --logdir runs
"""
import argparse
import json
import logging
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from dataset import (CocoDetectionDataset, Preprocessor, collate_fn, compute_channel_stats,
                     denormalize, draw_boxes)

LOG = logging.getLogger("train")


# --------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def split_ids(ids, val_fraction, seed):
    ids = sorted(ids)
    random.Random(seed).shuffle(ids)
    n_val = max(1, int(round(len(ids) * val_fraction)))
    return ids[n_val:], ids[:n_val]


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
class ResidualBlock(nn.Module):
    """Two 3x3 convs with a skip connection (1x1 projection when shapes change)."""

    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.shortcut = nn.Identity()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, stride, bias=False),
                                          nn.BatchNorm2d(out_ch))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


class PCBNet(nn.Module):
    """Small residual CNN built from scratch (no pretrained backbone).

    224 -> stem /2 -> 112 -> stages /1,/2,/2,/2 -> 14x14x256 -> global pool.
    See README for the reasoning behind depth, kernel sizes and skips.
    """

    def __init__(self, num_classes, widths=(32, 64, 128, 256), dropout=0.3):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, widths[0], 5, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(widths[0]), nn.ReLU(inplace=True))
        layers, in_ch = [], widths[0]
        for i, w in enumerate(widths):
            stride = 1 if i == 0 else 2
            layers += [ResidualBlock(in_ch, w, stride), ResidualBlock(w, w, 1)]
            in_ch = w
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.cls_head = nn.Linear(in_ch, num_classes)
        self.box_head = nn.Sequential(nn.Linear(in_ch, 128), nn.ReLU(inplace=True),
                                      nn.Linear(128, 4))
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        # Zero-init the last BN of each block so every block starts as identity:
        # this keeps early gradients well behaved when training from scratch.
        for m in self.modules():
            if isinstance(m, ResidualBlock):
                nn.init.zeros_(m.bn2.weight)

    def forward(self, x):
        feat = self.dropout(torch.flatten(self.pool(self.features(self.stem(x))), 1))
        logits = self.cls_head(feat)
        cxcywh = torch.sigmoid(self.box_head(feat))  # normalised to [0, 1]
        return logits, cxcywh_to_xyxy(cxcywh)


def cxcywh_to_xyxy(b):
    cx, cy, w, h = b.unbind(-1)
    return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1)


# --------------------------------------------------------------------------
# Loss
# --------------------------------------------------------------------------
def generalized_iou(a, b, eps=1e-7):
    """Element-wise GIoU between two (N, 4) xyxy box tensors."""
    area_a = (a[:, 2] - a[:, 0]).clamp(min=0) * (a[:, 3] - a[:, 1]).clamp(min=0)
    area_b = (b[:, 2] - b[:, 0]).clamp(min=0) * (b[:, 3] - b[:, 1]).clamp(min=0)
    lt = torch.max(a[:, :2], b[:, :2])
    rb = torch.min(a[:, 2:], b[:, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    union = area_a + area_b - inter
    iou = inter / (union + eps)
    lt_c = torch.min(a[:, :2], b[:, :2])
    rb_c = torch.max(a[:, 2:], b[:, 2:])
    area_c = (rb_c - lt_c).clamp(min=0).prod(-1)
    return iou - (area_c - union) / (area_c + eps), iou


class PCBLoss(nn.Module):
    """Weighted BCE for class presence + L1 + GIoU for the main box.

    * pos_weight counters class imbalance (rare classes get a larger push).
    * L1 alone treats a 5px error on a tiny box the same as on a huge box;
      GIoU is scale-invariant and still gives a gradient when boxes do not
      overlap, so the two complement each other.
    * Box terms are averaged only over images that actually have a box.
    """

    def __init__(self, pos_weight, l1_weight=2.0, giou_weight=1.0):
        super().__init__()
        self.register_buffer("pos_weight", pos_weight)
        self.l1_weight = l1_weight
        self.giou_weight = giou_weight

    def forward(self, logits, pred_boxes, cls_target, box_target, has_box):
        cls_loss = F.binary_cross_entropy_with_logits(logits, cls_target,
                                                      pos_weight=self.pos_weight)
        if has_box.any():
            p, t = pred_boxes[has_box], box_target[has_box]
            l1 = F.l1_loss(p, t)
            giou, _ = generalized_iou(p, t)
            giou_loss = (1 - giou).mean()
        else:
            l1 = giou_loss = logits.new_zeros(())
        total = cls_loss + self.l1_weight * l1 + self.giou_weight * giou_loss
        return total, {"cls": cls_loss.item(), "l1": l1.item(), "giou": giou_loss.item()}


def build_targets(targets, num_classes, img_size, device):
    """Turn per-image box lists into fixed-size tensors for the loss."""
    n = len(targets)
    cls_t = torch.zeros(n, num_classes)
    box_t = torch.zeros(n, 4)
    has_box = torch.zeros(n, dtype=torch.bool)
    for i, t in enumerate(targets):
        if len(t["labels"]) == 0:
            continue
        cls_t[i, t["labels"].unique()] = 1.0
        boxes = t["boxes"]
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        box_t[i] = boxes[areas.argmax()] / img_size
        has_box[i] = True
    return cls_t.to(device), box_t.to(device), has_box.to(device)


def class_pos_weight(dataset):
    """neg/pos ratio per class over training images, clamped to a sane range."""
    pos = np.zeros(dataset.num_classes)
    for image_id in dataset.ids:
        present = {dataset.cat_to_idx[a["category_id"]] for a in dataset.anns[image_id]}
        for c in present:
            pos[c] += 1
    n = len(dataset.ids)
    weight = (n - pos) / np.maximum(pos, 1)
    return torch.tensor(weight.clip(0.5, 10.0), dtype=torch.float32)


# --------------------------------------------------------------------------
# Early stopping
# --------------------------------------------------------------------------
class EarlyStopping:
    def __init__(self, patience=8, min_delta=1e-3):
        self.patience = patience
        self.min_delta = min_delta
        self.best = float("inf")
        self.bad_epochs = 0

    def step(self, value):
        """Return True if value is a new best."""
        if value < self.best - self.min_delta:
            self.best = value
            self.bad_epochs = 0
            return True
        self.bad_epochs += 1
        return False

    @property
    def should_stop(self):
        return self.bad_epochs >= self.patience


# --------------------------------------------------------------------------
# Train / evaluate
# --------------------------------------------------------------------------
def train_one_epoch(model, loader, loss_fn, optimizer, device, num_classes, img_size, grad_clip):
    model.train()
    sums, batches = {"loss": 0.0, "cls": 0.0, "l1": 0.0, "giou": 0.0}, 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        cls_t, box_t, has_box = build_targets(targets, num_classes, img_size, device)

        optimizer.zero_grad(set_to_none=True)
        logits, boxes = model(images)
        loss, parts = loss_fn(logits, boxes, cls_t, box_t, has_box)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        sums["loss"] += loss.item()
        for k, v in parts.items():
            sums[k] += v
        batches += 1
    return {k: v / max(batches, 1) for k, v in sums.items()}


@torch.no_grad()
def evaluate(model, loader, loss_fn, device, num_classes, img_size):
    model.eval()
    total_loss, batches = 0.0, 0
    tp = fp = fn = 0
    ious = []
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        cls_t, box_t, has_box = build_targets(targets, num_classes, img_size, device)
        logits, boxes = model(images)
        loss, _ = loss_fn(logits, boxes, cls_t, box_t, has_box)
        total_loss += loss.item()
        batches += 1

        pred = (torch.sigmoid(logits) > 0.5).float()
        tp += (pred * cls_t).sum().item()
        fp += (pred * (1 - cls_t)).sum().item()
        fn += ((1 - pred) * cls_t).sum().item()
        if has_box.any():
            _, iou = generalized_iou(boxes[has_box], box_t[has_box])
            ious.extend(iou.tolist())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    return {"loss": total_loss / max(batches, 1), "f1": f1, "precision": precision,
            "recall": recall, "mean_iou": float(np.mean(ious)) if ious else 0.0}


def log_augmented_samples(writer, loader, mean, std, class_names, epoch, n=8):
    """Write a grid of augmented training images (with their boxes) to TensorBoard."""
    images, targets = next(iter(loader))
    drawn = []
    for img, t in list(zip(images, targets))[:n]:
        vis = draw_boxes(denormalize(img, mean, std), t["boxes"], t["labels"], class_names)
        drawn.append(torch.from_numpy(vis).permute(2, 0, 1))
    writer.add_images("augmented_samples", torch.stack(drawn), epoch, dataformats="NCHW")


def build_loaders(args):
    full = CocoDetectionDataset(args.ann_file, args.image_dir)
    train_ids, val_ids = split_ids(full.ids, args.val_fraction, args.seed)
    stats_ds = CocoDetectionDataset(args.ann_file, args.image_dir, train_ids,
                                    Preprocessor(args.img_size))
    mean, std = compute_channel_stats(stats_ds)
    LOG.info("train=%d val=%d  mean=%s std=%s", len(train_ids), len(val_ids),
             np.round(mean, 3), np.round(std, 3))

    train_ds = CocoDetectionDataset(
        args.ann_file, args.image_dir, train_ids,
        Preprocessor(args.img_size, augment=True, mean=mean, std=std,
                     rng=random.Random(args.seed)))
    val_ds = CocoDetectionDataset(args.ann_file, args.image_dir, val_ids,
                                  Preprocessor(args.img_size, augment=False, mean=mean, std=std))
    g = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              collate_fn=collate_fn, num_workers=args.workers, generator=g,
                              pin_memory=torch.cuda.is_available())
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            collate_fn=collate_fn, num_workers=args.workers)
    return train_ds, train_loader, val_loader, mean, std


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    LOG.info("device: %s", device)

    train_ds, train_loader, val_loader, mean, std = build_loaders(args)
    num_classes = train_ds.num_classes

    model = PCBNet(num_classes).to(device)
    LOG.info("PCBNet parameters: %.2fM", sum(p.numel() for p in model.parameters()) / 1e6)
    loss_fn = PCBLoss(class_pos_weight(train_ds)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    # Short linear warm-up, then cosine decay to a small floor.
    warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1,
                                               total_iters=args.warmup_epochs)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(args.epochs - args.warmup_epochs, 1), eta_min=args.lr * 0.01)
    scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, [warmup, cosine],
                                                      milestones=[args.warmup_epochs])
    stopper = EarlyStopping(args.patience)

    run_name = time.strftime("%Y%m%d-%H%M%S")
    writer = SummaryWriter(Path(args.log_dir) / run_name)
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = Path(args.metrics_file)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text("", encoding="utf-8")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_m = train_one_epoch(model, train_loader, loss_fn, optimizer, device,
                                  num_classes, args.img_size, args.grad_clip)
        val_m = evaluate(model, val_loader, loss_fn, device, num_classes, args.img_size)
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        improved = stopper.step(val_m["loss"])
        if improved:
            torch.save({"model": model.state_dict(), "epoch": epoch, "mean": mean, "std": std,
                        "class_names": train_ds.class_names, "args": vars(args)},
                       ckpt_dir / "best.pt")

        for k, v in train_m.items():
            writer.add_scalar(f"train/{k}", v, epoch)
        for k, v in val_m.items():
            writer.add_scalar(f"val/{k}", v, epoch)
        writer.add_scalar("lr", lr, epoch)
        log_augmented_samples(writer, train_loader, mean, std, train_ds.class_names, epoch)

        record = {"epoch": epoch, "lr": lr, "train": train_m, "val": val_m,
                  "best_val_loss": stopper.best, "improved": improved,
                  "seconds": round(time.time() - t0, 1)}
        with open(metrics_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        LOG.info("epoch %3d | lr %.2e | train %.4f | val %.4f | f1 %.3f | mIoU %.3f %s",
                 epoch, lr, train_m["loss"], val_m["loss"], val_m["f1"], val_m["mean_iou"],
                 "*" if improved else "")

        if stopper.should_stop:
            LOG.info("early stopping at epoch %d (no improvement for %d epochs)",
                     epoch, args.patience)
            with open(metrics_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"event": "early_stopping", "epoch": epoch,
                                    "best_val_loss": stopper.best}) + "\n")
            break

    writer.close()
    LOG.info("best val loss %.4f; checkpoint at %s", stopper.best, ckpt_dir / "best.pt")


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ann-file", type=Path, default=Path("data/annotations.json"))
    ap.add_argument("--image-dir", type=Path, default=Path("data/images"))
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--warmup-epochs", type=int, default=3)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--grad-clip", type=float, default=5.0)
    ap.add_argument("--val-fraction", type=float, default=0.2)
    ap.add_argument("--workers", type=int, default=0, help="0 is safest on Windows")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log-dir", default="runs")
    ap.add_argument("--ckpt-dir", default="checkpoints")
    ap.add_argument("--metrics-file", default="metrics/training_log.jsonl")
    return ap.parse_args()


if __name__ == "__main__":
    main()
