"""Small helpers for loading and validating COCO-format annotation files.

Kept separate from the scraper so that dataset.py and llm_auditor.py can
import them without pulling in Playwright or transformers.
"""
import json
from pathlib import Path

REQUIRED_TOP_KEYS = ("images", "annotations", "categories")
REQUIRED_IMAGE_KEYS = ("id", "file_name", "width", "height")
REQUIRED_ANN_KEYS = ("id", "image_id", "category_id", "bbox", "area", "iscrowd")


class CocoValidationError(ValueError):
    """Raised when an annotation file does not follow the COCO schema."""


def load_coco(path, validate=True):
    """Read a COCO JSON file and (optionally) validate it."""
    with open(path, "r", encoding="utf-8") as f:
        coco = json.load(f)
    if validate:
        validate_coco(coco)
    return coco


def save_coco(coco, path):
    """Validate first, then write. We never write a broken file."""
    validate_coco(coco)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(coco, f, indent=2)


def validate_coco(coco):
    """Check the parts of the COCO detection schema that training relies on.

    Collects every problem instead of stopping at the first one, so a bad
    file can be fixed in a single pass.
    """
    problems = []

    for key in REQUIRED_TOP_KEYS:
        if not isinstance(coco.get(key), list):
            problems.append(f"top-level '{key}' must be a list")
    if problems:
        raise CocoValidationError("; ".join(problems))

    images = {}
    for img in coco["images"]:
        missing = [k for k in REQUIRED_IMAGE_KEYS if k not in img]
        if missing:
            problems.append(f"image {img.get('id')} missing {missing}")
            continue
        if img["id"] in images:
            problems.append(f"duplicate image id {img['id']}")
        if img["width"] <= 0 or img["height"] <= 0:
            problems.append(f"image {img['id']} has non-positive size")
        images[img["id"]] = img

    cat_ids = set()
    for cat in coco["categories"]:
        if "id" not in cat or "name" not in cat:
            problems.append(f"category missing id/name: {cat}")
            continue
        if cat["id"] in cat_ids:
            problems.append(f"duplicate category id {cat['id']}")
        cat_ids.add(cat["id"])

    ann_ids = set()
    for ann in coco["annotations"]:
        missing = [k for k in REQUIRED_ANN_KEYS if k not in ann]
        if missing:
            problems.append(f"annotation {ann.get('id')} missing {missing}")
            continue
        if ann["id"] in ann_ids:
            problems.append(f"duplicate annotation id {ann['id']}")
        ann_ids.add(ann["id"])
        if ann["image_id"] not in images:
            problems.append(f"annotation {ann['id']} -> unknown image {ann['image_id']}")
            continue
        if ann["category_id"] not in cat_ids:
            problems.append(f"annotation {ann['id']} -> unknown category {ann['category_id']}")

        bbox = ann["bbox"]
        if not (isinstance(bbox, list) and len(bbox) == 4):
            problems.append(f"annotation {ann['id']} bbox must be [x, y, w, h]")
            continue
        x, y, w, h = bbox
        img = images[ann["image_id"]]
        if w <= 0 or h <= 0:
            problems.append(f"annotation {ann['id']} has non-positive box size")
        # Allow half a pixel of slack for float rounding.
        if x < -0.5 or y < -0.5 or x + w > img["width"] + 0.5 or y + h > img["height"] + 0.5:
            problems.append(f"annotation {ann['id']} bbox outside image {img['id']}")
        if abs(ann["area"] - w * h) > 1.0 and "segmentation" not in ann:
            problems.append(f"annotation {ann['id']} area does not match bbox")

    if problems:
        preview = "; ".join(problems[:20])
        more = f" (+{len(problems) - 20} more)" if len(problems) > 20 else ""
        raise CocoValidationError(preview + more)
    return True


def xywh_to_xyxy(bbox):
    x, y, w, h = bbox
    return [x, y, x + w, y + h]
