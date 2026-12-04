"""Phase 1: scrape circuit-board images with Playwright, then auto-label them
with Grounding DINO (zero-shot) and save the result as COCO JSON.

Images come from Wikimedia Commons, whose files are freely licensed, so the
dataset can be shared and reproduced.

Usage:
    python collect_and_annotate.py                   # scrape + annotate
    python collect_and_annotate.py --skip-scrape     # only re-annotate
"""
import argparse
import logging
import time
from pathlib import Path
from urllib.parse import quote_plus

import cv2
import numpy as np
import torch
from PIL import Image
from playwright.sync_api import sync_playwright
from torchvision.ops import batched_nms
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

from coco_utils import save_coco

LOG = logging.getLogger("collect")

SEARCH_QUERIES = [
    "printed circuit board",
    "circuit board components",
    "PCB electronics",
    "motherboard",
    "arduino board",
    "raspberry pi board",
    "electronic circuit closeup",
]
SEARCH_URL = (
    "https://commons.wikimedia.org/w/index.php?search={query}"
    "&title=Special:Search&ns6=1&fulltext=1&limit=100&offset={offset}"
)
# Generic client name; Wikimedia asks automated clients to identify themselves.
USER_AGENT = "pcb-dataset-builder/1.0 (educational project)"
ALLOWED_EXT = (".jpg", ".jpeg", ".png")
MIN_SIDE = 512        # "high resolution": shorter side must be at least this
MAX_SIDE = 1600       # downscale huge originals so annotation stays fast
MAX_ORIGINAL_BYTES = 6 * 1024 * 1024

MODEL_ID = "IDEA-Research/grounding-dino-tiny"
# Grounding DINO expects lower-case phrases separated by " . "
TEXT_PROMPT = "a circuit board. a chip. a capacitor."
CATEGORIES = [
    {"id": 1, "name": "circuit_board", "supercategory": "electronics"},
    {"id": 2, "name": "chip", "supercategory": "component"},
    {"id": 3, "name": "capacitor", "supercategory": "component"},
]


# --------------------------------------------------------------------------
# Scraping
# --------------------------------------------------------------------------
def thumb_to_candidates(src):
    """Turn a search-result thumbnail URL into download candidates.

    Thumbnails look like .../thumb/a/ab/Name.jpg/120px-Name.jpg. The original
    file is tried first (served from cache, not rate-limited like on-the-fly
    thumbnail rendering) as long as it is not huge; the 1280px rendition is
    the fallback.
    """
    url = "https:" + src if src.startswith("//") else src
    if "/thumb/" not in url:
        return []
    base, _ = url.rsplit("/", 1)
    name = base.rsplit("/", 1)[1]
    return [base.replace("/thumb/", "/"), f"{base}/1280px-{name}"]


def collect_thumbnail_urls(page, target):
    """Walk the Commons search result pages until we have enough candidates."""
    seen = []
    for query in SEARCH_QUERIES:
        for offset in range(0, 300, 100):
            page.goto(SEARCH_URL.format(query=quote_plus(query), offset=offset),
                      wait_until="domcontentloaded")
            srcs = page.eval_on_selector_all(
                "ul.mw-search-results img", "els => els.map(e => e.getAttribute('src'))")
            new = [s for s in srcs if s and s.lower().split("?")[0].endswith(ALLOWED_EXT)
                   and s not in seen]
            seen.extend(new)
            LOG.info("query=%r offset=%d -> %d new (total %d)", query, offset, len(new), len(seen))
            if not new:
                break
            if len(seen) >= target * 2:   # over-collect: some will be too small
                return seen
    return seen


def download_image(request, candidates):
    """Return a decoded BGR image or None if no candidate is usable."""
    for url in candidates:
        try:
            if "/thumb/" not in url:
                # Check the original's size before downloading it.
                head = request.head(url, timeout=15_000)
                size = int(head.headers.get("content-length", 0))
                if not head.ok or size == 0 or size > MAX_ORIGINAL_BYTES:
                    continue
            resp = request.get(url, timeout=30_000)
        except Exception as exc:  # network hiccup, try next candidate
            LOG.debug("download failed %s: %s", url, exc)
            continue
        if not resp.ok:
            continue
        data = np.frombuffer(resp.body(), dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is not None:
            return img
    return None


def scrape_images(out_dir, num_images, delay, channel=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = len(list(out_dir.glob("*.jpg")))
    with sync_playwright() as p:
        # channel="msedge" uses the system Edge install (Chromium engine).
        browser = p.chromium.launch(headless=True, channel=channel or None)
        context = browser.new_context(user_agent=USER_AGENT)
        page = context.new_page()
        thumbs = collect_thumbnail_urls(page, num_images)

        for src in thumbs:
            if saved >= num_images:
                break
            img = download_image(context.request, thumb_to_candidates(src))
            time.sleep(delay)  # be polite to the server
            if img is None:
                continue
            h, w = img.shape[:2]
            if min(h, w) < MIN_SIDE:
                continue
            scale = MAX_SIDE / max(h, w)
            if scale < 1:
                img = cv2.resize(img, (round(w * scale), round(h * scale)),
                                 interpolation=cv2.INTER_AREA)
            saved += 1
            cv2.imwrite(str(out_dir / f"pcb_{saved:04d}.jpg"), img,
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
            if saved % 10 == 0:
                LOG.info("saved %d / %d images", saved, num_images)
        browser.close()
    LOG.info("scraping finished: %d images in %s", saved, out_dir)
    return saved


# --------------------------------------------------------------------------
# Zero-shot annotation
# --------------------------------------------------------------------------
def phrase_to_category(phrase):
    """Map Grounding DINO's matched phrase back to one of our category ids."""
    phrase = phrase.lower()
    if "chip" in phrase:
        return 2
    if "capacitor" in phrase:
        return 3
    if "circuit" in phrase or "board" in phrase:
        return 1
    return None


def detect(model, processor, image, device, box_thr, text_thr, nms_iou):
    """Run Grounding DINO on one PIL image and return (boxes_xyxy, cat_ids, scores)."""
    w, h = image.size
    inputs = processor(images=image, text=TEXT_PROMPT, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    result = processor.post_process_grounded_object_detection(
        outputs, inputs.input_ids, box_threshold=box_thr, text_threshold=text_thr,
        target_sizes=[(h, w)])[0]

    boxes, cats, scores = [], [], []
    for box, phrase, score in zip(result["boxes"], result["labels"], result["scores"]):
        cat = phrase_to_category(phrase)
        if cat is not None:
            boxes.append(box.cpu())
            cats.append(cat)
            scores.append(float(score))
    if not boxes:
        return [], [], []

    boxes_t = torch.stack(boxes).float()
    boxes_t[:, 0::2] = boxes_t[:, 0::2].clamp(0, w)
    boxes_t[:, 1::2] = boxes_t[:, 1::2].clamp(0, h)
    # Grounding DINO often returns near-duplicates; suppress them per class.
    keep = batched_nms(boxes_t, torch.tensor(scores), torch.tensor(cats), nms_iou)
    keep = keep.tolist()
    return [boxes_t[i].tolist() for i in keep], [cats[i] for i in keep], [scores[i] for i in keep]


def annotate_images(image_dir, out_json, box_thr, text_thr, nms_iou):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    LOG.info("loading %s on %s", MODEL_ID, device)
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL_ID).to(device).eval()

    coco = {
        "info": {"description": "PCB dataset, auto-labelled with Grounding DINO",
                 "model": MODEL_ID, "prompt": TEXT_PROMPT,
                 "box_threshold": box_thr, "text_threshold": text_thr},
        "images": [], "annotations": [], "categories": CATEGORIES,
    }
    ann_id = 1
    paths = sorted(image_dir.glob("*.jpg"))
    for img_id, path in enumerate(paths, start=1):
        image = Image.open(path).convert("RGB")
        w, h = image.size
        coco["images"].append({"id": img_id, "file_name": path.name, "width": w, "height": h})

        boxes, cats, scores = detect(model, processor, image, device, box_thr, text_thr, nms_iou)
        for (x0, y0, x1, y1), cat, score in zip(boxes, cats, scores):
            # Round first, then derive area from the rounded box, so the
            # stored area is exactly consistent with the stored bbox.
            bbox = [round(x0, 2), round(y0, 2), round(x1 - x0, 2), round(y1 - y0, 2)]
            if bbox[2] < 1 or bbox[3] < 1:
                continue
            coco["annotations"].append({
                "id": ann_id, "image_id": img_id, "category_id": cat,
                "bbox": bbox, "area": round(bbox[2] * bbox[3], 2),
                "iscrowd": 0, "score": round(score, 4),
            })
            ann_id += 1
        if img_id % 10 == 0:
            LOG.info("annotated %d / %d images (%d boxes so far)", img_id, len(paths), ann_id - 1)

    save_coco(coco, out_json)   # validates the schema before writing
    LOG.info("wrote %s: %d images, %d annotations (schema valid)",
             out_json, len(coco["images"]), len(coco["annotations"]))


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image-dir", type=Path, default=Path("data/images"))
    ap.add_argument("--out-json", type=Path, default=Path("data/annotations.json"))
    ap.add_argument("--num-images", type=int, default=160)
    ap.add_argument("--delay", type=float, default=0.3, help="seconds between downloads")
    ap.add_argument("--box-threshold", type=float, default=0.30)
    ap.add_argument("--text-threshold", type=float, default=0.25)
    ap.add_argument("--nms-iou", type=float, default=0.5)
    ap.add_argument("--skip-scrape", action="store_true")
    ap.add_argument("--browser-channel", default="msedge",
                    help="Playwright channel: msedge, chrome, or '' for bundled Chromium")
    return ap.parse_args()


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    if not args.skip_scrape:
        scrape_images(args.image_dir, args.num_images, args.delay, args.browser_channel)
    annotate_images(args.image_dir, args.out_json, args.box_threshold,
                    args.text_threshold, args.nms_iou)


if __name__ == "__main__":
    main()
