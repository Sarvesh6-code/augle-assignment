# PCB Data Pipeline: Auto-Labelling, Custom CNN and RAG Auditor

An end-to-end pipeline for printed circuit board (PCB) images:

1. **Collect and annotate:** Playwright scrapes freely licensed PCB photos from
   Wikimedia Commons. Grounding DINO labels them zero-shot, and the labels are
   saved as validated COCO JSON.
2. **Train:** a residual CNN written from scratch is trained with a manual
   PyTorch loop, a custom loss, an LR schedule and early stopping, and logged to TensorBoard.
3. **Audit:** a RAG agent (local Ollama LLM) answers questions about dataset
   health. It uses retrieved chunks for context and Python tools for exact numbers.

```
Wikimedia Commons --Playwright--> data/images/*.jpg
        |
        v  Grounding DINO (zero-shot) + per-class NMS
data/annotations.json (COCO, schema-validated)
        |                                   |
        v  dataset.py (OpenCV affine)       v
train.py --> checkpoints/best.pt    llm_auditor.py <-- metrics/training_log.jsonl
        --> runs/ (TensorBoard)      (chunks -> embeddings -> retrieval + tool calls)
```

## Setup

Tested on Windows 11 with Python 3.11.

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m playwright install chromium

# Phase 3 runs a local LLM through Ollama (https://ollama.com)
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
```

## Running the pipeline

```bash
python collect_and_annotate.py --num-images 160   # ~10 min scrape + annotate
python train.py --epochs 40                       # writes runs/, checkpoints/, metrics/
tensorboard --logdir runs                         # loss curves + augmented samples
python llm_auditor.py --demo                      # writes outputs/auditor_demo.md
python llm_auditor.py --query "Which class has the smallest boxes?"
```

Every script takes `--help`. Seeds are fixed (`--seed 42`) and every
dependency is pinned in `requirements.txt`.

## Phase 1: collection and annotation (`collect_and_annotate.py`)

* **Browser:** headless Chromium-engine Edge by default (`--browser-channel msedge`),
  because the bundled Chromium could not be spawned on the development machine.
  Pass `--browser-channel ""` to use Playwright's own Chromium.
* **Source:** Wikimedia Commons search across several PCB-related queries.
  Images are freely licensed, so the dataset can be shared and rebuilt. A
  generic user agent and a delay between downloads keep the scraper polite.
* **High resolution:** the 1280 px rendition is requested first, falling back to the
  original. Images whose shorter side is under 512 px are discarded. Huge
  originals are downscaled to 1600 px on the long side.
* **Labelling:** `IDEA-Research/grounding-dino-tiny` with the prompt
  `"a circuit board. a chip. a capacitor."`. Matched phrases are mapped to the
  three categories. Duplicate detections are removed with per-class NMS
  (IoU 0.5). The detector score is kept on each annotation (`score`) so the
  auditor can flag uncertain labels.
* **COCO compliance:** `coco_utils.validate_coco` runs before every write and
  on every load. It checks required keys, unique ids, valid image and category
  references, `[x, y, w, h]` boxes inside the image, and `area` consistency.

## Phase 1 preprocessing: geometry (`dataset.py`)

Each spatial operation is a 3×3 affine matrix in **continuous** coordinates
(pixel *i* covers [*i*, *i*+1)):

```
M = T(c + t) · R(θ) · S(s) · F · T(−c)  ·  T(pad) · S(letterbox)
```

* **Composed, not chained:** the image is resampled once with
  `cv2.warpAffine`, so there is no blur from repeated interpolation, and the
  boxes move with the *same* matrix.
* **Half-pixel correctness:** OpenCV indexes pixel centres at integers, so the
  matrix handed to OpenCV is `T(−½) · M · T(+½)`. Without this, boxes drift by
  up to half a pixel for each transform.
* **Boxes under rotation:** all four corners are transformed and the tightest
  axis-aligned box is taken. Boxes are then clipped to the canvas. A box is
  dropped if under 25 % of it stays visible or a side falls below 2 px.
* **Masks:** COCO polygon segmentations (if present) are transformed with
  the same matrix. Grounding DINO only produces boxes, so the current dataset
  has none.
* **Letterbox resize** keeps the aspect ratio. Stretching would distort component shapes.
* **Normalisation** uses per-channel mean/std computed on the training split
  (padding excluded). ImageNet statistics have no special meaning for a model
  trained from scratch.

## Phase 2: model and training (`train.py`)

**Task.** Multi-label class presence plus regression of the largest object's
box. With ~150 auto-labelled images, a full multi-object detector would not
train reliably. This task still makes the network learn both *what* and *where*.

**Architecture (PCBNet, about 2.8 M parameters):**

| Stage | Output (224 input) | Layers |
|---|---|---|
| Stem | 112×112×32 | 5×5 conv, stride 2, BN, ReLU |
| Stage 1 | 112×112×32 | 2 residual blocks |
| Stage 2 | 56×56×64 | 2 residual blocks (first strided) |
| Stage 3 | 28×28×128 | 2 residual blocks (first strided) |
| Stage 4 | 14×14×256 | 2 residual blocks (first strided) |
| Heads | | GAP → dropout 0.3 → class logits / box (cx, cy, w, h, sigmoid) |

Design choices:

* **5×5 stem:** a larger first receptive field is cheap on 3 input channels
  and picks up solder traces and component edges right away.
* **3×3 kernels after that:** two stacked 3×3 convs cover a 5×5 field with
  fewer parameters and an extra non-linearity.
* **Skip connections:** gradients reach early layers directly, which matters
  for a 17-layer net trained from scratch. The last BN of each block is
  zero-initialised so blocks start as identity, which keeps training stable.
* **Depth and width:** 4 stages bring the receptive field to about the full
  image at 14×14. Doubling width at each downsample keeps compute per stage
  roughly constant. The network is kept small because there are only ~150 images.
* **Dropout + weight decay + augmentation** fight overfitting on a tiny dataset.

**Custom loss (`PCBLoss`):** `BCE(pos_weight) + 2·L1 + 1·(1 − GIoU)`.
`pos_weight` (neg/pos per class) counters class imbalance. L1 alone is not
scale-aware. GIoU is scale-invariant and still has a gradient when boxes don't
overlap. Box terms are averaged only over images that have a box.

**Training loop:** manual loop with `zero_grad(set_to_none=True)` →
forward → loss → `backward` → gradient clipping (norm 5) → `step`.
Evaluation runs under `torch.no_grad()` with `model.eval()`, so BN and dropout
switch modes correctly. Tensors move to one `device`, and the loss's
`pos_weight` is a registered buffer, so it moves with `.to(device)`.

* **LR schedule:** 3-epoch linear warm-up, then cosine decay (AdamW, 1e-3).
* **Early stopping:** stops after 8 epochs without a val-loss improvement of
  1e-3. The best checkpoint is saved at every improvement.
* **Tracking:** TensorBoard scalars (train/val losses, F1, mean IoU, LR) and
  a grid of augmented training images with their boxes **every epoch**.
  The same metrics go to `metrics/training_log.jsonl`, which feeds Phase 3.

## Phase 3: agentic RAG auditor (`llm_auditor.py`)

* **Ingestion:** the COCO file becomes chunks (overview, one per class, groups of
  8 images with every box and score). The training log becomes groups of 5 epochs
  plus an early-stopping event.
* **Vector store:** `nomic-embed-text` embeddings, L2-normalised, cosine
  search in NumPy. At a few hundred chunks a separate vector DB adds nothing.
* **Grounding:** the top-k chunks go into the prompt with their similarity scores.
* **Tools** (exact computation, so the LLM never does the arithmetic):
  `find_small_boxes`, `class_balance_report`, `bbox_area_statistics`,
  `low_confidence_annotations`, `training_summary`.
* **Agent loop:** the LLM may call tools for up to 4 rounds. Results go back as
  `tool` messages until it answers. Bad arguments come back as an error the
  model can correct.

## Sample outputs

End-to-end run on 4 Dec 2026 (Windows 11, CPU PyTorch). Full logs:
`logs_annotate.txt`, `logs_train.txt`, `logs_auditor.txt`,
`metrics/training_log.jsonl`, `outputs/auditor_demo.md`.

**Phase 1:** 65 images, 173 annotations, schema valid
(`circuit_board` 69, `chip` 44, `capacitor` 60).

**Phase 2:** early stopping fired after 8 epochs without improvement:

```
epoch   7 | lr 9.84e-04 | train 0.9027 | val 1.0266 | f1 0.764 | mIoU 0.654 *
epoch   8 | lr 9.72e-04 | train 0.9035 | val 1.0016 | f1 0.737 | mIoU 0.663 *
...
epoch  16 | lr 7.65e-04 | train 0.8029 | val 1.0549 | f1 0.759 | mIoU 0.641
early stopping at epoch 16 (no improvement for 8 epochs)
best val loss 1.0016; checkpoint at checkpoints\best.pt
```

Training loss keeps falling while validation loss rises after epoch 8. That is
the overfitting you expect from 52 training images, and early stopping keeps the epoch-8 weights.

**Phase 3:** four demo questions, four distinct tool calls:

| Question | Tool called |
|---|---|
| Suspiciously small boxes? | `find_small_boxes(category="circuit_board", area_ratio_threshold=0.001)` |
| Is the dataset class-balanced? | `class_balance_report()` |
| How did training go? | `training_summary()` |
| Which labels need human review? | `low_confidence_annotations(score_threshold=0.4)` |

Excerpt (low-confidence review): *"pcb_0017.jpg: 5 low-confidence annotations,
pcb_0043.jpg: 4, pcb_0047.jpg: 4 …"*

**Observed LLM errors (qwen2.5:3b).** The tool outputs are correct, but the
small model sometimes misreads them. It said early stopping fired "at epoch 8"
(that was the *best* epoch; stopping was at 16). It also called a 1.57× class
ratio both "not balanced" and "not imbalanced". This is why exact numbers come
from tools rather than the LLM. The fix is a larger model
(`--model qwen2.5:7b`) or returning pre-phrased facts from the tools.

## Limitations

* The labels come from a zero-shot detector and are not human-verified. That
  is exactly what the auditor's small-box and low-confidence tools exist to surface.
* The rotated-box envelope grows with rotation angle. Polygons stay exact, which is one
  reason to add SAM masks next.
* **Dataset size:** the submitted run has **65 images**, below the 150 target.
  The scraper collected 300+ candidate links, but Wikimedia rate-limited
  on-the-fly thumbnail rendering (HTTP 429). Many originals were also over the
  6 MB cap or under 512 px. Under the deadline I chose a smaller, valid,
  fully labelled set over an incomplete one. `--num-images` and more
  `SEARCH_QUERIES` scale it up, and a second source (e.g. Openverse) would
  remove the bottleneck.
* With this few images, metrics have high variance between seeds.
* A bug the validator caught during development: `area` was computed from
  the unrounded box while the rounded box was stored, so large boxes were off by
  more than 1 px². Area is now derived from the stored bbox.

## Tools used

Developed with Claude (Anthropic) as a coding assistant.
