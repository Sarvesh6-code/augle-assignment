"""Phase 3: an agentic RAG auditor for the dataset and the training run.

Pipeline
  1. Ingest   - turn the COCO file and the training metrics log into short
                text chunks (dataset overview, per-class stats, groups of
                images, groups of epochs).
  2. Embed    - embed every chunk with a local embedding model (Ollama) and
                keep them in a small in-memory vector store (cosine search).
  3. Retrieve - for each question, put the top-k chunks into the prompt.
  4. Act      - the LLM may call Python tools that compute exact numbers
                from the JSON (box areas, class balance, training summary).
                Retrieval gives context; tools give arithmetic the LLM
                should not do in its head.

Usage:
    python llm_auditor.py --demo
    python llm_auditor.py --query "Which class has the smallest boxes?"
"""
import argparse
import json
import logging
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import ollama

from coco_utils import load_coco

LOG = logging.getLogger("auditor")

SYSTEM_PROMPT = (
    "You are a data-quality auditor for a computer-vision dataset of circuit boards "
    "in COCO format, and for the training run of a CNN on it. Answer using the "
    "retrieved context and the tools. Use a tool whenever the question needs exact "
    "counts, areas or ratios. Quote concrete numbers and file names. If the data "
    "does not answer the question, say so."
)

DEMO_QUERIES = [
    "Are there suspiciously small bounding boxes in the dataset? List the worst offenders.",
    "Is the dataset class-balanced? Which class is under-represented, and by how much?",
    "How did training go? Did early stopping trigger, and what was the best validation loss?",
    "Which images have low-confidence annotations that a human should review?",
]


# --------------------------------------------------------------------------
# Tools: exact computations over the JSON
# --------------------------------------------------------------------------
class DatasetTools:
    def __init__(self, coco, metrics):
        self.coco = coco
        self.metrics = metrics
        self.images = {img["id"]: img for img in coco["images"]}
        self.cat_names = {c["id"]: c["name"] for c in coco["categories"]}

    def _area_ratio(self, ann):
        img = self.images[ann["image_id"]]
        w, h = ann["bbox"][2], ann["bbox"][3]
        return (w * h) / (img["width"] * img["height"])

    def _cat_id(self, category):
        if not category:
            return None
        for cid, name in self.cat_names.items():
            if name.lower() == str(category).lower().strip():
                return cid
        raise ValueError(f"unknown category {category!r}; choose from {list(self.cat_names.values())}")

    def find_small_boxes(self, area_ratio_threshold=0.001, category=None, limit=10):
        """Boxes whose area is below a fraction of their image's area."""
        threshold = float(area_ratio_threshold)
        cat = self._cat_id(category)
        anns = [a for a in self.coco["annotations"] if cat is None or a["category_id"] == cat]
        small = sorted((a for a in anns if self._area_ratio(a) < threshold), key=self._area_ratio)
        return {
            "threshold_area_ratio": threshold,
            "category": category or "all",
            "boxes_checked": len(anns),
            "small_boxes": len(small),
            "percent_small": round(100 * len(small) / max(len(anns), 1), 2),
            "worst": [{
                "annotation_id": a["id"],
                "file_name": self.images[a["image_id"]]["file_name"],
                "category": self.cat_names[a["category_id"]],
                "bbox_xywh": a["bbox"],
                "area_px": round(a["bbox"][2] * a["bbox"][3], 1),
                "area_ratio": round(self._area_ratio(a), 6),
                "score": a.get("score"),
            } for a in small[:int(limit)]],
        }

    def class_balance_report(self):
        """Annotation and image counts per class, plus an imbalance ratio."""
        ann_counts = Counter(self.cat_names[a["category_id"]] for a in self.coco["annotations"])
        img_sets = defaultdict(set)
        for a in self.coco["annotations"]:
            img_sets[self.cat_names[a["category_id"]]].add(a["image_id"])
        counts = {name: ann_counts.get(name, 0) for name in self.cat_names.values()}
        nonzero = [c for c in counts.values() if c > 0]
        ratio = max(nonzero) / min(nonzero) if nonzero else None
        annotated = {a["image_id"] for a in self.coco["annotations"]}
        return {
            "annotations_per_class": counts,
            "images_per_class": {n: len(img_sets.get(n, ())) for n in self.cat_names.values()},
            "max_to_min_ratio": round(ratio, 2) if ratio else None,
            "classes_with_zero_annotations": [n for n, c in counts.items() if c == 0],
            "images_without_annotations": len(self.images) - len(annotated),
            "total_images": len(self.images),
            "imbalanced": bool(ratio and ratio > 3),
        }

    def bbox_area_statistics(self, category=None):
        """Distribution of box area (as a fraction of image area) per class."""
        cat = self._cat_id(category)
        groups = defaultdict(list)
        for a in self.coco["annotations"]:
            if cat is None or a["category_id"] == cat:
                groups[self.cat_names[a["category_id"]]].append(self._area_ratio(a))
        out = {}
        for name, vals in groups.items():
            arr = np.asarray(vals)
            out[name] = {"count": len(vals), "min": round(float(arr.min()), 6),
                         "p5": round(float(np.percentile(arr, 5)), 6),
                         "median": round(float(np.median(arr)), 6),
                         "mean": round(float(arr.mean()), 6),
                         "max": round(float(arr.max()), 6)}
        return out

    def low_confidence_annotations(self, score_threshold=0.35, limit=10):
        """Auto-labels whose detector confidence is below a threshold."""
        thr = float(score_threshold)
        low = sorted((a for a in self.coco["annotations"] if a.get("score", 1.0) < thr),
                     key=lambda a: a.get("score", 1.0))
        per_image = Counter(self.images[a["image_id"]]["file_name"] for a in low)
        return {"score_threshold": thr, "low_confidence_count": len(low),
                "images_most_affected": per_image.most_common(int(limit))}

    def training_summary(self):
        """Best epoch, final metrics and whether early stopping fired."""
        epochs = [m for m in self.metrics if "epoch" in m and "val" in m]
        if not epochs:
            return {"error": "no training metrics found"}
        best = min(epochs, key=lambda m: m["val"]["loss"])
        stop = next((m for m in self.metrics if m.get("event") == "early_stopping"), None)
        last = epochs[-1]
        return {"epochs_run": len(epochs), "best_epoch": best["epoch"],
                "best_val_loss": round(best["val"]["loss"], 4),
                "best_val_f1": round(best["val"]["f1"], 3),
                "best_val_mean_iou": round(best["val"]["mean_iou"], 3),
                "final_train_loss": round(last["train"]["loss"], 4),
                "final_val_loss": round(last["val"]["loss"], 4),
                "final_lr": last["lr"],
                "early_stopping_triggered": stop is not None,
                "overfitting_gap": round(last["val"]["loss"] - last["train"]["loss"], 4)}

    def dispatch(self, name, arguments):
        funcs = {"find_small_boxes": self.find_small_boxes,
                 "class_balance_report": self.class_balance_report,
                 "bbox_area_statistics": self.bbox_area_statistics,
                 "low_confidence_annotations": self.low_confidence_annotations,
                 "training_summary": self.training_summary}
        if name not in funcs:
            return {"error": f"unknown tool {name}"}
        try:
            return funcs[name](**(arguments or {}))
        except (TypeError, ValueError) as exc:  # bad arguments from the model
            return {"error": str(exc)}


def _fn(name, description, properties=None):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties or {}, "required": []}}}


CATEGORY_PROP = {"category": {"type": "string",
                              "description": "Optional class name: circuit_board, chip or capacitor"}}
TOOL_SCHEMAS = [
    _fn("find_small_boxes",
        "Find bounding boxes whose area is a tiny fraction of the image area "
        "(likely false positives or labelling noise).",
        {"area_ratio_threshold": {"type": "number",
                                  "description": "Box area / image area cut-off, default 0.001"},
         **CATEGORY_PROP}),
    _fn("class_balance_report", "Count annotations and images per class and measure imbalance."),
    _fn("bbox_area_statistics", "Min/percentile/median/max box area per class.", CATEGORY_PROP),
    _fn("low_confidence_annotations",
        "List auto-generated annotations with low detector confidence.",
        {"score_threshold": {"type": "number", "description": "Default 0.35"}}),
    _fn("training_summary", "Summarise the training run: best epoch, losses, early stopping."),
]


# --------------------------------------------------------------------------
# Ingestion: documents -> chunks
# --------------------------------------------------------------------------
def load_metrics(path):
    path = Path(path)
    if not path.exists():
        LOG.warning("metrics file %s not found; training questions will be limited", path)
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def chunk_dataset(coco, images_per_chunk=8):
    cat_names = {c["id"]: c["name"] for c in coco["categories"]}
    anns_by_img = defaultdict(list)
    for a in coco["annotations"]:
        anns_by_img[a["image_id"]].append(a)

    chunks = [f"DATASET OVERVIEW: {len(coco['images'])} images, {len(coco['annotations'])} "
              f"annotations, classes: {', '.join(cat_names.values())}. Labels were generated "
              f"automatically. Generator info: {json.dumps(coco.get('info', {}))}"]

    for cid, name in cat_names.items():
        anns = [a for a in coco["annotations"] if a["category_id"] == cid]
        if anns:
            scores = [a.get("score", 0) for a in anns]
            areas = [a["area"] for a in anns]
            chunks.append(
                f"CLASS {name}: {len(anns)} boxes in {len({a['image_id'] for a in anns})} images; "
                f"median box area {statistics.median(areas):.0f}px, "
                f"mean detector score {statistics.mean(scores):.3f}, min score {min(scores):.3f}.")
        else:
            chunks.append(f"CLASS {name}: no annotations at all.")

    images = coco["images"]
    for start in range(0, len(images), images_per_chunk):
        lines = []
        for img in images[start:start + images_per_chunk]:
            anns = anns_by_img[img["id"]]
            desc = "; ".join(f"{cat_names[a['category_id']]} bbox={a['bbox']} "
                             f"score={a.get('score', 'n/a')}" for a in anns) or "no objects"
            lines.append(f"{img['file_name']} ({img['width']}x{img['height']}, "
                         f"{len(anns)} boxes): {desc}")
        chunks.append("IMAGES:\n" + "\n".join(lines))
    return chunks


def chunk_metrics(metrics, epochs_per_chunk=5):
    epochs = [m for m in metrics if "epoch" in m and "val" in m]
    chunks = []
    for start in range(0, len(epochs), epochs_per_chunk):
        lines = [f"epoch {m['epoch']}: lr={m['lr']:.2e} train_loss={m['train']['loss']:.4f} "
                 f"val_loss={m['val']['loss']:.4f} val_f1={m['val']['f1']:.3f} "
                 f"val_mIoU={m['val']['mean_iou']:.3f}{' (new best)' if m['improved'] else ''}"
                 for m in epochs[start:start + epochs_per_chunk]]
        chunks.append("TRAINING LOG:\n" + "\n".join(lines))
    for m in metrics:
        if m.get("event") == "early_stopping":
            chunks.append(f"TRAINING EVENT: early stopping triggered at epoch {m['epoch']}, "
                          f"best validation loss {m['best_val_loss']:.4f}.")
    return chunks


# --------------------------------------------------------------------------
# Vector store
# --------------------------------------------------------------------------
class VectorStore:
    """Cosine-similarity search over L2-normalised embeddings held in memory.

    A few hundred chunks fit easily in a NumPy matrix; a dedicated vector DB
    would add a dependency without changing the results at this scale.
    """

    def __init__(self, embed_model):
        self.embed_model = embed_model
        self.texts = []
        self.matrix = None

    def _embed(self, texts):
        vecs = np.asarray(ollama.embed(model=self.embed_model, input=texts)["embeddings"],
                          dtype=np.float32)
        return vecs / np.linalg.norm(vecs, axis=1, keepdims=True).clip(min=1e-8)

    def add(self, texts, batch_size=32):
        parts = [self._embed(texts[i:i + batch_size]) for i in range(0, len(texts), batch_size)]
        new = np.vstack(parts)
        self.matrix = new if self.matrix is None else np.vstack([self.matrix, new])
        self.texts.extend(texts)

    def search(self, query, k=4):
        q = self._embed([query])[0]
        scores = self.matrix @ q
        top = np.argsort(-scores)[:k]
        return [(self.texts[i], float(scores[i])) for i in top]


# --------------------------------------------------------------------------
# Agent
# --------------------------------------------------------------------------
class DataAuditor:
    def __init__(self, ann_file, metrics_file, model, embed_model, top_k=4, max_steps=4):
        coco = load_coco(ann_file)
        metrics = load_metrics(metrics_file)
        self.tools = DatasetTools(coco, metrics)
        self.model = model
        self.top_k = top_k
        self.max_steps = max_steps
        self.store = VectorStore(embed_model)
        chunks = chunk_dataset(coco) + chunk_metrics(metrics)
        LOG.info("embedding %d chunks with %s", len(chunks), embed_model)
        self.store.add(chunks)

    def ask(self, question):
        """Return (answer, trace) where trace records retrieval and tool calls."""
        hits = self.store.search(question, self.top_k)
        context = "\n\n".join(f"[chunk {i + 1}, similarity {s:.2f}]\n{t}"
                              for i, (t, s) in enumerate(hits))
        messages = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"Retrieved context:\n{context}\n\n"
                                                f"Question: {question}"}]
        trace = {"question": question, "retrieved": [round(s, 3) for _, s in hits],
                 "tool_calls": []}

        for _ in range(self.max_steps):
            resp = ollama.chat(model=self.model, messages=messages, tools=TOOL_SCHEMAS,
                               options={"temperature": 0})
            msg = resp["message"]
            messages.append(msg)
            calls = msg.get("tool_calls") or []
            if not calls:
                return msg.get("content", ""), trace
            for call in calls:
                name = call["function"]["name"]
                args = call["function"].get("arguments") or {}
                result = self.tools.dispatch(name, args)
                LOG.info("tool call: %s(%s)", name, json.dumps(args))
                trace["tool_calls"].append({"name": name, "arguments": args})
                messages.append({"role": "tool", "content": json.dumps(result)})
        return "(stopped: too many tool-call rounds)", trace


def run_demo(auditor, out_file):
    lines = ["# Auditor demo run\n"]
    for q in DEMO_QUERIES:
        answer, trace = auditor.ask(q)
        calls = ", ".join(f"{c['name']}({json.dumps(c['arguments'])})"
                          for c in trace["tool_calls"]) or "none"
        block = (f"## Q: {q}\n\n**Tool calls:** {calls}\n\n"
                 f"**Retrieval similarities:** {trace['retrieved']}\n\n**Answer:**\n\n{answer}\n")
        print("\n" + "=" * 80 + "\n" + block)
        lines.append(block)
    Path(out_file).parent.mkdir(parents=True, exist_ok=True)
    Path(out_file).write_text("\n".join(lines), encoding="utf-8")
    LOG.info("demo transcript written to %s", out_file)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ann-file", default="data/annotations.json")
    ap.add_argument("--metrics-file", default="metrics/training_log.jsonl")
    ap.add_argument("--model", default="qwen2.5:3b", help="any Ollama model with tool support")
    ap.add_argument("--embed-model", default="nomic-embed-text")
    ap.add_argument("--top-k", type=int, default=4)
    ap.add_argument("--demo", action="store_true", help="run the built-in demo questions")
    ap.add_argument("--query", help="ask a single question")
    ap.add_argument("--demo-out", default="outputs/auditor_demo.md")
    return ap.parse_args()


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    args = parse_args()
    auditor = DataAuditor(args.ann_file, args.metrics_file, args.model, args.embed_model,
                          args.top_k)
    if args.query:
        answer, trace = auditor.ask(args.query)
        print(f"\nTool calls: {trace['tool_calls']}\n\n{answer}")
    else:
        run_demo(auditor, args.demo_out)


if __name__ == "__main__":
    main()
