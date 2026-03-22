#!/usr/bin/env python3
"""
Phase A: PCB dataset inventory, label validation, and sanity-check visualizations.

Reads YOLO-format labels (class xc yc w h, normalized) and data.yaml class names.
Writes a JSON summary + Markdown report and optional annotated images.

Compatible with Python 3.6+.

Progress: tqdm on long loops; logs via `--log-file` and `--log-level`.
"""

import argparse
import json
import logging
import random
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

from PIL import Image, ImageDraw, ImageFont

_SRC = Path(__file__).resolve().parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from pcb_dataset import (
    IMAGE_EXTENSIONS,
    SPLITS,
    find_image_path_for_label,
    find_label_path_for_image,
    iter_image_files,
    load_class_names,
    parse_yolo_label,
    yolo_to_xyxy,
)

from run_logging import configure_logger, tqdm_iter

LOG_NAME = "phase_a"


def analyze_split(dataset_root, split, num_classes, class_names, use_progress=False):
    # type: (Path, str, int, Dict[int, str]) -> Dict[str, Any]
    images_dir = dataset_root / split / "images"
    labels_dir = dataset_root / split / "labels"
    stats = {
        "split": split,
        "image_count": 0,
        "label_file_count": 0,
        "images_without_label_file": [],
        "labels_without_image": [],
        "empty_label_files": 0,
        "label_lines_total": 0,
        "boxes_per_image": {},
        "class_id_counts": {},
        "invalid_label_lines": [],
        "unknown_class_ids": {},
    }  # type: Dict[str, Any]

    image_files = iter_image_files(images_dir)
    stats["image_count"] = len(image_files)

    label_paths = {p.stem: p for p in labels_dir.glob("*.txt")} if labels_dir.is_dir() else {}
    stats["label_file_count"] = len(label_paths)

    image_stems = {p.stem for p in image_files}

    for stem in sorted(image_stems):
        if find_label_path_for_image(stem, labels_dir) is None:
            stats["images_without_label_file"].append(stem)

    for stem in sorted(label_paths.keys()):
        if find_image_path_for_label(stem, images_dir) is None:
            stats["labels_without_image"].append(stem)

    iterator = tqdm_iter(
        image_files,
        disable=not use_progress,
        desc="analyze %s" % split,
        unit="img",
    )
    for img_path in iterator:
        stem = img_path.stem
        lp = find_label_path_for_image(stem, labels_dir)
        if lp is None:
            continue
        boxes, bad_lines = parse_yolo_label(lp)
        if not boxes and lp.exists() and lp.read_text(encoding="utf-8", errors="replace").strip() == "":
            stats["empty_label_files"] += 1

        n = len(boxes)
        stats["label_lines_total"] += n
        stats["boxes_per_image"][stem] = n

        for cid, _, _, _, _ in boxes:
            if cid < 0 or cid >= num_classes:
                stats["unknown_class_ids"][cid] = stats["unknown_class_ids"].get(cid, 0) + 1
            stats["class_id_counts"][cid] = stats["class_id_counts"].get(cid, 0) + 1

        if bad_lines:
            stats["invalid_label_lines"].append(
                {"file": str(lp.relative_to(dataset_root)), "issues": bad_lines}
            )

    return stats


def draw_boxes(image, boxes, class_names):
    # type: (Image.Image, List[Tuple[int, float, float, float, float]], Dict[int, str]) -> Image.Image
    img = image.copy()
    draw = ImageDraw.Draw(img)
    w, h = img.size
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None

    colors = [
        "#e41a1c",
        "#377eb8",
        "#4daf4a",
        "#984ea3",
        "#ff7f00",
        "#ffff33",
    ]
    for cid, xc, yc, bw, bh in boxes:
        x1, y1, x2, y2 = yolo_to_xyxy(xc, yc, bw, bh, w, h)
        color = colors[cid % len(colors)]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
        name = class_names.get(cid, "id_%d" % cid)
        label = "%d:%s" % (cid, name)
        if font:
            draw.text((x1 + 2, max(0, y1 - 10)), label, fill=color, font=font)
        else:
            draw.text((x1 + 2, max(0, y1 - 10)), label, fill=color)
    return img


def save_visualizations(dataset_root, splits, class_names, out_dir, per_split, seed, use_progress=False):
    # type: (Path, List[str], Dict[int, str], Path, int, int, bool) -> List[str]
    random.seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []  # type: List[str]

    split_iter = tqdm_iter(
        splits,
        disable=not use_progress,
        desc="splits",
        unit="split",
    )
    for split in split_iter:
        labels_dir = dataset_root / split / "labels"
        images_dir = dataset_root / split / "images"
        candidates = []  # type: List[Path]
        for lp in sorted(labels_dir.glob("*.txt")):
            boxes, _ = parse_yolo_label(lp)
            if boxes:
                img_path = find_image_path_for_label(lp.stem, images_dir)
                if img_path is not None:
                    candidates.append(img_path)

        k = min(per_split, len(candidates))
        chosen = random.sample(candidates, k=k) if candidates else []

        viz_iter = tqdm_iter(
            list(enumerate(chosen)),
            disable=not use_progress,
            desc="viz %s" % split,
            unit="img",
        )
        for i, img_path in viz_iter:
            lp = find_label_path_for_image(img_path.stem, labels_dir)
            if lp is None:
                continue
            boxes, _ = parse_yolo_label(lp)
            im = Image.open(img_path)
            try:
                im = im.convert("RGB")
                vis = draw_boxes(im, boxes, class_names)
                out_path = out_dir / ("%s_%02d_%s.png" % (split, i, img_path.stem))
                vis.save(out_path)
                saved.append(str(out_path))
            finally:
                im.close()

    return saved


def build_report_md(dataset_root, class_names, split_stats, viz_paths):
    # type: (Path, Dict[int, str], List[Dict[str, Any]], List[str]) -> str
    lines = []  # type: List[str]
    lines.append("# Phase A — Data inventory report")
    lines.append("")
    lines.append("- Generated: %s" % datetime.now(timezone.utc).isoformat())
    lines.append("- Dataset root: `%s`" % dataset_root)
    lines.append("")
    lines.append(
        "Pairing rule: each image is matched to a label with the **same stem**, or the "
        "alternate resolution stem (`_600` ↔ `_256`), which this dataset often uses."
    )
    lines.append("")
    lines.append("## Class ID → name (from `data.yaml`)")
    lines.append("")
    lines.append("| ID | Name |")
    lines.append("|----|------|")
    for cid, name in sorted(class_names.items()):
        lines.append("| %d | %s |" % (cid, name))
    lines.append("")

    for s in split_stats:
        lines.append("## Split: `%s`" % s["split"])
        lines.append("")
        lines.append("- Images: **%d**" % s["image_count"])
        lines.append("- Label `.txt` files: **%d**" % s["label_file_count"])
        lines.append("- Empty label files (no defects): **%d**" % s["empty_label_files"])
        lines.append("- Total bounding boxes (parsed): **%d**" % s["label_lines_total"])
        if s["images_without_label_file"]:
            lines.append(
                "- **WARNING:** %d image(s) missing a label file"
                % len(s["images_without_label_file"])
            )
            for stem in s["images_without_label_file"][:20]:
                lines.append("  - `%s`" % stem)
            if len(s["images_without_label_file"]) > 20:
                lines.append("  - …")
        else:
            lines.append("- Every image has a matching label file ✓")
        if s["labels_without_image"]:
            lines.append(
                "- **WARNING:** %d label file(s) without a matching image"
                % len(s["labels_without_image"])
            )
            for stem in s["labels_without_image"][:20]:
                lines.append("  - `%s`" % stem)
            if len(s["labels_without_image"]) > 20:
                lines.append("  - …")
        else:
            lines.append("- Every label file has a matching image ✓")

        if s["unknown_class_ids"]:
            lines.append("- **WARNING:** Unknown class IDs in labels:")
            for cid, cnt in sorted(s["unknown_class_ids"].items(), key=lambda x: -x[1]):
                lines.append("  - id `%s`: %d box(es)" % (cid, cnt))

        counts = Counter(s["class_id_counts"])
        lines.append("")
        lines.append("### Boxes per class (this split)")
        lines.append("")
        lines.append("| Class ID | Name | Box count |")
        lines.append("|----------|------|-----------|")
        for cid in sorted(class_names.keys()):
            c = counts.get(cid, 0)
            lines.append("| %d | %s | %d |" % (cid, class_names[cid], c))
        lines.append("")

        bpi = list(s["boxes_per_image"].values())
        if bpi:
            mn, mx = min(bpi), max(bpi)
            mean = sum(bpi) / float(len(bpi))
            lines.append("### Boxes per image (distribution)")
            lines.append("")
            lines.append("- min: %d, max: %d, mean: %.2f" % (mn, mx, mean))
            lines.append("")

        if s["invalid_label_lines"]:
            lines.append("### Invalid / suspicious label lines")
            lines.append("")
            for entry in s["invalid_label_lines"][:10]:
                lines.append("- `%s`: %s" % (entry["file"], entry["issues"][:3]))
            if len(s["invalid_label_lines"]) > 10:
                lines.append("- …")
            lines.append("")

    lines.append("## Sanity-check visualizations")
    lines.append("")
    lines.append("Sample images with YOLO boxes drawn (see `outputs/phase_a/samples/`).")
    lines.append("")
    for p in viz_paths[:30]:
        lines.append("- `%s`" % p)
    if len(viz_paths) > 30:
        lines.append("- …")
    lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Phase A PCB dataset inventory")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "pcb" / "pcb-defect-dataset",
        help="Path to pcb-defect-dataset (contains data.yaml, train/, val/, test/)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "outputs" / "phase_a",
        help="Directory for report JSON, Markdown, and sample images",
    )
    parser.add_argument("--viz-per-split", type=int, default=6, help="Random annotated images per split")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--log-file",
        type=Path,
        default=None,
        help="Path to log file (default: <output-dir>/phase_a.log)",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        help="Logging level: DEBUG, INFO, WARNING, ERROR",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable tqdm progress bars",
    )
    args = parser.parse_args()

    dataset_root = args.dataset_root.resolve()
    yaml_path = dataset_root / "data.yaml"
    if not yaml_path.is_file():
        raise SystemExit("Missing data.yaml at %s" % yaml_path)

    class_names = load_class_names(yaml_path)
    num_classes = len(class_names)
    if num_classes == 0:
        raise SystemExit("data.yaml has no 'names' mapping")

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    samples_dir = out_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    log_path = args.log_file
    if log_path is None:
        log_path = out_dir / "phase_a.log"
    log = configure_logger(LOG_NAME, log_path, args.log_level, console=True)
    progress = not args.no_progress
    log.info("dataset_root=%s output_dir=%s", dataset_root, out_dir)
    log.info("progress_bars=%s log_file=%s", progress, log_path)

    split_stats = []  # type: List[Dict[str, Any]]
    for split in SPLITS:
        sp = dataset_root / split
        if not sp.is_dir():
            raise SystemExit("Missing split directory: %s" % sp)
        log.info("Analyzing split=%s", split)
        stats = analyze_split(
            dataset_root,
            split,
            num_classes,
            class_names,
            use_progress=progress,
        )
        split_stats.append(stats)

    log.info("Writing sanity-check visualizations (per_split=%d)", args.viz_per_split)
    viz_paths = save_visualizations(
        dataset_root,
        list(SPLITS),
        class_names,
        samples_dir,
        per_split=args.viz_per_split,
        seed=args.seed,
        use_progress=progress,
    )

    report_md = build_report_md(dataset_root, class_names, split_stats, viz_paths)
    (out_dir / "phase_a_report.md").write_text(report_md, encoding="utf-8")

    split_payload = []
    for s in split_stats:
        d = dict(s)
        bpi = d.pop("boxes_per_image", {})
        hist = Counter(list(bpi.values()))
        d["boxes_per_image_histogram"] = {str(k): hist[k] for k in sorted(hist.keys())}
        split_payload.append(d)

    payload = {
        "dataset_root": str(dataset_root),
        "num_classes": num_classes,
        "class_names": {str(k): v for k, v in class_names.items()},
        "splits": split_payload,
        "sample_images": viz_paths,
    }

    (out_dir / "phase_a_summary.json").write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )

    log.info("Wrote: %s", out_dir / "phase_a_report.md")
    log.info("Wrote: %s", out_dir / "phase_a_summary.json")
    log.info("Samples: %s (%d images)", samples_dir, len(viz_paths))


if __name__ == "__main__":
    main()
