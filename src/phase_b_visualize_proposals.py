#!/usr/bin/env python3
"""
Draw sample PCB images with classical proposals vs ground truth.

Legend (same IoU matching as Phase B):
  - Green solid: proposal matched a GT (TP)
  - Red dashed: proposal did not match any GT (FP)
  - Cyan solid: GT that was matched (also TP)
  - Orange dashed: GT with no matching proposal (FN)

Reads frozen params from phase_b_summary.json by default.

Python 3.6+; requires matplotlib (often installed with scikit-image).
"""

from __future__ import print_function

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Same thread limits as Phase B
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

_SRC = Path(__file__).resolve().parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.patches as patches  # noqa: E402
import numpy as np  # noqa: E402
from skimage import io  # type: ignore

from pcb_dataset import find_label_path_for_image, gt_boxes_xyxy, iter_image_files, parse_yolo_label

from phase_b_classical import classical_proposals, iou_xyxy, load_grayscale  # noqa: E402


def match_assignments(
    gt_boxes,  # type: List[Tuple[float, float, float, float]]
    pred_boxes,  # type: List[Tuple[float, float, float, float]]
    iou_thr,
):
    # type: (...) -> Tuple[List[Tuple[int, int, float]], List[int], List[int]]
    """
    Greedy same order as phase_b_classical.match_tp_fp_fn.
    Returns (pairs (gt_idx, pred_idx, iou), unmatched_gt_indices, unmatched_pred_indices).
    """
    used_pred = set()
    pairs = []  # type: List[Tuple[int, int, float]]
    for gi, gx in enumerate(gt_boxes):
        best_j = -1
        best_iou = 0.0
        for j, p in enumerate(pred_boxes):
            if j in used_pred:
                continue
            iou = iou_xyxy(gx, p)
            if iou > best_iou:
                best_iou = iou
                best_j = j
        if best_iou >= iou_thr and best_j >= 0:
            pairs.append((gi, best_j, best_iou))
            used_pred.add(best_j)
    matched_gt = {g for g, _, _ in pairs}
    matched_pred = {p for _, p, _ in pairs}
    fn_gt = [gi for gi in range(len(gt_boxes)) if gi not in matched_gt]
    fp_pred = [pj for pj in range(len(pred_boxes)) if pj not in matched_pred]
    return pairs, fn_gt, fp_pred


def draw_overlay(
    rgb,
    gt_boxes,
    pred_boxes,
    pairs,
    fn_gt,
    fp_pred,
    title,
    out_path,
):
    # type: (Any, List, List, List, List, List, str, Path) -> None
    fig, ax = plt.subplots(1, 1, figsize=(12, 12))
    ax.imshow(rgb)
    ax.set_axis_off()

    # Unmatched GT (FN) — orange dashed
    first_fn_gt = True
    for gi in fn_gt:
        x1, y1, x2, y2 = gt_boxes[gi]
        w, h = x2 - x1, y2 - y1
        lab = "GT no match (FN)" if first_fn_gt else "_FN_GT"
        first_fn_gt = False
        rect = patches.Rectangle(
            (x1, y1),
            w,
            h,
            linewidth=2.5,
            edgecolor="darkorange",
            facecolor="none",
            linestyle="--",
            label=lab,
        )
        ax.add_patch(rect)

    # Matched GT — cyan solid (thin)
    matched_gt_set = {g for g, _, _ in pairs}
    first_mg = True
    for gi in sorted(matched_gt_set):
        x1, y1, x2, y2 = gt_boxes[gi]
        w, h = x2 - x1, y2 - y1
        lab = "GT matched (TP)" if first_mg else "_MG"
        first_mg = False
        rect = patches.Rectangle(
            (x1, y1),
            w,
            h,
            linewidth=2,
            edgecolor="cyan",
            facecolor="none",
            linestyle="-",
            label=lab,
        )
        ax.add_patch(rect)

    # FP proposals — red dashed
    first_fp = True
    for pj in fp_pred:
        x1, y1, x2, y2 = pred_boxes[pj]
        w, h = x2 - x1, y2 - y1
        lab = "Proposal no match (FP)" if first_fp else "_FP"
        first_fp = False
        rect = patches.Rectangle(
            (x1, y1),
            w,
            h,
            linewidth=2,
            edgecolor="red",
            facecolor="none",
            linestyle="--",
            label=lab,
        )
        ax.add_patch(rect)

    # TP proposals — green solid (thick)
    first_tp = True
    for _, pj, iou in pairs:
        x1, y1, x2, y2 = pred_boxes[pj]
        w, h = x2 - x1, y2 - y1
        lab = "Proposal match (TP) IoU=%.2f" % iou if first_tp else "_TP"
        first_tp = False
        rect = patches.Rectangle(
            (x1, y1),
            w,
            h,
            linewidth=3,
            edgecolor="lime",
            facecolor="none",
            linestyle="-",
            label=lab,
        )
        ax.add_patch(rect)

    n_tp = len(pairs)
    n_fp = len(fp_pred)
    n_fn = len(fn_gt)
    ax.set_title("%s\nTP=%d FP=%d FN=%d  (proposals=%d, GT=%d)" % (title, n_tp, n_fp, n_fn, len(pred_boxes), len(gt_boxes)))
    handles, labels = ax.get_legend_handles_labels()
    by_label = {}  # type: Dict[str, Any]
    for h, lab in zip(handles, labels):
        if not lab.startswith("_"):
            by_label[lab] = h
    ax.legend(by_label.values(), by_label.keys(), loc="upper right", fontsize=9, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=120, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Visualize Phase B proposals vs GT (TP/FP/FN)")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "pcb" / "pcb-defect-dataset",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "outputs" / "phase_b" / "phase_b_summary.json",
        help="phase_b_summary.json (uses .params and split metrics .iou_threshold)",
    )
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--num-samples", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "outputs" / "phase_b" / "viz_tp_fp_fn",
    )
    parser.add_argument(
        "--max-tries",
        type=int,
        default=400,
        help="Random images tried to find samples with TP+FP+FN when --require-mixed",
    )
    parser.add_argument(
        "--require-mixed",
        action="store_true",
        help="Prefer images that have at least one TP, one FP, and one FN",
    )
    args = parser.parse_args()

    dataset_root = args.dataset_root.resolve()
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_path = args.summary_json.resolve()
    if not summary_path.is_file():
        raise SystemExit("Missing %s — run Phase B first or pass --summary-json" % summary_path)

    with open(summary_path, encoding="utf-8") as f:
        summary = json.load(f)
    params = summary["params"]
    split_key = args.split
    iou_thr = float(summary.get(split_key, {}).get("iou_threshold", 0.5))

    rng = random.Random(args.seed)
    all_paths = list(iter_image_files(dataset_root / args.split / "images"))
    rng.shuffle(all_paths)

    labels_dir = dataset_root / args.split / "labels"
    saved = 0
    tries = 0
    for img_path in all_paths:
        if saved >= args.num_samples:
            break
        if tries >= args.max_tries:
            break
        tries += 1

        stem = img_path.stem
        lp = find_label_path_for_image(stem, labels_dir)
        if lp is None:
            continue
        yolo_boxes, _ = parse_yolo_label(lp)
        if not yolo_boxes:
            continue

        gray = load_grayscale(img_path)
        h, w = gray.shape[:2]
        gt = gt_boxes_xyxy(yolo_boxes, w, h)
        preds = classical_proposals(gray, params)
        pairs, fn_gt, fp_pred = match_assignments(gt, preds, iou_thr)

        n_tp = len(pairs)
        n_fp = len(fp_pred)
        n_fn = len(fn_gt)
        if args.require_mixed and not (n_tp >= 1 and n_fp >= 1 and n_fn >= 1):
            continue

        rgb = io.imread(str(img_path))
        if rgb.ndim == 2:
            rgb = np.stack([rgb, rgb, rgb], axis=-1)
        if rgb.shape[-1] == 4:
            rgb = rgb[..., :3]

        out_name = "sample_%02d_%s_tp%d_fp%d_fn%d.png" % (saved, stem, n_tp, n_fp, n_fn)
        draw_overlay(
            rgb,
            gt,
            preds,
            pairs,
            fn_gt,
            fp_pred,
            title="%s / %s" % (args.split, stem),
            out_path=out_dir / out_name,
        )
        print("Wrote %s" % (out_dir / out_name))
        saved += 1

    if saved == 0:
        print(
            "No samples saved. Try without --require-mixed, or increase --max-tries, "
            "or check dataset paths.",
            file=sys.stderr,
        )
        raise SystemExit(1)
    print("Done: %d images in %s" % (saved, out_dir))


if __name__ == "__main__":
    main()
