#!/usr/bin/env python3
"""
Phase B: Classical computer vision baseline for PCB defect regions.

- Preprocessing: grayscale, optional CLAHE (equalize_adapthist; tuned on val only).
- Pipeline: Gaussian smoothing -> Canny -> morphological close/open -> region bounding boxes.
- Evaluation: match proposals to YOLO ground-truth boxes with IoU; micro precision/recall/F1.
- Tuning: grid search on a validation subset only; best params frozen for full val + test.

Uses scikit-image + NumPy (no OpenCV required). Python 3.6+.

Progress: `tqdm` bars on long loops; logs via `--log-file` and `--log-level`.
Run locally (do not rely on the assistant to execute long jobs).
"""

from __future__ import print_function

import os

# Avoid OpenBLAS thread explosion on shared/HPC nodes (RLIMIT_NPROC).
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import json
import logging
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_SRC = Path(__file__).resolve().parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from skimage import exposure, feature, io, measure, morphology  # type: ignore

from pcb_dataset import (
    find_label_path_for_image,
    gt_boxes_xyxy,
    iter_image_files,
    parse_yolo_label,
)

from run_logging import configure_logger, tqdm_iter

LOG_NAME = "phase_b"


def iou_xyxy(a, b):
    # type: (Tuple[float, float, float, float], Tuple[float, float, float, float]) -> float
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    x1 = max(ax1, bx1)
    y1 = max(ay1, by1)
    x2 = min(ax2, bx2)
    y2 = min(ay2, by2)
    iw = max(0.0, x2 - x1)
    ih = max(0.0, y2 - y1)
    inter = iw * ih
    aa = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    bb = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = aa + bb - inter
    if union <= 0:
        return 0.0
    return inter / union


def match_tp_fp_fn(
    gt_boxes,  # type: List[Tuple[float, float, float, float]]
    pred_boxes,  # type: List[Tuple[float, float, float, float]]
    iou_thr,
):  # type: (...) -> Tuple[int, int, int]
    """Greedy one-to-one matching: each GT matches at most one pred; IoU >= threshold."""
    used_pred = set()
    tp = 0
    for gx in gt_boxes:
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
            tp += 1
            used_pred.add(best_j)
    fn = len(gt_boxes) - tp
    fp = len(pred_boxes) - len(used_pred)
    return tp, fp, fn


def classical_proposals(gray_uint8, params):
    # type: (np.ndarray, Dict[str, Any]) -> List[Tuple[float, float, float, float]]
    """
    Edge + morphology baseline. `gray_uint8` is uint8 HxW.
    params: clahe_clip (0=off), canny_low/high (0-255), morph_kernel, min_area, max_area, canny_sigma
    """
    g = gray_uint8.astype(np.float64) / 255.0
    clahe_clip = float(params["clahe_clip"])
    if clahe_clip > 0:
        # clip_limit in skimage is typically ~0.01–0.05; map OpenCV-style clip (e.g. 2–4) down
        clip_lim = min(0.08, max(0.005, clahe_clip / 80.0))
        g = exposure.equalize_adapthist(g, clip_limit=clip_lim)

    sigma = float(params.get("canny_sigma", 1.0))
    low = float(params["canny_low"]) / 255.0
    high = float(params["canny_high"]) / 255.0
    if high <= low:
        high = min(1.0, low + 0.05)

    edges = feature.canny(g, sigma=sigma, low_threshold=low, high_threshold=high)

    mk = int(params["morph_kernel"])
    if mk < 1:
        mk = 1
    selem = morphology.square(mk)
    closed = morphology.binary_closing(edges, selem)
    opened = morphology.binary_opening(closed, selem)

    lab = measure.label(opened)
    min_area = float(params["min_area"])
    max_area = float(params["max_area"])
    boxes = []  # type: List[Tuple[float, float, float, float]]
    for region in measure.regionprops(lab):
        area = float(region.area)
        if area < min_area or area > max_area:
            continue
        minr, minc, maxr, maxc = region.bbox
        x1, y1, x2, y2 = float(minc), float(minr), float(maxc), float(maxr)
        boxes.append((x1, y1, x2, y2))
    return boxes


def classical_pipeline_intermediates(gray_uint8, params):
    # type: (np.ndarray, Dict[str, Any]) -> Tuple[List[Tuple[float, float, float, float]], Dict[str, Any]]
    """
    Same pipeline as classical_proposals, but returns intermediate arrays for debugging / figures.

    Dict keys (image values are float64 in [0,1] unless noted):
      - uint8_input: original grayscale uint8
      - scaled_0_1: after dividing by 255
      - clahe_skipped: bool
      - clahe_clip_limit_skimage: float or None — see docstring of classical_proposals for mapping
      - after_clahe: float [0,1] or None if skipped
      - canny_edges: bool HxW
      - morph_closed, morph_opened: bool HxW
      - label_map: int32 labeled components (before area filter)
      - proposals_mask: bool — pixels belonging to regions that pass min/max area (for viz)
    """
    out = {}  # type: Dict[str, Any]
    out["uint8_input"] = gray_uint8

    g = gray_uint8.astype(np.float64) / 255.0
    out["scaled_0_1"] = g.copy()

    clahe_clip = float(params["clahe_clip"])
    if clahe_clip > 0:
        clip_lim = min(0.08, max(0.005, clahe_clip / 80.0))
        out["clahe_skipped"] = False
        out["clahe_clip_limit_skimage"] = float(clip_lim)
        out["clahe_clip_grid_param"] = float(clahe_clip)
        g = exposure.equalize_adapthist(g, clip_limit=clip_lim)
        out["after_clahe"] = g.copy()
    else:
        out["clahe_skipped"] = True
        out["clahe_clip_limit_skimage"] = None
        out["clahe_clip_grid_param"] = 0.0
        out["after_clahe"] = None

    sigma = float(params.get("canny_sigma", 1.0))
    low = float(params["canny_low"]) / 255.0
    high = float(params["canny_high"]) / 255.0
    if high <= low:
        high = min(1.0, low + 0.05)

    edges = feature.canny(g, sigma=sigma, low_threshold=low, high_threshold=high)
    out["canny_edges"] = edges

    mk = int(params["morph_kernel"])
    if mk < 1:
        mk = 1
    selem = morphology.square(mk)
    closed = morphology.binary_closing(edges, selem)
    opened = morphology.binary_opening(closed, selem)
    out["morph_closed"] = closed
    out["morph_opened"] = opened

    lab = measure.label(opened)
    out["label_map"] = lab

    min_area = float(params["min_area"])
    max_area = float(params["max_area"])
    keep = np.zeros_like(opened, dtype=bool)
    boxes = []  # type: List[Tuple[float, float, float, float]]
    for region in measure.regionprops(lab):
        area = float(region.area)
        if area < min_area or area > max_area:
            continue
        keep[lab == region.label] = True
        minr, minc, maxr, maxc = region.bbox
        x1, y1, x2, y2 = float(minc), float(minr), float(maxc), float(maxr)
        boxes.append((x1, y1, x2, y2))
    out["proposals_mask"] = keep

    return boxes, out


def load_grayscale(path):
    # type: (Path) -> np.ndarray
    img = io.imread(str(path), as_gray=True)
    if img.dtype == np.float64 or img.dtype == np.float32:
        if img.max() <= 1.0:
            img = img * 255.0
    return np.clip(img, 0, 255).astype(np.uint8)


def eval_split(
    dataset_root,
    split,
    params,
    iou_thr,
    progress=False,
    log=None,
):  # type: (Path, str, Dict[str, Any], float, bool, Optional[logging.Logger]) -> Tuple[Dict[str, Any], float]
    """Returns metrics dict and mean seconds per image."""
    if log is None:
        log = logging.getLogger(LOG_NAME)
    images_dir = dataset_root / split / "images"
    labels_dir = dataset_root / split / "labels"
    paths = iter_image_files(images_dir)
    tp_t = fp_t = fn_t = 0
    t0 = time.time()
    n = 0
    log.info("Evaluating split=%s on %d images", split, len(paths))
    iterator = tqdm_iter(
        paths,
        disable=not progress,
        desc="eval %s" % split,
        unit="img",
    )
    for img_path in iterator:
        stem = img_path.stem
        lp = find_label_path_for_image(stem, labels_dir)
        if lp is None:
            continue
        boxes, _ = parse_yolo_label(lp)
        gray = load_grayscale(img_path)
        h, w = gray.shape[:2]
        gt = gt_boxes_xyxy(boxes, w, h)
        preds = classical_proposals(gray, params)
        tp, fp, fn = match_tp_fp_fn(gt, preds, iou_thr)
        tp_t += tp
        fp_t += fp
        fn_t += fn
        n += 1
    elapsed = time.time() - t0
    mean_sec = elapsed / max(1, n)
    prec = tp_t / (tp_t + fp_t) if (tp_t + fp_t) > 0 else 0.0
    rec = tp_t / (tp_t + fn_t) if (tp_t + fn_t) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    log.info(
        "split=%s done: TP=%d FP=%d FN=%d P=%.4f R=%.4f F1=%.4f time=%.1fs (%.1f ms/img)",
        split,
        tp_t,
        fp_t,
        fn_t,
        prec,
        rec,
        f1,
        elapsed,
        mean_sec * 1000.0,
    )
    out = {
        "split": split,
        "images": n,
        "tp": tp_t,
        "fp": fp_t,
        "fn": fn_t,
        "precision_micro": prec,
        "recall_micro": rec,
        "f1_micro": f1,
        "seconds_total": elapsed,
        "seconds_per_image_mean": mean_sec,
        "iou_threshold": iou_thr,
    }
    return out, mean_sec


def grid():
    # type: () -> List[Dict[str, Any]]
    """Small search space; tuned on val subset only."""
    out = []
    for clahe_clip in (0.0, 2.0, 4.0):
        for canny_low in (30, 50, 80):
            for canny_high in (100, 150, 200):
                if canny_high <= canny_low:
                    continue
                for morph_kernel in (3, 5, 7):
                    for min_area in (200, 800, 2000):
                        out.append(
                            {
                                "clahe_clip": float(clahe_clip),
                                "canny_low": int(canny_low),
                                "canny_high": int(canny_high),
                                "canny_sigma": 1.0,
                                "morph_kernel": int(morph_kernel),
                                "min_area": float(min_area),
                                "max_area": 800000.0,
                            }
                        )
    return out


def eval_split_subset(
    dataset_root,
    split,
    params,
    iou_thr,
    paths_subset,
    progress=False,
    log=None,
    log_every_n=0,
):
    # type: (Path, str, Dict[str, Any], float, Sequence[Path], bool, Any, int) -> Tuple[int, int, int]
    labels_dir = dataset_root / split / "labels"
    tp_t = fp_t = fn_t = 0
    total = len(paths_subset)
    iterator = tqdm_iter(
        paths_subset,
        disable=not progress,
        desc="tune subset",
        unit="img",
        leave=False,
    )
    for n_done, img_path in enumerate(iterator, start=1):
        stem = img_path.stem
        lp = find_label_path_for_image(stem, labels_dir)
        if lp is None:
            continue
        boxes, _ = parse_yolo_label(lp)
        gray = load_grayscale(img_path)
        h, w = gray.shape[:2]
        gt = gt_boxes_xyxy(boxes, w, h)
        preds = classical_proposals(gray, params)
        tp, fp, fn = match_tp_fp_fn(gt, preds, iou_thr)
        tp_t += tp
        fp_t += fp
        fn_t += fn
        if log_every_n and log is not None and n_done % log_every_n == 0:
            log.info(
                "  subset progress %d/%d images (running sum TP=%d FP=%d FN=%d)",
                n_done,
                total,
                tp_t,
                fp_t,
                fn_t,
            )
    return tp_t, fp_t, fn_t


def tune_on_val(
    dataset_root,
    iou_thr,
    max_grid,
    tune_seed,
    tune_subset,
    progress=False,
    log=None,
):
    # type: (Path, float, int, int, int, bool, Optional[logging.Logger]) -> Dict[str, Any]
    if log is None:
        log = logging.getLogger(LOG_NAME)
    val_dir = dataset_root / "val" / "images"
    all_paths = iter_image_files(val_dir)
    rng = random.Random(tune_seed)
    if tune_subset > 0 and tune_subset < len(all_paths):
        paths = rng.sample(all_paths, tune_subset)
    else:
        paths = list(all_paths)

    grids = grid()
    rng.shuffle(grids)
    grids = grids[:max_grid]

    log.info(
        "Tuning on val: %d images, %d grid settings (IoU thr=%.2f)",
        len(paths),
        len(grids),
        iou_thr,
    )
    best = None  # type: Optional[Tuple[float, Dict[str, Any]]]
    grid_iter = tqdm_iter(
        grids,
        disable=not progress,
        desc="grid search",
        unit="cfg",
    )
    n_grids = len(grids)
    subset_log_every = 25 if len(paths) >= 50 else 10
    for gi, params in enumerate(grid_iter, start=1):
        log.info(
            "Grid %d/%d start (canny %s-%s, morph %s, min_area %s, clahe %s)",
            gi,
            n_grids,
            params["canny_low"],
            params["canny_high"],
            params["morph_kernel"],
            int(params["min_area"]),
            params["clahe_clip"],
        )
        tp, fp, fn = eval_split_subset(
            dataset_root,
            "val",
            params,
            iou_thr,
            paths,
            progress=progress,
            log=log,
            log_every_n=subset_log_every,
        )
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        log.info(
            "Grid %d/%d done F1=%.4f P=%.4f R=%.4f TP=%d FP=%d FN=%d",
            gi,
            n_grids,
            f1,
            prec,
            rec,
            tp,
            fp,
            fn,
        )
        if best is None or f1 > best[0]:
            best = (f1, dict(params))

    if best is None:
        raise RuntimeError("No grid candidates evaluated.")
    log.info("Best val F1=%.4f params=%s", best[0], best[1])
    return best[1]


def main():
    parser = argparse.ArgumentParser(description="Phase B classical PCB baseline")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "pcb" / "pcb-defect-dataset",
        help="pcb-defect-dataset root (contains data.yaml, val/, test/)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "outputs" / "phase_b",
        help="Directory for JSON + Markdown report",
    )
    parser.add_argument(
        "--iou-threshold",
        type=float,
        default=0.5,
        help="IoU threshold for matching a proposal to a ground-truth box",
    )
    parser.add_argument(
        "--tune-subset",
        type=int,
        default=250,
        help="Number of val images used for grid search (0 = full val)",
    )
    parser.add_argument(
        "--max-grid",
        type=int,
        default=48,
        help="Max parameter combinations to try (random subset of full grid)",
    )
    parser.add_argument("--tune-seed", type=int, default=42)
    parser.add_argument(
        "--skip-tune",
        action="store_true",
        help="Skip tuning; use built-in defaults or --fixed-params-json",
    )
    parser.add_argument(
        "--fixed-params-json",
        type=Path,
        default=None,
        help="Path to JSON dict of pipeline params (if skipping tune)",
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        default=None,
        help="Path to log file (default: <output-dir>/phase_b.log)",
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
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    log_path = args.log_file
    if log_path is None:
        log_path = out_dir / "phase_b.log"
    log = configure_logger(LOG_NAME, log_path, args.log_level, console=True)
    progress = not args.no_progress

    log.info("dataset_root=%s output_dir=%s", dataset_root, out_dir)
    log.info("progress_bars=%s log_file=%s", progress, log_path)

    if args.skip_tune and args.fixed_params_json:
        params = json.loads(args.fixed_params_json.read_text(encoding="utf-8"))
    elif args.skip_tune:
        params = {
            "clahe_clip": 2.0,
            "canny_low": 50,
            "canny_high": 150,
            "canny_sigma": 1.0,
            "morph_kernel": 5,
            "min_area": 800.0,
            "max_area": 800000.0,
        }
    else:
        params = tune_on_val(
            dataset_root,
            args.iou_threshold,
            args.max_grid,
            args.tune_seed,
            args.tune_subset,
            progress=progress,
            log=log,
        )

    metrics_val, _ = eval_split(
        dataset_root,
        "val",
        params,
        args.iou_threshold,
        progress=progress,
        log=log,
    )
    metrics_test, _ = eval_split(
        dataset_root,
        "test",
        params,
        args.iou_threshold,
        progress=progress,
        log=log,
    )

    report = {
        "dataset_root": str(dataset_root),
        "note": (
            "Classical Canny + morphology baseline (scikit-image); thresholds chosen on val "
            "subset only, then fixed for full val and test. Metrics are micro precision/recall/F1 "
            "over all ground-truth boxes vs proposals (IoU matching)."
        ),
        "params": params,
        "tuning": {
            "subset": args.tune_subset,
            "max_grid": args.max_grid,
            "seed": args.tune_seed,
            "skipped": bool(args.skip_tune),
        },
        "val": metrics_val,
        "test": metrics_test,
    }
    (out_dir / "phase_b_summary.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    lines = []
    lines.append("# Phase B — Classical computer vision baseline")
    lines.append("")
    lines.append("- Dataset: `%s`" % dataset_root)
    lines.append(
        "- Matching: each GT box can match one proposal with IoU ≥ **%.2f**; "
        "micro precision/recall/F1 aggregate TP/FP/FN over all boxes." % args.iou_threshold
    )
    lines.append("")
    lines.append("## Frozen pipeline parameters (after tuning on val)")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps(params, indent=2))
    lines.append("```")
    lines.append("")
    lines.append("## Results")
    lines.append("")
    lines.append("| Split | Images | TP | FP | FN | Precision | Recall | F1 | sec/image (mean) |")
    lines.append("|-------|--------|----|----|----|-----------|--------|----|--------------------|")
    for m in (metrics_val, metrics_test):
        lines.append(
            "| %s | %d | %d | %d | %d | %.4f | %.4f | %.4f | %.4f |"
            % (
                m["split"],
                m["images"],
                m["tp"],
                m["fp"],
                m["fn"],
                m["precision_micro"],
                m["recall_micro"],
                m["f1_micro"],
                m["seconds_per_image_mean"],
            )
        )
    lines.append("")
    lines.append(
        "Interpretation: this baseline does **not** classify defect type; it only proposes "
        "regions from edges. Low precision usually means many edge fragments (false positives); "
        "low recall means missed faint defects. Compare to deep detectors in Phase C."
    )
    lines.append("")
    (out_dir / "phase_b_report.md").write_text("\n".join(lines), encoding="utf-8")

    log.info("Wrote %s", out_dir / "phase_b_report.md")
    log.info("Wrote %s", out_dir / "phase_b_summary.json")
    log.info(
        "Val F1: %.4f | Test F1: %.4f",
        metrics_val["f1_micro"],
        metrics_test["f1_micro"],
    )


if __name__ == "__main__":
    main()
