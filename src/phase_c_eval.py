#!/usr/bin/env python3
"""
Phase C: evaluate a trained YOLO detector (mAP50, mAP50-95, per-class AP).

Uses the same generated dataset YAML as training (cache + pcb_yolov8.yaml).

Example:
  python3 src/phase_c_eval.py \\
    --weights outputs/phase_c/runs/pcb_detect/weights/best.pt \\
    --split test \\
    --device 0
"""

from __future__ import print_function

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict

_SRC = Path(__file__).resolve().parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from phase_c_deps import ultralytics_import_error_message
from run_logging import configure_logger


def metrics_to_dict(metrics) -> Dict[str, Any]:
    """Best-effort conversion across Ultralytics versions."""
    out = {}  # type: Dict[str, Any]
    if hasattr(metrics, "results_dict") and isinstance(metrics.results_dict, dict):
        # copy primitives only
        for k, v in metrics.results_dict.items():
            try:
                json.dumps(v)
                out[k] = v
            except TypeError:
                out[k] = str(v)
        return out
    try:
        box = metrics.box
        out["metrics/mAP50-95(B)"] = float(box.map)
        out["metrics/mAP50(B)"] = float(box.map50)
        if hasattr(box, "map75"):
            out["metrics/mAP75(B)"] = float(box.map75)
        if hasattr(box, "mp"):
            out["metrics/precision(B)"] = float(box.mp)
        if hasattr(box, "mr"):
            out["metrics/recall(B)"] = float(box.mr)
        if hasattr(box, "maps") and box.maps is not None:
            out["metrics/AP_per_class"] = [float(x) for x in box.maps]
    except Exception as exc:
        out["parse_error"] = str(exc)
    return out


def main() -> None:
    if sys.version_info < (3, 8):
        raise SystemExit(
            "phase_c_eval.py requires Python 3.8+. This interpreter is %d.%d.%d. "
            "Use a newer venv (see phase_c_train.py docstring)."
            % (sys.version_info[0], sys.version_info[1], sys.version_info[2])
        )

    parser = argparse.ArgumentParser(description="Phase C: YOLO validation / test metrics")
    parser.add_argument(
        "--weights",
        type=Path,
        required=True,
        help="Path to best.pt (or last.pt)",
    )
    parser.add_argument(
        "--dataset-yaml",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "outputs" / "phase_c" / "pcb_yolov8.yaml",
        help="Ultralytics dataset YAML from training",
    )
    parser.add_argument(
        "--split",
        choices=("val", "test"),
        default="val",
        help="Which split from the YAML to evaluate",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Write metrics JSON (default: <output-dir>/phase_c_metrics_<split>.json)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "outputs" / "phase_c",
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--amp",
        action="store_true",
        help="Enable AMP during val (faster on GPU; may hit network for AMP self-check on some Ultralytics versions).",
    )
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument(
        "--log-file",
        type=Path,
        default=None,
        help="Log file (default: <output-dir>/phase_c_eval.log)",
    )
    args = parser.parse_args()

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.log_file or (out_dir / "phase_c_eval.log")
    configure_logger("phase_c", log_path, args.log_level, console=True)
    log = logging.getLogger("phase_c.eval")
    log.info("log_file=%s", log_path)

    weights = args.weights.resolve()
    if not weights.is_file():
        raise SystemExit("Weights not found: %s" % weights)

    dataset_yaml = args.dataset_yaml.resolve()
    if not dataset_yaml.is_file():
        raise SystemExit("Dataset YAML not found: %s (train first?)" % dataset_yaml)

    try:
        from ultralytics import YOLO  # type: ignore
    except ImportError as e:
        raise SystemExit(ultralytics_import_error_message(e))

    model = YOLO(str(weights))
    log.info("Running val split=%s weights=%s data=%s", args.split, weights, dataset_yaml)

    metrics = model.val(
        data=str(dataset_yaml),
        split=args.split,
        imgsz=int(args.imgsz),
        batch=int(args.batch),
        device=args.device,
        workers=int(args.workers),
        plots=True,
        amp=bool(args.amp),
    )

    payload = {
        "weights": str(weights),
        "dataset_yaml": str(dataset_yaml),
        "split": args.split,
        "metrics": metrics_to_dict(metrics),
    }

    out_json = args.output_json or (out_dir / ("phase_c_metrics_%s.json" % args.split))
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log.info("Wrote %s", out_json)
    print(json.dumps(payload["metrics"], indent=2))


if __name__ == "__main__":
    main()
