#!/usr/bin/env python3
"""
Phase C: train an object detector (Ultralytics YOLOv8) on the PCB YOLO dataset.

Steps:
  1) Build a cache where every image stem has a matching label file (handles _600/_256).
  2) Write an Ultralytics dataset YAML pointing at that cache.
  3) Fine-tune a pretrained YOLO model.

Requires Python 3.8+ and: pip install -r requirements-phase-c.txt

Logging: default log file outputs/phase_c/phase_c_train.log + stdout (flushed).
Progress: tqdm while building cache; YOLO training uses Ultralytics' own progress output.

Example (run on your GPU node):
  PYTHONUNBUFFERED=1 python3 -u src/phase_c_train.py --device 0 --epochs 50 --batch 16 --imgsz 640

Air-gapped / no GitHub: pass a local --model path and add --no-amp (Ultralytics otherwise
downloads a small checkpoint during the AMP self-check).
"""

from __future__ import print_function

import argparse
import logging
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from pcb_dataset import load_class_names

from phase_c_cache import build_dataset_cache, write_ultralytics_yaml
from phase_c_deps import ultralytics_import_error_message
from run_logging import configure_logger


def main() -> None:
    if sys.version_info < (3, 8):
        raise SystemExit(
            "phase_c_train.py requires Python 3.8+ (Ultralytics). This interpreter is "
            "%d.%d.%d.\n"
            "On the cluster: `module avail python` then e.g. "
            "`module load python/3.10` (names vary), then:\n"
            "  rm -rf .venv && python3 -m venv .venv && source .venv/bin/activate\n"
            "  python3 -m pip install -U pip setuptools wheel\n"
            "  pip install -r requirements-phase-c.txt"
            % (sys.version_info[0], sys.version_info[1], sys.version_info[2])
        )

    parser = argparse.ArgumentParser(description="Phase C: YOLOv8 PCB detector training")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "pcb" / "pcb-defect-dataset",
        help="Original pcb-defect-dataset (train/val/test with images+labels)",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "outputs" / "phase_c" / "yolo_cache",
        help="Writable cache with symlinked images + copied labels",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "outputs" / "phase_c",
        help="Where to write dataset YAML and Ultralytics run outputs",
    )
    parser.add_argument(
        "--dataset-yaml",
        type=Path,
        default=None,
        help="Path for generated Ultralytics YAML (default: <output-dir>/pcb_yolov8.yaml)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n.pt",
        help="Ultralytics pretrained weights name or path (e.g. yolov8n.pt, yolov8s.pt)",
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument(
        "--device",
        type=str,
        default="0",
        help="CUDA device index or 'cpu'",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Dataloader workers (lower if shared filesystem is slow)",
    )
    parser.add_argument(
        "--project",
        type=str,
        default=None,
        help="Ultralytics project dir (default: <output-dir>/runs)",
    )
    parser.add_argument("--name", type=str, default="pcb_detect", help="Ultralytics run name")
    parser.add_argument("--patience", type=int, default=20, help="Early stopping patience")
    parser.add_argument(
        "--mosaic",
        type=float,
        default=0.0,
        help="Mosaic augmentation prob (0 disables; safer for tiny defects)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )
    parser.add_argument(
        "--skip-cache",
        action="store_true",
        help="Reuse existing cache without rebuilding (must already be correct)",
    )
    parser.add_argument(
        "--no-amp",
        action="store_true",
        help="Disable mixed precision (FP16). Use on air-gapped nodes: Ultralytics' AMP "
        "self-check tries to download weights from GitHub otherwise.",
    )
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument(
        "--log-file",
        type=Path,
        default=None,
        help="Log file path (default: <output-dir>/phase_c_train.log)",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable tqdm bars during cache build",
    )
    parser.add_argument(
        "--cache-log-every",
        type=int,
        default=500,
        help="Log cache progress every N images (0 = only start/end per split). Default 500.",
    )
    args = parser.parse_args()

    dataset_root = args.dataset_root.resolve()
    yaml_src = dataset_root / "data.yaml"
    if not yaml_src.is_file():
        raise SystemExit("Missing %s" % yaml_src)

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.cache_dir.resolve()
    dataset_yaml = args.dataset_yaml or (out_dir / "pcb_yolov8.yaml")
    dataset_yaml = dataset_yaml.resolve()

    log_path = args.log_file or (out_dir / "phase_c_train.log")
    configure_logger("phase_c", log_path, args.log_level, console=True)
    log = logging.getLogger("phase_c.train")
    progress = not args.no_progress

    log.info("dataset_root=%s cache_dir=%s output_dir=%s", dataset_root, cache_dir, out_dir)
    log.info("progress_bars_cache=%s log_file=%s", progress, log_path)

    if not args.skip_cache:
        log.info("Building YOLO cache at %s", cache_dir)
        stats = build_dataset_cache(
            dataset_root,
            cache_dir,
            progress=progress,
            log_every_n=max(0, int(args.cache_log_every)),
        )
        log.info("Cache stats: %s", stats)
    else:
        log.info("Skipping cache build; using %s", cache_dir)

    names = load_class_names(yaml_src)
    write_ultralytics_yaml(dataset_yaml, cache_dir, names)
    log.info("Dataset YAML: %s", dataset_yaml)

    try:
        from ultralytics import YOLO  # type: ignore
    except ImportError as e:
        raise SystemExit(ultralytics_import_error_message(e))

    project = args.project or str(out_dir / "runs")

    model = YOLO(args.model)
    log.info(
        "Starting train model=%s epochs=%d imgsz=%d batch=%s device=%s amp=%s (Ultralytics will print epoch progress)",
        args.model,
        args.epochs,
        args.imgsz,
        args.batch,
        args.device,
        not args.no_amp,
    )
    model.train(
        data=str(dataset_yaml),
        epochs=int(args.epochs),
        imgsz=int(args.imgsz),
        batch=int(args.batch),
        device=args.device,
        workers=int(args.workers),
        project=str(project),
        name=str(args.name),
        exist_ok=True,
        patience=int(args.patience),
        seed=int(args.seed),
        mosaic=float(args.mosaic),
        plots=True,
        amp=not args.no_amp,
    )
    log.info("Training finished. Weights under %s/%s/weights/", project, args.name)


if __name__ == "__main__":
    main()
