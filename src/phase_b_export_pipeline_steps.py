#!/usr/bin/env python3
"""
Export intermediate images for the Phase B classical pipeline (one PCB image).

Saves one PNG per step so you can follow grayscale → (CLAHE) → Canny → morphology →
labels → accepted proposal regions → boxes on the original photo.

Also writes pipeline_steps_README.txt explaining the clahe_clip mapping.

Python 3.6+; needs matplotlib for the final overlay figure (same as phase_b_visualize).
"""

from __future__ import print_function

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

_SRC = Path(__file__).resolve().parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from skimage import io, util  # type: ignore
from skimage.color import label2rgb  # type: ignore

from phase_b_classical import classical_pipeline_intermediates, load_grayscale  # noqa: E402


def _save_float01(path, arr):
    # type: (Path, np.ndarray) -> None
    u8 = util.img_as_ubyte(np.clip(arr, 0.0, 1.0))
    io.imsave(str(path), u8)


def _save_bool(path, arr):
    # type: (Path, np.ndarray) -> None
    io.imsave(str(path), (arr.astype(np.uint8) * 255))


def _save_u8(path, arr):
    # type: (Path, np.ndarray) -> None
    io.imsave(str(path), arr)


def write_readme(out_dir, params, meta):
    # type: (Path, Dict[str, Any], Dict[str, Any]) -> None
    lines = []
    lines.append("Phase B classical pipeline — step-by-step export")
    lines.append("")
    lines.append("## clahe_clip (grid hyperparameter) vs skimage clip_limit")
    lines.append("")
    lines.append(
        "The JSON field `clahe_clip` in your tuned params is NOT passed directly to scikit-image. "
        "OpenCV CLAHE uses a different scale than skimage's `equalize_adapthist(..., clip_limit=...)`."
    )
    lines.append("")
    lines.append("In code (phase_b_classical.classical_proposals):")
    lines.append("")
    lines.append("  If clahe_clip <= 0: CLAHE is skipped.")
    lines.append("  Otherwise:")
    lines.append("    clip_limit_skimage = min(0.08, max(0.005, clahe_clip / 80.0))")
    lines.append("    g = exposure.equalize_adapthist(g, clip_limit=clip_limit_skimage)")
    lines.append("")
    lines.append("Examples:")
    lines.append("  clahe_clip=2.0  -> clip_limit ≈ 0.025")
    lines.append("  clahe_clip=4.0  -> clip_limit ≈ 0.050")
    lines.append("  clahe_clip=100  -> clip_limit capped at 0.08")
    lines.append("  clahe_clip=0.1  -> clip_limit floored at 0.005")
    lines.append("")
    lines.append("This run:")
    lines.append("  clahe_clip (param) = %s" % meta.get("clahe_clip_grid_param"))
    lines.append("  CLAHE skipped?      = %s" % meta.get("clahe_skipped"))
    lines.append("  clip_limit used     = %s" % meta.get("clahe_clip_limit_skimage"))
    lines.append("")
    lines.append("Full params JSON:")
    lines.append(json.dumps(params, indent=2))
    lines.append("")
    (out_dir / "pipeline_steps_README.txt").write_text("\n".join(lines), encoding="utf-8")


def save_boxes_on_rgb(rgb, boxes, out_path, title):
    # type: (np.ndarray, Any, Path, str) -> None
    fig, ax = plt.subplots(1, 1, figsize=(12, 12))
    ax.imshow(rgb)
    ax.set_axis_off()
    ax.set_title(title)
    for x1, y1, x2, y2 in boxes:
        w, h = x2 - x1, y2 - y1
        rect = patches.Rectangle(
            (x1, y1),
            w,
            h,
            linewidth=2,
            edgecolor="lime",
            facecolor="none",
        )
        ax.add_patch(rect)
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=120, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Export Phase B pipeline intermediate images")
    parser.add_argument(
        "--image",
        type=Path,
        required=True,
        help="Path to a PCB image (e.g. val/images/....jpg)",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "outputs" / "phase_b" / "phase_b_summary.json",
        help="phase_b_summary.json (uses .params)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output folder (default: outputs/phase_b/pipeline_steps/<stem>/)",
    )
    args = parser.parse_args()

    img_path = args.image.resolve()
    if not img_path.is_file():
        raise SystemExit("Image not found: %s" % img_path)

    summary_path = args.summary_json.resolve()
    if not summary_path.is_file():
        raise SystemExit("Missing %s" % summary_path)
    with open(summary_path, encoding="utf-8") as f:
        summary = json.load(f)
    params = summary["params"]

    stem = img_path.stem
    out_dir = args.output_dir
    if out_dir is None:
        out_dir = Path(__file__).resolve().parents[1] / "outputs" / "phase_b" / "pipeline_steps" / stem
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    gray = load_grayscale(img_path)
    boxes, inter = classical_pipeline_intermediates(gray, params)

    # 01 input grayscale
    _save_u8(out_dir / "01_grayscale_uint8.png", gray)

    # 02 same as scaled [0,1] shown as 8-bit
    _save_float01(out_dir / "02_scaled_to_unit_interval.png", inter["scaled_0_1"])

    if inter.get("clahe_skipped"):
        _save_u8(out_dir / "03_after_clahe_SKIPPED.png", gray)
    else:
        assert inter["after_clahe"] is not None
        _save_float01(out_dir / "03_after_equalize_adapthist_CLAHE.png", inter["after_clahe"])

    _save_bool(out_dir / "04_canny_edges.png", inter["canny_edges"])
    _save_bool(out_dir / "05_morph_binary_closing.png", inter["morph_closed"])
    _save_bool(out_dir / "06_morph_binary_opening.png", inter["morph_opened"])

    g_for_label = inter["after_clahe"] if inter["after_clahe"] is not None else inter["scaled_0_1"]
    lab_rgb = label2rgb(inter["label_map"], image=g_for_label, bg_label=0, alpha=0.35)
    io.imsave(str(out_dir / "07_label_map_overlay.png"), util.img_as_ubyte(lab_rgb))

    # Pixels that belong to a connected component whose area passed min_area / max_area
    _save_bool(out_dir / "08_proposals_kept_by_area_mask.png", inter["proposals_mask"])

    rgb = io.imread(str(img_path))
    if rgb.ndim == 2:
        rgb = np.stack([rgb, rgb, rgb], axis=-1)
    if rgb.shape[-1] == 4:
        rgb = rgb[..., :3]

    save_boxes_on_rgb(
        rgb,
        boxes,
        out_dir / "09_final_proposal_boxes_on_RGB.png",
        title="%s (%d boxes)" % (stem, len(boxes)),
    )

    meta = {
        "clahe_clip_grid_param": inter.get("clahe_clip_grid_param"),
        "clahe_skipped": inter.get("clahe_skipped"),
        "clahe_clip_limit_skimage": inter.get("clahe_clip_limit_skimage"),
    }
    write_readme(out_dir, params, meta)

    print("Wrote steps under: %s" % out_dir)
    print("Read: %s" % (out_dir / "pipeline_steps_README.txt"))


if __name__ == "__main__":
    main()
