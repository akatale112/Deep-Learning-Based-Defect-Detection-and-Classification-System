"""
Shared PCB dataset helpers: YOLO labels, image↔label pairing (_600 ↔ _256 stems).

Used by Phase A inventory and Phase B classical baseline.
Python 3.6+.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val", "test")


def resolution_alt_stem(stem):
    # type: (str) -> Optional[str]
    """Many PCB splits use `_600` images with `_256` labels (same logical id)."""
    if stem.endswith("_600"):
        return stem[:-4] + "_256"
    if stem.endswith("_256"):
        return stem[:-4] + "_600"
    return None


def find_label_path_for_image(stem, labels_dir):
    # type: (str, Path) -> Optional[Path]
    direct = labels_dir / ("%s.txt" % stem)
    if direct.exists():
        return direct
    alt = resolution_alt_stem(stem)
    if alt:
        p = labels_dir / ("%s.txt" % alt)
        if p.exists():
            return p
    return None


def find_image_path_for_label(stem, images_dir):
    # type: (str, Path) -> Optional[Path]
    for ext in sorted(IMAGE_EXTENSIONS):
        p = images_dir / ("%s%s" % (stem, ext))
        if p.exists():
            return p
    alt = resolution_alt_stem(stem)
    if alt:
        for ext in sorted(IMAGE_EXTENSIONS):
            p2 = images_dir / ("%s%s" % (alt, ext))
            if p2.exists():
                return p2
    return None


def load_class_names(yaml_path):
    # type: (Path) -> Dict[int, str]
    """Parse `names:` block from data.yaml (stdlib only)."""
    out = {}  # type: Dict[int, str]
    in_names = False
    for line in yaml_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("names:"):
            in_names = True
            continue
        if not in_names or not stripped or stripped.startswith("#"):
            continue
        if ":" not in stripped:
            continue
        key, _, rest = stripped.partition(":")
        key = key.strip()
        if not key.isdigit():
            continue
        out[int(key)] = rest.strip()
    return dict(sorted(out.items()))


def iter_image_files(images_dir):
    # type: (Path) -> List[Path]
    files = []
    for p in images_dir.iterdir():
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            files.append(p)
    return sorted(files)


def parse_yolo_label(path):
    # type: (Path) -> Tuple[List[Tuple[int, float, float, float, float]], List[str]]
    """Returns (valid_boxes, raw_invalid_line_messages)."""
    boxes = []  # type: List[Tuple[int, float, float, float, float]]
    bad = []  # type: List[str]
    if not path.exists():
        return boxes, ["missing_file"]
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        return boxes, bad
    for i, line in enumerate(text.splitlines(), start=1):
        parts = line.split()
        if len(parts) != 5:
            bad.append("line %d: expected 5 fields, got %d" % (i, len(parts)))
            continue
        try:
            cid = int(float(parts[0]))
            xc, yc, w, h = map(float, parts[1:5])
        except ValueError as e:
            bad.append("line %d: parse error (%s)" % (i, e))
            continue
        if not (0 <= xc <= 1 and 0 <= yc <= 1 and 0 <= w <= 1 and 0 <= h <= 1):
            bad.append("line %d: coords out of [0,1] range" % i)
        boxes.append((cid, xc, yc, w, h))
    return boxes, bad


def yolo_to_xyxy(xc, yc, w, h, img_w, img_h):
    # type: (float, float, float, float, int, int) -> Tuple[float, float, float, float]
    x1 = (xc - w / 2.0) * img_w
    y1 = (yc - h / 2.0) * img_h
    x2 = (xc + w / 2.0) * img_w
    y2 = (yc + h / 2.0) * img_h
    return x1, y1, x2, y2


def gt_boxes_xyxy(boxes, img_w, img_h):
    # type: (List[Tuple[int, float, float, float, float]], int, int) -> List[Tuple[float, float, float, float]]
    out = []
    for _, xc, yc, bw, bh in boxes:
        out.append(yolo_to_xyxy(xc, yc, bw, bh, img_w, img_h))
    return out
