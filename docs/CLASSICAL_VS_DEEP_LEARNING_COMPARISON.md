# Classical CV vs Deep Learning — Results Comparison (PCB Defects)

This note compares **Phase B** (classical edge + morphology proposals) with **Phase C** (YOLOv8n fine-tuned on the same PCB dataset). Numbers come from files already in `outputs/`; paths are relative to the project root.

---

## 1. What each pipeline actually does

| Aspect | Phase B — Classical CV | Phase C — Deep learning (YOLOv8n) |
|--------|-------------------------|-------------------------------------|
| **Output** | Unlabeled **bounding-box proposals** from Canny edges + morphology + area filters | **Boxes + defect class** (6 classes) |
| **Defect typing** | No — any proposal is “a blob” | Yes — `mouse_bite`, `spur`, `missing_hole`, `short`, `open_circuit`, `spurious_copper` |
| **Parameters** | Fixed after a small-grid search on **val** only (`phase_b_summary.json`) | Fine-tuned weights; `best.pt` chosen using **val** metrics during training |
| **Matching rule** | Micro-averaged box match: one GT box can match at most one proposal with **IoU ≥ 0.5** | Standard COCO-style **mAP** (IoU 0.5 and 0.5:0.95), plus reported **precision/recall** for boxes |

Because Phase B does **not** predict class labels, it is a **localization / proposal** baseline, not a full inspection competitor. The comparison still shows how far rule-based geometry gets versus a learned detector on the **same splits**.

---

## 2. Detection quality on **val** and **test**

### 2.1 Phase B (classical) — micro precision / recall / F1 over boxes

Source: `outputs/phase_b/phase_b_report.md`, `outputs/phase_b/phase_b_summary.json`.  
IoU threshold for a true positive: **0.5**.

| Split | Images | TP | FP | FN | Precision | Recall | F1 |
|-------|--------|----|----|-----|-----------|--------|-----|
| **val** | 1066 | 42 | 9 480 | 2 122 | **0.0044** | **0.0194** | **0.0072** |
| **test** | 1068 | 33 | 9 494 | 2 125 | **0.0035** | **0.0153** | **0.0056** |

**Readout:** extremely **low precision** (many spurious proposals) and **low recall** (most defects missed). The Phase B report notes this explicitly: edge fragments drive false positives; subtle defects are often missed.

### 2.2 Phase C (YOLOv8n) — validation (epoch 50, last row of training log)

Source: `outputs/phase_c/runs/pcb_detect/results.csv` (epoch **50**).

| Split | Precision (B) | Recall (B) | mAP50 (B) | mAP50-95 (B) |
|-------|----------------|------------|-----------|---------------|
| **val** | **0.986** | **0.991** | **0.993** | **0.667** |

### 2.3 Phase C (YOLOv8n) — **test** (held-out evaluation)

Source: `outputs/phase_c/phase_c_metrics_test.json` (run: `src/phase_c_eval.py --split test`).

| Split | Precision (B) | Recall (B) | mAP50 (B) | mAP50-95 (B) |
|-------|----------------|------------|-----------|---------------|
| **test** | **0.986** | **0.992** | **0.992** | **0.662** |

**Readout:** test metrics are **very close to val**, which suggests **no large train/val/test domain shift** for this dataset, and that the model **generalizes** well to test at IoU 0.5. **mAP50-95** is substantially lower than **mAP50**, which is typical: boxes align well at a loose overlap threshold but are **less tight** under stricter IoU.

---

## 3. Side-by-side summary (test split, where both have numbers)

| Metric | Phase B (test) | Phase C (test) |
|--------|----------------|----------------|
| **Precision** | 0.0035 | 0.986 |
| **Recall** | 0.0153 | 0.992 |
| **F1** (Phase B only) | 0.0056 | — |
| **mAP50** | — | 0.992 |
| **mAP50-95** | — | 0.662 |

Phase C does not report a single **F1** in the JSON export; **mAP** is the standard summary for detectors. The magnitude gap in **precision/recall** versus Phase B is **orders of magnitude** on the same **IoU ≥ 0.5** notion of a correct box (Phase B micro P/R vs Phase C’s detector P/R at default val settings).

---

## 4. Speed (order of magnitude)

| Pipeline | Split | Mean time / image | Source |
|----------|-------|-------------------|--------|
| Phase B | test | **~0.09 s** (~11 Hz CPU-side pipeline) | `phase_b_summary.json` → `seconds_per_image_mean` |
| Phase C | test | **~2.4 ms** preprocess + **~1.5 ms** inference + **~0.9 ms** postprocess (per Ultralytics line printout) | Terminal log from `phase_c_eval.py` on **NVIDIA A100-SXM4-40GB** |

**Caveat:** Phase C timing is for **GPU inference** with batching inside the validator; Phase B is **CPU** scikit-image. A fair deployment comparison would fix **hardware**, **batch size**, and **I/O** (disk vs memory).

---

## 5. Interpretation (for reports)

1. **Classical baseline:** Useful to show **failure modes** of fixed thresholds (lighting, texture, tiny defects): many **FP** edge blobs and **FN** on subtle damage. It does **not** solve the labeled **six-class** task.
2. **Deep learning:** Learns features and joint **localization + classification**, giving **high mAP50** and **high recall** on test — appropriate for YOLO-labeled PCB inspection.
3. **Remaining gap:** **mAP50-95** << **mAP50** implies room to improve **box tightness**, not just “finding something.”
4. **Methodology:** `best.pt` was selected using **validation** performance; **test** was evaluated **once** with `phase_c_eval.py` — good practice, but readers should know **model selection** used val.

---

## 6. Artifact index

| Artifact | Path |
|----------|------|
| Phase B narrative + table | `outputs/phase_b/phase_b_report.md` |
| Phase B machine-readable metrics | `outputs/phase_b/phase_b_summary.json` |
| Phase C training curves + val metrics | `outputs/phase_c/runs/pcb_detect/results.csv` |
| Phase C test metrics JSON | `outputs/phase_c/phase_c_metrics_test.json` |
| Phase C weights | `outputs/phase_c/runs/pcb_detect/weights/best.pt` |
| Phase C val plots (training run) | `outputs/phase_c/runs/pcb_detect/*.png`, `val_batch*_pred.jpg` |
| Phase C eval plots (Ultralytics default path) | `runs/detect/val/` (created when running `phase_c_eval.py` with `plots=True`) |

---

## 7. Reproduce

**Classical val + test** (after tuning params as in summary):

```bash
python -u src/phase_b_classical.py   # uses defaults / frozen params; see script for flags
```

**Deep learning test eval**:

```bash
python -u src/phase_c_eval.py \
  --weights outputs/phase_c/runs/pcb_detect/weights/best.pt \
  --dataset-yaml outputs/phase_c/pcb_yolov8.yaml \
  --split test \
  --device 0
```

---

*Generated to align with `docs/IMPLEMENTATION_PLAN.md` (Phase B vs Phase C narrative). Update this file if you change pipelines, splits, or rerun evaluation.*
