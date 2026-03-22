# Implementation Plan: PCB Defect Detection and Classification

This document describes what to build, in what order, and why each step matters, using plain language. The PCB images and labels live here:

**Local dataset path:** `/home/pmodi08/Defect Dectation/pcb-defect-dataset`

The folder layout is:

- `train/`, `val/`, `test/` — each contains `images/` and `labels/`
- Label files are YOLO-style: one `.txt` per image; each line is `class_id x_center y_center width height` with coordinates normalized between 0 and 1 (relative to image width and height)

Rough sizes: thousands of training images and about a thousand each for validation and test. Filenames mention defect types such as missing hole, short, open circuit, spur, spurious copper, and mouse bite, which matches common PCB defect benchmarks.

---

## 1. Goals (what “done” looks like)

1. **Detect** whether a PCB image contains defects and **where** they are (bounding boxes), using the provided labels.
2. **Classify** each defect into the correct type (and optionally compare with a classical pipeline: edges, morphology, thresholding).
3. **Measure performance** with clear numbers: accuracy or mAP, confusion matrix, false positives vs false negatives, and speed (images per second or milliseconds per image).
4. **Deliver** a small proof-of-concept: trained models, evaluation script, and a short note on how results compare to classical methods and to expectations from the literature.

The resume line mentions ResNet-50 in PyTorch. That fits image-level classification (whole board or cropped defect patches). Your labels are detection format. The plan below uses both: detection where the data naturally supports it, and ResNet-style classification where you want a direct comparison to classical + deep learning on classification tasks.

---

## 2. Phase A — Understand the data (before coding models)

### 2.1 Inventory

- Count images per split (train / val / test).
- List unique class IDs in all label files and map them to human-readable names (from dataset documentation or by inferring from filenames if needed).
- Check for missing pairs: every image should have a matching label file (or an empty `.txt` if no objects — confirm whether that occurs).

### 2.2 Visual sanity check

- Plot a few images with boxes drawn from the labels. This catches wrong coordinate order, wrong image extensions, or train/test leakage.

### 2.3 Decide the primary task

| Approach | What you train | Best when |
|----------|----------------|-----------|
| **Object detection** | Model outputs boxes + class per box | You want to match the YOLO labels directly; localization matters for inspection. |
| **Classification (ResNet-50)** | Single label per crop or per full image | You want a clear baseline aligned with “CNN classifier” and classical comparison on patches. |

**Recommendation:** Treat detection as the main task aligned with the dataset, and add ResNet-50 on cropped defect patches (and/or “defect vs no defect” on windows) for the classification and classical-vs-DL story.

---

## 3. Phase B — Classical computer vision baseline

**Purpose:** Show why learning-based methods are needed, and quantify speed and failure modes.

### 3.1 Preprocessing

- Convert to grayscale or use a fixed color space; optionally normalize illumination (e.g., CLAHE) so edges are stable under lighting names like `light_09` in filenames.

### 3.2 Edge-based pipeline (example)

- **Edges:** Canny or Sobel on the copper/board contrast.
- **Morphology:** closing/opening to connect or break regions — useful for scratches vs copper blobs.
- **Connected components** or contour analysis to propose regions.

### 3.3 Rules and limitations

- Tune thresholds on **validation only**, then freeze them for test.
- Classical methods often struggle when: defects are subtle, rotation/lighting varies a lot, or defects look like legitimate copper features. Document false positives (healthy copper flagged as defect) vs false negatives (missed defects).

**Deliverable:** A script that runs the classical pipeline on `val/` and `test/`, outputs precision/recall or a simple defect hit rate, and runtime per image.

---

## 4. Phase C — Deep learning: detection (matches your labels)

### 4.1 Why detection here

Your labels are boxes, not just one class per image. A detector learns location + class jointly, which matches automated inspection better than only classifying a whole photo.

### 4.2 Practical choices

- YOLO-family (small variants) or Faster R-CNN / RetinaNet in PyTorch — all can read YOLO-format labels after conversion to the framework’s expected dataset class.
- **Training:** Start with a pretrained backbone on ImageNet (or COCO), then fine-tune on PCB — small defects benefit from transfer learning.
- **Augmentation:** Flips, slight rotation (your data already has rotation in names), color jitter; mosaic/cutmix only if they do not break tiny defects — validate carefully.

### 4.3 Metrics

- mAP (mean Average Precision) at IoU 0.5 (and 0.5:0.95 if you want stricter localization).
- Per-class precision/recall for each defect type.
- Compare false positives to the classical pipeline on the same split.

---

## 5. Phase D — Deep learning: ResNet-50 classification (PyTorch)

### 5.1 How to build classification data from detection labels

- Crop each bounding box from the image with a small margin; assign the label from `class_id`.
- **Balance classes:** oversample rare defects or use class weights so the model does not always predict the majority class.
- **Optional:** Add background crops from areas with no defect label to train “non-defect patch” vs “defect patch.”

### 5.2 Model

- ResNet-50 pretrained on ImageNet, replace the final layer with `num_classes` outputs.
- **Loss:** cross-entropy; optionally focal loss if classes are very imbalanced.
- **Metrics:** top-1 accuracy, macro-F1, confusion matrix.

### 5.3 Link to the project story

This stage directly supports: “feasibility,” “annotated datasets,” and “92% accuracy” style claims — always report **which split** and **which task** (patch classification vs full image) when stating a number.

---

## 6. Phase E — Literature review (feasibility and design)

Use the review to justify architecture and preprocessing, not as decoration.

- **Search for:** PCB defect detection, surface-mount inspection, industrial defect datasets, small object detection, transfer learning for inspection.
- **Summarize:** Common backbones, whether detection or classification dominates in papers, and typical failure cases (lighting, false positives on pads).
- Tie one or two design choices to the papers (e.g., why pretrained ResNet, why data augmentation is limited for tiny defects).

**Deliverable:** 1–2 pages or a README section with citations and a table “method vs our choice.”

---

## 7. Phase F — Training procedure (reproducible)

- Fix random seeds where possible (PyTorch, NumPy, CUDA).
- **Hyperparameters:** Document batch size, learning rate, epochs, optimizer, image size.
- **Early stopping** on val mAP or classification F1 — do not tune on test.
- Checkpoint best weights only.
- Log curves (loss, mAP, accuracy) to a file or TensorBoard.

---

## 8. Phase G — Evaluation and comparison

### 8.1 Same data, fair comparison

- Run classical and DL on identical test images.
- For classification crops, use the same crops (same box definitions) for both if the classical method outputs a label per region.

### 8.2 What to report

- **Detection:** mAP, per-class AP, inference time per image (batch size 1 for “real-time” feel).
- **Classification:** accuracy / F1, confusion matrix.
- **Business-oriented:** false positive rate reduction (vs classical on the same metric definition), throughput (images per second).

### 8.3 Error analysis

- Show failure examples: missed defects, wrong class, duplicate boxes.
- Briefly explain why (too small, low contrast, ambiguous copper).

---

## 9. Phase H — Efficiency and scalability

- **Inference:** half precision (FP16) on GPU if available; batch inference for throughput.
- **Model size:** Consider a smaller backbone for deployment if latency matters more than the last 1% mAP.
- **I/O:** Prefetch batches, resize on GPU if possible.
- **Optional deployment path:** Export to TorchScript or ONNX for a factory demo without tying the story to one machine.

---

## 10. Suggested folder layout for code (example)

```
Defect_Detection_Project/
├── data/pcb/pcb-defect-dataset/   # existing — do not modify raw data in place
├── src/
│   ├── data/                      # datasets, loaders, label parsing
│   ├── models/                    # ResNet classifier, detector wrappers
│   ├── classical/                 # edge + morphology baselines
│   ├── train/                     # training scripts
│   └── eval/                      # metrics, visualization
├── configs/                       # yaml for hyperparameters
├── notebooks/                     # optional EDA only
└── README.md                      # how to run train/eval
```

Keep raw labels read-only; write processed crops or caches under something like `data/processed/` if needed.

**Note:** In this workspace, raw data can live under `pcb-defect-dataset/` at the project root; adjust paths consistently in configs.

---

## 11. Timeline (example for a solo project)

| Week | Focus |
|------|--------|
| 1 | Data inventory, visualization, classical baseline on val/test |
| 2 | Detection training (small model first), mAP on val |
| 3 | ResNet-50 on crops, metrics, confusion matrix |
| 4 | Error analysis, speed benchmarks, literature write-up, polish demo |

Adjust if you have GPU access only on certain days or if you need labeling fixes.

---

## 12. Risks and mitigations

| Risk | Mitigation |
|------|------------|
| Class imbalance | Weights, oversampling, focal loss, report per-class metrics |
| Overfitting | Strong val monitoring, simpler model if train ≫ val |
| Metric inflation | Never tune on test; state clearly if numbers are on val vs test |
| Claiming “92%” without context | Define: patch accuracy? image-level? which defect classes? |

---

## 13. Definition of done (checklist)

- [ ] Labels parsed and verified with visual samples
- [ ] Classical baseline numbers + runtime on test
- [ ] Detection model with mAP (and plots) on test
- [ ] ResNet-50 classification on crops with confusion matrix
- [ ] Written comparison: classical vs DL + literature tie-in
- [ ] Reproducible commands (environment file, single train / eval entry point)

---

This plan matches your PCB data path, respects the YOLO-style labels you already have, and connects cleanly to ResNet-50, classical CV, PyTorch, and performance + scalability goals described in the project summary.
