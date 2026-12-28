<div align="center">

# Deepfake Video Detection

**Spatiotemporal Video Classification using ResNeXt50 + BiLSTM + Temporal Attention**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.6%20CUDA-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Accuracy](https://img.shields.io/badge/Test%20Accuracy-96.16%25-10B981?style=for-the-badge)
![Macro F1](https://img.shields.io/badge/Macro%20F1-96.13%25-0EA5E9?style=for-the-badge)
![Track](https://img.shields.io/badge/DEPI-AI%20%26%20Data%20Science-1F2937?style=for-the-badge)

*End-to-end computer vision pipeline for detecting manipulated (Deepfake) vs. authentic videos across frame sequences and raw `.mp4` files.*

</div>

---

## Overview

Most naive Deepfake detectors classify individual frames in isolation and miss subtle temporal inconsistencies (unnatural blinking, boundary flickering, and expression drift). This project combines a **ResNeXt50-32x4d** spatial backbone with a **Bidirectional LSTM** and **Temporal Attention Pooling** so the model learns *which* frames in a 32-frame sequence carry the strongest manipulation cues.

To prevent dataset-source overfitting—a common failure mode in Deepfake benchmarks—the pipeline enforces **source-aware stratified splitting**, **class-identical augmentations**, **online face cropping**, and **gap-penalized checkpoint selection**.

---

## Benchmark Results (Test Set — 521 Videos)

| Evaluation Mode | Threshold | Accuracy | Macro F1 | Fake F1 | Real F1 | Fake Recall | Real Recall | F1 Gap |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Face-Cropped (Val-Tuned)** | `0.30` | **96.16%** | **96.13%** | **96.48%** | **95.78%** | **96%** | **96%** | **0.0070** |
| **Face-Cropped (Raw Argmax)** | `0.50` | 95.59% | 95.54% | 96.00% | 95.07% | 97.18% | 93.67% | 0.0093 |
| **Full-Frame Eval (NB3)** | `0.47` | 94.82% | 94.77% | 95.29% | 94.24% | 96% | 93% | 0.0105 |

---

## Architecture Pipeline

```mermaid
flowchart LR
    A["Input Video<br/>32 Frames × 224×224"] --> B["Online Face Crop<br/>Haar / MediaPipe / DNN"]
    B --> C["ResNeXt50-32x4d<br/>2048-d per Frame"]
    C --> D["BiLSTM<br/>512-d Temporal Encoder"]
    D --> E["Temporal Attention<br/>Weighted Frame Pooling"]
    E --> F["Dropout 0.4 + FC<br/>Fake / Real"]
```

### Engineering & Training Highlights

* **Model Capacity:** `27,835,203` end-to-end trainable parameters trained on `NVIDIA GeForce RTX 3060 Laptop GPU` with CUDA Automatic Mixed Precision (`AMP`).
* **Optimization:** `CrossEntropyLoss` (`label_smoothing=0.02`), `AdamW` (`lr=3e-5`, `weight_decay=1e-4`), `ReduceLROnPlateau`, mid-epoch resumable checkpointing, and Early Stopping (`patience=4`, best checkpoint at Epoch 8).
* **Face-Centric Stability:** Online face detection with `25%` bounding-box expansion and box reuse every 2 frames to reduce frame-to-frame jitter.
* **Anti-Bias Safeguards:**
  * Identical augmentation policy for Real and Fake classes (Horizontal Flip, Color Jitter, Gaussian Blur, Random JPEG Compression `Q=45–88`, Gaussian Noise).
  * Validation-based checkpoint selection penalized for class imbalance:
    `selection_score = macro_f1_tuned - 0.15 * |fake_f1 - real_f1|`

---

## Dataset & Source-Aware Splitting

* **Total Valid Samples:** `3,471` frame-sequence videos (`1,888 Fake` / `1,583 Real`) across **3 Real** and **3 Fake** sub-sources (`118` videos with `< 32` frames filtered out).
* **Stratification:** 70 / 15 / 15 split stratified jointly by **`class_name + source_name`** so every source is balanced across all partitions:

| Split | Total Videos | Fake | Real | Ratio |
| :--- | :---: | :---: | :---: | :---: |
| **Train** | `2,429` | 1,321 | 1,108 | 70% |
| **Validation** | `521` | 283 | 238 | 15% |
| **Test** | `521` | 284 | 237 | 15% |

---

## Pipeline Notebooks & Documentation

| File | Description |
| :--- | :--- |
| [`01_dataset_preparation_and_splitting.ipynb`](notebooks/01_dataset_preparation_and_splitting.ipynb) | Frame auditing, source-bias diagnostics, and combined-stratified CSV split generation. |
| [`02_model_training_and_evaluation.ipynb`](notebooks/02_model_training_and_evaluation.ipynb) | `ResNeXt50 + BiLSTM + Temporal Attention` training, AMP checkpointing, and test evaluation. |
| [`03_threshold_tuning_and_inference.ipynb`](notebooks/03_threshold_tuning_and_inference.ipynb) | Validation threshold sweep, hard FP/FN error export, multi-clip averaging (`3 clips`), and raw `.mp4` inference. |

### Project Documentation
* [Final Presentation (PDF)](docs/presentation.pdf) · [Literature Review (PDF)](docs/literature_review.pdf) · [Requirements Gathering (PDF)](docs/requirements_gathering.pdf) · [Project Planning (PDF)](docs/project_planning.pdf)

<details>
<summary><b>View System Design Diagrams (Use Case & Class Diagram)</b></summary>
<br>

**Use Case Diagram**
![Use Case Diagram](assets/use_case.png)

**Class Diagram**
![Class Diagram](assets/class_diagram.jpeg)

</details>

---

## Quick Start

1. **Install dependencies:**
   ```bash
   pip install torch torchvision opencv-python scikit-learn pandas numpy pillow tqdm matplotlib seaborn
   ```
2. **Configure local paths:** Update `BASE_DIR`, `SPLIT_DIR`, and `CHECKPOINT_DIR` at the top of each notebook to point to your extracted frame folders.
3. **Run in order:** Execute notebooks `01` → `02` → `03` for splitting, training, threshold tuning, and raw video inference.
