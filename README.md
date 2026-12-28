# Deepfake Video Detection (ResNeXt50 + BiLSTM + Temporal Attention)

An end-to-end spatiotemporal deep learning pipeline built in **PyTorch** to classify manipulated (Deepfake) vs. authentic videos from extracted frame sequences and raw video files. Developed as a capstone project under the **Digital Egypt Pioneers Initiative (DEPI) — AI & Data Science Track**.

---

## Key Results (Test Set — 521 Videos)

| Evaluation Setup | Threshold | Accuracy | Macro F1 | Fake F1 | Real F1 | Fake Recall | Real Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Face-Cropped (Validation-Tuned)** | `0.30` | **96.16%** | **96.13%** | **96.48%** | **95.78%** | 96% | 96% |
| **Face-Cropped (Raw Argmax)** | `0.50` | 95.59% | 95.54% | 96.00% | 95.07% | 97.18% | 93.67% |
| **Full-Frame Evaluation (NB3)** | `0.47` | 94.82% | 94.77% | 95.29% | 94.24% | 96% | 93% |

---

## Model Architecture

```text
Input Video (32 frames × 224×224 RGB)
        │
        ▼
Online Face Detection & Cropping (OpenCV Haar / MediaPipe / DNN SSD)
        │
        ▼
Spatial Feature Extractor: Pretrained ResNeXt50-32x4d (2048-d per frame)
        │
        ▼
Temporal Encoder: Bidirectional LSTM (hidden_dim=256 → 512-d)
        │
        ▼
Temporal Attention Pooling (Learned frame importance weights)
        │
        ▼
Dropout (0.4) → Linear Classifier (Fake / Real)