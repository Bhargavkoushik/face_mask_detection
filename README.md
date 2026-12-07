<div align="center">

# 🛡️ MaskGuard AI
### Face Mask Detection System

*An intelligent, real-time face mask detection system using Computer Vision, OpenCV, and Deep Learning (MobileNetV2)*

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![Gradio](https://img.shields.io/badge/Gradio-Web%20UI-FF7C00?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

</div>

---

## 📌 Overview

**MaskGuard AI** is my personal Computer Vision project for automated face mask compliance detection. It identifies whether individuals in static images, live webcam feeds, or uploaded video files are wearing face masks correctly, incorrectly, or not at all. Built with a dual-model architecture, the system provides real-time classification through a multi-tab **Gradio** web interface.

Designed for real-world public health compliance monitoring scenarios, MaskGuard AI offers a practical, automated solution applicable across offices, campuses, hospitals, and other high-traffic spaces.

---

## 🆕 Pipeline Evolution (v1.0 → v3.0)

| Feature | Baseline (v1.0) | Current Release (v3.0) |
|---|---|---|
| Classifier | HOG + SVM only | MobileNetV2 CNN + Fused SVM (switchable) |
| Feature Vector | HOG only (~1764 dims) | HOG + Gabor + HSV fused (~2308 dims) |
| Dimensionality Reduction | None | PCA (100 components) |
| Face Detection | 4 cascades simultaneously | 2 optimised cascades + CLAHE |
| Class Imbalance Handling | None | Weighted loss + balanced SVM |
| Explainability | None | CBIR visual retrieval tab |
| Low-Light Support | None | Auto-Night Mode (adaptive gamma LUT) |
| Coverage Estimation | None | Morphological mask coverage % |
| Video Processing | None | Frame-by-frame + annotated export |
| Interface | Single tab | Four-tab Gradio UI |

---

## 🚀 Key Features

- ✅ **Dual-Model Architecture** — Switch between MobileNetV2 CNN and HOG+Gabor+HSV+PCA+SVM at runtime without restarting
- ✅ **Real-Time Detection** — Continuous classification on live webcam feeds
- ✅ **Three-Class Output** — Detects `With Mask`, `Without Mask`, and `Incorrect Mask`
- ✅ **CBIR Explainability** — Retrieves top-3 most visually similar training patches to explain predictions
- ✅ **Auto-Night Mode** — Adaptive gamma correction via LUT for reliable detection in low-light environments
- ✅ **Mask Coverage %** — Morphological HSV segmentation calculates approximate mask coverage per face
- ✅ **Video Processing** — Upload any video, get annotated output (`outputs/maskguard_output.mp4`) + compliance summary report
- ✅ **Transfer Learning** — Pretrained ImageNet MobileNetV2 backbone with partial layer freezing
- ✅ **Local & Notebook Support** — Runs locally in a Python `.venv` via `app.py` / `train.py` or via Jupyter/Colab notebooks

---

## 🧰 Tech Stack

| Component | Tool / Library |
|---|---|
| **Language** | Python 3.11+ |
| **Deep Learning** | PyTorch / torchvision (MobileNetV2) |
| **Classical ML** | scikit-learn (SVM, PCA, StandardScaler) |
| **Face Detection** | Haar Cascade Classifiers (OpenCV 4.x) |
| **Image Processing** | OpenCV, NumPy, scikit-image (HOG, Gabor) |
| **Similarity Retrieval** | SciPy (Cosine Distance for CBIR) |
| **Dataset Handling** | Kaggle API, Custom PASCAL VOC XML Parser |
| **Interface** | Gradio |
| **Evaluation** | scikit-learn (Classification Report, Confusion Matrix) |
| **Visualisation** | Matplotlib |

---

## 📁 Project Structure

```text
Face-Mask-Detection-System-main/
│
├── app.py                                              # Local Gradio web application
├── train.py                                            # Local dataset setup and model training script
├── maskguard_core.py                                   # Shared CV, feature extraction, and model utilities
├── requirements.txt                                    # Python dependencies for local .venv setup
├── MaskGuard_AI_CV_FINAL.ipynb                         # End-to-end Jupyter / Colab notebook
├── CV_LAB_PROJECT_MID.ipynb                            # Initial baseline notebook
├── MaskGuard_AI_Final_Feasibility_Study_Final_CV.pdf   # Final feasibility study report
├── MaskGuard_AI_Feasibility_Study_MID.pdf              # Mid-stage feasibility study report
├── MaskGuard AI Face Mask Detection System Final.pptx  # Project presentation slides
├── README.md                                           # Project documentation
└── LICENSE                                             # License file
```

---

## ▶️ Getting Started

### Run Locally with `.venv` (Recommended)

1. **Create and activate a virtual environment**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   *(On Linux/macOS: `python3 -m venv .venv && source .venv/bin/activate`)*

2. **Install dependencies**
   ```powershell
   pip install -r requirements.txt
   ```

3. **Train the models (optional, required for trained predictions & CBIR)**
   - Ensure your Kaggle API token (`kaggle.json`) is placed in `%USERPROFILE%\.kaggle\kaggle.json` (or extract the [Face Mask Detection dataset](https://www.kaggle.com/datasets/andrewmvd/face-mask-detection) into `data/facemask/` with `images/` and `annotations/`).
   - Run training to generate `models/mask_mobilenet_best.pth`, `models/svm_pipeline.joblib`, and `models/cbir_index.npz`:
     ```powershell
     python train.py
     ```

4. **Launch the Gradio web application**
   ```powershell
   python app.py
   ```
   Open **http://127.0.0.1:7860** in your browser.

### Run via Notebook (Jupyter / Google Colab)

1. Open `MaskGuard_AI_CV_FINAL.ipynb` in Jupyter Notebook (using the `.venv` kernel) or Google Colab.
2. Provide your `kaggle.json` API token when prompted to download the dataset (~150 MB).
3. Run all cells sequentially to train the models and launch the Gradio interface.

---

## 🧠 Model Architecture

MaskGuard AI supports two classification pipelines selectable at runtime via a Gradio radio button:

### 1. Deep Learning Path — MobileNetV2

```text
Input Image (128x128x3)
        │
  MobileNetV2 Base (ImageNet weights, first 14 layers frozen)
        │
  Dropout (0.4) → Linear (256, ReLU) → Dropout (0.3)
        │
  Linear (3) — Output Layer
        │
  Output: [With Mask | Without Mask | Incorrect Mask]
```

**Training config:** AdamW (`lr=5e-4`, `weight_decay=1e-3`), CosineAnnealingLR (`T_max=20`), weighted CrossEntropyLoss `[1.0, 2.5, 2.0]`, 20 epochs, batch size 32.

### 2. Classical ML Path — Fused SVM

```text
Cropped Face ROI (64x64)
        │
  HOG (1764 dims) + Gabor (32 dims) + HSV Histogram (512 dims)
        │
  Fused Vector (2308 dims)
        │
  StandardScaler → PCA (100 components)
        │
  SVM (RBF Kernel, C=10, class_weight=balanced, probability=True)
        │
  Output: [With Mask | Without Mask | Incorrect Mask]
```

---

## 📊 System Pipeline

```text
Raw Input (Image / Video Frame / Webcam Stream)
        │
  ┌─────▼───────────────────────┐
  │   Auto-Night Mode           │  ← Adaptive gamma LUT if mean brightness < 80
  └─────┬───────────────────────┘
        │
  ┌─────▼───────────────────────┐
  │   CLAHE Preprocessing       │  ← Contrast-limited adaptive histogram equalisation
  └─────┬───────────────────────┘
        │
  ┌─────▼───────────────────────┐
  │   Haar Cascade Detection    │  ← Alt2 (primary) + Default (fallback)
  └─────┬───────────────────────┘
        │  Cropped Face ROIs
  ┌─────▼───────────────────────┐
  │   Classification Stage      │  ← MobileNetV2 OR Fused SVM (runtime switch)
  └─────┬───────────────────────┘
        │  Prediction + Confidence Score
  ┌─────▼───────────────────────┐
  │   Morphological Analysis    │  ← HSV segmentation → mask coverage %
  └─────┬───────────────────────┘
        │
  ┌─────▼───────────────────────┐
  │   Annotated Output          │  ← Bounding box + class label + coverage text
  └─────────────────────────────┘
```

---

## 🔍 CBIR Explainability

The CBIR tab makes SVM predictions transparent and verifiable:

```text
Query Face Image
        │
  HSV Histogram (512 dims) + Gabor Descriptor (32 dims)
        │
  Cosine Distance via scipy.spatial.distance.cdist
        │
  Compared against indexed training patches
        │
  Top-3 Most Similar Patches Retrieved
        │
  Visual Panel: Query | Match 1 | Match 2 | Match 3
  (each labelled with class name and similarity %)
```

---

## 🌙 Auto-Night Mode

Automatically activates when ambient lighting is poor:

- Measures mean brightness of each frame
- If mean brightness < 80 out of 255: computes gamma proportionally
- Gamma range: **1.1** (at threshold boundary) to **2.5** (very dark frames)
- Applied via `cv2.LUT` before face detection runs
- Bypassed entirely on well-lit frames to avoid overhead

---

## 🖥️ Gradio Interface — Four Tabs

| Tab | Description |
|---|---|
| **Webcam (Real-Time)** | Live continuous detection with night mode toggle and sensitivity slider |
| **Image Detection** | Upload static image, get annotated output + per-face confidence and coverage report |
| **Video Detection** | Upload video file, configure frame skip (1 to 5), download annotated video + compliance summary |
| **Visual Retrieval (CBIR)** | Upload a face image to get prediction + top-3 visually similar training examples displayed |

---

## 📄 License

This project is open-source and available under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

<div align="center">

**MaskGuard AI — Personal Computer Vision Project**

</div>
