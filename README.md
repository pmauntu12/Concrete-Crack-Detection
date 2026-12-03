# Concrete Crack Detection

> **Hybrid Digital Image Processing (DIP) + ResNet-18 + RBF SVM System** for automated concrete crack detection, multi-stage visual inspection, physical crack geometry quantification, and structural severity assessment.

<p align="center">
  <img src="docs/screenshots/7.red-overlay.png" alt="Concrete Crack Detection Dashboard" width="920" />
</p>

---

## Project Overview

Automated concrete inspection requires **both** high semantic reliability (distinguishing true structural cracks from aggregate pores, surface stains, oil marks, and shadows) **and** accurate pixel-level physical measurement (crack length, width, area, orientation, and severity).

This project solves both challenges using a **Two-Stage Hybrid Architecture**:
1. **Classical DIP Pipeline (`src/preprocessing/image_preprocessing.py`)**: Enhances local contrast, extracts multi-cue edge/threshold/morphological representations, isolates a clean binary crack mask, and computes exact geometric properties for any uploaded concrete image.
2. **Semantic Verification Model (`ResNet-18 + RBF SVM`)**: Extracts `69` handcrafted DIP features and `512` ImageNet ResNet-18 embeddings across multi-scale image tiles to verify whether a genuine structural crack exists — filtering out false positives before rendering final overlays and severity measurements.

---

## End-to-End System Workflow

### Phase A — Offline Model Training Workflow (SDNET2018 Dataset)

```text
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ 1. DATASET INGESTION & LABELING (scripts/prepare_dataset.py)            │
  │    Scans SDNET2018 (Deck, Pavement, Wall) → 56,092 labeled RGB patches  │
  └───────────────────────────────────┬─────────────────────────────────────┘
                                      ▼
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ 2. STRATIFIED SPLITTING (scripts/split_dataset.py)                      │
  │    70% Training  │  15% Validation (Tuning)  │  15% Held-out Test       │
  └───────────────────────────────────┬─────────────────────────────────────┘
                                      ▼
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ 3. DUAL FEATURE EXTRACTION (scripts/extract_features.py)                │
  │    ├── DIP Branch (69-d): Stats, Hist, GLCM, LBP, HOG, Sobel, Canny,    │
  │    │                      Otsu, Morphological Black-Hat & Geometry      │
  │    └── CNN Branch (512-d): Frozen ResNet-18 Global Avg Pool Embeddings  │
  └───────────────────────────────────┬─────────────────────────────────────┘
                                      ▼
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ 4. SCALING & RBF SVM TRAINING (scripts/train_classifier.py)             │
  │    • StandardScaler fit strictly on Train split (zero data leakage)     │
  │    • Balanced RBF SVM tuned on Validation Macro-F1 (C, gamma grid)      │
  │    • Saves: svm_dip.joblib, svm_cnn.joblib, svm_fusion.joblib           │
  └───────────────────────────────────┬─────────────────────────────────────┘
                                      ▼
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ 5. EVALUATION & REPORTING (scripts/evaluate.py)                         │
  │    Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix & PDF     │
  └─────────────────────────────────────────────────────────────────────────┘
```

### Phase B — Real-Time Image Inspection Workflow (`app.py`)

When a user uploads **any concrete surface image** (`H × W`), the dashboard executes the following pipeline step by step:

| Step | Stage | What Happens Inside the Pipeline | Output Produced |
| :---: | :--- | :--- | :--- |
| **1** | **Native Image Loading** | Loads the uploaded RGB image preserving aspect ratio (longest side capped at `768 px` for fast CPU processing). | `Original RGB` |
| **2** | **DIP Preprocessing (`run_dip_pipeline`)** | Runs Grayscale → **CLAHE** (`clipLimit=2.0`, `8×8` grid) → `5×5` Gaussian Blur → **Sobel** gradient, **Canny** edges, **Otsu** global binary, and **Black-Hat** (`15×15` ellipse). | Intermediate maps + `Otsu` threshold |
| **3** | **Mask Extraction (`extract_crack_mask`)** | Intersects `Black-Hat (max(26, Otsu, 94.5th%))` with `Adaptive Gaussian` threshold, closes small gaps, and removes circular aggregate pores via Connected-Component elongation rules. | Binary `Crack Mask` |
| **4** | **Multi-Tile Verification (`_predict_unified`)** | Generates a `256×256` global thumbnail plus overlapping `256×256` local tiles (for images `> 384 px`), extracts `69-d` DIP + `512-d` ResNet-18 features, and evaluates calibrated SVM probabilities. | `CRACK DETECTED` or `NO CRACK DETECTED` + Confidence `%` |
| **5** | **Gate & Geometry (`measure_crack_geometry`)** | **If No Crack:** clears mask to zeros and reports intact surface (`0 px`, `None`). **If Crack Detected:** computes Length, Avg/Max Width, Area, Orientation, Segments, Tortuosity, and Severity. | Metrics, `Low/Medium/High` Severity & Recommendation |
| **6** | **Visual Rendering** | Generates **Crack Heatmap** (`EDT`-weighted multi-scale Gaussian glow) and **Red Overlay** (vivid red mask + bounding boxes) across the interactive 8-stage dashboard. | Interactive UI + Exportable Annotated PNG |

---

## 8-Stage Visual DIP & Detection Showcase

Each uploaded image passes through **8 single-purpose visual stages**, displayed interactively in the dashboard strip:

<table>
  <tr>
    <td align="center" valign="top" width="50%">
      <img src="docs/screenshots/0.orginal.png" alt="0. Original Input" width="100%" />
    </td>
    <td align="center" valign="top" width="50%">
      <img src="docs/screenshots/1.clahe.png" alt="1. CLAHE" width="100%" />
    </td>
  </tr>
  <tr>
    <td align="center" valign="top" width="50%">
      <strong>0. Original Input</strong><br />
      <sub>Raw RGB concrete surface image loaded at native aspect ratio.</sub>
    </td>
    <td align="center" valign="top" width="50%">
      <strong>1. CLAHE (Local Contrast Enhancement)</strong><br />
      <sub>Grayscale + CLAHE (<code>clipLimit=2.0</code>, <code>8×8</code> tiles) highlights faint hairline cracks under uneven lighting.</sub>
    </td>
  </tr>

  <tr>
    <td align="center" valign="top" width="50%">
      <img src="docs/screenshots/2.sobel-edge.png" alt="2. Sobel Edge" width="100%" />
    </td>
    <td align="center" valign="top" width="50%">
      <img src="docs/screenshots/3.otsu-binary.png" alt="3. Otsu Binary" width="100%" />
    </td>
  </tr>
  <tr>
    <td align="center" valign="top" width="50%">
      <strong>2. Sobel Gradient Magnitude</strong><br />
      <sub>3×3 Sobel derivatives (<code>√(Gx² + Gy²)</code>) highlight sharp intensity transitions along crack walls.</sub>
    </td>
    <td align="center" valign="top" width="50%">
      <strong>3. Otsu Global Binary</strong><br />
      <sub>Automatic variance-minimizing threshold (<code>THRESH_BINARY_INV + THRESH_OTSU</code>) separating dark pixels.</sub>
    </td>
  </tr>

  <tr>
    <td align="center" valign="top" width="50%">
      <img src="docs/screenshots/4.black-hat.png" alt="4. Black-Hat" width="100%" />
    </td>
    <td align="center" valign="top" width="50%">
      <img src="docs/screenshots/5.crack-mask.png" alt="5. Crack Mask" width="100%" />
    </td>
  </tr>
  <tr>
    <td align="center" valign="top" width="50%">
      <strong>4. Morphological Black-Hat</strong><br />
      <sub><code>Closing(CLAHE) − CLAHE</code> with a <code>15×15</code> elliptical kernel isolates narrow dark crack valleys.</sub>
    </td>
    <td align="center" valign="top" width="50%">
      <strong>5. Pore-Filtered Binary Crack Mask</strong><br />
      <sub>Black-Hat ∩ Adaptive Gaussian threshold filtered by Connected-Component area and aspect-ratio rules.</sub>
    </td>
  </tr>

  <tr>
    <td align="center" valign="top" width="50%">
      <img src="docs/screenshots/6.crack-heatmap.png" alt="6. Crack Heatmap" width="100%" />
    </td>
    <td align="center" valign="top" width="50%">
      <img src="docs/screenshots/7.red-overlay.png" alt="7. Red Overlay" width="100%" />
    </td>
  </tr>
  <tr>
    <td align="center" valign="top" width="50%">
      <strong>6. Crack Thermal Heatmap</strong><br />
      <sub>Multi-scale Gaussian density glow weighted by <code>EDT</code> crack width using <code>COLORMAP_JET</code>.</sub>
    </td>
    <td align="center" valign="top" width="50%">
      <strong>7. Red-Marked Crack Overlay</strong><br />
      <sub>Final verified detection overlay blending red crack pixels with component bounding boxes.</sub>
    </td>
  </tr>
</table>

---

## Crack Geometry & Severity Rules

For **any uploaded image** of size $H \times W$ where a crack is confirmed (`crack_detected = True`), all physical metrics are computed directly from its cleaned binary mask $M \in \{0, 255\}^{H \times W}$ inside `measure_crack_geometry()` (`src/preprocessing/image_preprocessing.py`):

| Measurement | General Formula / Computation (Any Input Image) | What It Represents |
| :--- | :--- | :--- |
| **Crack Area ($\text{px}^2$ & $\%$)** | $\text{Area}_{\text{px}} = \sum (M > 0)$ <br> $\text{Area}_{\%} = \frac{\text{Area}_{\text{px}}}{H \times W} \times 100$ | Total damaged pixel footprint and percentage of the concrete surface covered by cracks. |
| **Crack Length ($\text{px}$)** | $S = \text{skeletonize}(M > 0)$ <br> $\text{Length}_{\text{px}} = \sum S$ | Thins the crack mask to a 1-pixel centerline (medial axis) and sums its pixels — length independent of thickness. |
| **Avg & Max Width ($\text{px}$)** | $D = \text{EDT}(M > 0)$ *(distance to nearest edge)* <br> $\text{AvgWidth} = 2 \cdot \text{mean}(D[S])$ <br> $\text{MaxWidth} = 2 \cdot \max(D[S])$ | Samples half-widths (radii) along the skeleton using Euclidean Distance Transform and doubles them to get full crack widths. |
| **Crack Segments** | $\max(K - 1, 1)$, where $K = \text{connectedComponents}(M)$ | Counts distinct disconnected crack branches / clusters present in the image. |
| **Orientation ($^\circ$ & Class)** | Covariance Matrix of crack coordinates $(x_i, y_i)$ → principal eigenvector angle $\theta \in [0^\circ, 180^\circ)$ | Classifies crack alignment: **Horizontal** ($\theta \le 22.5^\circ$ or $\ge 157.5^\circ$), **Vertical** ($67.5^\circ \le \theta \le 112.5^\circ$), or **Diagonal** (otherwise). |
| **Tortuosity Index** | $\max\left(1.0,\ \frac{\text{Length}_{\text{px}}}{\sqrt{(x_{\max}-x_{\min})^2 + (y_{\max}-y_{\min})^2}}\right)$ | Measures how curved or jagged the crack path is (`1.00` = perfectly straight line; higher = more winding). |

*(If `crack_detected = False` or the mask is empty, every metric resets to `0`, orientation becomes `--`, and severity becomes `None`.)*

### Severity Classification Rules (`OR` Logic)

Once geometry is calculated, the **Severity Meter** evaluates the crack against three structural thresholds using an **OR** condition (meaning triggering **any one** severe indicator escalates the severity):

| Severity Level | Decision Rule (Any Condition Triggers) | Structural Recommendation |
| :--- | :--- | :--- |
| **NONE** | `crack_detected == False` or empty mask | *"Surface appears intact; routine inspection only."* |
| **LOW** | Detected crack with `max_width < 4.5 px` **AND** `area < 0.7%` **AND** `length < 110.0 px` | *"Hairline crack; seal surface & monitor periodically."* |
| **MEDIUM** | `max_width >= 4.5 px` **OR** `area >= 0.7%` **OR** `length >= 110.0 px` | *"Schedule epoxy/grout sealing and track growth."* |
| **HIGH** | `max_width >= 10.0 px` **OR** `area >= 2.0%` **OR** `length >= 280.0 px` | *"Urgent structural assessment and repair advised."* |

---

## Project Structure

```text
Concrete-Crack-Detection/
├── app.py
├── config.py
├── requirements.txt
├── setup_windows.bat
├── run_all_data.bat
├── run_pipeline.bat
├── run_demo.bat
├── docs/
│   └── screenshots/
│       ├── 0.orginal.png
│       ├── 1.clahe.png
│       ├── 2.sobel-edge.png
│       ├── 3.otsu-binary.png
│       ├── 4.black-hat.png
│       ├── 5.crack-mask.png
│       ├── 6.crack-heatmap.png
│       └── 7.red-overlay.png
├── scripts/
│   ├── prepare_dataset.py
│   ├── split_dataset.py
│   ├── extract_features.py
│   ├── train_classifier.py
│   ├── train_cnn.py
│   └── evaluate.py
├── src/
│   ├── preprocessing/image_preprocessing.py
│   ├── feature_extraction/dip_features.py
│   ├── feature_extraction/cnn_features.py
│   ├── classification/svm_classifier.py
│   ├── evaluation/evaluate_model.py
│   └── gui/dashboard.py
└── tests/
    └── test_pipeline.py
```
