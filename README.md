# 🔬 Real-Time CV Object & Particle Size Analyzer

An interactive computer vision and particle metrology platform for **TEM, SEM, Fluorescence, and Optical microscopy**—benchmarking a custom fine-tuned **Deep Learning (`YOLOv8s-seg`)** model, a **Zero-Shot Foundation Model (`FastSAM-s`)**, and **Classical Computer Vision (Marker-Controlled Watershed)** side-by-side with physical scale calibration and ISO-standard size analytics.

**Live App:** [cv-object-particle-analyzer-akshanshj-2112.streamlit.app](https://cv-object-particle-analyzer-akshanshj-2112.streamlit.app)

---

## 📸 Live Dashboard Comparison

| Multi-Domain v2 (`YOLOv8s @ 960`) vs. Watershed | Universal Zero-Shot (`FastSAM-s`) vs. Watershed |
| :---: | :---: |
| ![YOLOv8s vs Watershed](assets/demo_yolov8_segmentation.png) | ![FastSAM vs Watershed](assets/demo_fastsam_segmentation.png) |
| **PSD Histograms & Metrics (`YOLOv8s`)** | **PSD Histograms & Metrics (`FastSAM-s`)** |
| ![YOLOv8s PSD & Table](assets/demo_yolov8_psd_table.png) | ![FastSAM PSD & Table](assets/demo_fastsam_psd_table.png) |

> **Example benchmark above (2500× SEM microspheres, `1160×1006 px`, calibrated at `1 px = 0.0435 µm`):**
> * **Multi-Domain v2 (`YOLOv8s @ 960`)** cleanly separates **110 complete spheres** (`D50 = 2.78 µm`) while excluding 15 edge-sliced spheres.
> * **Universal Zero-Shot (`FastSAM-s`)** captures both primary spheres and tiny surface satellites with high recall.
> * **Classical Watershed** is misled by 3D specular highlights and shadows, carving into larger spheres and under-reporting the median diameter by nearly half (`D50 = 1.61 µm`).

---

## 🎯 Project Overview & Core Features

In materials science, nanotechnology, and pharmaceuticals, a sample's **Particle Size Distribution (PSD)** directly governs physical behavior (dissolution rate, catalytic surface area, mechanical strength). Manual tracing is slow, while fixed thresholding breaks whenever lighting is uneven or particles touch.

This application provides an end-to-end automated metrology workflow:
* **Three Segmentation Engines in One UI:** Run **Multi-Domain `YOLOv8s-seg`**, **Zero-Shot `FastSAM-s`**, or **Classical Watershed** individually or in a live side-by-side benchmark.
* **Automatic High-Resolution Tiling (SAHI):** Images larger than `1500 px` are automatically sliced into overlapping `2×2` or `3×3` grids so small nanoparticles aren't lost to downscaling, then stitched back with seam-aware deduplication.
* **Physical Scale Calibration (`px`, `nm`, `µm`):** Convert raw pixel masks into physical area, equivalent circular diameter, aspect ratio, and **D10 / D50 / D90** percentiles.
* **ISO 13322-1 Border Exclusion:** Automatically detects and excludes particles truncated by the image frame so partial spheres don't skew size or aspect-ratio statistics.
* **Domain-Shift Guardrail:** Flags low-confidence YOLO runs (mean confidence `< 0.35`) and prompts the user to switch to zero-shot `FastSAM-s` or `Watershed`.
* **Exportable Analytics:** Live PSD histograms with percentile markers and one-click CSV export of per-particle measurements.

---

## 🧠 How It Works (A First-Timer's Guide to the Concepts)

If you are reading a Computer Vision or Machine Learning project for the first time, here is what happens under the hood in plain English:

### 1. Instance Segmentation (Why Boxes Aren't Enough)
Standard object detection draws a rectangle around each object. Particles are rarely rectangular, and touching particles overlap inside each other's boxes. **Instance Segmentation** predicts a pixel-exact outline (*mask*) for every individual particle—even when two particles touch—allowing accurate area and diameter measurements.

### 2. Comparing the Three Engines

| Engine | How It Works (Plain English) | Best For | Main Trade-Off |
| :--- | :--- | :--- | :--- |
| **Classical Watershed** *(OpenCV)* | Pure math, no AI. Converts the image to grayscale, flattens uneven background glow, finds bright/dark centers, and expands outward until touching blobs meet at a boundary. | Clean, flat, high-contrast images with uniform lighting (~55–90 ms). | Fooled by 3D shading, specular highlights, and complex textures. |
| **Multi-Domain `YOLOv8s-seg`** *(Custom Fine-Tuned)* | A neural network trained on **3,391 hand-traced microscopy particles**. Learns edges, circular contours, and grain textures across microscope modalities. | Real TEM, SEM, and optical micrographs—especially touching or 3D-shaded particles. | Confidence drops on visual styles completely absent from training data. |
| **Zero-Shot `FastSAM-s`** *(Foundation Model)* | A general-purpose "segment anything" model pre-trained on millions of diverse images. Needs no retraining to outline distinct objects. | Out-of-distribution samples, unusual lighting, high-contrast spheres, or synthetic graphics. | Higher latency and can over-segment surface specks or background regions without filtering. |

### 3. Particle Metrology & ISO 13322-1
For every segmented contour of pixel area $A$, `src/metrics.py` computes the **Equivalent Circular Diameter**—the diameter of a circle with the same projected area:

$$d_{eq} = \sqrt{\frac{4A}{\pi}}$$

Across all detected particles, the app reports **D10** (10th percentile, fine tail), **D50** (median diameter), and **D90** (90th percentile, coarse tail). Particles touching the outer border are excluded per **ISO 13322-1** because their true size is truncated by the frame.

---

## 🏗️ System Architecture

```text
                       ┌──────────────────────────────────────┐
                       │   User Upload / Sample Micrograph    │
                       │    (PNG, JPG, TIFF — TEM/SEM/Opt)    │
                       └──────────────────┬───────────────────┘
                                          │
                 ┌────────────────────────┴────────────────────────┐
                 ▼                                                 ▼
┌─────────────────────────────────────┐         ┌─────────────────────────────────────┐
│       DEEP LEARNING PIPELINE        │         │     CLASSICAL WATERSHED PIPELINE    │
│  • Cached YOLOv8s-seg / FastSAM-s   │         │  • Auto Light/Dark Polarity Detect  │
│  • Auto SAHI Tiling (1×1, 2×2, 3×3) │         │  • 4× Downscaled Illumination Flat  │
│  • Seam-Aware IoU Deduplication     │         │  • Otsu Threshold + Morph Opening   │
│  • Background & Sliver Rejection    │         │  • Distance Transform + Watershed   │
└────────────────┬────────────────────┘         └──────────────────┬──────────────────┘
                 │                                                 │
                 └────────────────────────┬────────────────────────┘
                                          ▼
                       ┌──────────────────────────────────────┐
                       │    METROLOGY & ISO 13322-1 ENGINE    │
                       │  • Border-Touching Particle Guard    │
                       │  • Scale Calibration (px / nm / µm)  │
                       │  • Area, Eq. Diameter, Aspect Ratio  │
                       │  • D10 / D50 / D90 Distribution Stats│
                       └──────────────────┬───────────────────┘
                                          │
          ┌───────────────────────────────┼───────────────────────────────┐
          ▼                               ▼                               ▼
┌───────────────────┐          ┌─────────────────────┐         ┌─────────────────────┐
│ Annotated Overlay │          │ Live PSD Histograms │         │ Per-Engine CSV Data │
│ (Side-by-Side UI) │          │  (D10 / D50 / D90)  │         │  (One-Click Export) │
└───────────────────┘          └─────────────────────┘         └─────────────────────┘
```

---

## 📊 Dataset, Training & Benchmarks

### Multi-Domain Training Dataset (`Multi-Domain v2`)
Microscopy models trained on a single instrument often fail when handed images from another (e.g., light-background TEM vs. dark-background SEM). Using `scripts/merge_datasets.py`, polygon-labeled instance segmentation datasets from three imaging domains were unified into a single class-agnostic `particle` dataset:

* **Domains Included:**
  * **TEM (Transmission Electron Microscopy):** Dark, high-contrast nanoparticles on light backgrounds.
  * **SEM (Scanning Electron Microscopy):** Bright, 3D-shaded grains and microspheres on dark backgrounds.
  * **Optical / Slide Microscopy:** Lower-contrast, variable-size particles and clusters (~50% of training images).
* **Dataset Split:**
  * **Train:** `162` images (`3,391` annotated particle polygons)
  * **Validation:** `42` images (`814` instances)
  * **Held-Out Test:** `27` images (`612` instances — 6 TEM, 9 SEM, 12 Optical)
* **Training Setup:** `YOLOv8s-seg` fine-tuned at **`960×960`** native resolution (`retina_masks=True`) to preserve sharp boundaries on small particles.

### Model Performance & Runtime

| Model | Input Resolution | Mask mAP50 (Val) | Mask mAP50-95 (Val) | Typical Inference Time |
| :--- | :---: | :---: | :---: | :--- |
| **Multi-Domain v2 (`YOLOv8s-seg`)** | `960×960` | **86.5%** | **65.7%** | ~15 ms (Apple MPS) · ~445 ms (Cloud CPU) |
| **Universal Zero-Shot (`FastSAM-s`)** | `1024×1024` | Zero-Shot | Zero-Shot | ~200–330 ms (1×1) · ~800 ms (3×3 Tiled) |
| **Classical Watershed (OpenCV)** | Native | Unsupervised | Unsupervised | **~56–87 ms** (even at 2504×1424 px) |

### Key Engineering Challenges Solved
1. **Uneven Illumination Collapsing Otsu Thresholding:** On dark-field / fluorescence images with a central glow, global Otsu merged the entire image into **1 giant 808 px blob**. Subtracting a Gaussian-estimated background flattened the glow—jumping Watershed from **1 broken blob → 53 individual detections**.
2. **1.6-Second Gaussian Blur Bottleneck:** Running a large-sigma Gaussian blur on a 3.5 MP (`2504×1424`) image took `1611 ms`. Estimating the smooth background on a **4× downscaled** copy and resizing back cut Watershed runtime by **~18×** (`1611 ms → 86.9 ms`) with identical masks.
3. **SAHI Tile-Seam Artifacts & Edge Slivers:** On low-contrast regions, tiled AI models occasionally emitted full-tile background rectangles or skinny `10:1` edge slivers. Adding tile-coverage (`>25%` area / `>78%` width) and aspect-ratio (`>10:1`) filters eliminated these artifacts across both YOLO and FastSAM.

---

## ⚠️ Scope & Limitations (What It Can and Cannot Do)

Understanding where a computer vision system breaks is just as important as knowing where it works.

### ✅ What It Handles Well
* Real **TEM and SEM** micrographs with circular, elliptical, or granular particles.
* **Touching and densely packed spheres** (via `YOLOv8s-seg` and `FastSAM-s`), including 3D-shaded SEM particles where classical thresholding fails.
* **Uneven lighting, vignettes, and fluorescence glows** (via Watershed's 4× downscaled background flattening).
* **High-resolution images (`>1500 px`)** via automatic SAHI `2×2` / `3×3` tiling.

### ❌ Known Limitations & Workarounds
1. **Out-of-Distribution / Synthetic Graphics (`YOLOv8s`):** Because `YOLOv8s-seg` learns microscopy textures, synthetic diagrams or neon bokeh-style images can cause low confidence or missed detections. *Workaround:* Switch to **Universal Zero-Shot (`FastSAM-s`)** or **Classical Watershed** (the app automatically warns you when mean confidence drops below `0.35`).
2. **Dataset Dilution Trade-Off in `v2`:** Roughly half of `v2`'s training set consists of noisy, lower-contrast optical slide clusters. While this broadens generalization, it can occasionally cause `v2` to group tightly packed low-contrast clusters into a single mask compared to a pure TEM/SEM model.
3. **Microscope Info Bars Must Be Cropped:** Raw SEM/TEM exports often include a bottom black banner with magnification text and a printed scale bar. Upload only the cropped micrograph—otherwise models will detect text characters as particles and dark borders will interfere with ISO border exclusion.
4. **Nested "Satellite" Particles Under SAHI Tiling:** When `2×2` or `3×3` tiling is enabled, the cross-tile deduplicator (`contain_thresh = 0.60`) can suppress tiny satellite particles sitting completely inside the bounding box of a much larger sphere. *Workaround:* Set **AI inference tiling** to **`Off (1×1 Fast)`** on images with small surface satellites.
5. **2D Projection & Equivalent-Circle Assumption:** Measurements are derived from 2D projected masks. For highly elongated fibers or nanorods, `aspect_ratio` is more informative than equivalent circular diameter ($d_{eq}$), and particles occluded behind others in 3D cannot have their hidden geometry reconstructed.
6. **Manual Scale Bar Entry:** Physical calibration (`nm`/`µm`) currently requires the user to enter the scale bar's pixel width and known value manually (automated OCR scale-bar detection is not yet implemented).
7. **Cloud CPU Latency & Sleep:** The live Streamlit Community Cloud deployment runs on CPU (~200–800 ms per image depending on model and tiling) and hibernates after 12 hours of inactivity.

---

## 📁 Repository Structure

```text
Real-Time-CV-Object-Particle-Analyzer/
├── app.py                              # Main Streamlit dashboard (YOLO, FastSAM, Watershed, SAHI, PSD)
├── src/
│   └── metrics.py                      # Equivalent diameter, aspect ratio, D10/D50/D90 & DataFrame utilities
├── scripts/
│   └── merge_datasets.py               # Multi-domain polygon dataset unification & YAML generator
├── models/
│   └── multidomain_v2_yolov8s_seg.pt   # Fine-tuned Multi-Domain v2 YOLOv8s-seg weights (23.9 MB)
├── sample_images/                      # Built-in sample micrographs for instant testing
├── assets/                             # README visuals & benchmark screenshots
├── requirements.txt                    # Linux/Cloud-compatible Python dependencies
└── packages.txt                        # System-level OpenCV libraries (libgl1, libglib2.0-0) for Cloud
```

---

## 🚀 Quickstart (Run Locally)

```bash
git clone [https://github.com/akshanshj-2112/Real-Time-CV-Object-Particle-Analyzer.git](https://github.com/akshanshj-2112/Real-Time-CV-Object-Particle-Analyzer.git)
cd Real-Time-CV-Object-Particle-Analyzer

python3 -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Open **`http://localhost:8501`** in your browser, select a sample micrograph, or upload your own `.png`, `.jpg`, or `.tif` image.

### Optional: Evaluate on Held-Out Test Split (CLI)
If you have the unified dataset under `datasets/multidomain_v2/`:
```bash
yolo segment val \
  model=models/multidomain_v2_yolov8s_seg.pt \
  data=datasets/multidomain_v2/data.yaml \
  split=test \
  imgsz=960
```

---

## 🛠️ Tech Stack

* **Deep Learning:** PyTorch, Ultralytics (`YOLOv8s-seg`, `FastSAM-s`)
* **Classical CV:** OpenCV (`opencv-python-headless`)
* **Data & Metrology:** NumPy, Pandas, Matplotlib
* **App & Deployment:** Streamlit Community Cloud (`Python 3.11/3.12`, `packages.txt` for headless Linux `libgl1`)