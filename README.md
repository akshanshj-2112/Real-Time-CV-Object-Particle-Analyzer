# 🔬 Real-Time CV Object & Particle Size Analyzer

[![Live Streamlit App](https://img.shields.io/badge/Live%20Demo-Streamlit%20Cloud-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://cv-object-particle-analyzer-akshanshj-2112.streamlit.app)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![YOLOv8-seg](https://img.shields.io/badge/Model-YOLOv8s--seg%20%7C%20FastSAM--s-00FFFF?style=for-the-badge)](https://github.com/ultralytics/ultralytics)
[![OpenCV](https://img.shields.io/badge/Classical%20CV-OpenCV%20Watershed-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)

An interactive computer vision and particle metrology platform that automatically detects, segments, and measures microscopic particles across **TEM, SEM, Fluorescence, and Optical microscopy**—comparing a custom-trained **Deep Learning (`YOLOv8s-seg`)** model, a **Zero-Shot Foundation Model (`FastSAM-s`)**, and **Classical Computer Vision (Marker-Controlled Watershed)** side-by-side in real time.

👉 **[Try the Live App Here](https://cv-object-particle-analyzer-akshanshj-2112.streamlit.app)**

---

## 📸 Live Comparison: Deep Learning vs. Classical CV

| Multi-Domain v2 (`YOLOv8s @ 960`) vs. Watershed | Universal Zero-Shot (`FastSAM-s`) vs. Watershed |
| :---: | :---: |
| ![YOLOv8s vs Watershed](assets/demo_yolov8_segmentation.png) | ![FastSAM vs Watershed](assets/demo_fastsam_segmentation.png) |
| **PSD Histograms & Metrics (`YOLOv8s`)** | **PSD Histograms & Metrics (`FastSAM-s`)** |
| ![YOLOv8s PSD & Table](assets/demo_yolov8_psd_table.png) | ![FastSAM PSD & Table](assets/demo_fastsam_psd_table.png) |

> **What you're looking at above:** On a real 2500× Scanning Electron Microscopy (SEM) micrograph of 3D-shaded microspheres (`1160×1006 px`, calibrated to `1 px = 0.0435 µm`), **Multi-Domain v2 (`YOLOv8s @ 960`)** cleanly separates **110 complete spheres** (`D50 = 2.78 µm`) while excluding 15 edge-sliced spheres. **Classical Watershed** gets fooled by the bright highlights and dark shadows on the 3D spheres, hollowing them out and under-reporting the median diameter by nearly half (`D50 = 1.61 µm`).

---

## 🧠 Wait—What Is This Actually Doing? (A First-Timer's Guide to CV & ML)

If you have never studied Machine Learning or Computer Vision before, here is every core concept behind this project explained from first principles.

### 1. The Real-World Problem
In materials science, nanotechnology, and pharmaceuticals, the physical size of microscopic particles (measured in nanometers `nm` or micrometers `µm`) controls everything—from how fast a drug dissolves in the body to how well a battery holds charge. Traditionally, researchers either trace hundreds of particles by hand or use rigid brightness rules that break whenever lighting changes or particles touch each other.

This tool automates the entire pipeline: **Upload a microscope image → Segment every individual particle → Calibrate pixels to real-world `nm`/`µm` → Export publication-grade size statistics.**

### 2. Instance Segmentation vs. Object Detection
Most beginner AI demos do **Object Detection**—drawing a simple rectangle (bounding box) around an object.
* **Why boxes aren't enough here:** Particles aren't rectangles, and touching particles overlap inside each other's boxes.
* **Instance Segmentation** traces the *exact pixel-by-pixel outline (mask)* of every individual particle—even when two particles are touching. That pixel mask lets us calculate true area, circularity, and equivalent diameter.

### 3. The Three Engines Under the Hood

| Engine | How It "Sees" the Image (Plain English) | Best Used For | Main Limitation |
| :--- | :--- | :--- | :--- |
| **Classical Watershed** *(OpenCV)* | Uses pure math, not AI. It converts the image to black-and-white brightness, finds the "centers" of bright/dark blobs, and floods outward until touching blobs meet at a boundary (like water filling valleys on a map). | Clean, flat, high-contrast images with uniform lighting. Ultra-fast (~50–150 ms). | Easily fooled by 3D shading, uneven glow, or overlapping textures. |
| **Multi-Domain `YOLOv8s-seg`** *(Custom Deep Learning)* | A neural network trained on **3,391 hand-traced microscopy particles**. Instead of relying on a single brightness cutoff, it learned what edges, circular contours, and grain textures *look like* across multiple microscope types. | Real TEM, SEM, and optical micrographs—especially touching or 3D-shaded particles. | Can lose confidence on visual styles completely absent from its training data. |
| **Zero-Shot `FastSAM-s`** *(Foundation Model)* | A general-purpose "segment anything" AI pre-trained on millions of diverse images. It doesn't need to be retrained on your specific microscope to outline distinct objects. | Out-of-distribution samples, unusual lighting, synthetic/diagrammatic images, or quick exploration. | Slightly slower and can occasionally segment background regions without filtering. |

### 4. SAHI-Style Tiled Inference (Why Big Images Need Slicing)
Deep learning models resize every input image to a fixed square (e.g., `960×960`) before running. If you feed a massive `2504×1424` high-resolution micrograph directly into the network, small 15-pixel nanoparticles get shrunk down to 5 pixels and vanish.

**Our solution (Slicing Aided Hyper Inference):**
1. For large images (`>1500 px`), the app automatically slices the image into an overlapping **`2×2`** or **`3×3`** grid (with 20% overlap between adjacent tiles).
2. Each tile is analyzed at full resolution so tiny particles stay sharp.
3. All detections are stitched back into global coordinates and run through a custom **IoU + Containment Deduplicator** that prioritizes complete particles over fragments cut along tile seams.

### 5. Particle Metrology & ISO 13322-1
Once masks are extracted, `src/metrics.py` converts raw pixels into standard industrial particle metrics:
* **Physical Scale Calibration:** Enter any printed scale bar's pixel width and real length (`nm` or `µm`) to convert pixels into physical dimensions.
* **Equivalent Circular Diameter ($d_{eq}$):** The diameter of a perfect circle with the exact same area $A$ as the detected particle:
  $$d_{eq} = \sqrt{\frac{4A}{\pi}}$$
* **D10, D50, and D90 Percentiles:** Industry-standard distribution summaries. **D50** is the median diameter (50% of particles are smaller, 50% are larger); **D10** and **D90** capture the fine and coarse tails of the distribution.
* **ISO 13322-1 Border Exclusion:** Particles touching the outer frame of an image are physically cut in half. Including them artificially skews size and aspect-ratio measurements, so the pipeline automatically flags and excludes border-touching contours.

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

## 📊 Model Training, Benchmarks & Real-World Engineering Fixes

### Multi-Domain Dataset & Training (`Multi-Domain v2`)
To prevent overfitting to a single microscope type, `scripts/merge_datasets.py` unifies polygon-labeled instance segmentation datasets across **TEM, SEM, Fluorescence, and Optical microscopy** into a single class-agnostic `particle` dataset:
* **Dataset Split:** `162` train images (`3,391` polygons) · `42` validation images (`814` instances) · `27` held-out test images (`612` instances).
* **Architecture:** `YOLOv8s-seg` trained at **`960×960`** native resolution with `retina_masks=True` for crisp polygon boundaries.

| Model | Resolution | Mask mAP50 (Val) | Mask mAP50-95 (Val) | Inference Speed |
| :--- | :---: | :---: | :---: | :--- |
| **Multi-Domain v2 (`YOLOv8s-seg`)** | `960×960` | **86.5%** | **65.7%** | ~14.8 ms (Apple MPS) / ~445 ms (Cloud CPU) |
| **Universal Zero-Shot (`FastSAM-s`)** | `1024×1024` | Zero-Shot | Zero-Shot | ~200–330 ms (1×1) / ~800 ms (3×3 Tiled) |
| **Classical Watershed (OpenCV)** | Native | Unsupervised | Unsupervised | **~56–87 ms** (even at 2504×1424 px) |

### Engineering Failure Modes We Hit (and How We Fixed Them)
Building a CV app that works outside clean textbook datasets meant solving four real failure modes:
1. **Uneven Glow Breaking Otsu Thresholding:** On fluorescence-style images with a bright central glow, global Otsu collapsed the entire image into **1 giant 808 px blob**. Adding Gaussian background estimation and subtraction flattened the illumination—jumping Watershed from **1 broken blob → 53 clean particles**.
2. **1.6-Second Gaussian Blur Bottleneck:** Running a large-sigma Gaussian blur on a 3.5 MP (`2504×1424`) image took `1611 ms`. Estimating the smooth background on a **4× downscaled** copy and upscaling linearly cut runtime by **~18×** (`1611 ms → 86.9 ms`) with identical segmentation output.
3. **SAHI Tile-Seam Artifacts & Edge Slivers:** On low-contrast regions, tiled AI models occasionally predicted full-tile background rectangles or skinny `10:1` edge slivers. Adding tile-coverage (`>25%` area / `>78%` width) and aspect-ratio (`>10:1`) filters eliminated these artifacts across both YOLO and FastSAM.
4. **Domain Shift Warnings:** If the fine-tuned YOLO model encounters a completely out-of-distribution image and outputs a mean confidence `< 0.35`, the dashboard automatically alerts the user to switch to **Universal Zero-Shot (`FastSAM-s`)** or **Classical Watershed**.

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
├── requirements.txt                    # Clean Linux/Cloud-compatible Python dependencies
└── packages.txt                        # System-level OpenCV libraries (libgl1, libglib2.0-0) for Cloud
```

---

## 🚀 Quickstart (Run Locally)

### 1. Clone & Set Up Environment
```bash
git clone [https://github.com/akshanshj-2112/Real-Time-CV-Object-Particle-Analyzer.git](https://github.com/akshanshj-2112/Real-Time-CV-Object-Particle-Analyzer.git)
cd Real-Time-CV-Object-Particle-Analyzer

python3 -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Launch the Interactive Dashboard
```bash
streamlit run app.py
```
Open **`http://localhost:8501`** in your browser. Select a sample image from the sidebar or upload any `.png`, `.jpg`, or `.tif` micrograph.

### 3. Run CLI Evaluation (Optional)
If you have the unified dataset locally under `datasets/multidomain_v2/`, evaluate the held-out test split directly:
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
* **Classical Computer Vision:** OpenCV (`opencv-python-headless`)
* **Data & Metrology:** NumPy, Pandas, Matplotlib
* **Web App & Deployment:** Streamlit Community Cloud (`Python 3.11/3.12`, `packages.txt` for headless Linux `libgl1`)