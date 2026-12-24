# 🔬 Real-Time CV Object & Particle Size Analyzer

**Automated particle size distribution (PSD) analysis for microscopy images.** You upload a TEM, SEM, optical or fluorescence micrograph. The app finds every particle, separates the ones that touch, turns the pixel masks into physical sizes, and gives you D10 / D50 / D90, a size histogram and a per-particle CSV. Done by hand, the same job takes 15–30 minutes per image.

Three segmentation engines run behind one interface (`Engine.segment(image) → list[Instance]`), so you can compare them on your own image:

| Engine | Type | What it brings |
| :-- | :-- | :-- |
| **Multi-Domain v2 `YOLOv8s-seg`** | Supervised deep learning, fine-tuned here | Learned particle priors across TEM/SEM/optical; separates touching, 3D-shaded particles |
| **`FastSAM-s`** | Zero-shot foundation model | No training needed; strong on clean, high-contrast or out-of-distribution images |
| **Marker-controlled Watershed** | Classical CV (OpenCV) | No model, fully explainable, fastest on small images; a baseline the ML models have to beat |

[![Live demo](https://img.shields.io/badge/demo-Streamlit%20Cloud-FF4B4B?logo=streamlit)](https://cv-object-particle-analyzer-akshanshj-2112.streamlit.app)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776AB?logo=python)
![Ultralytics](https://img.shields.io/badge/ultralytics-YOLOv8--seg%20%7C%20FastSAM-111F68)
![License](https://img.shields.io/badge/license-GPL--3.0-blue)

> **Live app:** <https://cv-object-particle-analyzer-akshanshj-2112.streamlit.app> (Streamlit Community Cloud, CPU only; it sleeps after inactivity, so the first load can take about 30 s)
>
> **Demo video:** `TODO: add 2-minute demo link`

---

## Table of contents

1. [Why this exists](#1-why-this-exists)
2. [Demo](#2-demo)
3. [Quickstart](#3-quickstart)
4. [System architecture](#4-system-architecture)
5. [How the ML works](#5-how-the-ml-works)
6. [Classical baseline: marker-controlled watershed](#6-classical-baseline-marker-controlled-watershed)
7. [High-resolution inference: SAHI-style tiling](#7-high-resolution-inference-sahi-style-tiling)
8. [Metrology: from pixels to a PSD](#8-metrology-from-pixels-to-a-psd)
9. [Dataset & training](#9-dataset--training)
10. [Evaluation & results](#10-evaluation--results)
11. [Design decisions & trade-offs](#11-design-decisions--trade-offs)
12. [Limitations](#12-limitations)
13. [Repository structure](#13-repository-structure)
14. [Configuration reference](#14-configuration-reference)
15. [Problem-statement traceability](#15-problem-statement-traceability)
16. [Roadmap](#16-roadmap)
17. [References](#17-references)

---

## 1. Why this exists

In crystallization, pharmaceuticals, catalysis and materials science, the **particle size distribution** of a sample controls how it behaves: how fast it dissolves, how much surface it offers for a reaction, how a powder flows and packs, and how strong the final material is. The usual lab workflow is still a person tracing particles in ImageJ. It is slow, it varies between operators, and it breaks down on exactly the images that matter: touching particles, uneven lighting and dense fields.

**Who it is for:** lab engineers and researchers who already have micrographs and want a repeatable, auditable PSD in seconds rather than a hand-traced one in half an hour.

**What a good answer looks like:** a PSD that matches a careful manual measurement within a few percent at D50, with each particle traceable to an outline you can see. Section [10](#10-evaluation--results) is honest about how close the project currently gets.

---

## 2. Demo

| Multi-Domain v2 (`YOLOv8s @ 960`) vs. Watershed | Zero-Shot `FastSAM-s` vs. Watershed |
| :---: | :---: |
| ![YOLOv8s vs Watershed](assets/demo_yolov8_segmentation.png) | ![FastSAM vs Watershed](assets/demo_fastsam_segmentation.png) |
| **PSD & per-particle table (`YOLOv8s`)** | **PSD & per-particle table (`FastSAM-s`)** |
| ![YOLOv8s PSD](assets/demo_yolov8_psd_table.png) | ![FastSAM PSD](assets/demo_fastsam_psd_table.png) |

*2500× SEM microspheres, 1160×1006 px, calibrated at 1 px = 0.0435 µm.* `YOLOv8s-seg` keeps 110 particles after excluding 15 that touch the border (D50 = 2.78 µm). `FastSAM-s` also picks up the small satellite spheres sitting on larger ones, which pulls D50 down to about 1.9 µm. Watershed follows specular highlights instead of sphere edges and reports D50 = 1.61 µm.

> **How to read this.** The three engines give three different D50s on the same image. Without a hand-annotated ground truth for this image, the demo shows that **engine choice changes the answer by up to about 40%**. It does not show which answer is correct. Closing that gap is the top roadmap item ([§16](#16-roadmap)).

---

## 3. Quickstart

```bash
git clone https://github.com/akshanshj-2112/Real-Time-CV-Object-Particle-Analyzer.git
cd Real-Time-CV-Object-Particle-Analyzer

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # add requirements-dev.txt for tests and linting

streamlit run app.py               # opens http://localhost:8501
```

- The fine-tuned weights (`models/multidomain_v2_yolov8s_seg.pt`, 23.9 MB) ship with the repo. `FastSAM-s.pt` downloads automatically on first use.
- No GPU is needed. Ultralytics uses Apple MPS or CUDA automatically when present.
- On a CPU-only machine, install the CPU build of PyTorch first. It is about 10× smaller: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`.

**In the app**

1. Upload a PNG/JPG/TIFF (8- or 16-bit) or pick a sample. If the microscope's info bar is still on the image, set **Crop info bar** so it is removed.
2. Pick one or more engines. With two or more selected, they run side by side and the app warns when their D50s disagree by more than 25%.
3. Enter the scale bar (length in px and real value) to get nm or µm.
4. Choose the distribution basis (number, area or volume). Read D10/D50/D90 and the cumulative curve, then download the CSV, the JSON run report or the overlay PNG.

**Batch / command line**

```bash
python -m particle_analyzer.cli images/*.tif --engine Watershed --unit µm --scale 0.0435 --crop-bottom 60 --out results/
# → results/<image>.csv, <image>.json, <image>_overlay.png, summary.csv, all_particles.csv
```

**Tests and evaluation**

```bash
pytest -m "not model"     # fast unit tests (synthetic images, no weights needed)
pytest                    # + golden tests against the real model and a Streamlit smoke test
python scripts/evaluate.py datasets/multidomain_v2/test --engine "Multi-Domain v2 (YOLOv8s-seg)"
```

---

## 4. System architecture

```mermaid
flowchart TD
    A[Upload / sample / CLI path] --> L[image_io.load_image<br/>8/16-bit · gray · RGBA · EXIF · multi-page]
    L --> C[crop_info_bar]
    C --> P[pipeline.analyze]
    P --> E{Engine.segment}
    E -->|UltralyticsEngine| T[tiling: auto grid from model imgsz<br/>20% overlap]
    T --> D1[YOLOv8s-seg · imgsz from checkpoint]
    T --> D2[FastSAM-s · imgsz 1024]
    D1 --> F[postprocess.is_artifact<br/>area · elongation · solidity · background test]
    D2 --> F
    F --> M[postprocess.merge_tiles<br/>mask IoU, cross-tile only, whole-before-fragment]
    E -->|WatershedEngine| W[polarity · flatten · Otsu · fill holes<br/>per-blob seeds · watershed on distance map]
    M --> B[postprocess.split_border]
    W --> B
    B --> X[metrics.measure_all<br/>d_eq · Feret · circularity · solidity · ML weight]
    X --> S[metrics.distribution_stats<br/>number / area / volume · Miles–Lantuéjoul]
    S --> R[AnalysisResult]
    R --> V1[viz.overlay]
    R --> V2[viz.psd_figure<br/>histogram + cumulative]
    R --> V3[report.to_csv / to_json]
```

**Design rules**

- **One entry point.** `pipeline.analyze(image, engine, calibration, options)` is the only function the app, CLI, evaluation script and tests call, so they can't drift apart.
- **Engines only segment.** Every engine returns `list[Instance]` (a boolean mask crop, bbox, score and tile). Border handling, measurement and statistics happen once, after segmentation. Engine comparisons therefore compare segmentation only.
- **Units are converted once.** Everything is measured in pixels, then converted through a validated `Calibration` object. Pixel and physical values can't be mixed.
- **Models live in a registry.** `engines.MODELS` is the only place that knows about weight files. The training resolution is read from the checkpoint, not guessed from the file name.
- **The UI holds no logic.** `app.py` maps widgets to parameters. `st.cache_resource` holds models, and `st.cache_data` caches results by (image bytes, engine, parameters, calibration, options), so moving an unrelated slider never re-runs inference.
- **Every run is traceable.** The JSON report stores the image SHA-256, engine parameters, calibration, options, package version and timings.

---

## 5. How the ML works

### 5.1 Why instance segmentation, not detection

A bounding box says *where* a particle is. It doesn't say *how big* it is, because particles are not rectangles, and two touching particles share pixels inside each other's boxes. **Instance segmentation** predicts a separate pixel mask for each object, so each particle's area, and from it its size, comes from its own pixels. **Semantic** segmentation isn't enough either: it labels pixels as "particle" or "background" but merges touching particles into one blob.

### 5.2 YOLOv8-seg architecture

`YOLOv8s-seg` is a one-stage, anchor-free instance segmentation network, about 11.8 M parameters.

```
input (960×960×3)
   │
   ▼
Backbone  CSPDarknet with C2f blocks + SPPF  →  multi-scale features at strides 8 / 16 / 32
   │
   ▼
Neck      PAN-FPN (top-down + bottom-up fusion)  →  P3, P4, P5
   │
   ├──► Detect head (decoupled, anchor-free, per feature-map cell)
   │       • class score            (1 class: "Nanoparticle")
   │       • box via Distribution Focal Loss (DFL) regression
   │       • 32 mask coefficients   c ∈ ℝ³²
   │
   └──► Proto head (on P3)  →  32 prototype masks  P ∈ ℝ³²ˣ(H/4)ˣ(W/4)   (240×240 at imgsz 960)

Instance mask  =  σ( cᵀ · P )  →  cropped to the predicted box  →  thresholded at 0.5
```

The mask design follows **YOLACT**. The network learns one shared set of 32 "basis" masks per image, and each detection is a linear combination of them. Mask cost therefore barely grows with the number of particles, which matters when one SEM field holds a hundred or more.

**Training objective** (Ultralytics defaults): BCE for classification, CIoU + DFL for boxes, and per-pixel BCE for masks, computed inside the ground-truth box. Predictions are matched to targets with the **Task-Aligned Assigner**, which pairs each target with the predictions that score well on *both* classification and localization.

**Inference settings used in the app**

| Setting | Value | Why |
| :-- | :-- | :-- |
| `imgsz` | read from the checkpoint (`train_args.imgsz` = 960 for v2) | Matches training resolution; small particles survive the resize |
| `conf` | 0.25 (slider) | Ultralytics default; lower it for faint particles, raise it to suppress noise |
| `retina_masks` | `True` | Upsamples masks to the input's native resolution **before** thresholding, so size measurements aren't limited by the 1/4-resolution prototype grid |
| NMS IoU | 0.7 (default) | Standard class-agnostic suppression of duplicate detections |

### 5.3 FastSAM-s: zero-shot segmentation

**FastSAM** reproduces the "segment anything" task of Meta's SAM with a much cheaper CNN. It is a YOLOv8-seg network trained on about 2% of the **SA-1B** dataset (roughly 11 M images, 1 B masks) to output *every* object-like region in an image, with no class labels. SAM runs a ViT-H image encoder; FastSAM's YOLO backbone is one to two orders of magnitude faster, at some cost in mask quality.

The app uses FastSAM in **everything mode**, with no point or box prompts: `imgsz=1024`, `iou=0.7`, `retina_masks=True`. "Segment everything" also returns background regions, shadows and surface specks. A post-filter (§7.3) removes masks that cover most of the frame or tile, and long thin slivers.

**When FastSAM wins:** clean, high-contrast images, synthetic test images, and imaging modalities missing from the fine-tuning set.
**When it loses:** low-contrast textured fields, where it may return nothing or large background regions (see [§10](#10-evaluation--results)).

### 5.4 Quality guardrails (`pipeline.quality_warnings`, `pipeline.compare`)

- **Low confidence:** a mean confidence below 0.35 suggests the image is out of distribution. This is a heuristic; detector confidences tend to be over-confident on unfamiliar inputs.
- **Too few particles:** under 20 particles, D10 and D90 aren't statistically meaningful.
- **Too many border particles:** over 30% excluded means the field of view is too small for the particle size.
- **Engine disagreement:** when two or more engines run, a D50 spread over 25% is flagged. This is the most reliable warning, because independent methods rarely fail the same way.

---

## 6. Classical baseline: marker-controlled watershed

`particle_analyzer/engines/watershed.py`. Each step fixes a specific failure of plain thresholding.

| # | Step | Implementation | Problem it solves |
| :-: | :-- | :-- | :-- |
| 1 | **Polarity detection** | Is the border's median below the image's own Otsu threshold? | TEM is dark-on-light, SEM and fluorescence light-on-dark. Comparing with the image's Otsu threshold works for mid-grey backgrounds, where a fixed `< 127` test fails |
| 2 | **Background flattening** | Gaussian illumination estimate (σ = max(21, min(H,W)/12)) computed at **¼ scale**, then `signal = background − image` | Glow and vignetting make one global threshold impossible. The ¼-scale blur is about 18× faster with the same result |
| 3 | **Otsu threshold** | On the flattened, 5×5-blurred signal | Automatic threshold |
| 4 | **Opening + hole filling** | 3×3 ellipse, 2 iterations; `binary_fill_holes` | Removes noise; hollow or rimmed particles become solid |
| 5 | **Seeds** | Distance transform; keep pixels above `split_sensitivity` × **the maximum of their own blob** | Each touching particle gets its own seed. A global maximum (v1) gave no seed to any particle smaller than 25% of the largest one, so those particles vanished from the PSD |
| 6 | **Watershed** | `skimage.segmentation.watershed(−distance, seeds, mask=foreground)` | Boundaries fall on the neck between touching particles, and `mask=` stops each region at the particle outline. v1 flooded the raw image with `cv2.watershed`, which snaps boundaries to the strongest intensity edge; for rimmed particles that is the rim's inner edge, so those particles came out too small |
| 7 | **Extraction** | `ndimage.find_objects` → one bbox crop per label | Single pass over the label image (v1 built a full-image mask per label: O(labels × pixels)) |

Defaults: `split_sensitivity = 0.5` (higher splits more), `min_area_px = 50`, flattening and hole filling on.

**Accuracy on synthetic ground truth** (4 images, 61 discs, half in touching pairs): precision 1.00, recall 0.97, **D50 error 0.3%**.

---

## 7. High-resolution inference: SAHI-style tiling

### 7.1 The problem

The network sees the image resized to its training resolution (960 px for v2, 1024 for FastSAM). On a 3072×2048 micrograph that is a 3.2× downscale: a 10-px particle shrinks to about 3 px and disappears.

### 7.2 Tile planning (`tiling.py`)

`auto_grid` picks the smallest grid for which each tile is downscaled at most 1.6× (e.g. 640² → 1×1; 3072×2048 at 960 → 2×2; 6000×4000 → 4×4). Tiles are padded by 20% of the tile step on each inner side, so a particle cut by one tile's edge is whole in a neighbour. Each instance records its tile, and whether it touches an **inner** seam.

### 7.3 Artifact filter (`postprocess.is_artifact`)

| Filter | YOLO default | FastSAM default | Catches |
| :-- | :-- | :-- | :-- |
| Min area | 12 px² | 20 px² | Specks |
| Max area | 35% of tile (25% when tiled) | same | Whole-background masks |
| Elongation (rotated rect) | > 10:1 | same | Seam slivers |
| Solidity | off | < 0.6 | Ragged background fragments |
| Background test | off | ≥ 2% of tile **and** < 15% foreground pixels | "Segment-everything" masks around empty background |

### 7.4 Cross-tile merging (`postprocess.merge_tiles`)

Candidates are sorted with whole particles first, then by confidence. A candidate is dropped only when it comes from a **different tile** than an already-kept instance **and** either their **mask** IoU is ≥ 0.5, or it is a seam-cut fragment lying ≥ 70% inside the kept one. Within one tile, the model's NMS has already run. That is why a small satellite on a large sphere now survives; v1's bounding-box containment rule deleted it.

---

## 8. Metrology: from pixels to a PSD

All measurement happens in `particle_analyzer/metrics.py`, so every engine is measured the same way.

### 8.1 Calibration

$$s = \frac{\text{scale-bar value}}{\text{scale-bar length (px)}},\qquad L = s\,L_{px},\qquad A = s^2 A_{px}$$

`Calibration` rejects unknown units and non-positive scales.

### 8.2 Per-particle descriptors (ISO 9276-6)

| Column | Definition |
| :-- | :-- |
| `area_px`, `area_<unit>2` | **Pixel count** of the mask. v1 used the contour's polygon area, which runs through boundary-pixel centres and read diameters 10% low at r = 5 px and 17% low at r = 3 px |
| `d_eq_px`, `d_eq_<unit>` | Area-equivalent circle diameter $\sqrt{4A/\pi}$ |
| `feret_max`, `feret_min` | Largest and smallest caliper diameter (exact, from the convex hull) |
| `aspect_ratio` | `feret_max / feret_min` |
| `circularity` | $4\pi A / P^2$ (1 = circle) |
| `solidity` | area / convex-hull area (low = irregular or agglomerated) |
| `perimeter` | Contour length |
| `x`, `y` | Mask centroid (px) |
| `confidence` | Model score (empty for Watershed) |
| `ml_weight` | Miles–Lantuéjoul weight (see 8.4) |

### 8.3 Distribution statistics

`distribution_stats(table, weighting)` returns D10/D50/D90, span = (D90 − D10)/D50, mean, std, D[3,2] (Sauter) and D[4,3]. These come from a weighted quantile on one of three bases:

| Basis | ISO 9276-1 | Weight per particle | Use when |
| :-- | :-: | :-- | :-- |
| number | Q0 | 1 | Default image-analysis result |
| area | Q2 | d² | Surface-driven properties (dissolution, catalysis) |
| volume | Q3 | d³ | **Comparing with laser diffraction** (Malvern, Horiba), which reports Q3 |

The cumulative undersize curve Q(x) is plotted on the same basis.

### 8.4 Border exclusion and its correction

Particles touching the image frame are excluded (ISO 13322-1) and drawn grey in the overlay. Exclusion on its own under-samples large particles: a w×h particle fits fully inside a W×H frame in only (W−w)(H−h) of the W·H positions. With **Miles–Lantuéjoul correction** on (the default), each kept particle is weighted by W·H / ((W−w)(H−h)), which removes that bias from the statistics.

---

## 9. Dataset & training

### 9.1 Sources

Four public, polygon-annotated instance segmentation datasets from Roboflow Universe were merged by `scripts/merge_datasets.py`:

| Tag | Source export | Modality |
| :-- | :-- | :-- |
| `tem` | `Bio-nanoparticle.v2i.yolov8` | TEM: dark particles on light background |
| `sem` | `Nanoparticles.v7i.yolov8` | SEM: bright, 3D-shaded grains on dark |
| `fluor` | `particles.v1i.yolov8` | Fluorescence / dark-field |
| `optical` | `particles.v2i.yolov8` | Optical slide microscopy: low contrast, clustered |

**What the merge does:** it remaps every class to `0` (`particle`; the shipped v2 checkpoint still says `Nanoparticle`), drops malformed polygons (fewer than 3 points, an odd number of coordinates, or coordinates outside [0, 1]), skips images with no valid labels, prefixes filenames with the domain tag, keeps each source's train/valid/test split, **drops valid/test images whose perceptual hash matches a training image** (augmented-copy leakage), and writes `data.yaml` and `dataset_summary.csv`.

| Split | Images | Instances |
| :-- | --: | --: |
| Train | 162 | 3,391 |
| Valid | 42 | 814 |
| Test (held out) | 27 (6 TEM · 9 SEM · 12 optical) | 612 |

The datasets are not committed. Download them from Roboflow into `datasets/` and run `python scripts/merge_datasets.py`.

### 9.2 Training configuration

Read from the checkpoint's stored `train_args`:

| Parameter | Value | Rationale |
| :-- | :-- | :-- |
| Initial weights | `yolov8s-seg.pt` (COCO-pretrained) | Transfer learning: edges and shapes already learned; 162 images is far too few to train from scratch |
| `imgsz` | 960 | Higher than the default 640, to keep small particles |
| Epochs | 80 | `patience=100`, so early stopping never triggered |
| Batch | 4 | Memory limit at 960 px on Apple MPS |
| Optimizer / `lr0` | AdamW / 0.002 | |
| `degrees` | 180 | Particles have no "up", so full rotation is a free augmentation |
| `flipud`, `fliplr` | 0.5 / 0.5 | Same reason |
| `mosaic` / `close_mosaic` | 1.0 / last 10 epochs off | Mosaic adds density variety; turned off at the end to match real images |
| `hsv_v`, `scale` | 0.4 / 0.5 | Brightness and magnification robustness |
| Device, seed | `mps`, 0 | |
| Ultralytics | 8.4.236 | |

Reproduce (all of the above is in `configs/train_v2.yaml`; the script also reports held-out **test** metrics):

```bash
python scripts/merge_datasets.py
python scripts/train.py configs/train_v2.yaml
```

---

## 10. Evaluation & results

### 10.1 Segmentation quality & size accuracy (held-out test split)

Evaluated on the unified dataset (`datasets/multidomain_v2`, 27 held-out test images, 611 instances):

| Split | Precision | Recall | Mask mAP50 | Mask mAP50-95 |
| :-- | --: | --: | --: | --: |
| Validation (42 images, 814 instances) | 0.867 | 0.746 | 0.864 | 0.657 |
| **Held-out Test (27 images, 611 instances)** | **0.785** | **0.740** | **0.826** | **0.613** |

**Per-domain size accuracy (`scripts/evaluate.py`, held-out test split, mask IoU ≥ 0.5):**

| Engine | Domain (images) | Precision | Recall | F1 | Median \|count err\| | Median \|D50 err\| | Median \|D90 err\| |
| :-- | :-- | --: | --: | --: | --: | --: | --: |
| **Multi-Domain v2 (`YOLOv8s-seg`)** | TEM (6) | 0.939 | 0.960 | **0.950** | **0.0%** | **0.6%** | **2.3%** |
| | SEM (9) | 0.454 | 0.557 | 0.500 | 74.1% | 7.4% | 21.0% |
| | Optical (12) | 0.505 | 0.890 | 0.644 | 58.9% | 17.8% | 9.2% |
| | **ALL (27)** | **0.606** | **0.805** | **0.692** | **47.1%** | **7.2%** | **7.4%** |
| **Zero-Shot `FastSAM-s`** | TEM (6) | 0.679 | 0.910 | 0.778 | 39.9% | 1.3% | 20.2% |
| | SEM (9) | 0.406 | 0.377 | 0.391 | 65.0% | 16.5% | 6.8% |
| | Optical (12) | 0.400 | 0.012 | 0.024 | 100.0% | 49.7% | 66.8% |
| | **ALL (27)** | **0.569** | **0.446** | **0.500** | **100.0%** | **15.3%** | **22.6%** |
| **Classical Watershed** | TEM (6) | 0.695 | 0.684 | 0.689 | 22.8% | 14.5% | 7.7% |
| | SEM (9) | 0.036 | 0.126 | 0.056 | 785.7% | 85.0% | 67.4% |
| | Optical (12) | 0.001 | 0.362 | 0.003 | 27,286% | 85.9% | 85.3% |
| | **ALL (27)** | **0.005** | **0.396** | **0.009** | **1,320%** | **80.4%** | **76.5%** |

* **Key takeaway:** On TEM micrographs, `YOLOv8s-seg` matches ground-truth D50 within **0.6%** (`0.950` F1). Across all domains, it cuts median D50 error in half compared to zero-shot `FastSAM-s` (`7.2%` vs. `15.3%`) and avoids Watershed's catastrophic over-segmentation on noisy SEM and optical backgrounds.

### 10.2 Size accuracy on synthetic ground truth

`particle_analyzer.synthetic.discs` draws discs of exactly known size (half the images in touching pairs). Four images, 61 particles:

| Engine | Precision | Recall | Median abs. count error | Median abs. D50 error | Median abs. D90 error |
| :-- | --: | --: | --: | --: | --: |
| Watershed | 1.00 | 0.97 | 3% | **0.3%** | 0.5% |
| YOLOv8s-seg | 1.00 | 1.00 | 0% | 6.6% (masks too **large**) | 5.3% |
| FastSAM-s | 0.81 | 1.00 | 22% | 7.6% | 6.8% |

YOLO finds every particle, but its masks are consistently 6–10% too large in diameter. On real images this needs checking against the test split. If it holds, it is a calibratable offset (see roadmap).

### 10.3 Engine agreement and latency on the bundled samples

App defaults (no info-bar crop, border exclusion on, units px). Hardware: 2-vCPU Linux container, **CPU only**, warm.

| Image | Size | Watershed n / D50 / ms | YOLOv8s-seg n / D50 / ms | FastSAM-s n / D50 / ms |
| :-- | :-- | :-- | :-- | :-- |
| `bio_nano_1.jpg` (TEM) | 640×640 | 36* / 54.1 / 54 | 29 / 59.8 / ~650 | 31 / 59.4 / 820 |
| `bio_nano_2.jpg` (TEM) | 640×640 | 14* / 107.4 / 52 | 8 / 138.8 / 670 | 16 / 138.3 / 785 |
| `external_test.jpg` | 2048×2308 | 145 / 18.8 / 898 | 52 / 178.2 / 3212 | 156 / 24.9 / 4684 |
| `sem_cu_test.jpg` (SEM) | 640×640 | 49 / 13.3 / 41 | 47 / 23.7 / 773 | 27 / 20.7 / 823 |
| `sem_overlap_1.jpg` (SEM) | 640×640 | 84 / 23.0 / 56 | 52 / 58.9 / 798 | 40 / 67.2 / 859 |
| `sem_overlap_2.jpg` (SEM) | 640×640 | 86 / 12.0 / 53 | 11 / 114.2 / 706 | 1 / 231.1 / 771 |
| `particles_v2_1.jpg` (optical) | 3072×2048 | 2476 / 21.5 / 1628 | 21 / 76.0 / 2140 | 2 / 40.1 / 2188 |
| `synthetic_particles.png` (11 discs) | 800×600 | **11** / 64.3 / 47 | **5** / 60.2 / 533 | **11** / 64.1 / 607 |

\* includes characters from the microscope's info bar. With `--crop-bottom 30`, bio_nano_1 gives 28 for both Watershed and YOLO.

**Reading the table**

- **TEM:** YOLO and FastSAM agree on D50 within 1%. This is where the tool is most trustworthy.
- **Dense SEM:** the engines differ by 2–5× on D50. Watershed splits textured grains into fragments, and YOLO's confidence sits near the warning level. Always check the overlay.
- **Optical texture fields:** Watershed counts texture (thousands of fragments), FastSAM finds almost nothing, and YOLO lands in between. No engine is reliable here yet.
- **Synthetic flat discs:** YOLO finds 5 of 11. It is a clear out-of-distribution failure, which the 0.35 confidence guardrail does not catch.
- **Latency:** YOLO takes about 0.6–0.8 s per 640-px image on CPU and about 15 ms on an Apple M-series GPU. Tiled 5–6 MP images take 2–3 s.

---

## 11. Design decisions & trade-offs

| Decision | Alternative considered | Why this choice |
| :-- | :-- | :-- |
| **YOLOv8s-seg** fine-tuned | Mask R-CNN, Cellpose/StarDist, SAM | One-stage, CPU-friendly, simple training CLI, export to ONNX/TensorRT. Cellpose/StarDist are strong for star-convex blobs and should be benchmarked ([§16](#16-roadmap)) |
| **Single class** `Nanoparticle` | Keep per-dataset classes | The task is "is this a particle?". Merging classes pools 3.4 k instances into one target and avoids learning dataset identity |
| **`s` model at 960 px** | `n` at 640, `m`/`l` at 1280 | Resolution matters more than depth for small objects. `s` keeps cloud CPU latency under about 1 s per image |
| **FastSAM** as the zero-shot engine | SAM / SAM 2 / MobileSAM | Runs on the same Ultralytics stack. SAM ViT-H is far too heavy for a free CPU host |
| **Classical baseline kept in the product** | ML only | Gives a fast, explainable fallback and an honest yardstick for the ML models |
| **SAHI-style tiling written by hand** | `sahi` library | No extra dependency; mask-level, cross-tile-only merging that keeps satellites |
| **One shared metrics module** | Per-engine measurement | Measurement differences can't be confused with segmentation differences |
| **Watershed on the distance map** (scikit-image) | `cv2.watershed` on the image | Correct boundaries for rimmed particles and for touching pairs. Costs one dependency and is slightly slower on 6 MP images |
| **Streamlit** | FastAPI + React | Fastest route to an interactive, deployable tool. It is not built for concurrent, high-throughput, API-driven use ([§16](#16-roadmap)) |

---

## 12. Limitations

1. **Still images only.** Video and live streams are on the roadmap.
2. **Scale and info bar are manual.** Enter the scale bar yourself, and crop the info bar with the *Crop info bar* setting (its text gets detected as particles otherwise).
3. **2D projection.** All sizes are projected sizes. For rods and fibres, use Feret diameters and aspect ratio rather than $d_{eq}$.
4. **Domain coverage.** About 160 training images. Expect weaker results far from TEM/SEM/optical styles in the training set, as with the synthetic-disc failure.
5. **YOLO mask bias.** Masks are 6–10% too large on synthetic discs; this is not yet measured on real test data.
6. **FastSAM background rejection is a heuristic** (solidity + foreground fraction). It can still keep a large background region on dense SEM images.
7. **Confidence ≠ correctness.** The low-confidence warning misses some failures. The cross-engine disagreement warning is the stronger signal.
8. **Free cloud host.** Streamlit Community Cloud is CPU-only and sleeps when idle.

---

## 13. Repository structure

```text
Real-Time-CV-Object-Particle-Analyzer/
├── app.py                          # Streamlit UI only: widgets → particle_analyzer
├── particle_analyzer/              # the library (importable, tested)
│   ├── __init__.py                 # __version__
│   ├── types.py                    # Instance (mask crop + bbox + score + tile), AnalysisResult
│   ├── calibration.py              # Calibration: unit + units_per_px, validated
│   ├── image_io.py                 # robust loading (16-bit, gray, RGBA, EXIF, multi-page), info-bar crop
│   ├── tiling.py                   # auto grid, overlapping tiles, inner-seam test
│   ├── postprocess.py              # artifact filter, mask-level tile merge, border split, ML weights
│   ├── metrics.py                  # descriptors, weighted quantiles, Q0/Q2/Q3 stats, cumulative curve
│   ├── pipeline.py                 # analyze(), quality_warnings(), compare()
│   ├── viz.py                      # overlay, Plotly histogram + cumulative curve
│   ├── report.py                   # CSV with units in headers, JSON run report
│   ├── cli.py                      # batch analysis
│   ├── synthetic.py                # ground-truth test images + YOLO labels
│   └── engines/
│       ├── __init__.py             # MODELS registry, build_engine()
│       ├── base.py                 # Engine protocol
│       ├── ultralytics_engine.py   # YOLOv8-seg and FastSAM (one code path)
│       └── watershed.py            # classical baseline
├── scripts/
│   ├── merge_datasets.py           # build the single-class dataset, drop cross-split duplicates
│   ├── train.py                    # train from a YAML config, then report TEST metrics
│   └── evaluate.py                 # PSD accuracy vs. ground truth, per domain
├── configs/train_v2.yaml           # exact hyper-parameters of the shipped model
├── models/multidomain_v2_yolov8s_seg.pt
├── tests/                          # pytest: metrics, postprocess, I/O, watershed, models, app
├── examples/week1_contours.py      # Week 1 learning script (Otsu + findContours)
├── sample_images/  assets/
├── requirements.txt  requirements-dev.txt  packages.txt  pyproject.toml
├── .pre-commit-config.yaml
└── .github/workflows/ci.yml        # ruff + pytest on every push / PR
```

---

## 14. Configuration reference

| Setting (app / CLI) | Default | Effect |
| :-- | :-- | :-- |
| Crop info bar / `--crop-bottom` | 0 px | Removes the microscope's data strip |
| Engines / `--engine` | YOLO + Watershed | Two or more run side by side with a disagreement check |
| Confidence / `--conf` | 0.25 | AI detection threshold |
| Tiling | Auto | 1×1 … 4×4; Auto keeps the downscale ≤ 1.6× |
| Watershed background | Auto-detect | Override polarity |
| Watershed min area | 50 px² | Drops fragments |
| Watershed split sensitivity | 0.5 | Higher splits touching particles more |
| Unit + scale bar / `--unit --scale` | px | px, nm, µm |
| Exclude border / `--keep-border` | on | ISO 13322-1 exclusion |
| Miles–Lantuéjoul correction | on | Removes the size bias exclusion causes |
| Distribution basis / `--weighting` | number | number (Q0), area (Q2), volume (Q3) |
| Log size axis | off | For wide distributions |

---
<!-->
## 15. Problem-statement traceability

| Requirement | Status | Where |
| :-- | :-: | :-- |
| OpenCV grayscale, threshold, morphology, `findContours` (Week 1) | ✅ | `examples/week1_contours.py` |
| Count + bounding boxes + pixel areas (Week 1 milestone) | ✅ | same |
| YOLOv8-seg and/or watershed for overlapping particles (Week 2) | ✅ Both, plus a fine-tuned model and FastSAM | `particle_analyzer/engines/` |
| Equivalent diameter, area, aspect ratio per mask | ✅ plus Feret, circularity, solidity | `metrics.py` |
| Streamlit app: upload, pixel-to-micron calibration, overlay | ✅ | `app.py` |
| Live PSD histogram **and cumulative curve** | ✅ | `viz.psd_figure` |
| Downloadable CSV report | ✅ plus JSON run report and overlay PNG | `report.py` |
| Test on 5–10 diverse images, document limitations | ✅ 11 real + synthetic ground truth | §10, §12 |
| Modular Python pipeline | ✅ | `particle_analyzer/` |
| Deployed to Streamlit Cloud | ✅ | link above |
| Video / stream input | ⏳ Planned | §16 |
| GitHub repo + 2-minute demo video | ⚠️ Video link to add | |

---

## 16. Roadmap

**Next**
- [ ] Run `scripts/evaluate.py` on the test split and publish per-domain count and D50 error (§10.1)
- [ ] Hand-annotate 5–10 real images per domain, then compare against manual ImageJ measurements (Bland–Altman)
- [ ] Measure YOLO's mask-size bias on real data; if consistent, add a calibrated boundary correction
- [ ] Video and webcam input: frame sampling, per-frame PSD, rolling D50 chart, ByteTrack so each particle is counted once

**Later**
- [ ] Automatic scale-bar detection (line detection + OCR) and automatic info-bar cropping
- [ ] Retrain on the deduplicated dataset with more SEM/optical data; try `yolo11s-seg` and imgsz 1280
- [ ] Benchmark against Cellpose, StarDist and SAM 2
- [ ] ONNX / OpenVINO export for faster CPU inference; FastAPI endpoint for instrument integration
- [ ] Active learning: user corrections in the UI become new training labels

---

## 17. References

- Jocher, G. et al. *Ultralytics YOLOv8*, 2023. <https://docs.ultralytics.com/tasks/segment/>
- Zhao, X. et al. *Fast Segment Anything* (FastSAM), arXiv:2306.12156, 2023.
- Kirillov, A. et al. *Segment Anything*, ICCV 2023.
- Bolya, D. et al. *YOLACT: Real-time Instance Segmentation*, ICCV 2019.
- Akyon, F. C. et al. *Slicing Aided Hyper Inference (SAHI)*, ICIP 2022.
- Beucher, S. & Meyer, F. *The morphological approach to segmentation: the watershed transformation*, 1993.
- Otsu, N. *A threshold selection method from gray-level histograms*, IEEE TSMC, 1979.
- ISO 13322-1:2014, *Particle size analysis: Image analysis methods, Part 1: Static image analysis methods*.
- ISO 9276-1 / 9276-6, *Representation of results of particle size analysis*.
- OpenCV tutorial: [Image Segmentation with Watershed Algorithm](https://docs.opencv.org/4.x/d3/db4/tutorial_py_watershed.html)
- Roboflow Universe datasets: Bio-nanoparticle, Nanoparticles, particles (v1, v2)

---

## License

GPL-3.0; see [LICENSE](LICENSE). Note that Ultralytics YOLOv8 and FastSAM weights are distributed under AGPL-3.0.
-->