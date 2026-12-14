# Tiny Mechanical Component Detection & Counting

A hybrid **Google Colab GPU -> Local Windows CPU** computer vision pipeline designed to detect and accurately count tiny mechanical parts (screws, washers, nuts, pins, springs, bearings, SMD parts).

---

## Architecture Overview

| Stage | Where It Runs | Models & Tools | Why |
| :--- | :--- | :--- | :--- |
| **1. Zero-Shot Auto-Labeling** | Google Colab (GPU) | `nvidia/LocateAnything-3B` (`NVlabs/Eagle`) + tile slicing | Runs cleanly on Colab Linux GPU (no Windows `deepspeed` errors) and labels dense tiny parts automatically |
| **2. Fine-Tuning** | Google Colab (GPU) | `YOLO11s` (`imgsz=1024`) | Trained at high resolution with small-object augmentations (mosaic, copy-paste, low erasing) |
| **3. Local Counting** | Your Windows PC (CPU / iGPU) | Exported `best.onnx` + native SAHI overlapping tiles + seam-safe NMS | Zero PyTorch, zero CUDA, zero DeepSpeed required — runs directly via ONNX Runtime or OpenCV DNN |

---

## Project Layout

```text
vision Model/
├── colab/
│   └── tiny_parts_colab_pipeline.ipynb   # Upload to Google Colab (GPU runtime)
├── local/
│   ├── detector.py                       # ONNX Runtime / OpenCV DNN + SAHI tiling & seam NMS
│   ├── count_parts.py                    # CLI: single image, folder batch (CSV/JSON), video, webcam
│   ├── web_app.py                        # Zero-dep browser UI (http://127.0.0.1:8000)
│   ├── test_pipeline.py                  # Self-test for tiling, YOLO decode, seam deduplication
│   └── requirements.txt                  # Lightweight local Windows CPU dependencies
├── models/                               # Drop best.onnx + model_meta.json from Colab here
└── data/                                 # Store raw photos & capture guidelines
```

---

## Quick Start

### Step 1: Train & Export on Google Colab (GPU)

1. Upload `colab/tiny_parts_colab_pipeline.ipynb` to [Google Colab](https://colab.research.google.com/).
2. Enable GPU: **Runtime -> Change runtime type -> Hardware accelerator -> GPU (T4 / L4 / A100)**.
3. In **Section 1**, edit `CLASS_NAMES` and `CLASS_PROMPTS` to match your mechanical components.
4. Upload photos of your parts (via Google Drive or `.zip` upload in **Section 3**).
5. Run the notebook top-to-bottom:
   - **Section 4** uses `nvidia/LocateAnything-3B` with overlapping tiles to auto-label your photos and saves QA previews (`qa_previews/`) so you can verify labels. *(Skip if you already have a labeled YOLO/Roboflow dataset.)*
   - **Section 6** trains high-resolution `YOLO11s` (`imgsz=1024`) on the Colab GPU.
   - **Section 7** exports `tiny_parts_windows_bundle.zip` (`best.onnx` + `model_meta.json`) and downloads it.

### Step 2: Place Exported Model Locally

Unzip `tiny_parts_windows_bundle.zip` directly into the `models/` folder so you have:
- `models/best.onnx`
- `models/model_meta.json`

### Step 3: Run on Your Windows PC (CPU)

*(Optional speed boost)* Install ONNX Runtime if available for your Python version (otherwise the code automatically uses OpenCV DNN, which is already installed):

```powershell
pip install -r local/requirements.txt
```

**Option A — Browser Dashboard (Drag & Drop + Live Sliders + CSV Export):**
```powershell
python local/web_app.py
```
Then open `http://127.0.0.1:8000` in your browser.

**Option B — Command Line (Single Image, Batch Folder, Video, or Webcam):**
```powershell
# Single image
python local/count_parts.py --source data/sample.jpg

# Batch folder -> saves annotated images + outputs/counts_summary.csv + JSON
python local/count_parts.py --source data/raw_images/ --output outputs/batch1

# Live USB/laptop webcam (press 's' to save snapshot, 'q' to quit)
python local/count_parts.py --source 0 --no-tiling
```

### Verify Your Local Setup Right Now

Even before training your first model on Colab, verify your Windows CPU tiling & counting engine:
```powershell
python local/test_pipeline.py
```
