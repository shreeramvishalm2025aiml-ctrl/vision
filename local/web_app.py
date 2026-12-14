"""
All-in-One Local Web Dashboard for Tiny Electronic/Mechanical Component Counting.

Features:
1. Live Camera Feed (MJPEG stream with low-latency async inference & live part count).
2. Capture Live Camera Frames directly into data/raw_images/ for retraining.
3. Drag & Drop Photo Counting (with SAHI tiling & CSV export).
4. Training Dataset Manager: multi-photo upload -> data/raw_images/ + one-click
   Package & Download raw_images.zip for Google Colab.

Run:
    python local/web_app.py
Then open:
    http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import threading
import time
import zipfile
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from statistics import median
from typing import Dict, Optional

import cv2
import numpy as np

from detector import TinyPartDetector, UniqueComponentTracker, annotate_image

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = ROOT / "models" / "best.onnx"
RAW_IMAGES_DIR = ROOT / "data" / "raw_images"
RAW_ZIP_PATH = ROOT / "data" / "raw_images.zip"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


class LiveCameraManager:
    """Manages low-latency USB/built-in camera capture + async background detection."""

    def __init__(self, detector: Optional[TinyPartDetector]) -> None:
        self.detector = detector
        self._lock = threading.Lock()
        self._cap: Optional[cv2.VideoCapture] = None
        self._running = False
        self._camera_index = 1
        self._conf = 0.35
        self._iou = 0.45
        self._use_tiling = False
        self._show_numbers = True

        self._latest_raw: Optional[np.ndarray] = None
        self._latest_result: Optional[Dict] = None
        self._stable_count = 0
        self._det_fps = 0.0
        self._count_hist: deque[int] = deque(maxlen=5)
        self._tracker = UniqueComponentTracker(match_distance=65.0, min_hits=2, max_missed=45)
        self._reader_thread: Optional[threading.Thread] = None
        self._infer_thread: Optional[threading.Thread] = None

    def start(self, camera_index: int = 1, width: int = 1920, height: int = 1080) -> Dict:
        self.stop()
        ready_evt = threading.Event()
        err_box: list[str] = []

        with self._lock:
            self._camera_index = camera_index
            self._running = True
            self._latest_raw = None
            self._latest_result = None
            self._stable_count = 0
            self._det_fps = 0.0
            self._count_hist.clear()
            self._tracker.reset()

        self._reader_thread = threading.Thread(
            target=self._reader_loop,
            args=(camera_index, width, height, ready_evt, err_box),
            daemon=True,
        )
        self._reader_thread.start()
        ready_evt.wait(timeout=4.0)

        if err_box:
            self.stop()
            raise RuntimeError(err_box[0])
        if not self._running:
            raise RuntimeError(f"Camera {camera_index} failed to start.")

        self._infer_thread = threading.Thread(target=self._infer_loop, daemon=True)
        self._infer_thread.start()
        return self.status()

    def stop(self) -> Dict:
        with self._lock:
            self._running = False
        if self._reader_thread is not None:
            self._reader_thread.join(timeout=2.0)
            self._reader_thread = None
        if self._infer_thread is not None:
            self._infer_thread.join(timeout=1.0)
            self._infer_thread = None
        with self._lock:
            self._cap = None
            self._latest_raw = None
        return self.status()

    def update_settings(
        self,
        conf: Optional[float] = None,
        iou: Optional[float] = None,
        use_tiling: Optional[bool] = None,
        show_numbers: Optional[bool] = None,
    ) -> None:
        with self._lock:
            if conf is not None:
                self._conf = float(conf)
            if iou is not None:
                self._iou = float(iou)
            if use_tiling is not None:
                self._use_tiling = bool(use_tiling)
            if show_numbers is not None:
                self._show_numbers = bool(show_numbers)

    def reset_counter(self) -> Dict:
        with self._lock:
            self._tracker.reset()
            self._count_hist.clear()
            self._stable_count = 0
        return self.status()

    def status(self) -> Dict:
        with self._lock:
            return {
                "running": self._running,
                "camera_index": self._camera_index,
                "stable_count": self._stable_count,
                "unique_total": self._tracker.total_unique_count,
                "det_fps": round(self._det_fps, 1),
                "latest_result": self._latest_result,
            }

    def capture_raw_frame(self) -> Optional[np.ndarray]:
        with self._lock:
            return None if self._latest_raw is None else self._latest_raw.copy()

    def get_annotated_jpeg(self) -> Optional[bytes]:
        with self._lock:
            frame = None if self._latest_raw is None else self._latest_raw.copy()
            result = self._latest_result
            show_num = self._show_numbers
        if frame is None:
            return None
        if result is not None:
            vis = annotate_image(frame, result, show_labels=True, show_numbers=show_num)
        else:
            vis = frame
        ok, enc = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        return enc.tobytes() if ok else None

    def _reader_loop(
        self,
        camera_index: int,
        width: int,
        height: int,
        ready_evt: threading.Event,
        err_box: list[str],
    ) -> None:
        # Open, read, and release VideoCapture strictly on this same thread
        # Request MJPG 1920x1080 (Full HD 1080p Hi-Res USB camera) with automatic fallback
        cap = None
        for api in (cv2.CAP_MSMF, cv2.CAP_DSHOW, cv2.CAP_ANY):
            candidate = cv2.VideoCapture(camera_index, api)
            if not candidate.isOpened():
                candidate.release()
                continue
            candidate.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            candidate.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            candidate.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            candidate.set(cv2.CAP_PROP_FPS, 30)
            candidate.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            ok, first_frame = candidate.read()
            if ok and first_frame is not None:
                actual_h, actual_w = first_frame.shape[:2]
                print(f"[Camera {camera_index}] Streaming at {actual_w}x{actual_h}")
                cap = candidate
                with self._lock:
                    self._latest_raw = first_frame
                break
            candidate.release()

        if cap is None:
            err_box.append(
                f"Could not open camera {camera_index}. Close other camera apps or try Camera 0."
            )
            with self._lock:
                self._running = False
            ready_evt.set()
            return

        ready_evt.set()
        try:
            while True:
                with self._lock:
                    if not self._running:
                        break
                ok, frame = cap.read()
                if not ok:
                    time.sleep(0.01)
                    continue
                with self._lock:
                    self._latest_raw = frame
        finally:
            cap.release()

    def _infer_loop(self) -> None:
        while True:
            with self._lock:
                if not self._running:
                    break
                frame = None if self._latest_raw is None else self._latest_raw.copy()
                conf = self._conf
                iou = self._iou
                tiling = self._use_tiling
            if frame is None or self.detector is None:
                time.sleep(0.03)
                continue
            t0 = time.perf_counter()
            res = self.detector.detect(
                frame,
                conf_threshold=conf,
                iou_threshold=iou,
                use_tiling=tiling,
                tile_overlap=0.15,
                include_full_image=False,
            )
            fps = 1.0 / max(1e-4, time.perf_counter() - t0)
            with self._lock:
                res["detections"] = self._tracker.update(res["detections"])
                res["unique_total"] = self._tracker.total_unique_count
                self._count_hist.append(res["total_count"])
                self._stable_count = int(round(median(self._count_hist)))
                self._det_fps = fps
                self._latest_result = res


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Component Counter & Training Studio</title>
<script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.min.js"></script>
<style>
  :root {
    --bg: #0f131a;
    --card: #171d27;
    --border: #283244;
    --accent: #2ecc71;
    --accent-2: #38bdf8;
    --text: #eef2f7;
    --muted: #93a1b5;
    --warn: #f59e0b;
    --danger: #ef4444;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.45;
  }
  header {
    padding: 16px 28px;
    border-bottom: 1px solid var(--border);
    display: flex;
    justify-content: space-between;
    align-items: center;
    background: #121720;
  }
  header h1 { margin: 0; font-size: 1.15rem; font-weight: 600; }
  .pill {
    font-size: 0.82rem;
    padding: 5px 12px;
    border-radius: 999px;
    border: 1px solid var(--border);
    background: var(--card);
    color: var(--muted);
  }
  .pill.ready { border-color: #1f6f43; color: var(--accent); }
  .pill.missing { border-color: #7c5112; color: var(--warn); }
  main {
    max-width: 1320px;
    margin: 22px auto;
    padding: 0 22px 40px;
    display: grid;
    grid-template-columns: 360px 1fr;
    gap: 22px;
  }
  @media (max-width: 960px) { main { grid-template-columns: 1fr; } }
  .card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 18px;
  }
  .card h2 { margin: 0 0 12px; font-size: 0.98rem; color: var(--text); }
  .tabs { display: flex; gap: 8px; margin-bottom: 14px; }
  .tab-btn {
    flex: 1;
    padding: 8px 10px;
    border-radius: 8px;
    border: 1px solid var(--border);
    background: #121720;
    color: var(--muted);
    cursor: pointer;
    font-weight: 600;
    font-size: 0.85rem;
    margin-top: 0;
  }
  .tab-btn.active { background: var(--accent-2); color: #07131a; border-color: var(--accent-2); }
  .dropzone {
    border: 2px dashed var(--border);
    border-radius: 10px;
    padding: 22px 14px;
    text-align: center;
    cursor: pointer;
    transition: border-color 0.2s, background 0.2s;
    color: var(--muted);
    margin-bottom: 12px;
  }
  .dropzone:hover, .dropzone.dragover {
    border-color: var(--accent-2);
    background: rgba(56, 189, 248, 0.06);
    color: var(--text);
  }
  .control { margin-bottom: 12px; }
  .control label {
    display: flex;
    justify-content: space-between;
    font-size: 0.84rem;
    color: var(--muted);
    margin-bottom: 4px;
  }
  .control input[type="range"], select { width: 100%; accent-color: var(--accent); }
  select {
    background: #121720;
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 10px;
    font-size: 0.88rem;
  }
  .check-row {
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 0.86rem;
    margin-bottom: 8px;
  }
  button {
    width: 100%;
    padding: 10px 14px;
    border-radius: 8px;
    border: none;
    font-weight: 600;
    cursor: pointer;
    font-size: 0.9rem;
    margin-top: 8px;
  }
  .btn-primary { background: var(--accent); color: #0a140e; }
  .btn-primary:disabled { opacity: 0.45; cursor: not-allowed; }
  .btn-danger { background: var(--danger); color: #fff; }
  .btn-info { background: var(--accent-2); color: #07131a; }
  .btn-secondary {
    background: transparent;
    color: var(--text);
    border: 1px solid var(--border);
  }
  .row-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(130px, 1fr));
    gap: 12px;
    margin-bottom: 14px;
  }
  .kpi {
    background: #121720;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 14px;
  }
  .kpi .label { font-size: 0.76rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
  .kpi .val { font-size: 1.6rem; font-weight: 700; margin-top: 2px; color: var(--accent); }
  .preview-wrap {
    background: #0b0e14;
    border: 1px solid var(--border);
    border-radius: 10px;
    min-height: 440px;
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: hidden;
    position: relative;
  }
  .preview-wrap img, .preview-wrap video { max-width: 100%; max-height: 72vh; display: block; }
  .overlay-stage {
    position: relative;
    display: inline-block;
    max-width: 100%;
    line-height: 0;
  }
  .overlay-stage canvas {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    pointer-events: none;
  }
  .meta-line { font-size: 0.82rem; color: var(--muted); margin-top: 10px; }
  hr.sep { border: none; border-top: 1px solid var(--border); margin: 18px 0; }
</style>
</head>
<body>
<header>
  <h1>Component Counter &amp; Training Studio</h1>
  <div id="statusPill" class="pill">Checking model...</div>
</header>

<main>
  <section class="card">
    <div class="tabs">
      <button id="tabCam" class="tab-btn active">Live Camera</button>
      <button id="tabPhoto" class="tab-btn">Upload Photo</button>
    </div>

    <div id="camPanel">
      <h2>1. Live Camera Feed (Browser / USB)</h2>
      <div class="control">
        <label><span>Camera Source</span></label>
        <select id="camSelect">
          <option value="local" selected>Auto-detect Browser / USB Camera</option>
        </select>
      </div>
      <div class="row-2">
        <button id="startCamBtn" class="btn-primary">Start Camera</button>
        <button id="stopCamBtn" class="btn-danger" disabled>Stop</button>
      </div>
      <button id="scanBatchBtn" class="btn-primary" style="background:#f59e0b;color:#140e04;" disabled>
        Scan Dense Batch (200-300 parts)
      </button>
      <button id="captureTrainBtn" class="btn-info" disabled>
        Capture Frame to Training Folder
      </button>
    </div>

    <div id="photoPanel" style="display:none;">
      <h2>1. Photo Upload &amp; Count</h2>
      <div id="dropzone" class="dropzone">
        Drop photo of components here<br/><small>or click to browse (JPG / PNG)</small>
        <input id="fileInput" type="file" accept="image/*" style="display:none" />
      </div>
      <button id="runBtn" class="btn-primary" disabled>Count Components</button>
      <button id="csvBtn" class="btn-secondary" disabled>Download CSV Summary</button>
    </div>

    <hr class="sep" />
    <h2>Detection Settings</h2>
    <div class="control">
      <label><span>Confidence Threshold</span><span id="confVal">0.25</span></label>
      <input id="conf" type="range" min="0.05" max="0.95" step="0.05" value="0.25" />
    </div>
    <div class="control">
      <label><span>NMS IoU Threshold</span><span id="iouVal">0.45</span></label>
      <input id="iou" type="range" min="0.10" max="0.90" step="0.05" value="0.45" />
    </div>
    <div class="control">
      <label><span>SAHI Tile Size (px)</span><span id="tileVal">640</span></label>
      <input id="tileSize" type="range" min="320" max="1280" step="64" value="640" />
    </div>
    <label class="check-row">
      <input id="useTiling" type="checkbox" checked /> Enable SAHI Tiling (for 100-300 tiny parts)
    </label>
    <label class="check-row">
      <input id="showNumbers" type="checkbox" checked /> Show #1, #2 part numbers
    </label>

    <hr class="sep" />
    <h2>2. Training Dataset (For Colab)</h2>
    <div style="font-size:0.83rem;color:var(--muted);margin-bottom:10px;">
      Saved in <code>data/raw_images/</code>: <strong id="trainImgCount" style="color:var(--text);">0</strong> image(s)
    </div>
    <div id="trainDropzone" class="dropzone" style="padding:16px 12px;margin-bottom:8px;">
      Drop multiple training photos here<br/><small>or click to select files (JPG / PNG)</small>
      <input id="trainFileInput" type="file" accept="image/*" multiple style="display:none" />
    </div>
    <div class="row-2">
      <button id="pkgZipBtn" class="btn-secondary" style="border-color:var(--accent-2);color:var(--accent-2);">
        Zip Dataset
      </button>
      <button id="dlZipBtn" class="btn-secondary">
        Download .zip
      </button>
    </div>
    <div id="trainStatus" class="meta-line"></div>
  </section>

  <section class="card">
    <h2>Live Feed / Detection View</h2>
    <div class="kpi-grid">
      <div class="kpi"><div class="label">Total Parts</div><div class="val" id="totalCount">—</div></div>
      <div class="kpi"><div class="label">Inference Speed</div><div class="val" id="infTime" style="color:var(--accent-2)">—</div></div>
      <div class="kpi"><div class="label">Mode / Tiles</div><div class="val" id="tileCount" style="color:#eef2f7">—</div></div>
    </div>
    <div id="classGrid" class="kpi-grid"></div>
    <div class="preview-wrap" id="previewWrap">
      <span style="color:var(--muted)">Click "Start Camera" or switch to "Upload Photo".</span>
    </div>
    <div class="meta-line" id="metaLine"></div>
  </section>
</main>

<script>
let selectedBase64 = null;
let selectedName = "image.jpg";
let lastResult = null;
let modelLoaded = false;
let camTimer = null;

async function checkStatus() {
  const res = await fetch("/api/status");
  const data = await res.json();
  const pill = document.getElementById("statusPill");
  modelLoaded = data.model_loaded;
  if (data.model_loaded) {
    pill.textContent = `Ready • ${data.backend} • ${data.classes.length} class(es)`;
    pill.className = "pill ready";
  } else {
    pill.textContent = "Model Not Found (models/best.onnx)";
    pill.className = "pill missing";
  }
  updateRunState();
}

function updateRunState() {
  document.getElementById("runBtn").disabled = !(modelLoaded && selectedBase64);
}

// Tabs
document.getElementById("tabCam").addEventListener("click", () => {
  document.getElementById("tabCam").classList.add("active");
  document.getElementById("tabPhoto").classList.remove("active");
  document.getElementById("camPanel").style.display = "block";
  document.getElementById("photoPanel").style.display = "none";
});
document.getElementById("tabPhoto").addEventListener("click", () => {
  document.getElementById("tabPhoto").classList.add("active");
  document.getElementById("tabCam").classList.remove("active");
  document.getElementById("photoPanel").style.display = "block";
  document.getElementById("camPanel").style.display = "none";
});

// Sliders + live camera setting sync
for (const [id, out] of [["conf","confVal"], ["iou","iouVal"], ["tileSize","tileVal"]]) {
  const el = document.getElementById(id);
  el.addEventListener("input", () => {
    document.getElementById(out).textContent = el.value;
    syncCameraSettings();
  });
}
document.getElementById("useTiling").addEventListener("change", syncCameraSettings);
document.getElementById("showNumbers").addEventListener("change", syncCameraSettings);

async function syncCameraSettings() {
  await fetch("/api/camera/settings", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      conf: parseFloat(document.getElementById("conf").value),
      iou: parseFloat(document.getElementById("iou").value),
      use_tiling: document.getElementById("useTiling").checked,
      show_numbers: document.getElementById("showNumbers").checked,
    }),
  });
}

// Client-side ONNX Runtime Web inference (runs directly on YOUR laptop CPU/GPU at 5-15+ Hz
// instead of Render's 0.1 CPU free tier @ 0.2 Hz — 0 ms network latency!)
let browserStream = null;
let browserLoopActive = false;
let liveVideoEl = null;
let overlayCanvas = null;
let hiddenCanvas = document.createElement("canvas");
let inferCanvas = document.createElement("canvas");
const INPUT_SIZE = 640;
let ortSession = null;

// Browser-side UniqueComponentTracker (same logic as local/detector.py)
const tracker = {
  matchDist: 65,
  minHits: 2,
  maxMissed: 45,
  nextId: 1,
  tracks: new Map(),
  uniqueTotal: 0,
  reset() {
    this.nextId = 1;
    this.tracks.clear();
    this.uniqueTotal = 0;
  },
  update(dets) {
    const centers = dets.map(d => [(d.x1 + d.x2) * 0.5, (d.y1 + d.y2) * 0.5]);
    const tids = [...this.tracks.keys()];
    const usedT = new Set();
    const usedD = new Set();
    const pairs = [];
    for (let di = 0; di < centers.length; di++) {
      for (const tid of tids) {
        const tr = this.tracks.get(tid);
        const dist = Math.hypot(centers[di][0] - tr.cx, centers[di][1] - tr.cy);
        if (dist <= this.matchDist) pairs.push([dist, di, tid]);
      }
    }
    pairs.sort((a, b) => a[0] - b[0]);
    for (const [, di, tid] of pairs) {
      if (usedD.has(di) || usedT.has(tid)) continue;
      usedD.add(di);
      usedT.add(tid);
      const tr = this.tracks.get(tid);
      tr.cx = centers[di][0];
      tr.cy = centers[di][1];
      tr.hits++;
      tr.missed = 0;
      if (!tr.counted && tr.hits >= this.minHits) {
        tr.counted = true;
        this.uniqueTotal++;
      }
      dets[di].track_id = tid;
    }
    for (let di = 0; di < centers.length; di++) {
      if (usedD.has(di)) continue;
      const tid = this.nextId++;
      this.tracks.set(tid, { cx: centers[di][0], cy: centers[di][1], hits: 1, missed: 0, counted: false });
      dets[di].track_id = tid;
    }
    for (const tid of tids) {
      if (!usedT.has(tid)) {
        const tr = this.tracks.get(tid);
        tr.missed++;
        if (tr.missed > this.maxMissed) this.tracks.delete(tid);
      }
    }
    return dets;
  },
};

function nmsBoxes(dets, iouThresh, iosThresh = 0.70) {
  dets.sort((a, b) => b.conf - a.conf);
  const keep = [];
  for (const d of dets) {
    let suppress = false;
    const a1 = (d.x2 - d.x1) * (d.y2 - d.y1);
    for (const k of keep) {
      const ix1 = Math.max(d.x1, k.x1);
      const iy1 = Math.max(d.y1, k.y1);
      const ix2 = Math.min(d.x2, k.x2);
      const iy2 = Math.min(d.y2, k.y2);
      const inter = Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1);
      if (inter <= 0) continue;
      const a2 = (k.x2 - k.x1) * (k.y2 - k.y1);
      const iou = inter / Math.max(1e-6, a1 + a2 - inter);
      const ios = inter / Math.max(1e-6, Math.min(a1, a2));
      if (iou > iouThresh || ios > iosThresh) { suppress = true; break; }
    }
    if (!suppress) keep.push(d);
  }
  return keep;
}

async function ensureOrtSession() {
  if (ortSession) return ortSession;
  if (typeof ort === "undefined") {
    throw new Error("ONNX Runtime Web failed to load from CDN.");
  }
  ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
  const statusEl = document.getElementById("metaLine");
  statusEl.textContent = "Loading best_int8.onnx (3 MB) into browser engine...";
  try {
    ortSession = await ort.InferenceSession.create("/models/best_int8.onnx", {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
    statusEl.textContent = "In-browser AI ready (best_int8.onnx • 0 ms network latency)";
  } catch (e) {
    statusEl.textContent = "Falling back to best.onnx (10 MB)...";
    ortSession = await ort.InferenceSession.create("/models/best.onnx", {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
    statusEl.textContent = "In-browser AI ready (best.onnx • 0 ms network latency)";
  }
  return ortSession;
}

async function runSingleCropInference(sourceEl, sx, sy, sw, sh, confThresh) {
  inferCanvas.width = INPUT_SIZE;
  inferCanvas.height = INPUT_SIZE;
  const ctx = inferCanvas.getContext("2d", { willReadFrequently: true });
  ctx.fillStyle = "rgb(114,114,114)";
  ctx.fillRect(0, 0, INPUT_SIZE, INPUT_SIZE);
  const scale = Math.min(INPUT_SIZE / sw, INPUT_SIZE / sh);
  const nw = Math.round(sw * scale);
  const nh = Math.round(sh * scale);
  const padX = Math.floor((INPUT_SIZE - nw) / 2);
  const padY = Math.floor((INPUT_SIZE - nh) / 2);
  ctx.drawImage(sourceEl, sx, sy, sw, sh, padX, padY, nw, nh);

  const imgData = ctx.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE).data;
  const area = INPUT_SIZE * INPUT_SIZE;
  const floatData = new Float32Array(3 * area);
  for (let i = 0; i < area; i++) {
    const p = i * 4;
    floatData[i] = imgData[p] / 255.0;
    floatData[area + i] = imgData[p + 1] / 255.0;
    floatData[2 * area + i] = imgData[p + 2] / 255.0;
  }

  const inputName = ortSession.inputNames[0];
  const tensor = new ort.Tensor("float32", floatData, [1, 3, INPUT_SIZE, INPUT_SIZE]);
  const outMap = await ortSession.run({ [inputName]: tensor });
  const out = outMap[ortSession.outputNames[0]];
  const data = out.data;
  const dims = out.dims; // [1, 4+C, N]
  const numCols = dims[2];
  const numClasses = dims[1] - 4;
  const maxW = sw * 0.35;
  const maxH = sh * 0.35;

  const dets = [];
  for (let i = 0; i < numCols; i++) {
    let bestScore = 0;
    for (let c = 0; c < numClasses; c++) {
      const s = data[(4 + c) * numCols + i];
      if (s > bestScore) bestScore = s;
    }
    if (bestScore < confThresh) continue;
    const cx = (data[i] - padX) / scale;
    const cy = (data[numCols + i] - padY) / scale;
    const bw = data[2 * numCols + i] / scale;
    const bh = data[3 * numCols + i] / scale;
    if (bw > maxW || bh > maxH || bw < 2 || bh < 2) continue;
    dets.push({
      x1: Math.max(0, cx - bw / 2) + sx,
      y1: Math.max(0, cy - bh / 2) + sy,
      x2: Math.min(sw, cx + bw / 2) + sx,
      y2: Math.min(sh, cy + bh / 2) + sy,
      conf: bestScore,
    });
  }
  return dets;
}

function generateTiles(width, height, tileSize, overlap = 0.25) {
  if (width <= tileSize && height <= tileSize) return [[0, 0, width, height]];
  const stride = Math.max(1, Math.round(tileSize * (1 - overlap)));
  const xs = [];
  const ys = [];
  for (let x = 0; x <= Math.max(0, width - tileSize); x += stride) xs.push(x);
  for (let y = 0; y <= Math.max(0, height - tileSize); y += stride) ys.push(y);
  if (!xs.length || xs[xs.length - 1] + tileSize < width) xs.push(Math.max(0, width - tileSize));
  if (!ys.length || ys[ys.length - 1] + tileSize < height) ys.push(Math.max(0, height - tileSize));
  const tiles = [];
  for (const y0 of [...new Set(ys)]) {
    for (const x0 of [...new Set(xs)]) {
      tiles.push([x0, y0, Math.min(width - x0, tileSize), Math.min(height - y0, tileSize)]);
    }
  }
  return tiles;
}

async function runBrowserInference(videoEl, confThresh, iouThresh, forceTiling = null) {
  const vw = videoEl.videoWidth;
  const vh = videoEl.videoHeight;
  if (!vw || !vh) return { dets: [], tiles: 0 };

  const useTiling = forceTiling !== null ? forceTiling : document.getElementById("useTiling").checked;
  const tileSize = parseInt(document.getElementById("tileSize").value, 10) || 640;

  let allDets = [];
  let tilesCount = 0;
  if (useTiling && (vw > tileSize || vh > tileSize)) {
    const tiles = generateTiles(vw, vh, tileSize, 0.25);
    for (const [sx, sy, sw, sh] of tiles) {
      const part = await runSingleCropInference(videoEl, sx, sy, sw, sh, confThresh);
      allDets = allDets.concat(part);
      tilesCount++;
    }
  } else {
    allDets = await runSingleCropInference(videoEl, 0, 0, vw, vh, confThresh);
    tilesCount = 1;
  }
  return { dets: nmsBoxes(allDets, iouThresh, 0.70), tiles: tilesCount };
}

function drawOverlay(dets, vw, vh) {
  if (!overlayCanvas) return;
  if (overlayCanvas.width !== vw || overlayCanvas.height !== vh) {
    overlayCanvas.width = vw;
    overlayCanvas.height = vh;
  }
  const octx = overlayCanvas.getContext("2d");
  octx.clearRect(0, 0, vw, vh);
  const showNums = document.getElementById("showNumbers").checked;
  octx.lineWidth = Math.max(2, Math.round(vw / 420));
  const fs = Math.max(13, Math.round(vw / 62));
  octx.font = `bold ${fs}px Segoe UI, sans-serif`;
  for (let i = 0; i < dets.length; i++) {
    const d = dets[i];
    octx.strokeStyle = "#2ecc71";
    octx.strokeRect(d.x1, d.y1, d.x2 - d.x1, d.y2 - d.y1);
    if (showNums) {
      const label = `#${d.track_id || i + 1}`;
      const tw = octx.measureText(label).width + 8;
      const ly = Math.max(fs + 6, d.y1);
      octx.fillStyle = "#2ecc71";
      octx.fillRect(d.x1, ly - fs - 4, tw, fs + 4);
      octx.fillStyle = "#0a140e";
      octx.fillText(label, d.x1 + 4, ly - 3);
    }
  }
}

async function populateCameras() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return;
  try {
    const devs = await navigator.mediaDevices.enumerateDevices();
    const cams = devs.filter(d => d.kind === "videoinput");
    if (!cams.length) return;
    const sel = document.getElementById("camSelect");
    const prev = sel.value;
    sel.innerHTML = "";
    cams.forEach((c, idx) => {
      const opt = document.createElement("option");
      opt.value = c.deviceId;
      opt.textContent = c.label || `Camera ${idx}`;
      sel.appendChild(opt);
    });
    if (prev && [...sel.options].some(o => o.value === prev)) sel.value = prev;
  } catch (e) {}
}

document.getElementById("startCamBtn").addEventListener("click", async () => {
  const startBtn = document.getElementById("startCamBtn");
  startBtn.disabled = true;
  startBtn.textContent = "Loading...";
  document.getElementById("previewWrap").innerHTML = `<span style="color:var(--muted)">Loading camera & in-browser AI model...</span>`;
  try {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error("Browser camera API unavailable. Open via HTTPS (Render) or http://127.0.0.1.");
    }
    const selVal = document.getElementById("camSelect").value;
    const videoConstraint = (selVal && selVal !== "local")
      ? { deviceId: { exact: selVal }, width: { ideal: 1280 }, height: { ideal: 720 } }
      : { width: { ideal: 1280 }, height: { ideal: 720 } };

    const [stream] = await Promise.all([
      navigator.mediaDevices.getUserMedia({ video: videoConstraint, audio: false }),
      ensureOrtSession(),
    ]);
    browserStream = stream;
    await populateCameras();

    document.getElementById("previewWrap").innerHTML = `
      <div class="overlay-stage">
        <video id="liveVideoEl" autoplay playsinline muted></video>
        <canvas id="overlayCanvas"></canvas>
      </div>`;
    liveVideoEl = document.getElementById("liveVideoEl");
    overlayCanvas = document.getElementById("overlayCanvas");
    liveVideoEl.srcObject = browserStream;
    await liveVideoEl.play();

    document.getElementById("stopCamBtn").disabled = false;
    document.getElementById("scanBatchBtn").disabled = false;
    document.getElementById("captureTrainBtn").disabled = false;

    browserLoopActive = true;
    const loop = async () => {
      while (browserLoopActive && browserStream && liveVideoEl) {
        if (liveVideoEl.readyState >= 2) {
          const t0 = performance.now();
          const conf = parseFloat(document.getElementById("conf").value);
          const iou = parseFloat(document.getElementById("iou").value);
          const out = await runBrowserInference(liveVideoEl, conf, iou);
          drawOverlay(out.dets, liveVideoEl.videoWidth, liveVideoEl.videoHeight);
          const hz = (1000 / Math.max(1, performance.now() - t0)).toFixed(1);
          document.getElementById("totalCount").textContent = out.dets.length;
          document.getElementById("infTime").textContent = `${hz} Hz`;
          document.getElementById("tileCount").textContent = `${out.tiles} tile(s)`;
        }
        await new Promise(r => setTimeout(r, 0));
      }
    };
    loop();
  } catch (err) {
    startBtn.disabled = false;
    document.getElementById("previewWrap").innerHTML = `<span style="color:var(--danger)">${err.message}</span>`;
  } finally {
    startBtn.textContent = "Start Camera";
  }
});

document.getElementById("stopCamBtn").addEventListener("click", async () => {
  browserLoopActive = false;
  if (browserStream) {
    browserStream.getTracks().forEach(t => t.stop());
    browserStream = null;
  }
  liveVideoEl = null;
  overlayCanvas = null;
  document.getElementById("startCamBtn").disabled = false;
  document.getElementById("stopCamBtn").disabled = true;
  document.getElementById("scanBatchBtn").disabled = true;
  document.getElementById("captureTrainBtn").disabled = true;
  document.getElementById("previewWrap").innerHTML = `<span style="color:var(--muted)">Camera stopped.</span>`;
});

document.getElementById("scanBatchBtn").addEventListener("click", async () => {
  if (!browserStream || !liveVideoEl || liveVideoEl.readyState < 2) return;
  const btn = document.getElementById("scanBatchBtn");
  btn.disabled = true;
  btn.textContent = "Scanning frame...";
  try {
    const conf = parseFloat(document.getElementById("conf").value);
    const iou = parseFloat(document.getElementById("iou").value);
    const t0 = performance.now();
    const out = await runBrowserInference(liveVideoEl, conf, iou, true);
    drawOverlay(out.dets, liveVideoEl.videoWidth, liveVideoEl.videoHeight);
    const ms = Math.round(performance.now() - t0);
    document.getElementById("totalCount").textContent = out.dets.length;
    document.getElementById("infTime").textContent = `${ms} ms`;
    document.getElementById("tileCount").textContent = `${out.tiles} tile(s)`;
    document.getElementById("metaLine").textContent = `Dense Batch Scan: ${out.dets.length} parts across ${out.tiles} overlapping tiles in ${ms} ms`;
  } finally {
    btn.textContent = "Scan Dense Batch (200-300 parts)";
    btn.disabled = false;
  }
});

document.getElementById("captureTrainBtn").addEventListener("click", async () => {
  const statusEl = document.getElementById("trainStatus");
  if (!browserStream || !liveVideoEl || liveVideoEl.readyState < 2) {
    statusEl.textContent = "Start the camera first.";
    return;
  }
  hiddenCanvas.width = liveVideoEl.videoWidth;
  hiddenCanvas.height = liveVideoEl.videoHeight;
  hiddenCanvas.getContext("2d").drawImage(liveVideoEl, 0, 0);
  const b64 = hiddenCanvas.toDataURL("image/jpeg", 0.92).split(",")[1];
  const res = await fetch("/api/training/upload", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ files: [{ name: `cam_${Date.now()}.jpg`, base64: b64 }] }),
  });
  const data = await res.json();
  statusEl.textContent = `Captured frame! Total training photos: ${data.total}`;
  refreshTrainStatus();
});

// Photo upload counting
const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("fileInput");
dropzone.addEventListener("click", () => fileInput.click());
dropzone.addEventListener("dragover", e => { e.preventDefault(); dropzone.classList.add("dragover"); });
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
dropzone.addEventListener("drop", e => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  if (e.dataTransfer.files.length) loadFile(e.dataTransfer.files[0]);
});
fileInput.addEventListener("change", () => { if (fileInput.files.length) loadFile(fileInput.files[0]); });

function loadFile(file) {
  selectedName = file.name;
  const reader = new FileReader();
  reader.onload = () => {
    selectedBase64 = reader.result.split(",")[1];
    document.getElementById("previewWrap").innerHTML = `<img src="${reader.result}" alt="Preview" />`;
    dropzone.innerHTML = `<strong>${file.name}</strong><br/><small>Click or drop to replace</small>`;
    updateRunState();
  };
  reader.readAsDataURL(file);
}

document.getElementById("runBtn").addEventListener("click", async () => {
  const btn = document.getElementById("runBtn");
  btn.disabled = true;
  btn.textContent = "Scanning on CPU...";
  try {
    const payload = {
      image_base64: selectedBase64,
      conf: parseFloat(document.getElementById("conf").value),
      iou: parseFloat(document.getElementById("iou").value),
      tile_size: parseInt(document.getElementById("tileSize").value, 10),
      use_tiling: document.getElementById("useTiling").checked,
      show_numbers: document.getElementById("showNumbers").checked,
    };
    const res = await fetch("/api/detect", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Inference failed");
    lastResult = data;
    document.getElementById("totalCount").textContent = data.total_count;
    document.getElementById("infTime").textContent = `${data.inference_ms} ms`;
    document.getElementById("tileCount").textContent = `${data.tiles_processed} tiles`;
    document.getElementById("previewWrap").innerHTML = `<img src="data:image/jpeg;base64,${data.annotated_base64}" alt="Result" />`;
    document.getElementById("metaLine").textContent =
      `Backend: ${data.backend} | Resolution: ${data.image_size.width}x${data.image_size.height}`;
    const classGrid = document.getElementById("classGrid");
    classGrid.innerHTML = "";
    for (const [cname, cnt] of Object.entries(data.counts_by_class)) {
      classGrid.innerHTML += `<div class="kpi"><div class="label">${cname}</div><div class="val" style="font-size:1.3rem">${cnt}</div></div>`;
    }
    document.getElementById("csvBtn").disabled = false;
  } catch (err) {
    alert(err.message);
  } finally {
    btn.textContent = "Count Components";
    updateRunState();
  }
});

document.getElementById("csvBtn").addEventListener("click", () => {
  if (!lastResult) return;
  const rows = [["part_number", "class_name", "confidence", "x1", "y1", "x2", "y2"]];
  lastResult.detections.forEach((d, idx) => {
    rows.push([idx + 1, d.class_name, d.confidence.toFixed(4), d.x1.toFixed(1), d.y1.toFixed(1), d.x2.toFixed(1), d.y2.toFixed(1)]);
  });
  const blob = new Blob([rows.map(r => r.join(",")).join("\\n")], { type: "text/csv" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `counts_${selectedName.replace(/\\.[^.]+$/, "")}.csv`;
  a.click();
});

// Training dataset upload & Colab zip
async function refreshTrainStatus() {
  const res = await fetch("/api/training/status");
  const data = await res.json();
  document.getElementById("trainImgCount").textContent = data.image_count;
}

const trainDrop = document.getElementById("trainDropzone");
const trainInput = document.getElementById("trainFileInput");
trainDrop.addEventListener("click", () => trainInput.click());
trainDrop.addEventListener("dragover", e => { e.preventDefault(); trainDrop.classList.add("dragover"); });
trainDrop.addEventListener("dragleave", () => trainDrop.classList.remove("dragover"));
trainDrop.addEventListener("drop", e => {
  e.preventDefault();
  trainDrop.classList.remove("dragover");
  if (e.dataTransfer.files.length) uploadTrainingFiles(e.dataTransfer.files);
});
trainInput.addEventListener("change", () => {
  if (trainInput.files.length) uploadTrainingFiles(trainInput.files);
});

async function uploadTrainingFiles(fileList) {
  const statusEl = document.getElementById("trainStatus");
  statusEl.textContent = `Uploading ${fileList.length} image(s)...`;
  const filesPayload = [];
  for (const file of fileList) {
    const b64 = await new Promise((resolve) => {
      const r = new FileReader();
      r.onload = () => resolve(r.result.split(",")[1]);
      r.readAsDataURL(file);
    });
    filesPayload.push({ name: file.name, base64: b64 });
  }
  const res = await fetch("/api/training/upload", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ files: filesPayload }),
  });
  const data = await res.json();
  statusEl.textContent = `Added ${data.saved} image(s). Total in data/raw_images/: ${data.total}`;
  refreshTrainStatus();
}

document.getElementById("pkgZipBtn").addEventListener("click", async () => {
  const statusEl = document.getElementById("trainStatus");
  statusEl.textContent = "Packaging data/raw_images.zip...";
  const res = await fetch("/api/training/package", { method: "POST" });
  const data = await res.json();
  if (!res.ok) { statusEl.textContent = data.error || "Packaging failed."; return; }
  statusEl.innerHTML = `Packaged <strong>${data.count}</strong> images (${data.size_mb} MB) -> <code>data/raw_images.zip</code>`;
});

document.getElementById("dlZipBtn").addEventListener("click", () => {
  window.location.href = "/api/training/download";
});

checkStatus();
refreshTrainStatus();
</script>
</body>
</html>
"""


def make_handler(detector: Optional[TinyPartDetector], cam_mgr: LiveCameraManager):
    web_trackers: Dict[str, UniqueComponentTracker] = {}
    web_trackers_lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, payload: dict, status: int = 200):
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                raw = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            elif path in ("/models/best_int8.onnx", "/models/best.onnx"):
                model_file = ROOT / path.lstrip("/")
                if not model_file.exists():
                    self.send_error(404, "Model file not found")
                    return
                raw = model_file.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Cache-Control", "public, max-age=86400")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            elif path == "/healthz":
                self._send_json({"ok": True, "model_loaded": detector is not None})
            elif path == "/api/status":
                self._send_json({
                    "model_loaded": detector is not None,
                    "backend": detector.backend_name if detector else None,
                    "classes": detector.class_names if detector else [],
                })
            elif path == "/api/camera/status":
                self._send_json(cam_mgr.status())
            elif path == "/api/camera/stream":
                self.send_response(200)
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
                self.send_header("Pragma", "no-cache")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while cam_mgr.status()["running"]:
                        jpg = cam_mgr.get_annotated_jpeg()
                        if jpg is not None:
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n")
                            self.wfile.write(jpg)
                            self.wfile.write(b"\r\n")
                        time.sleep(0.033)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass
            elif path == "/api/training/status":
                RAW_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
                imgs = [p for p in RAW_IMAGES_DIR.rglob("*") if p.suffix.lower() in IMAGE_EXTS]
                self._send_json({
                    "image_count": len(imgs),
                    "zip_exists": RAW_ZIP_PATH.exists(),
                })
            elif path == "/api/training/download":
                RAW_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
                imgs = sorted([p for p in RAW_IMAGES_DIR.rglob("*") if p.suffix.lower() in IMAGE_EXTS])
                if not imgs:
                    self.send_error(404, "No images in data/raw_images/")
                    return
                with zipfile.ZipFile(RAW_ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as zf:
                    for p in imgs:
                        zf.write(p, arcname=p.name)
                data = RAW_ZIP_PATH.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "application/zip")
                self.send_header("Content-Disposition", 'attachment; filename="raw_images.zip"')
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            else:
                self.send_error(404)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}

            if self.path == "/api/camera/start":
                try:
                    st = cam_mgr.start(camera_index=int(body.get("camera_index", 1)))
                    self._send_json(st)
                except Exception as e:
                    self._send_json({"error": str(e)}, 400)
                return

            if self.path == "/api/camera/stop":
                self._send_json(cam_mgr.stop())
                return

            if self.path == "/api/camera/settings":
                cam_mgr.update_settings(
                    conf=body.get("conf"),
                    iou=body.get("iou"),
                    use_tiling=body.get("use_tiling"),
                    show_numbers=body.get("show_numbers"),
                )
                self._send_json({"ok": True})
                return

            if self.path == "/api/camera/scan_batch":
                if detector is None:
                    self._send_json({"error": "No ONNX model loaded."}, 400)
                    return
                frame = cam_mgr.capture_raw_frame()
                if frame is None:
                    self._send_json({"error": "No live camera frame available."}, 400)
                    return
                res = detector.detect(
                    frame,
                    conf_threshold=float(body.get("conf", 0.35)),
                    iou_threshold=float(body.get("iou", 0.45)),
                    use_tiling=True,
                    tile_size=int(body.get("tile_size", 640)),
                    tile_overlap=0.25,
                )
                with cam_mgr._lock:
                    cam_mgr._latest_result = res
                    cam_mgr._stable_count = res["total_count"]
                self._send_json(res)
                return

            if self.path == "/api/camera/reset_count":
                sid = str(body.get("session_id", ""))
                if sid:
                    with web_trackers_lock:
                        if sid in web_trackers:
                            web_trackers[sid].reset()
                self._send_json(cam_mgr.reset_counter())
                return

            if self.path == "/api/detect_frame":
                if detector is None:
                    self._send_json({"error": "No ONNX model loaded."}, 400)
                    return
                img_bytes = base64.b64decode(body["image_base64"])
                arr = np.frombuffer(img_bytes, dtype=np.uint8)
                bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if bgr is None:
                    self._send_json({"error": "Failed to decode frame."}, 400)
                    return
                res = detector.detect(
                    bgr,
                    conf_threshold=float(body.get("conf", 0.35)),
                    iou_threshold=float(body.get("iou", 0.45)),
                    use_tiling=bool(body.get("use_tiling", False)),
                    tile_size=int(body.get("tile_size", 640)),
                    tile_overlap=0.20,
                    include_full_image=False,
                )
                sid = str(body.get("session_id", "default"))
                with web_trackers_lock:
                    tr = web_trackers.setdefault(sid, UniqueComponentTracker(match_distance=65.0, min_hits=2, max_missed=45))
                    res["detections"] = tr.update(res["detections"])
                    res["unique_total"] = tr.total_unique_count
                annotated = annotate_image(
                    bgr,
                    res,
                    show_labels=True,
                    show_numbers=bool(body.get("show_numbers", True)),
                )
                ok, enc = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                if not ok:
                    self._send_json({"error": "Failed to encode frame."}, 500)
                    return
                res["annotated_base64"] = base64.b64encode(enc.tobytes()).decode("ascii")
                self._send_json(res)
                return

            if self.path == "/api/camera/capture":
                frame = cam_mgr.capture_raw_frame()
                if frame is None:
                    self._send_json({"error": "No live frame available yet."}, 400)
                    return
                RAW_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
                fname = f"cam_{int(time.time() * 1000)}.jpg"
                cv2.imwrite(str(RAW_IMAGES_DIR / fname), frame)
                total = len([p for p in RAW_IMAGES_DIR.rglob("*") if p.suffix.lower() in IMAGE_EXTS])
                self._send_json({"filename": fname, "total": total})
                return

            if self.path == "/api/training/upload":
                RAW_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
                saved = 0
                for item in body.get("files", []):
                    fname = Path(item["name"]).name
                    raw_bytes = base64.b64decode(item["base64"])
                    (RAW_IMAGES_DIR / fname).write_bytes(raw_bytes)
                    saved += 1
                total = len([p for p in RAW_IMAGES_DIR.rglob("*") if p.suffix.lower() in IMAGE_EXTS])
                self._send_json({"saved": saved, "total": total})
                return

            if self.path == "/api/training/package":
                RAW_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
                imgs = sorted([p for p in RAW_IMAGES_DIR.rglob("*") if p.suffix.lower() in IMAGE_EXTS])
                if not imgs:
                    self._send_json({"error": "No images in data/raw_images/ yet."}, 400)
                    return
                with zipfile.ZipFile(RAW_ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as zf:
                    for p in imgs:
                        zf.write(p, arcname=p.name)
                size_mb = round(RAW_ZIP_PATH.stat().st_size / (1024 * 1024), 2)
                self._send_json({"count": len(imgs), "size_mb": size_mb, "zip_path": str(RAW_ZIP_PATH)})
                return

            if self.path != "/api/detect":
                self.send_error(404)
                return
            if detector is None:
                self._send_json({"error": "No ONNX model loaded. Place best.onnx in models/."}, 400)
                return

            img_bytes = base64.b64decode(body["image_base64"])
            arr = np.frombuffer(img_bytes, dtype=np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if bgr is None:
                self._send_json({"error": "Failed to decode uploaded image."}, 400)
                return

            result = detector.detect(
                bgr,
                conf_threshold=float(body.get("conf", 0.35)),
                iou_threshold=float(body.get("iou", 0.45)),
                use_tiling=bool(body.get("use_tiling", False)),
                tile_size=int(body.get("tile_size", 640)),
                tile_overlap=0.25,
            )
            annotated = annotate_image(
                bgr,
                result,
                show_labels=True,
                show_numbers=bool(body.get("show_numbers", True)),
            )
            ok, enc = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            if not ok:
                self._send_json({"error": "Failed to encode result image."}, 500)
                return

            result["annotated_base64"] = base64.b64encode(enc.tobytes()).decode("ascii")
            self._send_json(result)

        def log_message(self, fmt, *args):
            pass

    return Handler


def main() -> None:
    cv2.setUseOptimized(True)
    cv2.setNumThreads(cv2.getNumberOfCPUs())

    parser = argparse.ArgumentParser(description="All-in-One Web Dashboard for Component Counting")
    env_low_ram = os.environ.get("LOW_RAM", "0") == "1"
    default_model_path = ROOT / "models" / "best_int8.onnx" if (env_low_ram and (ROOT / "models" / "best_int8.onnx").exists()) else DEFAULT_MODEL
    parser.add_argument("--model", type=Path, default=default_model_path, help="Path to best.onnx or best_int8.onnx")
    parser.add_argument("--host", default="0.0.0.0" if "PORT" in os.environ else "127.0.0.1")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    args = parser.parse_args()

    detector: Optional[TinyPartDetector] = None
    if args.model.exists():
        detector = TinyPartDetector(args.model)
        print(f"Loaded model: {args.model} ({detector.backend_name})")
        print(f"Classes     : {detector.class_names}")
    else:
        print(f"[INFO] Model not found at {args.model}. Starting UI in setup mode.")

    cam_mgr = LiveCameraManager(detector)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(detector, cam_mgr))
    print(f"Open in browser: http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        cam_mgr.stop()
        print("\nServer stopped.")


if __name__ == "__main__":
    main()
