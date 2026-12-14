"""
Low-Latency Live Webcam Analyzer & Counter for Tiny Electronic/Mechanical Components.

Why this has near-zero camera lag even on CPU:
1. Dedicated Camera Reader Thread + MJPG + BUFFERSIZE=1: continuously drains the USB
   camera buffer so you always see the real-time frame (never 1-2 seconds behind).
2. Dedicated Async Inference Thread: runs ONNX detection in the background while the
   display window renders at full camera FPS (~30 FPS).
3. Rolling median count smoothing so the displayed count doesn't flicker.

Live keyboard controls:
    t     : Toggle SAHI tiling ON/OFF (OFF = fastest detection; ON = tiny/distant parts)
    + / - : Raise or lower confidence threshold live
    space : Pause / resume live feed
    s     : Save annotated snapshot (.jpg) + CSV count report to outputs/
    q     : Quit

Run:
    python local/live_cam.py --camera 1
"""

from __future__ import annotations

import argparse
import csv
import threading
import time
from collections import deque
from pathlib import Path
from statistics import median
from typing import Dict, Optional

import cv2
import numpy as np

from detector import TinyPartDetector, annotate_image


class LatestFrameCamera:
    """Background camera reader that always keeps only the newest frame (zero buffer lag)."""

    def __init__(self, camera_index: int, width: int, height: int) -> None:
        self.cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(camera_index)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open webcam index {camera_index}.")

        # Request MJPG + 30 FPS + minimal internal buffer to prevent USB bandwidth lag
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._running = True
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def _reader_loop(self) -> None:
        while self._running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.005)
                continue
            with self._lock:
                self._frame = frame

    def read_latest(self) -> Optional[np.ndarray]:
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def release(self) -> None:
        self._running = False
        self._thread.join(timeout=1.0)
        self.cap.release()


def main() -> None:
    cv2.setUseOptimized(True)
    cv2.setNumThreads(cv2.getNumberOfCPUs())

    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Low-latency live webcam component counter.")
    parser.add_argument("--model", type=Path, default=root / "models" / "best.onnx")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument("--width", type=int, default=1920, help="Requested capture width (1080p default)")
    parser.add_argument("--height", type=int, default=1080, help="Requested capture height (1080p default)")
    parser.add_argument("--conf", type=float, default=0.35, help="Initial confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")
    parser.add_argument("--tiling", action="store_true", help="Start with SAHI tiling enabled")
    parser.add_argument("--output", type=Path, default=root / "outputs" / "live_snapshots")
    args = parser.parse_args()

    detector = TinyPartDetector(args.model)
    print(f"Loaded: {args.model} ({detector.backend_name}, {cv2.getNumThreads()} CPU threads)")
    print(f"Classes: {detector.class_names}")

    cam = LatestFrameCamera(args.camera, args.width, args.height)
    args.output.mkdir(parents=True, exist_ok=True)

    state_lock = threading.Lock()
    shared = {
        "use_tiling": args.tiling,
        "conf": args.conf,
        "paused": False,
        "running": True,
        "latest_result": None,  # type: Optional[Dict]
        "det_fps": 0.0,
        "stable_count": 0,
    }
    count_history: deque[int] = deque(maxlen=5)

    def inference_worker() -> None:
        while shared["running"]:
            if shared["paused"]:
                time.sleep(0.03)
                continue
            frame = cam.read_latest()
            if frame is None:
                time.sleep(0.01)
                continue

            with state_lock:
                tiling = shared["use_tiling"]
                conf = shared["conf"]

            t0 = time.perf_counter()
            result = detector.detect(
                frame,
                conf_threshold=conf,
                iou_threshold=args.iou,
                use_tiling=tiling,
                tile_overlap=0.15,
                include_full_image=False,
            )
            det_fps = 1.0 / max(1e-4, time.perf_counter() - t0)
            count_history.append(result["total_count"])
            stable = int(round(median(count_history)))

            with state_lock:
                shared["latest_result"] = result
                shared["det_fps"] = det_fps
                shared["stable_count"] = stable

    worker = threading.Thread(target=inference_worker, daemon=True)
    worker.start()

    win_name = "Live Component Counter (t=tiling, +/-=conf, space=pause, s=save, q=quit)"
    snap_idx = 1
    paused_frame: Optional[np.ndarray] = None
    last_annotated: Optional[np.ndarray] = None
    last_result: Optional[Dict] = None
    disp_t0 = time.perf_counter()
    disp_fps = 0.0

    print("Live camera started (decoupled 30 FPS feed)! Press 'q' in the video window to quit.")

    try:
        while True:
            with state_lock:
                paused = shared["paused"]
                result = shared["latest_result"]
                det_fps = shared["det_fps"]
                stable_count = shared["stable_count"]
                use_tiling = shared["use_tiling"]
                conf = shared["conf"]

            if not paused:
                frame = cam.read_latest()
                if frame is None:
                    time.sleep(0.01)
                    continue
                paused_frame = frame
            else:
                frame = paused_frame

            if frame is not None:
                if result is not None:
                    annotated = annotate_image(frame, result, show_labels=True, show_numbers=True)
                    last_result = result
                else:
                    annotated = frame.copy()

                now = time.perf_counter()
                disp_fps = 0.85 * disp_fps + 0.15 * (1.0 / max(1e-4, now - disp_t0))
                disp_t0 = now

                status = (
                    f"LIVE {disp_fps:.0f} FPS | Det {det_fps:.1f} Hz | Stable Count: {stable_count} | "
                    f"Conf: {conf:.2f} | Tiling: {'ON' if use_tiling else 'OFF'}"
                )
                cv2.putText(
                    annotated,
                    status,
                    (14, annotated.shape[0] - 16),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.56,
                    (46, 204, 113),
                    2,
                    cv2.LINE_AA,
                )
                last_annotated = annotated
                cv2.imshow(win_name, annotated)

            key = cv2.waitKey(15) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("t"):
                with state_lock:
                    shared["use_tiling"] = not shared["use_tiling"]
                    count_history.clear()
                    print(f"SAHI Tiling -> {'ON' if shared['use_tiling'] else 'OFF'}")
            elif key in (ord("+"), ord("=")):
                with state_lock:
                    shared["conf"] = min(0.95, round(shared["conf"] + 0.05, 2))
                    print(f"Confidence -> {shared['conf']:.2f}")
            elif key in (ord("-"), ord("_")):
                with state_lock:
                    shared["conf"] = max(0.05, round(shared["conf"] - 0.05, 2))
                    print(f"Confidence -> {shared['conf']:.2f}")
            elif key == ord(" "):
                with state_lock:
                    shared["paused"] = not shared["paused"]
                    print("PAUSED" if shared["paused"] else "RESUMED")
            elif key == ord("s") and last_annotated is not None and last_result is not None:
                img_out = args.output / f"live_{snap_idx:03d}.jpg"
                csv_out = args.output / f"live_{snap_idx:03d}.csv"
                cv2.imwrite(str(img_out), last_annotated)
                with csv_out.open("w", newline="", encoding="utf-8") as f:
                    w = csv.writer(f)
                    w.writerow(["part_number", "class_name", "confidence", "x1", "y1", "x2", "y2"])
                    for idx, d in enumerate(last_result["detections"], start=1):
                        w.writerow([
                            idx, d["class_name"], f"{d['confidence']:.4f}",
                            f"{d['x1']:.1f}", f"{d['y1']:.1f}", f"{d['x2']:.1f}", f"{d['y2']:.1f}",
                        ])
                print(f"Saved snapshot -> {img_out} (TOTAL={last_result['total_count']})")
                snap_idx += 1
    finally:
        shared["running"] = False
        worker.join(timeout=1.0)
        cam.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
