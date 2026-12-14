"""
Tiny Mechanical Component Detector & Counter (Local Windows CPU / Integrated GPU).

Features:
- Zero PyTorch, zero CUDA, zero DeepSpeed required.
- Primary backend: ONNX Runtime (supports CPU, DirectML for Windows iGPU, OpenVINO).
- Automatic fallback: OpenCV DNN (cv2.dnn.readNetFromONNX), so it works out of the box
  even on brand-new Python versions where onnxruntime wheels may not be installed yet.
- Built-in SAHI-style overlapping tile slicing + full-image merge + NMS + seam
  deduplication (IOS) so tiny mechanical parts are detected and never double-counted.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

try:
    import onnxruntime as ort  # type: ignore
except ImportError:
    ort = None


PALETTE: List[Tuple[int, int, int]] = [
    (46, 204, 113),   # Emerald
    (52, 152, 219),   # Blue
    (241, 196, 15),   # Yellow
    (231, 76, 60),    # Red
    (155, 89, 182),   # Purple
    (26, 188, 156),   # Teal
    (230, 126, 34),   # Orange
    (236, 240, 241),  # Silver
]


@dataclass
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int
    class_name: str
    polygon: Optional[List[List[int]]] = None

    def to_dict(self) -> Dict:
        return asdict(self)


def generate_tile_boxes(
    width: int,
    height: int,
    tile_size: int = 640,
    overlap: float = 0.25,
) -> List[Tuple[int, int, int, int]]:
    """Compute overlapping (x0, y0, x1, y1) tiles covering the full image."""
    if tile_size <= 0 or (width <= tile_size and height <= tile_size):
        return [(0, 0, width, height)]

    overlap = float(np.clip(overlap, 0.0, 0.75))
    stride = max(1, int(round(tile_size * (1.0 - overlap))))

    xs = list(range(0, max(1, width - tile_size + 1), stride))
    ys = list(range(0, max(1, height - tile_size + 1), stride))
    if not xs or xs[-1] + tile_size < width:
        xs.append(max(0, width - tile_size))
    if not ys or ys[-1] + tile_size < height:
        ys.append(max(0, height - tile_size))

    # Deduplicate coordinates while preserving order
    xs = list(dict.fromkeys(xs))
    ys = list(dict.fromkeys(ys))

    tiles: List[Tuple[int, int, int, int]] = []
    for y0 in ys:
        for x0 in xs:
            tiles.append((x0, y0, min(width, x0 + tile_size), min(height, y0 + tile_size)))
    return tiles


def letterbox(
    image: np.ndarray,
    target_size: int = 640,
    color: Tuple[int, int, int] = (114, 114, 114),
) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    """Resize with unchanged aspect ratio using padding (matches Ultralytics YOLO)."""
    h, w = image.shape[:2]
    scale = min(target_size / h, target_size / w)
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_w = target_size - new_w
    pad_h = target_size - new_h
    pad_left = pad_w // 2
    pad_top = pad_h // 2
    pad_right = pad_w - pad_left
    pad_bottom = pad_h - pad_top

    padded = cv2.copyMakeBorder(
        resized,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        cv2.BORDER_CONSTANT,
        value=color,
    )
    return padded, scale, (pad_left, pad_top)


def class_aware_nms(
    detections: List[Detection],
    iou_threshold: float = 0.45,
    ios_threshold: float = 0.70,
) -> List[Detection]:
    """
    Remove overlapping duplicate detections per class using both:
    - IoU (standard overlap suppression)
    - IoS (Intersection over Smaller area): prevents partial boxes clipped at a tile
      seam from double-counting the same tiny component.
    """
    if not detections:
        return []

    kept: List[Detection] = []
    by_class: Dict[int, List[Detection]] = {}
    for det in detections:
        by_class.setdefault(det.class_id, []).append(det)

    for cls_dets in by_class.values():
        cls_dets.sort(key=lambda d: d.confidence, reverse=True)
        boxes = np.array([[d.x1, d.y1, d.x2, d.y2] for d in cls_dets], dtype=np.float32)
        areas = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])

        order = np.arange(len(cls_dets))
        while order.size > 0:
            i = int(order[0])
            kept.append(cls_dets[i])
            if order.size == 1:
                break

            rest = order[1:]
            xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
            yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
            xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
            yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])

            inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
            union = np.maximum(areas[i] + areas[rest] - inter, 1e-6)
            smaller = np.maximum(np.minimum(areas[i], areas[rest]), 1e-6)

            iou = inter / union
            ios = inter / smaller

            keep_mask = (iou <= iou_threshold) & (ios <= ios_threshold)
            order = rest[keep_mask]

    kept.sort(key=lambda d: (d.class_id, d.y1, d.x1))
    return kept


def decode_yolo_output(
    raw_output: np.ndarray,
    class_names: Sequence[str],
    scale: float,
    pad: Tuple[int, int],
    orig_w: int,
    orig_h: int,
    conf_threshold: float = 0.35,
    offset_x: int = 0,
    offset_y: int = 0,
    proto_output: Optional[np.ndarray] = None,
    input_size: int = 640,
) -> List[Detection]:
    """
    Decode YOLO11 / YOLOv8 detection OR instance segmentation (-seg) ONNX outputs.
    - Detection: single tensor (1, 4+C, N)
    - Segmentation: output0 (1, 4+C+M, N) + proto_output (1, M, mh, mw)
    """
    out = np.squeeze(raw_output)
    if out.ndim != 2:
        raise ValueError(f"Unexpected YOLO ONNX output shape: {raw_output.shape}")

    num_classes = len(class_names)
    mask_dim = 0
    proto = None
    if proto_output is not None:
        proto = np.squeeze(proto_output)
        if proto.ndim == 3:
            mask_dim = proto.shape[0]

    expected_channels = 4 + num_classes + mask_dim

    # Transpose so rows = predictions (N), cols = 4 + C + M
    if out.shape[0] == expected_channels and out.shape[1] != expected_channels:
        preds = out.T
    elif out.shape[1] == expected_channels:
        preds = out
    elif out.shape[0] < out.shape[1]:
        preds = out.T
    else:
        preds = out

    boxes_xywh = preds[:, :4]
    class_end = 4 + num_classes
    class_scores = preds[:, 4:class_end]
    mask_coeffs = preds[:, class_end:] if mask_dim > 0 and preds.shape[1] >= class_end + mask_dim else None
    if class_scores.size == 0:
        return []

    class_ids = np.argmax(class_scores, axis=1)
    confidences = class_scores[np.arange(len(class_scores)), class_ids]

    mask = confidences >= conf_threshold
    if not np.any(mask):
        return []

    boxes_xywh = boxes_xywh[mask]
    class_ids = class_ids[mask]
    confidences = confidences[mask]
    if mask_coeffs is not None:
        mask_coeffs = mask_coeffs[mask]

    pad_left, pad_top = pad
    cx = (boxes_xywh[:, 0] - pad_left) / scale
    cy = (boxes_xywh[:, 1] - pad_top) / scale
    bw = boxes_xywh[:, 2] / scale
    bh = boxes_xywh[:, 3] / scale

    x1_local = np.clip(cx - bw / 2.0, 0.0, orig_w)
    y1_local = np.clip(cy - bh / 2.0, 0.0, orig_h)
    x2_local = np.clip(cx + bw / 2.0, 0.0, orig_w)
    y2_local = np.clip(cy + bh / 2.0, 0.0, orig_h)

    x1 = x1_local + offset_x
    y1 = y1_local + offset_y
    x2 = x2_local + offset_x
    y2 = y2_local + offset_y

    # Pre-reshape mask prototypes if segmentation is active
    proto_flat = None
    mh = mw = 0
    if proto is not None and mask_coeffs is not None:
        mh, mw = proto.shape[1], proto.shape[2]
        proto_flat = proto.reshape(mask_dim, -1)

    detections: List[Detection] = []
    for i in range(len(confidences)):
        if x2[i] <= x1[i] + 1.0 or y2[i] <= y1[i] + 1.0:
            continue
        cid = int(class_ids[i])
        cname = class_names[cid] if cid < len(class_names) else f"class_{cid}"

        poly_pts: Optional[List[List[int]]] = None
        if proto_flat is not None and mask_coeffs is not None:
            raw_mask = (mask_coeffs[i] @ proto_flat).reshape(mh, mw)
            prob_mask = 1.0 / (1.0 + np.exp(-np.clip(raw_mask, -50.0, 50.0)))
            # Map prototype mask back through letterbox -> original crop coordinates
            upsampled = cv2.resize(prob_mask.astype(np.float32), (input_size, input_size), interpolation=cv2.INTER_LINEAR)
            unpadded_w = max(1, int(round(orig_w * scale)))
            unpadded_h = max(1, int(round(orig_h * scale)))
            cropped_pad = upsampled[pad_top:pad_top + unpadded_h, pad_left:pad_left + unpadded_w]
            if cropped_pad.size > 0:
                crop_mask = cv2.resize(cropped_pad, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
                bin_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
                bx1, by1 = int(max(0, np.floor(x1_local[i]))), int(max(0, np.floor(y1_local[i])))
                bx2, by2 = int(min(orig_w, np.ceil(x2_local[i]))), int(min(orig_h, np.ceil(y2_local[i])))
                if bx2 > bx1 and by2 > by1:
                    bin_mask[by1:by2, bx1:bx2] = (crop_mask[by1:by2, bx1:bx2] >= 0.5).astype(np.uint8)
                    contours, _ = cv2.findContours(bin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    if contours:
                        largest = max(contours, key=cv2.contourArea)
                        if len(largest) >= 3:
                            pts = largest.reshape(-1, 2)
                            poly_pts = [[int(px + offset_x), int(py + offset_y)] for px, py in pts]

        detections.append(
            Detection(
                x1=float(x1[i]),
                y1=float(y1[i]),
                x2=float(x2[i]),
                y2=float(y2[i]),
                confidence=float(confidences[i]),
                class_id=cid,
                class_name=cname,
                polygon=poly_pts,
            )
        )
    return detections


class TinyPartDetector:
    """
    ONNX + SAHI-tiled detector for tiny mechanical components on Windows CPU.
    """

    def __init__(
        self,
        model_path: str | Path,
        meta_path: Optional[str | Path] = None,
        class_names: Optional[Sequence[str]] = None,
        input_size: Optional[int] = None,
        backend: str = "auto",
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {self.model_path}")

        meta: Dict = {}
        if meta_path is None:
            candidate = self.model_path.parent / "model_meta.json"
            if candidate.exists():
                meta_path = candidate
        if meta_path is not None and Path(meta_path).exists():
            meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))

        self.meta = meta
        self.class_names: List[str] = list(
            class_names or meta.get("class_names") or ["component"]
        )
        self.input_size: int = int(input_size or meta.get("input_size") or 640)
        self.backend_name: str = ""
        self._ort_session = None
        self._ort_input_name: Optional[str] = None
        self._cv_net = None

        self._init_backend(backend)

    def _init_backend(self, backend: str) -> None:
        use_ort = backend in ("auto", "onnxruntime") and ort is not None
        if use_ort:
            available = ort.get_available_providers()
            preferred = [
                p
                for p in (
                    "DmlExecutionProvider",
                    "OpenVINOExecutionProvider",
                    "CPUExecutionProvider",
                )
                if p in available
            ]
            if not preferred:
                preferred = ["CPUExecutionProvider"]
            sess_opts = ort.SessionOptions()
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._ort_session = ort.InferenceSession(
                str(self.model_path),
                sess_options=sess_opts,
                providers=preferred,
            )
            self._ort_input_name = self._ort_session.get_inputs()[0].name
            in_shape = self._ort_session.get_inputs()[0].shape
            if len(in_shape) == 4 and isinstance(in_shape[2], int) and in_shape[2] > 0:
                self.input_size = int(in_shape[2])
            active_provider = self._ort_session.get_providers()[0]
            self.backend_name = f"onnxruntime ({active_provider})"
        elif backend == "onnxruntime" and ort is None:
            raise ImportError(
                "onnxruntime is not installed. Install it (`pip install onnxruntime`) "
                "or use backend='auto' / 'opencv'."
            )
        else:
            self._cv_net = cv2.dnn.readNetFromONNX(str(self.model_path))
            self._cv_net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            self._cv_net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            self.backend_name = "opencv-dnn (CPU)"

    def _infer_single(
        self,
        bgr_image: np.ndarray,
        conf_threshold: float,
        offset_x: int = 0,
        offset_y: int = 0,
    ) -> List[Detection]:
        orig_h, orig_w = bgr_image.shape[:2]
        padded, scale, pad = letterbox(bgr_image, self.input_size)

        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        blob = np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255.0
        blob = np.expand_dims(blob, axis=0)

        if self._ort_session is not None:
            outputs = self._ort_session.run(None, {self._ort_input_name: blob})
        else:
            self._cv_net.setInput(blob)
            out_names = self._cv_net.getUnconnectedOutLayersNames()
            outputs = self._cv_net.forward(out_names)

        # Distinguish detection (1 output) vs YOLO11-seg (2 outputs: preds + proto)
        raw = outputs[0]
        proto = None
        if len(outputs) >= 2:
            if outputs[0].ndim == 4 and outputs[1].ndim == 3:
                proto, raw = outputs[0], outputs[1]
            else:
                raw, proto = outputs[0], outputs[1]

        return decode_yolo_output(
            raw_output=raw,
            class_names=self.class_names,
            scale=scale,
            pad=pad,
            orig_w=orig_w,
            orig_h=orig_h,
            conf_threshold=conf_threshold,
            offset_x=offset_x,
            offset_y=offset_y,
            proto_output=proto,
            input_size=self.input_size,
        )

    def detect(
        self,
        bgr_image: np.ndarray,
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        use_tiling: bool = True,
        tile_size: Optional[int] = None,
        tile_overlap: float = 0.25,
        include_full_image: bool = True,
        max_box_ratio: float = 0.35,
    ) -> Dict:
        """
        Run detection & counting on a BGR image (OpenCV format).
        Automatically applies SAHI-style overlapping tiles for tiny mechanical parts.
        """
        t0 = time.perf_counter()
        h, w = bgr_image.shape[:2]
        ts = int(tile_size or self.meta.get("recommended_tile_size") or self.input_size)

        all_dets: List[Detection] = []
        tiles_processed = 0

        if use_tiling and (w > ts or h > ts):
            tiles = generate_tile_boxes(w, h, tile_size=ts, overlap=tile_overlap)
            for (x0, y0, x1, y1) in tiles:
                crop = bgr_image[y0:y1, x0:x1]
                all_dets.extend(self._infer_single(crop, conf_threshold, offset_x=x0, offset_y=y0))
                tiles_processed += 1

            if include_full_image:
                all_dets.extend(self._infer_single(bgr_image, conf_threshold, offset_x=0, offset_y=0))
                tiles_processed += 1
        else:
            all_dets.extend(self._infer_single(bgr_image, conf_threshold, offset_x=0, offset_y=0))
            tiles_processed = 1

        merged = class_aware_nms(all_dets, iou_threshold=iou_threshold)
        if 0.0 < max_box_ratio < 1.0:
            max_w = w * max_box_ratio
            max_h = h * max_box_ratio
            merged = [d for d in merged if (d.x2 - d.x1) <= max_w and (d.y2 - d.y1) <= max_h]
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        counts_by_class: Dict[str, int] = {name: 0 for name in self.class_names}
        for det in merged:
            counts_by_class[det.class_name] = counts_by_class.get(det.class_name, 0) + 1

        return {
            "total_count": len(merged),
            "counts_by_class": counts_by_class,
            "inference_ms": elapsed_ms,
            "tiles_processed": tiles_processed,
            "backend": self.backend_name,
            "image_size": {"width": w, "height": h},
            "detections": [d.to_dict() for d in merged],
        }


class UniqueComponentTracker:
    """
    Lightweight centroid tracker that remembers detected components across frames
    so each physical component is counted ONLY ONCE (no double-counting on conveyor
    or during brief hand occlusion / camera jitter).
    """

    def __init__(
        self,
        match_distance: float = 65.0,
        min_hits: int = 2,
        max_missed: int = 45,
    ) -> None:
        self.match_distance = float(match_distance)
        self.min_hits = int(min_hits)
        self.max_missed = int(max_missed)
        self._next_track_id = 1
        self._tracks: Dict[int, Dict] = {}
        self.total_unique_count = 0

    def reset(self) -> None:
        self._next_track_id = 1
        self._tracks.clear()
        self.total_unique_count = 0

    def update(self, detections: List[Dict]) -> List[Dict]:
        """
        Match frame detections to remembered tracks.
        Annotates each detection dict with 'track_id' (stable unique ID) and
        'counted' (True once confirmed and added to total_unique_count).
        """
        centers = [
            (((d["x1"] + d["x2"]) * 0.5), ((d["y1"] + d["y2"]) * 0.5))
            for d in detections
        ]

        track_ids = list(self._tracks.keys())
        used_tracks = set()
        used_dets = set()

        # Greedy closest-pair matching between current detections and active tracks
        if track_ids and centers:
            pairs = []
            for di, (cx, cy) in enumerate(centers):
                for tid in track_ids:
                    tx, ty = self._tracks[tid]["center"]
                    dist = float(np.hypot(cx - tx, cy - ty))
                    if dist <= self.match_distance:
                        pairs.append((dist, di, tid))
            pairs.sort(key=lambda x: x[0])

            for _dist, di, tid in pairs:
                if di in used_dets or tid in used_tracks:
                    continue
                used_dets.add(di)
                used_tracks.add(tid)
                tr = self._tracks[tid]
                tr["center"] = centers[di]
                tr["hits"] += 1
                tr["missed"] = 0
                if not tr["counted"] and tr["hits"] >= self.min_hits:
                    tr["counted"] = True
                    self.total_unique_count += 1
                detections[di]["track_id"] = tr["display_id"]
                detections[di]["counted"] = tr["counted"]

        # Create new tracks for unmatched detections
        for di, (cx, cy) in enumerate(centers):
            if di in used_dets:
                continue
            tid = self._next_track_id
            self._next_track_id += 1
            counted = self.min_hits <= 1
            if counted:
                self.total_unique_count += 1
            self._tracks[tid] = {
                "center": (cx, cy),
                "hits": 1,
                "missed": 0,
                "counted": counted,
                "display_id": tid,
            }
            detections[di]["track_id"] = tid
            detections[di]["counted"] = counted

        # Age unmatched tracks; drop only after max_missed frames
        stale = []
        for tid in track_ids:
            if tid not in used_tracks:
                self._tracks[tid]["missed"] += 1
                if self._tracks[tid]["missed"] > self.max_missed:
                    stale.append(tid)
        for tid in stale:
            del self._tracks[tid]

        return detections


def annotate_image(
    bgr_image: np.ndarray,
    result: Dict,
    show_labels: bool = True,
    show_numbers: bool = True,
) -> np.ndarray:
    """Draw bounding boxes, part numbers, and a live count overlay onto the image."""
    canvas = bgr_image.copy()
    h, w = canvas.shape[:2]
    thickness = max(1, int(round(min(h, w) / 450)))
    font_scale = max(0.45, min(0.85, min(h, w) / 1400.0))

    mask_overlay = canvas.copy()
    has_polys = False
    for det in result["detections"]:
        poly = det.get("polygon")
        if poly and len(poly) >= 3:
            has_polys = True
            cid = int(det["class_id"])
            color = PALETTE[cid % len(PALETTE)]
            pts = np.array(poly, dtype=np.int32)
            cv2.fillPoly(mask_overlay, [pts], color)
    if has_polys:
        cv2.addWeighted(mask_overlay, 0.35, canvas, 0.65, 0, canvas)

    # Automatically use compact #1, #2 badges when > 10 detections so labels don't cover tiny parts
    compact_mode = len(result["detections"]) > 10
    for idx, det in enumerate(result["detections"], start=1):
        x1, y1, x2, y2 = int(det["x1"]), int(det["y1"]), int(det["x2"]), int(det["y2"])
        cid = int(det["class_id"])
        color = PALETTE[cid % len(PALETTE)]

        poly = det.get("polygon")
        if poly and len(poly) >= 3:
            pts = np.array(poly, dtype=np.int32)
            cv2.polylines(canvas, [pts], isClosed=True, color=color, thickness=thickness)
        else:
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

        parts = []
        if show_numbers:
            label_id = det.get("track_id", idx)
            parts.append(f"#{label_id}")
        if show_labels and not compact_mode:
            parts.append(f"{det['class_name']} {det['confidence']:.2f}")
        tag = " ".join(parts)

        if tag:
            (tw, th), baseline = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
            ty = max(th + 6, y1)
            cv2.rectangle(canvas, (x1, ty - th - 6), (x1 + tw + 6, ty), color, -1)
            cv2.putText(
                canvas,
                tag,
                (x1 + 3, ty - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (15, 15, 15),
                1,
                cv2.LINE_AA,
            )

    # Top-left summary HUD
    if "unique_total" in result:
        hud_lines = [
            f"UNIQUE TOTAL: {result['unique_total']}",
            f"In View Now: {result['total_count']}",
        ]
    else:
        hud_lines = [f"TOTAL PARTS: {result['total_count']}"]
    for cname, cnt in result["counts_by_class"].items():
        if cnt > 0:
            hud_lines.append(f"  {cname}: {cnt}")
    hud_lines.append(f"({result['inference_ms']} ms | {result['tiles_processed']} tiles)")

    line_h = 24
    hud_w = max(230, max(len(line) for line in hud_lines) * 10 + 20)
    hud_h = len(hud_lines) * line_h + 16
    overlay = canvas.copy()
    cv2.rectangle(overlay, (12, 12), (12 + hud_w, 12 + hud_h), (20, 24, 32), -1)
    cv2.addWeighted(overlay, 0.78, canvas, 0.22, 0, canvas)
    cv2.rectangle(canvas, (12, 12), (12 + hud_w, 12 + hud_h), (46, 204, 113), 1)

    for i, line in enumerate(hud_lines):
        y = 34 + i * line_h
        col = (46, 204, 113) if i == 0 else ((180, 190, 205) if i == len(hud_lines) - 1 else (245, 245, 245))
        weight = 2 if i == 0 else 1
        cv2.putText(canvas, line, (22, y), cv2.FONT_HERSHEY_SIMPLEX, 0.56, col, weight, cv2.LINE_AA)

    return canvas
