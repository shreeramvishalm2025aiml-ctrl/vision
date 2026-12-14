"""
Self-test for the local Windows CPU detection & counting pipeline.
Runs without requiring a trained ONNX model yet — verifies:
  1. Overlapping SAHI tile slicing geometry on high-res (1920x1080) images.
  2. YOLO11 ONNX tensor decoding + letterbox un-padding accuracy.
  3. Seam deduplication (IoU + IoS): a tiny component split across overlapping tiles
     is counted ONCE, never twice.
  4. Annotated HUD output rendering via OpenCV.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from detector import (
    Detection,
    annotate_image,
    class_aware_nms,
    decode_yolo_output,
    generate_tile_boxes,
    letterbox,
)


def test_tile_generation() -> None:
    tiles = generate_tile_boxes(width=1920, height=1080, tile_size=640, overlap=0.25)
    assert len(tiles) >= 6, f"Expected multiple tiles for 1920x1080, got {len(tiles)}"
    # Verify full coverage of corners
    assert any(x0 == 0 and y0 == 0 for x0, y0, _, _ in tiles)
    assert any(x1 == 1920 and y1 == 1080 for _, _, x1, y1 in tiles)
    print(f"[PASS] Tile generation: 1920x1080 -> {len(tiles)} overlapping 640x640 tiles")


def test_letterbox_and_yolo_decode() -> None:
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    padded, scale, pad = letterbox(img, target_size=640)
    assert padded.shape == (640, 640, 3)

    # Simulate a tiny screw located at pixel (960, 540) with size 24x18 in 1920x1080
    cx_pad = 960 * scale + pad[0]
    cy_pad = 540 * scale + pad[1]
    bw_pad = 24 * scale
    bh_pad = 18 * scale

    # YOLO11 raw ONNX output shape: (1, 4 + num_classes, num_anchors)
    class_names = ["screw", "washer", "nut"]
    raw = np.zeros((1, 4 + len(class_names), 5), dtype=np.float32)
    raw[0, 0, 2] = cx_pad
    raw[0, 1, 2] = cy_pad
    raw[0, 2, 2] = bw_pad
    raw[0, 3, 2] = bh_pad
    raw[0, 4 + 0, 2] = 0.91  # screw score

    dets = decode_yolo_output(
        raw_output=raw,
        class_names=class_names,
        scale=scale,
        pad=pad,
        orig_w=1920,
        orig_h=1080,
        conf_threshold=0.35,
    )
    assert len(dets) == 1, f"Expected 1 detection, got {len(dets)}"
    d = dets[0]
    assert d.class_name == "screw"
    assert abs(((d.x1 + d.x2) / 2) - 960) < 1.5
    assert abs(((d.y1 + d.y2) / 2) - 540) < 1.5
    print(f"[PASS] YOLO11 ONNX decode + un-letterbox: center=({(d.x1+d.x2)/2:.1f}, {(d.y1+d.y2)/2:.1f})")


def test_seam_deduplication_and_render() -> None:
    # Two detections of the same tiny washer across a tile seam (one clipped/smaller)
    # plus one distinct screw nearby.
    dets = [
        Detection(630, 300, 654, 324, 0.92, 1, "washer"),  # Full box from tile 2
        Detection(631, 302, 640, 322, 0.74, 1, "washer"),  # Partial clipped box from tile 1
        Detection(120, 200, 148, 214, 0.88, 0, "screw"),
        Detection(410, 510, 434, 526, 0.85, 0, "screw"),
    ]
    merged = class_aware_nms(dets, iou_threshold=0.45, ios_threshold=0.70)
    assert len(merged) == 3, f"Expected 3 unique parts (1 washer + 2 screws), got {len(merged)}"

    counts = {"screw": 0, "washer": 0}
    for m in merged:
        counts[m.class_name] += 1
    assert counts == {"screw": 2, "washer": 1}, f"Unexpected counts: {counts}"

    # Render annotated preview image
    canvas = np.full((720, 960, 3), 30, dtype=np.uint8)
    result = {
        "total_count": len(merged),
        "counts_by_class": counts,
        "inference_ms": 42.5,
        "tiles_processed": 4,
        "backend": "self-test",
        "detections": [m.to_dict() for m in merged],
    }
    annotated = annotate_image(canvas, result)
    assert annotated.shape == canvas.shape
    out_path = Path(__file__).resolve().parent.parent / "outputs" / "self_test_preview.jpg"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), annotated)
    print(f"[PASS] Tile-seam NMS deduplication & HUD rendering -> {out_path}")


def test_yolo_seg_decode() -> None:
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    padded, scale, pad = letterbox(img, target_size=640)

    # Simulate YOLO11-seg outputs: output0 (1, 4 + 1 + 32, 3), output1 (1, 32, 160, 160)
    class_names = ["sensor_component"]
    raw = np.zeros((1, 4 + 1 + 32, 3), dtype=np.float32)
    proto = np.full((1, 32, 160, 160), -10.0, dtype=np.float32)

    cx_pad = 640 * scale + pad[0]
    cy_pad = 360 * scale + pad[1]
    bw_pad = 40 * scale
    bh_pad = 40 * scale
    raw[0, 0, 1] = cx_pad
    raw[0, 1, 1] = cy_pad
    raw[0, 2, 1] = bw_pad
    raw[0, 3, 1] = bh_pad
    raw[0, 4, 1] = 0.90
    raw[0, 5 + 0, 1] = 1.0  # Weight on prototype channel 0

    # Activate prototype channel 0 around center (80, 80) in 160x160 grid
    proto[0, 0, 74:86, 74:86] = 10.0

    dets = decode_yolo_output(
        raw_output=raw,
        class_names=class_names,
        scale=scale,
        pad=pad,
        orig_w=1280,
        orig_h=720,
        conf_threshold=0.35,
        proto_output=proto,
        input_size=640,
    )
    assert len(dets) == 1, f"Expected 1 seg detection, got {len(dets)}"
    assert dets[0].polygon is not None and len(dets[0].polygon) >= 3, "Expected segmentation polygon"
    print(f"[PASS] YOLO11-seg ONNX mask decode: polygon with {len(dets[0].polygon)} points")


def test_unique_tracker() -> None:
    from detector import UniqueComponentTracker
    tr = UniqueComponentTracker(match_distance=60.0, min_hits=2, max_missed=10)
    # Frame 1: Part A appears (unconfirmed yet -> unique=0)
    d1 = tr.update([{"x1": 100, "y1": 100, "x2": 130, "y2": 130}])
    assert tr.total_unique_count == 0
    # Frame 2: Part A moves slightly (confirmed -> unique=1)
    d2 = tr.update([{"x1": 105, "y1": 102, "x2": 135, "y2": 132}])
    assert tr.total_unique_count == 1 and d2[0]["track_id"] == 1
    # Frame 3: Part A briefly occluded (0 detections)
    tr.update([])
    # Frame 4: Part A reappears + new Part B appears
    d4 = tr.update([
        {"x1": 106, "y1": 103, "x2": 136, "y2": 133},
        {"x1": 400, "y1": 300, "x2": 430, "y2": 330},
    ])
    assert tr.total_unique_count == 1  # Part A NOT double-counted, Part B seen 1x so far
    # Frame 5: Both still visible -> Part B confirmed -> unique=2
    tr.update([
        {"x1": 106, "y1": 103, "x2": 136, "y2": 133},
        {"x1": 404, "y1": 302, "x2": 434, "y2": 332},
    ])
    assert tr.total_unique_count == 2
    tr.reset()
    assert tr.total_unique_count == 0
    print("[PASS] UniqueComponentTracker: no double-counting + occlusion memory + reset")


if __name__ == "__main__":
    test_tile_generation()
    test_letterbox_and_yolo_decode()
    test_yolo_seg_decode()
    test_seam_deduplication_and_render()
    test_unique_tracker()
    print("\nAll local Windows pipeline checks PASSED!")
