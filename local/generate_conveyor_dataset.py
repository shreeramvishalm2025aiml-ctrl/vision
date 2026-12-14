"""
Generates a pixel-accurate YOLO-seg training dataset for dense conveyor-belt
counting (50-250+ tiny components per frame) using clean component cutouts
and real camera/conveyor backgrounds.

Zero manual labeling and zero VLM auto-labeling errors!

Run:
    python local/generate_conveyor_dataset.py
Outputs:
    data/yolo_seg_dataset.zip  (ready to upload to Colab Section 3!)
"""

from __future__ import annotations

import argparse
import random
import shutil
import zipfile
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np


def extract_component_cutouts(
    sheet_path: Path,
    min_area: int = 250,
    head_only: bool = True,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Extract (BGR crop, alpha mask) cutouts from a white-background component photo.
    When head_only=True, isolates the compact blue/white ceramic head (ignoring thin leads)
    so overlapping wire leads in dense 200-part piles never suppress detections.
    """
    bgr = cv2.imread(str(sheet_path))
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {sheet_path}")

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    # Foreground = non-white pixels (captures both dark blue heads & off-white ceramic heads/leads)
    fg = ((gray < 240) | (hsv[:, :, 1] > 20)).astype(np.uint8) * 255
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=1)

    if head_only:
        # Thin leads are ~2-3px wide; morphological opening removes thin leads while keeping solid heads
        head_mask = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8), iterations=2)
    else:
        head_mask = fg

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(head_mask, connectivity=8)
    cutouts: List[Tuple[np.ndarray, np.ndarray]] = []
    h_img, w_img = bgr.shape[:2]

    for lid in range(1, num_labels):
        x, y, w, h, area = stats[lid]
        if area < min_area or w < 10 or h < 10:
            continue
        pad = 4
        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        x1 = min(w_img, x + w + pad)
        y1 = min(h_img, y + h + pad)

        crop = bgr[y0:y1, x0:x1].copy()
        mask = (labels[y0:y1, x0:x1] == lid).astype(np.uint8) * 255
        cutouts.append((crop, mask))

    return cutouts


def make_conveyor_background(
    width: int,
    height: int,
    bg_images: List[np.ndarray],
    rng: random.Random,
) -> np.ndarray:
    """Create a realistic conveyor/table background (from real camera frames or procedural belt)."""
    if bg_images and rng.random() < 0.75:
        src = rng.choice(bg_images)
        bg = cv2.resize(src, (width, height), interpolation=cv2.INTER_LINEAR)
        # Apply slight brightness/tint jitter
        gain = rng.uniform(0.82, 1.18)
        bg = np.clip(bg.astype(np.float32) * gain, 0, 255).astype(np.uint8)
        return bg

    # Procedural matte conveyor belt (dark grey, matte blue, matte green, or tan)
    palette = [
        (45, 48, 52),     # Dark rubber conveyor
        (55, 75, 55),     # Matte ESD green
        (85, 65, 45),     # Matte ESD blue
        (155, 160, 162),  # Light grey belt
    ]
    base = np.array(rng.choice(palette), dtype=np.float32)
    bg = np.tile(base, (height, width, 1))
    noise = np.random.normal(0, rng.uniform(4.0, 11.0), (height, width, 3))
    bg = np.clip(bg + noise, 0, 255).astype(np.uint8)
    return bg


def rotate_crop_and_mask(
    crop: np.ndarray,
    mask: np.ndarray,
    angle: float,
    target_size_px: int,
) -> Tuple[np.ndarray, np.ndarray]:
    h, w = crop.shape[:2]
    scale = target_size_px / max(h, w)
    nw = max(6, int(round(w * scale)))
    nh = max(6, int(round(h * scale)))
    c_res = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    m_res = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)

    diag = int(np.ceil(np.hypot(nw, nh))) + 4
    pad_c = np.zeros((diag, diag, 3), dtype=np.uint8)
    pad_m = np.zeros((diag, diag), dtype=np.uint8)
    ox = (diag - nw) // 2
    oy = (diag - nh) // 2
    pad_c[oy:oy + nh, ox:ox + nw] = c_res
    pad_m[oy:oy + nh, ox:ox + nw] = m_res

    M = cv2.getRotationMatrix2D((diag / 2.0, diag / 2.0), angle, 1.0)
    rot_c = cv2.warpAffine(pad_c, M, (diag, diag), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    rot_m = cv2.warpAffine(pad_m, M, (diag, diag), flags=cv2.INTER_NEAREST, borderValue=0)
    return rot_c, rot_m


def generate_dataset(
    cutout_sources: List[Path],
    bg_dir: Path,
    out_dir: Path,
    out_zip: Path,
    num_train: int = 120,
    num_val: int = 24,
    img_w: int = 1280,
    img_h: int = 720,
) -> None:
    rng = random.Random(42)
    cutouts: List[Tuple[np.ndarray, np.ndarray]] = []
    for src in cutout_sources:
        if src.exists():
            cutouts.extend(extract_component_cutouts(src, head_only=True))

    if not cutouts:
        raise RuntimeError("No component cutouts found! Provide a clean white-background photo.")
    print(f"Extracted {len(cutouts)} clean component head cutouts.")

    bg_images: List[np.ndarray] = []
    if bg_dir.exists():
        for p in sorted(bg_dir.glob("cam_*.jpg")):
            im = cv2.imread(str(p))
            if im is not None:
                bg_images.append(im)

    if out_dir.exists():
        shutil.rmtree(out_dir)
    for split in ("train", "val"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    total = num_train + num_val
    for idx in range(total):
        split = "train" if idx < num_train else "val"
        canvas = make_conveyor_background(img_w, img_h, bg_images, rng)

        # Mix: 10% empty background, 30% sparse (5-35), 60% dense conveyor (60-240 parts)
        r = rng.random()
        if r < 0.08:
            target_count = 0
        elif r < 0.35:
            target_count = rng.randint(5, 35)
        else:
            target_count = rng.randint(60, 240)

        occupied = np.zeros((img_h, img_w), dtype=np.uint8)
        poly_lines: List[str] = []

        for _ in range(target_count):
            crop, mask = rng.choice(cutouts)
            angle = rng.uniform(0, 360)
            # Match typical USB conveyor camera scale (14px to 42px heads)
            size_px = rng.randint(14, 42)
            rc, rm = rotate_crop_and_mask(crop, mask, angle, size_px)
            rh, rw = rm.shape[:2]
            if rw >= img_w - 4 or rh >= img_h - 4:
                continue

            # Try up to 15 random non-overlapping placements
            placed = False
            for _attempt in range(15):
                px = rng.randint(4, img_w - rw - 4)
                py = rng.randint(4, img_h - rh - 4)
                roi_occ = occupied[py:py + rh, px:px + rw]
                overlap = np.count_nonzero((roi_occ > 0) & (rm > 0))
                if overlap <= 0.12 * max(1, np.count_nonzero(rm > 0)):
                    placed = True
                    break
            if not placed:
                continue

            # Feather mask edges slightly for realistic blending
            alpha = cv2.GaussianBlur(rm.astype(np.float32) / 255.0, (3, 3), 0)[..., None]
            roi = canvas[py:py + rh, px:px + rw].astype(np.float32)
            blended = rc.astype(np.float32) * alpha + roi * (1.0 - alpha)
            canvas[py:py + rh, px:px + rw] = np.clip(blended, 0, 255).astype(np.uint8)
            occupied[py:py + rh, px:px + rw] = np.maximum(occupied[py:py + rh, px:px + rw], rm)

            contours, _ = cv2.findContours(rm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            largest = max(contours, key=cv2.contourArea)
            if len(largest) < 3:
                continue
            pts = largest.reshape(-1, 2)
            coords = " ".join(f"{(px + x) / img_w:.6f} {(py + y) / img_h:.6f}" for x, y in pts)
            poly_lines.append(f"0 {coords}")

        stem = f"synth_{idx:04d}"
        cv2.imwrite(str(out_dir / "images" / split / f"{stem}.jpg"), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        (out_dir / "labels" / split / f"{stem}.txt").write_text("\n".join(poly_lines), encoding="utf-8")

    data_yaml_text = (
        "path: /content/tiny_parts_project/dataset\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: sensor_component\n"
    )
    (out_dir / "data.yaml").write_text(data_yaml_text, encoding="utf-8")

    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(out_dir.rglob("*")):
            if p.is_file():
                zf.write(p, arcname=p.relative_to(out_dir))

    size_mb = out_zip.stat().st_size / (1024 * 1024)
    print(f"Generated {total} pixel-accurate YOLO-seg images -> {out_zip} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Generate synthetic conveyor YOLO-seg dataset.")
    parser.add_argument("--sheets", nargs="+", type=Path, default=[root / "data" / "cutout_sheet.jpg"])
    parser.add_argument("--bg-dir", type=Path, default=root / "data" / "raw_images")
    parser.add_argument("--out-dir", type=Path, default=root / "data" / "yolo_seg_dataset")
    parser.add_argument("--out-zip", type=Path, default=root / "data" / "yolo_seg_dataset.zip")
    parser.add_argument("--train", type=int, default=120)
    parser.add_argument("--val", type=int, default=24)
    args = parser.parse_args()
    generate_dataset(args.sheets, args.bg_dir, args.out_dir, args.out_zip, args.train, args.val)
