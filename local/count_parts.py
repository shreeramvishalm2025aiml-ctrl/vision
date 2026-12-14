"""
CLI tool to detect and count tiny mechanical components on Windows CPU.

Usage examples:
  # Single image
  python local/count_parts.py --source photo.jpg

  # Batch folder of images -> saves annotated images + counts_summary.csv + JSON
  python local/count_parts.py --source data/raw_images/ --output outputs/batch1

  # Live webcam (camera index 0)
  python local/count_parts.py --source 0 --no-tiling
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import List

import cv2

from detector import TinyPartDetector, annotate_image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".wmv"}


def process_images(
    detector: TinyPartDetector,
    image_paths: List[Path],
    output_dir: Path,
    args: argparse.Namespace,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    all_rows = []
    json_records = []

    print(f"Running on {len(image_paths)} image(s) using backend: {detector.backend_name}")
    for idx, img_path in enumerate(image_paths, start=1):
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            print(f"[WARN] Could not read image: {img_path}")
            continue

        result = detector.detect(
            bgr,
            conf_threshold=args.conf,
            iou_threshold=args.iou,
            use_tiling=not args.no_tiling,
            tile_size=args.tile_size,
            tile_overlap=args.overlap,
            include_full_image=not args.no_full_frame,
        )

        annotated = annotate_image(
            bgr,
            result,
            show_labels=not args.hide_labels,
            show_numbers=not args.hide_numbers,
        )
        out_img_path = output_dir / f"counted_{img_path.name}"
        cv2.imwrite(str(out_img_path), annotated)

        row = {
            "image": img_path.name,
            "total_count": result["total_count"],
            "inference_ms": result["inference_ms"],
            "tiles_processed": result["tiles_processed"],
        }
        for cname in detector.class_names:
            row[f"count_{cname}"] = result["counts_by_class"].get(cname, 0)
        all_rows.append(row)

        json_records.append({"image": str(img_path), **result})

        breakdown = ", ".join(
            f"{k}={v}" for k, v in result["counts_by_class"].items() if v > 0
        ) or "none"
        print(
            f"[{idx}/{len(image_paths)}] {img_path.name}: "
            f"TOTAL={result['total_count']} ({breakdown}) "
            f"in {result['inference_ms']} ms [{result['tiles_processed']} tiles]"
        )

    if all_rows:
        csv_path = output_dir / "counts_summary.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)

        json_path = output_dir / "counts_summary.json"
        json_path.write_text(json.dumps(json_records, indent=2), encoding="utf-8")

        print(f"\nSaved annotated images & reports to: {output_dir}")
        print(f"  CSV : {csv_path}")
        print(f"  JSON: {json_path}")


def process_stream(
    detector: TinyPartDetector,
    source: str | int,
    output_dir: Path,
    args: argparse.Namespace,
) -> None:
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open camera/video source: {source}")

    output_dir.mkdir(parents=True, exist_ok=True)
    is_webcam = isinstance(source, int)
    writer = None

    if not is_webcam:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out_vid = output_dir / f"counted_{Path(str(source)).stem}.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_vid), fourcc, fps, (w, h))
        print(f"Writing annotated video to: {out_vid}")
    else:
        print("Live webcam started. Press 's' to save a snapshot, 'q' to quit.")

    snap_idx = 1
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            result = detector.detect(
                frame,
                conf_threshold=args.conf,
                iou_threshold=args.iou,
                use_tiling=not args.no_tiling,
                tile_size=args.tile_size,
                tile_overlap=args.overlap,
                include_full_image=not args.no_full_frame,
            )
            annotated = annotate_image(frame, result)

            if writer is not None:
                writer.write(annotated)

            if is_webcam or args.show:
                cv2.imshow("Tiny Mechanical Parts Counter (q=quit, s=save)", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("s"):
                    snap_path = output_dir / f"snapshot_{snap_idx:03d}.jpg"
                    cv2.imwrite(str(snap_path), annotated)
                    print(f"Saved snapshot: {snap_path} (TOTAL={result['total_count']})")
                    snap_idx += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Detect and count tiny mechanical components on Windows CPU."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=root / "models" / "best.onnx",
        help="Path to exported ONNX model from Google Colab (default: models/best.onnx)",
    )
    parser.add_argument(
        "--meta",
        type=Path,
        default=None,
        help="Path to model_meta.json (auto-detected next to best.onnx by default)",
    )
    parser.add_argument(
        "--source",
        required=True,
        help="Image file, folder of images, video file, or webcam index (e.g. 0)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "outputs",
        help="Directory to save annotated outputs and CSV/JSON reports",
    )
    parser.add_argument("--conf", type=float, default=0.35, help="Confidence threshold (default: 0.35)")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold (default: 0.45)")
    parser.add_argument("--tile-size", type=int, default=640, help="SAHI tile size in pixels (default: 640)")
    parser.add_argument("--overlap", type=float, default=0.25, help="SAHI tile overlap ratio (default: 0.25)")
    parser.add_argument("--no-tiling", action="store_true", help="Disable SAHI tiling (faster for webcam)")
    parser.add_argument("--no-full-frame", action="store_true", help="Skip full-frame merge pass when tiling")
    parser.add_argument("--backend", choices=["auto", "onnxruntime", "opencv"], default="auto")
    parser.add_argument("--hide-labels", action="store_true", help="Hide class name & confidence text")
    parser.add_argument("--hide-numbers", action="store_true", help="Hide #1, #2 part numbering")
    parser.add_argument("--show", action="store_true", help="Preview video window while processing")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    detector = TinyPartDetector(
        model_path=args.model,
        meta_path=args.meta,
        backend=args.backend,
    )

    if args.source.isdigit():
        process_stream(detector, int(args.source), args.output, args)
        return

    src = Path(args.source)
    if not src.exists():
        raise FileNotFoundError(f"Source not found: {src}")

    if src.is_dir():
        images = sorted([p for p in src.rglob("*") if p.suffix.lower() in IMAGE_EXTS])
        if not images:
            raise RuntimeError(f"No images found inside folder: {src}")
        process_images(detector, images, args.output, args)
    elif src.suffix.lower() in IMAGE_EXTS:
        process_images(detector, [src], args.output, args)
    elif src.suffix.lower() in VIDEO_EXTS:
        process_stream(detector, str(src), args.output, args)
    else:
        raise ValueError(f"Unsupported source format: {src}")


if __name__ == "__main__":
    main()
