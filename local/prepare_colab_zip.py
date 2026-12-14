"""
Packages all photos inside data/raw_images/ into data/raw_images.zip
ready to upload directly into the Google Colab GPU notebook.

Run:
    python local/prepare_colab_zip.py
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import cv2

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    raw_dir = root / "data" / "raw_images"
    out_zip = root / "data" / "raw_images.zip"

    raw_dir.mkdir(parents=True, exist_ok=True)
    images = sorted([p for p in raw_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS])

    if not images:
        print(f"[WARN] No images found in {raw_dir}. Add your photos there first!")
        return

    valid = []
    for p in images:
        img = cv2.imread(str(p))
        if img is None:
            print(f"[SKIP] Unreadable image: {p}")
            continue
        valid.append((p, img.shape[1], img.shape[0]))

    MAX_SIDE = 1280  # Keeps full detail for imgsz=1024 while shrinking 4MB phone photos ~7x
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for p, w, h in valid:
            if max(w, h) > MAX_SIDE:
                img = cv2.imread(str(p))
                scale = MAX_SIDE / max(w, h)
                resized = cv2.resize(
                    img,
                    (int(round(w * scale)), int(round(h * scale))),
                    interpolation=cv2.INTER_AREA,
                )
                ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                if ok:
                    zf.writestr(f"{p.stem}.jpg", buf.tobytes())
                    continue
            zf.write(p, arcname=p.name)

    size_mb = out_zip.stat().st_size / (1024 * 1024)
    print(f"Packaged {len(valid)} valid image(s) -> {out_zip} ({size_mb:.2f} MB)")
    if len(valid) < 25:
        print(
            f"[TIP] You currently have {len(valid)} photo(s). "
            "Aim for 30-60 photos (including multiple components per photo, both blue-side "
            "and ceramic-white-side up, and dense clusters) before training in Colab!"
        )
    else:
        print("Ready! Upload data/raw_images.zip in Section 3 of the Colab notebook.")


if __name__ == "__main__":
    main()
