# -*- coding: utf-8 -*-
"""Package crop_yolo (v1) into a Roboflow-importable YOLOv8 dataset.

Resolves the symlinked images to real bytes, keeps the existing YOLO boxes as
pre-annotations, writes the standard train/ + valid/ + data.yaml layout, and
zips it for upload to Roboflow.

Run:  .venv/bin/python scripts/build_roboflow_dataset.py
Out:  crop_roboflow_v1/  and  crop_roboflow_v1.zip
"""
from __future__ import annotations

import argparse
import os
import shutil
import zipfile
from pathlib import Path

import cv2

SRC = Path("crop_yolo")
OUT = Path("crop_roboflow_v1")
SPLITS = {"train": "train", "val": "valid"}  # YOLO name -> Roboflow name


def _copy_image(real: Path, dst: Path, max_side: int):
    """Copy image, downscaling so the long side <= max_side (0 = keep full)."""
    if max_side <= 0:
        shutil.copyfile(real, dst)
        return
    im = cv2.imread(str(real))
    if im is None:  # unreadable -> fall back to raw copy
        shutil.copyfile(real, dst)
        return
    h, w = im.shape[:2]
    s = max(h, w)
    if s > max_side:
        scale = max_side / s
        im = cv2.resize(im, (round(w * scale), round(h * scale)),
                        interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(dst), im, [cv2.IMWRITE_JPEG_QUALITY, 92])


def build(max_side: int = 2560):
    if OUT.exists():
        shutil.rmtree(OUT)
    total_img = 0
    total_box = 0
    missing = []
    for yolo_split, rf_split in SPLITS.items():
        img_dir = SRC / "images" / yolo_split
        lbl_dir = SRC / "labels" / yolo_split
        out_img = OUT / rf_split / "images"
        out_lbl = OUT / rf_split / "labels"
        out_img.mkdir(parents=True, exist_ok=True)
        out_lbl.mkdir(parents=True, exist_ok=True)

        for link in sorted(img_dir.glob("*.jpg")):
            stem = link.stem
            real = Path(os.path.realpath(link))
            lbl = lbl_dir / f"{stem}.txt"
            if not real.exists():
                missing.append(f"image:{stem}")
                continue
            if not lbl.exists():
                missing.append(f"label:{stem}")
                continue
            _copy_image(real, out_img / f"{stem}.jpg", max_side)
            shutil.copyfile(lbl, out_lbl / f"{stem}.txt")
            total_img += 1
            total_box += sum(
                1 for ln in lbl.read_text().splitlines() if ln.strip()
            )

    (OUT / "data.yaml").write_text(
        "train: ../train/images\n"
        "val: ../valid/images\n"
        "\n"
        "nc: 1\n"
        "names: ['wing']\n"
    )

    # Zip for upload
    zip_path = Path(f"{OUT}.zip")
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(OUT.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(OUT.parent))

    print(f"images packaged : {total_img}")
    print(f"total wing boxes: {total_box}")
    print(f"missing/skipped : {len(missing)}")
    for m in missing[:10]:
        print("  -", m)
    print(f"folder          : {OUT.resolve()}")
    print(f"zip             : {zip_path.resolve()}  "
          f"({zip_path.stat().st_size/1e6:.1f} MB)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-side", type=int, default=2560,
                    help="downscale long side to this many px (0 = full res)")
    a = ap.parse_args()
    build(max_side=a.max_side)
