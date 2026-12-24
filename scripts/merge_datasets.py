"""Merge several Roboflow YOLO-seg exports into one single-class dataset.

Changes from v1:
  * class name is `particle` (generic), written once in data.yaml
  * near-duplicate images ACROSS splits are detected with a perceptual hash and
    removed from valid/test (Roboflow exports often contain augmented copies, which
    leak training images into evaluation and inflate mAP)
  * a per-domain, per-split summary is written to dataset_summary.csv

    python scripts/merge_datasets.py
"""

from __future__ import annotations

import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

SOURCES = [
    ("tem", Path("datasets/Bio-nanoparticle.v2i.yolov8")),
    ("sem", Path("datasets/Nanoparticles.v7i.yolov8")),
    ("fluor", Path("datasets/particles.v1i.yolov8")),
    ("optical", Path("datasets/particles.v2i.yolov8")),
]
OUT_DIR = Path("datasets/multidomain_v2")
SPLITS = ["train", "valid", "test"]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
HASH_MAX_DIST = 4  # bits out of 64; ≤4 ≈ same picture after flips/brightness changes


def clean_polygon_label(src_label: Path) -> list[str]:
    """Keep valid polygons (≥3 points, even number of coords, coords in [0, 1]) and remap to class 0."""
    lines: list[str] = []
    if not src_label.exists():
        return lines
    for raw in src_label.read_text(encoding="utf-8").splitlines():
        parts = raw.split()
        coords = parts[1:]
        if len(coords) < 6 or len(coords) % 2:
            continue
        vals = np.array(coords, float)
        if (vals < 0).any() or (vals > 1).any():
            continue
        lines.append("0 " + " ".join(coords))
    return lines


def dhash(path: Path) -> int:
    """64-bit difference hash, invariant to the horizontal/vertical flips Roboflow applies."""
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    variants = [g, cv2.flip(g, 0), cv2.flip(g, 1), cv2.flip(g, -1)]
    hashes = []
    for v in variants:
        s = cv2.resize(v, (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
        bits = (s[:, 1:] > s[:, :-1]).flatten()
        hashes.append(int("".join("1" if b else "0" for b in bits), 2))
    return min(hashes)


def main() -> None:
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    records = []
    train_hashes: list[int] = []

    for split in SPLITS:  # train first, so valid/test can be checked against it
        (OUT_DIR / split / "images").mkdir(parents=True, exist_ok=True)
        (OUT_DIR / split / "labels").mkdir(parents=True, exist_ok=True)
        for tag, root in SOURCES:
            img_dir, lbl_dir = root / split / "images", root / split / "labels"
            if not img_dir.exists():
                continue
            for img in sorted(img_dir.iterdir()):
                if img.suffix.lower() not in IMG_EXTS:
                    continue
                labels = clean_polygon_label(lbl_dir / f"{img.stem}.txt")
                if not labels:
                    continue
                h = dhash(img)
                if split == "train":
                    train_hashes.append(h)
                elif any(bin(h ^ t).count("1") <= HASH_MAX_DIST for t in train_hashes):
                    records.append(
                        {
                            "split": split,
                            "domain": tag,
                            "image": img.name,
                            "status": "dropped: near-duplicate of a train image",
                        }
                    )
                    continue
                stem = f"{tag}_{img.stem}"
                shutil.copy2(img, OUT_DIR / split / "images" / f"{stem}{img.suffix}")
                (OUT_DIR / split / "labels" / f"{stem}.txt").write_text("\n".join(labels) + "\n", encoding="utf-8")
                records.append(
                    {"split": split, "domain": tag, "image": img.name, "status": "kept", "instances": len(labels)}
                )

    (OUT_DIR / "data.yaml").write_text(
        f"path: {OUT_DIR.resolve()}\ntrain: train/images\nval: valid/images\ntest: test/images\n\nnames:\n  0: particle\n",
        encoding="utf-8",
    )
    df = pd.DataFrame(records)
    df.to_csv(OUT_DIR / "dataset_summary.csv", index=False)
    kept = df[df.status == "kept"]
    print(kept.pivot_table(index="domain", columns="split", values="instances", aggfunc=["count", "sum"], fill_value=0))
    leaks = df[df.status != "kept"]
    print(f"\nDropped {len(leaks)} valid/test images that duplicate a train image.")


if __name__ == "__main__":
    main()
