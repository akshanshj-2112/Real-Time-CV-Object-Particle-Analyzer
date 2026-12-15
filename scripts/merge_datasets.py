from pathlib import Path
import shutil

SOURCES = [
    ("tem", Path("datasets/Bio-nanoparticle.v2i.yolov8")),
    ("sem", Path("datasets/Nanoparticles.v7i.yolov8")),
    ("fluor", Path("datasets/particles.v1i.yolov8")),
    ("optical", Path("datasets/particles.v2i.yolov8")),
]
OUT_DIR = Path("datasets/multidomain_v2")
SPLITS = ["train", "valid", "test"]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def clean_polygon_label(src_label: Path) -> list[str]:
    """Remap all valid polygon segmentation lines to class 0."""
    valid_lines: list[str] = []
    if not src_label.exists():
        return valid_lines

    for raw in src_label.read_text(encoding="utf-8").splitlines():
        parts = raw.strip().split()
        # A valid YOLO-seg polygon needs class_id + at least 3 (x, y) pairs (7+ tokens, even coords)
        if len(parts) >= 7 and (len(parts) - 1) % 2 == 0:
            parts[0] = "0"
            valid_lines.append(" ".join(parts))
    return valid_lines


def main() -> None:
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)

    counts = {split: {tag: 0 for tag, _ in SOURCES} | {"polygons": 0} for split in SPLITS}

    for split in SPLITS:
        out_img_dir = OUT_DIR / split / "images"
        out_lbl_dir = OUT_DIR / split / "labels"
        out_img_dir.mkdir(parents=True, exist_ok=True)
        out_lbl_dir.mkdir(parents=True, exist_ok=True)

        for tag, src_root in SOURCES:
            img_dir = src_root / split / "images"
            lbl_dir = src_root / split / "labels"
            if not img_dir.exists():
                continue

            for img_path in sorted(img_dir.iterdir()):
                if img_path.suffix.lower() not in IMG_EXTS:
                    continue

                lbl_path = lbl_dir / f"{img_path.stem}.txt"
                cleaned = clean_polygon_label(lbl_path)
                if not cleaned:
                    continue

                new_stem = f"{tag}_{img_path.stem}"
                shutil.copy2(img_path, out_img_dir / f"{new_stem}{img_path.suffix}")
                (out_lbl_dir / f"{new_stem}.txt").write_text("\n".join(cleaned) + "\n", encoding="utf-8")

                counts[split][tag] += 1
                counts[split]["polygons"] += len(cleaned)

    yaml_text = (
        f"path: {OUT_DIR.resolve()}\n"
        "train: train/images\n"
        "val: valid/images\n"
        "test: test/images\n\n"
        "nc: 1\n"
        "names: ['Nanoparticle']\n"
    )
    (OUT_DIR / "data.yaml").write_text(yaml_text, encoding="utf-8")

    print("Merged dataset ready:", OUT_DIR.resolve())
    for split, c in counts.items():
        summary = " | ".join(f"{tag.upper()}: {c[tag]:3d}" for tag, _ in SOURCES)
        print(f"  {split:5s} -> {summary} | Total polygons: {c['polygons']}")


if __name__ == "__main__":
    main()