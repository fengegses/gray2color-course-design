import argparse
import csv
import random
from pathlib import Path

import cv2
import numpy as np

from gray2color.color.gray import rgb_to_gray

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/images")
    ap.add_argument("--out", default="data/processed/pairs")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train", type=float, default=0.8)
    ap.add_argument("--val", type=float, default=0.1)
    args = ap.parse_args()

    raw = Path(args.raw)
    out = Path(args.out)

    files = sorted([p for p in raw.rglob("*") if p.suffix.lower() in IMG_EXTS])
    if not files:
        raise SystemExit(f"No images found in {raw}")

    rng = random.Random(args.seed)
    rng.shuffle(files)

    n = len(files)
    n_train = int(n * args.train)
    n_val = int(n * args.val)

    splits = {
        "train": files[:n_train],
        "val": files[n_train:n_train + n_val],
        "test": files[n_train + n_val:],
    }

    manifest = []

    for split, paths in splits.items():
        sdir = out / split
        sdir.mkdir(parents=True, exist_ok=True)

        for i, p in enumerate(paths):
            bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if bgr is None:
                print("skip unreadable:", p)
                continue

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            gray = rgb_to_gray(rgb)

            stem = f"{split}_{i:06d}"
            gray_u8 = np.clip(gray * 255.0, 0, 255).astype(np.uint8)

            cv2.imwrite(str(sdir / f"{stem}_gray.png"), gray_u8)
            cv2.imwrite(
                str(sdir / f"{stem}_color.png"),
                cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            )

            manifest.append({
                "split": split,
                "stem": stem,
                "original": str(p),
                "width": rgb.shape[1],
                "height": rgb.shape[0],
            })

    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["split", "stem", "original", "width", "height"]
        )
        writer.writeheader()
        writer.writerows(manifest)

    print("Done:", len(manifest), "pairs ->", out)


if __name__ == "__main__":
    main()