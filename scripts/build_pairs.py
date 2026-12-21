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
    # 全局图像上限与单来源上限:通过 --max-per-category 控制
    # COCO 与壁纸的比例(例如 280/120 约为 70%/30%,偏写实训练)
    ap.add_argument("--max-images", type=int, default=None)
    ap.add_argument("--max-per-category", type=int, default=None)
    args = ap.parse_args()

    raw = Path(args.raw)
    out = Path(args.out)

    # 按父目录(来源)分组:category 即 raw 下的第一级目录名
    # 如 coco / wallpaper,便于后续按来源统计损失与视觉效果
    by_category: dict[str, list[Path]] = {}
    for p in sorted(raw.rglob("*")):
        if p.suffix.lower() not in IMG_EXTS:
            continue
        rel = p.relative_to(raw)
        category = rel.parts[0] if len(rel.parts) > 1 else "unknown"
        by_category.setdefault(category, []).append(p)
    if not by_category:
        raise SystemExit(f"No images found in {raw}")

    rng = random.Random(args.seed)

    # 1) 每个来源先各自打乱并截断到 --max-per-category
    for category, paths in by_category.items():
        rng.shuffle(paths)
        if args.max_per_category is not None:
            paths = paths[: args.max_per_category]
        by_category[category] = paths

    # 2) 各来源按 train/val 比例独立划分,保证每个 split 都同时
    #    包含 COCO 与壁纸;剩余部分全部作为 test
    splits: dict[str, list[Path]] = {"train": [], "val": [], "test": []}
    for category, paths in sorted(by_category.items()):
        n = len(paths)
        n_train = int(n * args.train)
        n_val = int(n * args.val)
        splits["train"].extend(paths[:n_train])
        splits["val"].extend(paths[n_train:n_train + n_val])
        splits["test"].extend(paths[n_train + n_val:])

    # 3) 全局上限 --max-images:打乱后截断(优先保留 train)
    rng.shuffle(splits["train"])
    rng.shuffle(splits["val"])
    rng.shuffle(splits["test"])
    if args.max_images is not None:
        order = ["train", "val", "test"]
        # 按 train > val > test 的顺序填满预算
        budget = args.max_images
        for split in order:
            take = min(len(splits[split]), budget)
            splits[split] = splits[split][:take]
            budget -= take
            if budget <= 0:
                break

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

            rel = p.relative_to(raw)
            category = rel.parts[0] if len(rel.parts) > 1 else "unknown"

            manifest.append({
                "split": split,
                "stem": stem,
                "category": category,   # coco 或 wallpaper
                "original": str(p),
                "width": rgb.shape[1],
                "height": rgb.shape[0],
            })

    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["split", "stem", "category", "original", "width", "height"]
        )
        writer.writeheader()
        writer.writerows(manifest)

    print("Done:", len(manifest), "pairs ->", out)


if __name__ == "__main__":
    main()