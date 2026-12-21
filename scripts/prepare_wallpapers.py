import argparse
from pathlib import Path

import cv2

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def center_crop_square(img, size=512):
    h, w = img.shape[:2]
    side = min(h, w)
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    crop = img[y0:y0 + side, x0:x0 + side]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="壁纸原始文件夹")
    ap.add_argument("--dst", required=True, help="输出文件夹")
    ap.add_argument("--size", type=int, default=512)
    args = ap.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)

    count = 0
    for p in sorted(src.rglob("*")):
        if p.suffix.lower() not in IMG_EXTS:
            continue

        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            print("skip unreadable:", p)
            continue

        out = center_crop_square(img, args.size)
        out_name = f"wallpaper_{count:06d}.jpg"
        cv2.imwrite(str(dst / out_name), out, [cv2.IMWRITE_JPEG_QUALITY, 92])
        count += 1

    print(f"Done: {count} wallpapers -> {dst}")


if __name__ == "__main__":
    main()