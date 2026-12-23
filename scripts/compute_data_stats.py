"""统计训练集 LAB 分量分布，写入 configs/data_stats.json。

逐张读取 data/processed/pairs/train 下的 *_color.png，经 letterbox
缩放到 256x256 后转换到 CIELAB 色彩空间，对 L/a/b 三个通道做稀疏采样
（每 64 个像素取 1 个，降低耗时），汇总均值、标准差、极值与分位数。

结果供 zscore 归一化（data/normalize.py 的 zscore_normalize）使用，
需在项目根目录下运行：python scripts/compute_data_stats.py
"""

import json
from pathlib import Path

import cv2
import numpy as np

from gray2color.color.rgb_xyz_lab import rgb_to_lab
from gray2color.data.transforms import resize_pair
from gray2color.math_core.stats import percentiles


def main():
    # 定位训练集彩色图（与 ColorizationPairDataset 的命名约定一致）
    root = Path("data/processed/pairs/train")
    files = sorted(root.glob("*_color.png"))
    if not files:
        raise SystemExit("no train pairs found")

    values = []
    for p in files:
        # OpenCV 读图为 BGR uint8，转成 [0, 1] 的 RGB float32
        # imread 失败时返回 None，先检查再转换，避免 cvtColor 收到空图像
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is None:
            raise SystemExit(f"failed to read image: {p}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        # 统一尺寸，使所有样本的统计口径一致
        rgb = resize_pair(rgb, 256)
        lab = rgb_to_lab(rgb)
        # 稀疏采样降低耗时：每 64 个像素取 1 个 (N*H*W/64, 3)
        values.append(lab.reshape(-1, 3)[::64])

    # 拼接所有样本的采样点，按通道统计
    data = np.concatenate(values, axis=0)
    out = {}
    for i, ch in enumerate(["L", "a", "b"]):
        x = data[:, i]
        out[ch] = {
            "mean": float(x.mean()),
            "std": float(x.std()),
            "min": float(x.min()),
            "max": float(x.max()),
            "percentiles": percentiles(x),
        }

    # 写入配置文件（目录不存在则创建）
    Path("configs").mkdir(exist_ok=True)
    Path("configs/data_stats.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("saved configs/data_stats.json")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()