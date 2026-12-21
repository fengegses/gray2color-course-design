"""PyTorch 数据集模块:灰度转彩色(colorization)训练数据加载。

本模块实现 ColorizationPairDataset,按照数据集目录约定
(root/train/、root/val/ ... 下存放 *_color.png 彩色图片)读取图像,
经增强流水线 transforms.augment_pair 与归一化工具 normalize 处理后,
输出 PyTorch 张量对:

- 输入: 归一化亮度 L,形状 (1, H, W),值域 [-1, 1];
- 目标: 归一化色度 a/b,形状 (2, H, W),值域 [-1, 1]。

可直接用于 torch.utils.data.DataLoader 组装训练/验证批次。
"""

from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

# 同包内的归一化与增强工具(见 normalize.py / transforms.py)
from .normalize import normalize_l, normalize_ab
from .transforms import augment_pair


class ColorizationPairDataset(Dataset):
    """灰度转彩色配对数据集。

    以 *_color.png 彩色图像作为样本来源:每张图经 RGB->LAB 拆分后,
    L 通道充当网络的灰度输入, a/b 通道充当需要学习的色彩目标。

    :param root: 数据集根目录,其下按 split 子目录存放图片
    :param split: 数据划分名称(train/val/test 等),默认 "train"
    :param size: 输出图像边长,默认 256
    :param augment: 是否启用数据增强,默认 True
    :param seed: 随机种子,用于可复现的逐样本增强,默认 42
    """

    def __init__(self, root, split="train", size=256, augment=True, seed=42):
        # 拼接根目录与划分子目录,如 data/Celeba/train
        self.root = Path(root) / split
        # 收集所有彩色样本文件;sorted 保证顺序确定,
        # 使 seed + idx 的逐样本随机增强在不同运行间可复现
        self.files = sorted(self.root.glob("*_color.png"))
        self.size = size
        self.augment = augment
        self.seed = seed

    def __len__(self):
        """返回数据集样本总数(Dataset 协议要求)。"""
        return len(self.files)

    def __getitem__(self, idx):
        """读取第 idx 个样本,返回 (L, ab) 两个归一化张量。

        处理流程:
        1. 用 OpenCV 读取图像(注意 OpenCV 默认按 BGR 存储);
        2. 转为 RGB 并归一化到 [0, 1] 浮点;
        3. 以 seed + idx 构造逐样本确定性随机数生成器,
           保证同一样本的增强结果可复现(尤其适配多进程 DataLoader);
        4. 经 augment_pair 增强并拆分出 L / a-b 通道;
        5. 归一化到 [-1, 1] 并整理为通道在前的张量布局。

        :param idx: 样本索引
        :return: 元组 (L_tensor, ab_tensor):
            - L:  (1, size, size) float32,归一化亮度输入
            - ab: (2, size, size) float32,归一化色度目标
        """
        # 第 1 步:定位样本文件并用 OpenCV 读取(返回 uint8 BGR 图)
        p = self.files[idx]
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        # imread 失败时返回 None(文件缺失/损坏/无法解码),
        # 显式检查既消除类型收窄问题,也给出清晰的错误定位
        if bgr is None:
            raise FileNotFoundError(f"无法读取图像文件: {p}")
        # 第 2 步:BGR -> RGB,并除以 255 归一化到 [0, 1] 的 float32
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        # 第 3 步:逐样本确定性 RNG(全局 seed + 样本索引),
        # 同一 idx 无论何时读取都得到相同的增强结果
        rng = np.random.default_rng(self.seed + idx)
        # 第 4 步:增强并拆分;丢弃返回的 RGB 原图(此处仅需要 L/ab)
        L, ab, _ = augment_pair(rgb, self.size, self.augment, rng)

        # 第 5 步:归一化 + 整理为 PyTorch 常用的通道在前布局
        # L: [0, 100] -> [-1, 1],[None, ...] 增加通道维 -> (1, H, W)
        L = normalize_l(L)[None, ...]           # 1,H,W
        # ab: [-128, 128] -> [-1, 1],(H, W, 2) 转置为通道在前 -> (2, H, W)
        ab = np.transpose(normalize_ab(ab), (2, 0, 1))  # 2,H,W

        # 转为 float32 torch 张量并返回训练对
        return (
            torch.from_numpy(L.astype(np.float32)),
            torch.from_numpy(ab.astype(np.float32)),
        )