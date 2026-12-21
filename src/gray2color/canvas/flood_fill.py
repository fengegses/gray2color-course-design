"""洪水填充模块:用新颜色替换种子像素所在的整块连通区域。

基于 region_grow 实现:先从种子像素生长出颜色相似区域
(收集与种子色距离不超过容差的连通像素),再把该区域的全部
像素一次性替换为 new_color。
"""

import numpy as np

from .region_grow import region_grow


def flood_fill(image, seed, new_color, tolerance=10.0, connectivity=4):
    """洪水填充:将种子像素所在区域的颜色替换为 new_color。

    :param image: 原图像,(H, W) 灰度或 (H, W, C) 彩色
    :param seed: 种子像素坐标 (y, x),行在前、列在后
    :param new_color: 填充颜色,通道数应与图像一致
        (灰度图为标量,彩色图为长度 C 的序列)
    :param tolerance: 区域增长的颜色相似阈值,透传给 region_grow
    :param connectivity: 连通模式(4 或 8),透传给 region_grow
    :return: 元组 (填充后的图像, 区域掩码);图像统一为 float32,
        掩码为 (H, W) 布尔数组
    """
    # 转为 float32 并复制:避免就地修改传入的原图像
    img = np.asarray(image, dtype=np.float32).copy()
    # 第一步:从种子生长出颜色相似的连通区域
    mask = region_grow(img, seed, tolerance, connectivity)
    # 第二步:布尔索引批量替换,区域内所有像素置为新颜色
    img[mask] = np.asarray(new_color, dtype=np.float32)
    return img, mask