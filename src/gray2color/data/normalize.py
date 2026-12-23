"""LAB 色彩空间归一化工具模块。

本模块提供 CIELAB 色彩空间各分量(L 亮度通道与 a/b 色度通道)的
归一化与反归一化函数,用于灰度转彩色(gray2color)模型的数据预处理:

- 归一化:将原始 LAB 分量映射到 [-1, 1] 区间,便于神经网络训练;
- 反归一化:将网络输出的 [-1, 1] 区间数值还原为原始 LAB 取值范围,
  以便后续转换回 RGB 进行可视化或评估;
- Z-score 归一化/反归一化:基于数据集统计量(均值/标准差)的标准化,
  统计量由 scripts/compute_data_stats.py 生成,两者严格互逆。
"""

import numpy as np

# CIELAB 中 L 通道(亮度)的理论取值范围为 [0, 100],
# 因此归一化时以其最大值 100 作为缩放基准。
L_MAX = 100.0

# CIELAB 中 a/b 通道(色度)通常在 8 位量化下取值范围为 [-128, 127],
# 这里取绝对值上界 128 作为缩放基准。
AB_LIMIT = 128.0


def normalize_l(l):
    """将 L(亮度)通道从 [0, L_MAX] 归一化到 [-1, 1]。

    变换公式: l_norm = (l / L_MAX) * 2 - 1
    即先将 [0, L_MAX] 线性缩放到 [0, 1],再映射到 [-1, 1]。

    参数:
        l: 原始 L 通道值,可为标量或 ndarray(通常取值 [0, 100])。

    返回:
        归一化后的 float32 数组,元素位于 [-1, 1]。
    """
    # 统一转换为 float32 类型的 ndarray,保证后续数值运算精度一致
    l = np.asarray(l, dtype=np.float32)
    # 线性映射: [0, L_MAX] -> [0, 1] -> [-1, 1]
    return (l / L_MAX) * 2.0 - 1.0


def denormalize_l(l):
    """将归一化的 L 通道从 [-1, 1] 反归一化回 [0, L_MAX]。

    变换公式: l = (l_norm + 1) * 0.5 * L_MAX
    即 normalize_l 的逆变换。

    参数:
        l: 归一化的 L 通道值,取值 [-1, 1]。

    返回:
        反归一化后的 float32 数组,元素位于 [0, 100](理论上)。
    """
    l = np.asarray(l, dtype=np.float32)
    # 线性逆映射: [-1, 1] -> [0, 1] -> [0, L_MAX]
    return (l + 1.0) * 0.5 * L_MAX


def normalize_ab(ab):
    """将 a/b(色度)通道除以 AB_LIMIT 并裁剪到 [-1, 1]。

    变换公式: ab_norm = clip(ab / AB_LIMIT, -1, 1)
    注意:该函数会截断超出 [-AB_LIMIT, AB_LIMIT] 范围的值,
    因此与 denormalize_ab 并非严格互逆(超出范围的原始值无法还原)。

    参数:
        ab: 原始 a 或 b 通道值(通常取值 [-128, 127])。

    返回:
        归一化后的 float32 数组,元素位于 [-1, 1]。
    """
    ab = np.asarray(ab, dtype=np.float32)
    # 缩放到约 [-1, 1] 并裁剪,防止异常值破坏训练稳定性
    return np.clip(ab / AB_LIMIT, -1.0, 1.0)


def denormalize_ab(ab):
    """将归一化的 a/b 通道乘以 AB_LIMIT 还原为原始色度值。

    变换公式: ab = ab_norm * AB_LIMIT
    即 normalize_ab 的(近似)逆变换。

    参数:
        ab: 归一化的 a/b 通道值,取值 [-1, 1]。

    返回:
        反归一化后的 float32 数组,元素位于 [-128, 128]。
    """
    ab = np.asarray(ab, dtype=np.float32)
    # 逆缩放: [-1, 1] -> [-AB_LIMIT, AB_LIMIT]
    return ab * AB_LIMIT


def zscore_normalize(x, mean, std):
    """Z-score 标准化: x_norm = (x - mean) / std。

    与 Min-Max 归一化(固定映射到 [-1, 1])不同, Z-score 基于数据集
    统计量把数据变为均值 0、标准差 1 的分布, 保留原始分布形状,
    是神经网络训练常用的预处理方式。

    参数:
        x:   待归一化数组(如 LAB 的 L/a/b 通道)。
        mean: 该通道的数据集均值(来自 configs/data_stats.json)。
        std:  该通道的数据集标准差。

    返回:
        归一化后的 float32 数组。
    """
    x = np.asarray(x, dtype=np.float32)
    # max(std, 1e-6) 防止常数通道 std=0 导致除零
    return ((x - mean) / max(std, 1e-6)).astype(np.float32)


def zscore_denormalize(x, mean, std):
    """Z-score 反归一化: x = x_norm * std + mean(严格逆变换)。

    参数:
        x:   归一化后的数组。
        mean: 该通道的数据集均值。
        std:  该通道的数据集标准差。

    返回:
        还原后的 float32 数组(与 zscore_normalize 互逆)。
    """
    x = np.asarray(x, dtype=np.float32)
    return (x * std + mean).astype(np.float32)