"""数学基础层与数据增强的单元测试。

覆盖本批次新增/更新的模块：
- math_core/linalg.py:    仿射矩阵构造与应用、线性方程组求解；
- math_core/stats.py:     逐轴均值/方差/标准差、分位数、协方差矩阵；
- math_core/interpolate.py: 手写双三次插值（形状与常量保持性）；
- data/normalize.py:      Z-score 归一化与反归一化的互逆性；
- data/transforms.py:     augment_pair 的输入/标签同步与值域约束。
"""

import numpy as np
import pytest

from gray2color.math_core.interpolate import bicubic_resize
from gray2color.math_core.linalg import affine_matrix, apply_affine, solve_linear
from gray2color.math_core.stats import mean_var_std, percentiles, covariance
from gray2color.data.normalize import zscore_normalize, zscore_denormalize
from gray2color.data.transforms import augment_pair, resize_pair


def test_bicubic_shape_and_constant():
    """双三次插值：输出形状正确，且常量图缩放后仍为常量（权重之和恒为 1）。"""
    img = np.full((10, 20, 3), 0.5, np.float32)
    out = bicubic_resize(img, 16, 16)
    assert out.shape == (16, 16, 3)
    # 立方卷积核满足单位分解（w0+w1+w2+w3 == 1），常量输入应原样保留
    assert np.allclose(out, 0.5, atol=1e-5)


def test_linalg_affine_and_solve():
    """仿射矩阵：90° 旋转把 (1, 0) 映到 (0, 1)；线性方程组求解正确。"""
    # 逆时针 90°：cos90≈0, sin90=1，矩阵为 [[0,-1,0],[1,0,0],[0,0,1]]
    M = affine_matrix(angle_deg=90.0, scale=1.0)
    pts = apply_affine([[1.0, 0.0]], M)
    assert np.allclose(pts, [[0.0, 1.0]], atol=1e-5)
    # 对角方程组：2*x0 = 4, 4*x1 = 8 => x = (2, 2)
    x = solve_linear([[2.0, 0.0], [0.0, 4.0]], [4.0, 8.0])
    assert np.allclose(x, [2.0, 2.0])


def test_stats_and_zscore_roundtrip():
    """统计量与 Z-score：均值/方差/标准差与 numpy 一致，分位数中点正确，
    协方差矩阵形状正确，且 Z-score 归一化与反归一化互逆。"""
    x = np.arange(10, dtype=np.float32)
    mean, var, std = mean_var_std(x)
    assert np.isclose(mean, x.mean())
    assert np.isclose(var, x.var())
    assert np.isclose(std, x.std())
    # 0..9 的中位数（50 分位）为 4.5
    p = percentiles(x)
    assert np.isclose(p[50], 4.5, atol=1e-5)
    # 两列完全相同的特征 => 协方差矩阵为 (2, 2)，对角线为各自方差
    cov = covariance(np.stack([x, x], axis=1))
    assert cov.shape == (2, 2)

    # Z-score 往返：(x - mean)/std 再 * std + mean 应还原 x
    z = zscore_normalize(x, mean, std)
    back = zscore_denormalize(z, mean, std)
    assert np.allclose(back, x, atol=1e-4)


def test_augment_pair_sync_and_ranges():
    """增强流水线：输出形状/值域正确，且 L、ab 与增强后 RGB 转 LAB 的结果同步。"""
    rng = np.random.default_rng(0)
    rgb = rng.random((427, 640, 3)).astype(np.float32)
    L, ab, rgb_aug = augment_pair(rgb, size=256, augment=True, rng=rng)
    assert L.shape == (256, 256)
    assert ab.shape == (256, 256, 2)
    assert rgb_aug.shape == (256, 256, 3)
    # 所有增强步骤最终都裁剪回 [0, 1]
    assert rgb_aug.min() >= 0.0 and rgb_aug.max() <= 1.0
    # 由同一 rgb_aug 转 LAB 应得到相同 L/ab（输入与标签同源，保证同步）
    from gray2color.color.rgb_xyz_lab import rgb_to_lab
    lab = rgb_to_lab(rgb_aug)
    assert np.allclose(L, lab[..., 0], atol=1e-3)
    assert np.allclose(ab, lab[..., 1:], atol=1e-3)