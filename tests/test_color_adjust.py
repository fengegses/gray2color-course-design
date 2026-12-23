"""canvas.color_adjust 选区色彩调整纯函数测试。

覆盖三个调整函数的核心保证:
- 纯函数:输入不被原地修改,输出为新数组且 dtype 为 float32;
- 恒等参数:brightness=0/contrast=1、hue/scale 全 1、levels 默认,
  输出近似等于输入(atol=1e-4);
- 选区语义:mask 外逐像素与输入相同(array_equal),mask 内发生变化;
- 公式正确性:brightness 已知像素手算、hue 旋转对纯红像素、
  levels 端点映射与 gamma 2 时 0.25 -> 0.5;
- 容错:非 (H,W,3)/非 float32 输入、mask 形状不匹配、
  非法 contrast/saturation_scale/value_scale/gamma/in_white 均抛 ValueError。

输入约定与项目一致:值域 [0, 1] 的 float32 RGB 图像。
"""

import numpy as np
import pytest

from gray2color.canvas.color_adjust import (
    adjust_brightness_contrast,
    adjust_hsv,
    adjust_levels,
)


# ---------------- 恒等参数 ----------------


def test_identity_params_match_input():
    """测试恒等参数下三个函数输出近似等于输入(atol=1e-4)。

    brightness=0/contrast=1、hue_shift=0/scales=1、levels 全默认,
    均应为恒等变换;mask=None 表示全图生效。
    """
    rgb = np.random.default_rng(0).random((8, 8, 3)).astype(np.float32)
    # 恒等变换在 float32 管线上有微小误差,用 1e-4 容差比对
    assert np.allclose(adjust_brightness_contrast(rgb), rgb, atol=1e-4)
    assert np.allclose(adjust_hsv(rgb), rgb, atol=1e-4)
    assert np.allclose(adjust_levels(rgb), rgb, atol=1e-4)


# ---------------- 选区语义 ----------------


def test_mask_outside_untouched_inside_changed():
    """测试 mask 外逐像素不变、mask 内发生变化。

    左半为选区,亮度 +0.5 对暗色像素效果显著:
    选区内被改动,选区外与输入 array_equal(逐位相同)。
    """
    rgb = np.full((6, 6, 3), 0.2, np.float32)
    mask = np.zeros((6, 6), bool)
    mask[:, :3] = True  # 左半选区
    out = adjust_brightness_contrast(rgb, brightness=0.5, mask=mask)
    # 选区外逐像素相同
    assert np.array_equal(out[:, 3:], rgb[:, 3:])
    # 选区内发生变化:0.2 + 0.5 = 0.7
    assert np.allclose(out[:, :3], 0.7)


# ---------------- 公式正确性 ----------------


def test_brightness_known_pixel_formula():
    """测试 brightness=0.1 对已知像素符合 clip(rgb + 0.1) 公式。

    - 0.3 -> 0.4(未越界);
    - 0.95 -> 1.0(越界被 clip 到上界)。
    """
    rgb = np.full((1, 1, 3), 0.3, np.float32)
    out = adjust_brightness_contrast(rgb, brightness=0.1)
    assert np.allclose(out, 0.4)
    # 越界像素被钳制到 [0, 1]
    rgb2 = np.full((1, 1, 3), 0.95, np.float32)
    out2 = adjust_brightness_contrast(rgb2, brightness=0.1)
    assert np.allclose(out2, 1.0)


def test_hue_shift_changes_pure_red_and_stays_in_range():
    """测试 hue_shift 对纯红像素产生变化且输出仍在 [0, 1]。

    纯红 H=0 旋转 60 度后为黄色 (1, 1, 0);
    随机图像整体旋转后仍在合法值域内。
    """
    red = np.zeros((2, 2, 3), np.float32)
    red[..., 0] = 1.0  # 纯红
    out = adjust_hsv(red, hue_shift_deg=60.0)
    # HSV->RGB 往返有 float32 微小舍入(如 B 通道 ~1.2e-7),用 atol 比对
    assert np.allclose(out[..., :2], 1.0, atol=1e-6)   # 黄色 (R=1, G=1)
    assert np.allclose(out[..., 2], 0.0, atol=1e-6)    # B 通道保持 0
    assert not np.allclose(out, red)       # 确实发生变化
    # 随机图上旋转后仍在 [0, 1]
    rgb = np.random.default_rng(1).random((8, 8, 3)).astype(np.float32)
    out2 = adjust_hsv(rgb, hue_shift_deg=137.0)
    assert out2.min() >= 0.0 and out2.max() <= 1.0


def test_levels_endpoint_mapping_and_gamma():
    """测试 levels 端点映射与 gamma 校正公式。

    - in_black=0.2, in_white=0.8 时:0.2->0, 0.8->1, 0.5->0.5;
    - gamma=2 时按 x**(1/gamma):0.25 -> 0.5。
    """
    # 端点映射:裁剪归一后 0.2->0、0.8->1,中点 0.5 保持
    vals = np.array([[[0.2, 0.8, 0.5]]], np.float32)
    out = adjust_levels(vals, in_black=0.2, in_white=0.8)
    assert np.allclose(out[..., 0], 0.0)
    assert np.allclose(out[..., 1], 1.0)
    assert np.allclose(out[..., 2], 0.5)
    # gamma=2:0.25 ** (1/2) = 0.5
    out2 = adjust_levels(np.full((1, 1, 3), 0.25, np.float32), gamma=2.0)
    assert np.allclose(out2, 0.5)


# ---------------- 纯函数保证 ----------------


def test_inputs_not_modified_in_place():
    """测试三个函数均不原地修改输入。

    调用前后输入数组逐位相同;输出是新数组(不与输入共享内存)。
    """
    rgb = np.random.default_rng(2).random((5, 5, 3)).astype(np.float32)
    snapshot = rgb.copy()
    outs = [
        adjust_brightness_contrast(rgb, brightness=0.3),
        adjust_hsv(rgb, hue_shift_deg=45.0),
        adjust_levels(rgb, gamma=1.5),
    ]
    assert np.array_equal(rgb, snapshot)   # 输入未被修改
    for out in outs:
        assert out.dtype == np.float32
        assert not np.shares_memory(out, rgb)  # 返回的是新数组


# ---------------- 容错 ----------------


def test_invalid_rgb_raises():
    """测试非法 rgb 形状与 dtype 抛 ValueError。

    - (H, W) 灰度与 (H, W, 4) 带 alpha 均拒绝;
    - 约定严格 float32:float64 / uint8 输入拒绝。
    """
    good = np.zeros((4, 4, 3), np.float32)
    with pytest.raises(ValueError):
        adjust_brightness_contrast(np.zeros((4, 4), np.float32))
    with pytest.raises(ValueError):
        adjust_levels(np.zeros((4, 4, 4), np.float32))
    with pytest.raises(ValueError):
        adjust_hsv(np.zeros((4, 4, 3), np.float64))
    with pytest.raises(ValueError):
        adjust_brightness_contrast(np.zeros((4, 4, 3), np.uint8))


def test_mask_shape_mismatch_raises():
    """测试 mask 形状与图像不匹配抛 ValueError。

    三个函数对同一种形状错误(行列数不符)均拒绝;
    形状正确时正常返回(对照组)。
    """
    rgb = np.zeros((4, 4, 3), np.float32)
    with pytest.raises(ValueError):
        adjust_brightness_contrast(rgb, mask=np.zeros((5, 4), bool))
    with pytest.raises(ValueError):
        adjust_hsv(rgb, mask=np.zeros((4, 5), bool))
    with pytest.raises(ValueError):
        adjust_levels(rgb, mask=np.zeros((4,), bool))
    # 对照组:形状正确的 mask 正常返回
    assert adjust_brightness_contrast(rgb, mask=np.zeros((4, 4), bool)).shape == (4, 4, 3)


def test_invalid_scalar_params_raise():
    """测试非法标量参数抛 ValueError。

    - contrast / saturation_scale / value_scale 必须 >= 0(负值拒绝);
    - gamma 必须 > 0(0 与负值拒绝);
    - in_white 必须 > in_black(相等与倒挂均拒绝)。
    """
    rgb = np.zeros((4, 4, 3), np.float32)
    with pytest.raises(ValueError):
        adjust_brightness_contrast(rgb, contrast=-0.5)
    with pytest.raises(ValueError):
        adjust_hsv(rgb, saturation_scale=-1.0)
    with pytest.raises(ValueError):
        adjust_hsv(rgb, value_scale=-0.1)
    with pytest.raises(ValueError):
        adjust_levels(rgb, gamma=0.0)
    with pytest.raises(ValueError):
        adjust_levels(rgb, gamma=-2.0)
    with pytest.raises(ValueError):
        adjust_levels(rgb, in_black=0.5, in_white=0.5)   # 相等:非法
    with pytest.raises(ValueError):
        adjust_levels(rgb, in_black=0.8, in_white=0.2)   # 倒挂:非法
