"""数据变换模块的单元测试。

重点覆盖 resize_pair 的 letterbox(等比缩放+居中填充)行为,
防止回归到"矩形图被强行拉伸成方形"的旧实现。
"""

import numpy as np
import cv2

from gray2color.data.transforms import resize_pair


def _make_rect(h, w):
    """生成带渐变内容的 (h, w, 3) uint8 矩形图(所有像素 > 0, 便于区分填充区)。"""
    ramp = np.linspace(1, 255, w, dtype=np.uint8)
    return np.stack([np.resize(ramp, (h, w))] * 3, axis=-1)


def test_letterbox_landscape_preserves_aspect():
    """640x427 横向矩形 -> 256x256: 内容区应为 171 行高(等比), 上下为黑边。"""
    rgb = _make_rect(427, 640)
    out = resize_pair(rgb, 256)

    # 输出仍是正方形,且 dtype 与输入一致
    assert out.shape == (256, 256, 3)
    assert out.dtype == np.uint8

    # 等比缩放: 427 * 256/640 = 170.88 -> 171 行内容
    row_has_content = (out.sum(axis=2) > 0).any(axis=1)
    assert row_has_content.sum() == 171

    # 居中填充: y0 = (256-171)//2 = 42, 上下填充区严格为零
    assert out[:42].sum() == 0
    assert out[213:].sum() == 0
    # 宽边(640)是长边,横向无填充
    assert out[:, 0].sum() != 0


def test_letterbox_portrait_preserves_aspect():
    """427x640 纵向矩形 -> 256x256: 内容区应为 171 列宽, 左右为黑边。"""
    rgb = _make_rect(640, 427)
    out = resize_pair(rgb, 256)

    assert out.shape == (256, 256, 3)
    col_has_content = (out.sum(axis=2) > 0).any(axis=0)
    assert col_has_content.sum() == 171

    # 居中填充: x0 = (256-171)//2 = 42, 左右填充区严格为零
    assert out[:, :42].sum() == 0
    assert out[:, 213:].sum() == 0
    # 高边(640)是长边,纵向无填充
    assert out[0].sum() != 0


def test_letterbox_square_input_no_padding():
    """方形输入不应产生任何填充带(缩放后铺满整个画布)。"""
    rgb = np.full((300, 300, 3), 200, np.uint8)
    out = resize_pair(rgb, 256)

    assert out.shape == (256, 256, 3)
    # 常量非零图缩放后仍全非零 => 没有黑边
    assert out.min() > 0


def test_letterbox_does_not_stretch():
    """内容区应与独立的 INTER_AREA 等比缩放结果一致(未被拉伸变形)。"""
    rgb = np.random.default_rng(0).integers(0, 256, (427, 640, 3), dtype=np.uint8)
    out = resize_pair(rgb, 256)

    # 测试内独立重算参考值: 等比缩放 + 居中粘贴
    scale = 256 / 640
    nh, nw = int(round(427 * scale)), int(round(640 * scale))
    ref = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((256, 256, 3), np.uint8)
    canvas[42:42 + nh, 0:nw] = ref  # nh=171, nw=256, y0=42, x0=0
    assert np.array_equal(out, canvas)


def test_letterbox_preserves_float_dtype():
    """float32 [0,1] 输入应输出同 dtype 的 float32。"""
    rgb = np.random.default_rng(1).random((427, 640, 3)).astype(np.float32)
    out = resize_pair(rgb, 256)

    assert out.shape == (256, 256, 3)
    assert out.dtype == np.float32
    assert out.min() >= 0.0 and out.max() <= 1.0