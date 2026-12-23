"""canvas.commands 的 ROI 增量撤销命令测试。

覆盖 RegionPatchCommand 的核心保证:
- 省内存:构造时只保存 ROI 局部数组,形状断言证明不是整图快照;
- 正确性:undo/redo 把局部数组写回 target 的 bbox 区域,
  ROI 外像素始终不变;支持 (H, W, 3) RGB 与 (H, W) 灰度;
- 选区语义:mask_patch 提供时 undo/redo 只写选区内像素;
- 栈兼容:可直接 push 到现有 UndoStack,走完整
  push → undo → redo → 新 push 作废旧 redo 流程;
- 容错:bbox 越界、patch/mask 形状不匹配均抛 ValueError。

测试中图像统一为值域 [0, 1] 的 float32,符合项目约定;
另有专项用例验证 uint8 target 的 dtype 在 undo/redo 后保持不变。
"""

import numpy as np
import pytest

from gray2color.canvas.commands import RegionPatchCommand
from gray2color.canvas.undo import UndoStack


def roi(img, bbox):
    """按半开区间 bbox=(y0, y1, x0, x1) 取图像局部 ROI(与命令语义一致)。"""
    y0, y1, x0, x1 = bbox
    return img[y0:y1, x0:x1]


# ---------------- 省内存:patch 只存 ROI 局部 ----------------


def test_patch_shapes_are_roi_not_whole_image():
    """测试命令保存的是 ROI 局部数组,形状而非整图尺寸。

    40x30 的 RGB 图上编辑 10x20 的 ROI:
    before/after patch 形状必须是 (10, 20, 3),
    且远小于整图 (40, 30, 3) —— 证明没有深拷贝整图。
    """
    img = np.zeros((40, 30, 3), np.float32)
    bbox = (5, 15, 10, 30)  # 10 行 x 20 列
    before = roi(img, bbox).copy()
    after = np.ones_like(before)
    cmd = RegionPatchCommand(img, bbox, before, after)
    # 私有存储的 patch 形状就是 ROI 形状,不是整图
    assert cmd._before.shape == (10, 20, 3)
    assert cmd._after.shape == (10, 20, 3)
    # 整图尺寸远大于 ROI 面积,证明存的是局部块
    assert cmd._before.nbytes < img.nbytes


# ---------------- ROI 外不变 + undo/redo 正确恢复 ----------------


def test_undo_redo_restores_rgb_roi():
    """测试 RGB 图上 undo/redo 正确恢复,ROI 外像素始终不变。

    在 8x8 图的 4x4 左上 ROI 内把颜色改为 1.0:
    - redo 后 ROI 内为 1.0、ROI 外保持 0.0;
    - undo 后整张图回到编辑前的全 0;
    - 再 redo 恢复编辑结果。
    """
    img = np.zeros((8, 8, 3), np.float32)
    bbox = (0, 4, 0, 4)
    before = roi(img, bbox).copy()          # 全 0
    after = np.ones((4, 4, 3), np.float32)
    cmd = RegionPatchCommand(img, bbox, before, after, name="paint")

    img[bbox[0]:bbox[1], bbox[2]:bbox[3]] = after                  # 模拟编辑
    assert np.allclose(roi(img, bbox), 1.0)
    assert np.allclose(img[4:, :], 0.0)  # ROI 外未被编辑触及

    cmd.undo()
    # undo 精确恢复:ROI 内回到 0,ROI 外仍是 0(整图回到编辑前)
    assert np.allclose(img, 0.0)
    assert cmd.name == "paint"

    cmd.redo()
    assert np.allclose(roi(img, bbox), 1.0)
    assert np.allclose(img[4:, :], 0.0)  # redo 同样不碰 ROI 外


def test_undo_redo_grayscale_2d_target():
    """测试 (H, W) 灰度图上 ROI 命令同样正确(无第三维)。

    灰度 ROI 内写 0.5 再撤销回 0.25,验证 2D target 支持。
    """
    img = np.full((6, 6), 0.25, np.float32)
    bbox = (2, 5, 1, 4)  # 3 行 x 3 列灰度 ROI
    before = roi(img, bbox).copy()
    after = np.full_like(before, 0.5)
    cmd = RegionPatchCommand(img, bbox, before, after)

    img[bbox[0]:bbox[1], bbox[2]:bbox[3]] = after
    cmd.undo()
    assert np.allclose(img, 0.25)
    cmd.redo()
    assert np.allclose(roi(img, bbox), 0.5)
    assert np.allclose(img[0, 0], 0.25)  # ROI 外不变


# ---------------- mask_patch 只改选区内部 ----------------


def test_mask_patch_only_writes_selected_pixels():
    """测试带选区掩码时 undo/redo 只写 mask 为 True 的像素。

    ROI 为 4x4,掩码只选中左上 2x2:
    - redo 后仅掩码内像素变成 1.0,ROI 内掩码外保持 0.0;
    - undo 后掩码内像素回到 before 值,其余不受影响。
    """
    img = np.zeros((8, 8, 3), np.float32)
    bbox = (2, 6, 2, 6)
    before = roi(img, bbox).copy()                      # 全 0
    after = np.ones((4, 4, 3), np.float32)         # 想全部涂白
    mask = np.zeros((4, 4), bool)
    mask[:2, :2] = True                            # 只选左上 2x2
    cmd = RegionPatchCommand(img, bbox, before, after, mask_patch=mask)

    cmd.redo()
    # 掩码内:after 的 1.0 被写入
    assert np.allclose(img[2:4, 2:4], 1.0)
    # ROI 内掩码外:保持 0,不被 after 覆盖(局部修补语义)
    assert np.allclose(img[4:6, 2:6], 0.0)
    assert np.allclose(img[2:6, 4:6], 0.0)
    # ROI 外:完全不变
    assert np.allclose(img[0:2, :], 0.0)

    cmd.undo()
    # 撤销只回写掩码内像素(本来就全是 0,此处验证掩码语义双向一致)
    assert np.allclose(roi(img, bbox), 0.0)
    assert np.allclose(img[4:, :], 0.0)


# ---------------- 与 UndoStack 联合 ----------------


def test_region_command_with_undo_stack():
    """测试 RegionPatchCommand 可直接 push 到现有 UndoStack。

    走完整流程:push → undo(恢复) → redo(重放) →
    新 push 后旧 redo 历史作废(与 PS 行为一致)。
    """
    img = np.zeros((8, 8, 3), np.float32)
    stack = UndoStack()
    assert stack.undo() is None  # 空栈边界

    bbox = (1, 5, 1, 5)
    before = roi(img, bbox).copy()
    after = np.full((4, 4, 3), 0.7, np.float32)
    cmd = RegionPatchCommand(img, bbox, before, after, name="edit1")
    stack.push(cmd)
    assert stack.can_undo() and not stack.can_redo()

    # push 后模拟编辑,undo 恢复
    img[bbox[0]:bbox[1], bbox[2]:bbox[3]] = after
    undone = stack.undo()
    assert undone is cmd
    assert np.allclose(img, 0.0)
    assert stack.can_redo()

    # redo 重放编辑
    redone = stack.redo()
    assert redone is cmd
    assert np.allclose(roi(img, bbox), 0.7)
    assert not stack.can_redo()

    # 撤销后做新编辑:旧 redo 历史作废
    stack.undo()
    cmd2 = RegionPatchCommand(img, bbox, roi(img, bbox).copy(),
                              np.full((4, 4, 3), 0.9, np.float32), name="edit2")
    stack.push(cmd2)
    assert not stack.can_redo()  # 新编辑作废旧的重做历史


# ---------------- 参数非法抛 ValueError ----------------


def test_bbox_out_of_range_raises():
    """测试 bbox 越界与退化时构造抛 ValueError。

    越界(超出画布)、退化(y1<=y0 或 x1<=x0)、负坐标、
    长度不为 4 的 bbox 都必须被拒绝。
    """
    img = np.zeros((10, 10, 3), np.float32)
    roi = np.zeros((2, 2, 3), np.float32)
    # y1 越界
    with pytest.raises(ValueError):
        RegionPatchCommand(img, (5, 15, 0, 2), roi, roi.copy())
    # x 越界
    with pytest.raises(ValueError):
        RegionPatchCommand(img, (0, 2, 8, 12), roi, roi.copy())
    # 负坐标
    with pytest.raises(ValueError):
        RegionPatchCommand(img, (-1, 2, 0, 2), roi, roi.copy())
    # 退化矩形(y1 == y0)
    with pytest.raises(ValueError):
        RegionPatchCommand(img, (3, 3, 0, 2), roi, roi.copy())
    # bbox 长度错误
    with pytest.raises(ValueError):
        RegionPatchCommand(img, (0, 4, 0), roi, roi.copy())


def test_patch_shape_mismatch_raises():
    """测试 patch / mask 形状不匹配时构造抛 ValueError。

    - before_patch 形状错(整图而非 ROI)→ ValueError;
    - after_patch 通道数错(灰度 patch 给 RGB target)→ ValueError;
    - mask_patch 形状与 ROI 不符 → ValueError;
    - target 非法形状(1D)→ ValueError。
    """
    img = np.zeros((10, 10, 3), np.float32)
    bbox = (2, 6, 3, 7)  # 4 行 x 4 列 ROI
    good = np.zeros((4, 4, 3), np.float32)

    # patch 传成整图形状
    with pytest.raises(ValueError):
        RegionPatchCommand(img, bbox, img, good.copy())
    # 通道数不匹配
    with pytest.raises(ValueError):
        RegionPatchCommand(img, bbox, np.zeros((4, 4), np.float32), good.copy())
    # mask 形状不匹配
    with pytest.raises(ValueError):
        RegionPatchCommand(img, bbox, good.copy(), good.copy(),
                           mask_patch=np.ones((4, 5), bool))
    # 非法 target 形状(1D)
    with pytest.raises(ValueError):
        RegionPatchCommand(np.zeros(10, np.float32), (0, 2, 0, 2),
                           np.zeros((2, 2), np.float32), np.zeros((2, 2), np.float32))


# ---------------- uint8 target 的 dtype 保持 ----------------


def test_region_command_preserves_uint8_target_dtype():
    """测试 uint8 target 上 undo/redo 后 dtype 仍为 uint8,ROI 外不变。

    20x30x3 的 uint8 画布,在 bbox 局部做编辑:
    - 编辑前后 img.dtype 均为 uint8(命令写回走 numpy 赋值,不做类型提升);
    - before/after patch 均为 uint8,构造与 undo/redo 均不改变 target dtype;
    - ROI 外像素全程保持 0。
    """
    img = np.zeros((20, 30, 3), np.uint8)
    assert img.dtype == np.uint8

    bbox = (5, 12, 10, 25)  # 7 行 x 15 列 uint8 ROI
    before = roi(img, bbox).copy()               # 全 0,uint8
    after = np.full_like(before, 200)            # 值域 [0, 255] 内的非零编辑
    assert before.dtype == np.uint8 and after.dtype == np.uint8

    cmd = RegionPatchCommand(img, bbox, before, after, name="uint8-edit")

    # 模拟编辑:局部写入 200
    img[bbox[0]:bbox[1], bbox[2]:bbox[3]] = after
    assert img.dtype == np.uint8
    assert np.allclose(roi(img, bbox), 200)

    cmd.undo()
    assert img.dtype == np.uint8          # dtype 保持,不被提升为 float/uint 之外类型
    assert np.allclose(img, 0)            # 整图回到编辑前
    assert np.allclose(roi(img, bbox), 0)

    cmd.redo()
    assert img.dtype == np.uint8
    assert np.allclose(roi(img, bbox), 200)
    # ROI 外全程未被触及
    assert np.allclose(img[0:5, :], 0)
    assert np.allclose(img[12:, :], 0)
    assert np.allclose(img[:, 0:10], 0)
    assert np.allclose(img[:, 25:], 0)
