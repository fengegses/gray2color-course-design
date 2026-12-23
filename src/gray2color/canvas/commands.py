"""
增量式(ROI)撤销命令:只记录编辑区域的小块数组。

undo.py 中的 ArrayCommand 是「快照式」命令——每次编辑都深拷贝
整张图的两份快照,对 4000x3000 的 RGB 大图(float32)来说单条
命令就要 2 * 4000*3000*3*4B ≈ 96MB,长时间编辑后内存开销不可接受。

本模块提供省内存的替代方案 RegionPatchCommand:
- 构造时只保存编辑区域(bbox 指定的 ROI)的局部数组
  before_patch / after_patch,而不是整图快照;
- 可选的 mask_patch 与 ROI 同形状,提供时 undo/redo 只把
  选区(mask 为 True)内的像素写回,实现「局部修补/着色」语义
  (与 selection.py 的布尔掩码选区配合);
- bbox 采用半开区间 (y0, y1, x0, x1),与 numpy 切片一致;
- undo()/redo()/name 三要素与 ArrayCommand 相同,可直接 push
  到现有 UndoStack,无需改动栈的实现。

教学要点:增量命令是工业软件 undo 系统的常见做法——把「逆操作」
物化为一个小数据块 + 写回规则,内存占用从 O(H*W) 降到 O(ROI)。
代价是要求调用方正确提供 before/after 局部块,本类在构造时做
形状与越界校验,非法参数立即抛 ValueError。
"""

import numpy as np


class RegionPatchCommand:
    """
    ROI 增量式撤销命令:只保存编辑区域(而非整图)的 undo/redo 数据。

    :param target: 被编辑的数组,支持 (H, W) 灰度或 (H, W, 3) RGB,
        原地修改(与 ArrayCommand 一致);
    :param bbox: 编辑区域 (y0, y1, x0, x1),半开区间 [y0, y1) x [x0, x1),
        与 numpy 切片语义相同;越界或退化(宽/高为 0)抛 ValueError;
    :param before_patch: 编辑前 ROI 的局部数组,形状须与 target[bbox] 一致,
        否则抛 ValueError(构造时做小拷贝,防止后续原地修改污染命令);
    :param after_patch: 编辑后 ROI 的局部数组,形状校验同上;
    :param mask_patch: 可选,与 ROI 同形状的 bool 数组;提供时
        undo/redo 只写回 mask 为 True 的像素(局部选区编辑语义);
    :param name: 命令名称,用于 UI 展示(默认 "edit")。

    内存占用只与 ROI 面积成正比,与整图尺寸无关——4000x3000 大图上
    编辑一个小选区时,单条命令仅存两个小数组。
    """

    def __init__(self, target, bbox, before_patch, after_patch,
                 mask_patch=None, name="edit"):
        target = np.asarray(target)
        if target.ndim not in (2, 3) or (target.ndim == 3 and target.shape[2] != 3):
            raise ValueError(
                "target must be a (H, W) or (H, W, 3) array, "
                f"got shape {target.shape}"
            )
        h, w = target.shape[:2]

        # --- bbox 校验:必须是 4 个整数,半开区间且在画布内、非退化 ---
        if len(bbox) != 4:
            raise ValueError(f"bbox must have 4 elements (y0, y1, x0, x1), got {len(bbox)}")
        y0, y1, x0, x1 = (int(v) for v in bbox)
        if not (0 <= y0 < y1 <= h and 0 <= x0 < x1 <= w):
            raise ValueError(
                f"bbox out of range or degenerate: {(y0, y1, x0, x1)} "
                f"not within ({h}, {w}) with y0 < y1 and x0 < x1"
            )
        self._bbox = (y0, y1, x0, x1)

        # --- patch 形状校验:必须与 ROI 完全一致 ---
        roi_shape = (y1 - y0, x1 - x0) + target.shape[2:]
        self.target = target
        self._before = self._validated_patch(before_patch, roi_shape, "before_patch")
        self._after = self._validated_patch(after_patch, roi_shape, "after_patch")

        # --- mask 可选:提供时须与 ROI 同形状的布尔数组 ---
        self._mask = None
        if mask_patch is not None:
            mask = np.asarray(mask_patch, dtype=bool)
            if mask.shape != roi_shape[:2]:
                raise ValueError(
                    f"mask_patch shape {mask.shape} does not match ROI "
                    f"{roi_shape[:2]}"
                )
            self._mask = mask
        self.name = name

    @staticmethod
    def _validated_patch(patch, roi_shape, label):
        """校验 patch 形状并做局部小拷贝(只拷 ROI,绝不整图)。"""
        patch = np.asarray(patch)
        if patch.shape != roi_shape:
            raise ValueError(
                f"{label} shape {patch.shape} does not match ROI {roi_shape}"
            )
        return patch.copy()

    def _apply(self, patch):
        """把局部数组写回 target 的 ROI;有 mask 时只写选区内像素。"""
        y0, y1, x0, x1 = self._bbox
        if self._mask is None:
            # 无选区:整个 ROI 直接覆盖写回
            self.target[y0:y1, x0:x1] = patch
        else:
            # 有选区掩码:只写 mask 为 True 的像素,ROI 内其余不动
            region = self.target[y0:y1, x0:x1]
            region[self._mask] = patch[self._mask]

    def undo(self):
        """撤销:把编辑前的局部数组写回 ROI(遵守选区掩码)。"""
        self._apply(self._before)

    def redo(self):
        """重做:把编辑后的局部数组写回 ROI(遵守选区掩码)。"""
        self._apply(self._after)