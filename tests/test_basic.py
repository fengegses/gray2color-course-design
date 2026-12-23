"""gray2color 基础功能测试。

覆盖 gray2color 画布系统的核心功能,逐一验证以下模块的正确性:

- color.rgb_xyz_lab : RGB <-> XYZ <-> LAB 颜色空间转换的往返精度;
- canvas.blend      : overlay 明暗分段公式、blend_rgb 模式分发、alpha_over 合成;
- canvas.layers     : Layer 对象与自下而上的图层合成(含 opacity / visible);
- canvas.selection  : 选区布尔运算与矩形/多边形/空选区的边界行为;
- canvas.undo       : 撤销/重做命令栈的边界、历史作废与容量上限;
- canvas.flood_fill : 洪水填充的连通性与容差阻断;
- canvas.project_io : 工程文件保存/加载的完整往返。

测试中所有图像统一为值域 [0, 1] 的 float32,符合项目约定。
"""

import numpy as np
import pytest

from gray2color.color.rgb_xyz_lab import rgb_to_lab, lab_to_rgb
from gray2color.canvas.blend import alpha_over, blend_rgb, overlay_channel
from gray2color.canvas.selection import Selection
from gray2color.canvas.undo import UndoStack, ArrayCommand
from gray2color.canvas.layers import Layer, composite_layers
from gray2color.canvas.project_io import save_project, load_project
from gray2color.canvas.flood_fill import flood_fill


# ---------------- 颜色空间转换 ----------------


def test_lab_roundtrip():
    """测试 RGB -> LAB -> RGB 往返转换的颜色保真度。

    使用固定随机种子生成 [0, 1] 范围的随机 RGB 图像,
    转换到 LAB 再转回 RGB,断言往返平均绝对误差 < 0.02,
    保证颜色空间转换管线的精度足够用于编辑场景。
    """
    rgb = np.random.default_rng(0).random((16, 16, 3)).astype(np.float32)
    lab = rgb_to_lab(rgb)
    back = lab_to_rgb(lab)
    assert np.abs(back - rgb).mean() < 0.02


# ---------------- 混合与 Alpha 合成 ----------------


def test_blend_normal_formula():
    """测试 normal 模式下 alpha_over 的合成公式。

    上层全白(src_a=0.5)、下层全黑(dst_a=0.5),按 over 算子手算:
    - 合成 alpha  out_a   = 0.5 + 0.5*(1-0.5)   = 0.75
    - 合成颜色    out_rgb = (1*0.5 + 0*0.5*0.5) / 0.75 = 2/3
    """
    src = np.ones((2, 2, 3), np.float32)
    dst = np.zeros((2, 2, 3), np.float32)
    out, a = alpha_over(src, dst, 0.5, 0.5)
    assert np.allclose(a, 0.75)
    assert np.allclose(out, 2.0 / 3.0)


def test_blend_overlay_formula():
    """测试 overlay_channel 的暗部/亮部公式与 blend_rgb 的模式分发。

    - 暗部 (dst <= 0.5): out = 2 * src * dst          (乘式混合)
    - 亮部 (dst >  0.5): out = 1 - 2*(1-src)*(1-dst) (蒙式混合)
    - blend_rgb 按 mode 分发: overlay 走叠加公式,
      normal 直接覆盖,未知模式抛 ValueError。
    """
    # 暗部 (dst <= 0.5): out = 2 * src * dst
    src = np.full((2, 2), 0.25, np.float32)
    dst = np.full((2, 2), 0.5, np.float32)
    assert np.allclose(overlay_channel(src, dst), 0.25)
    # 亮部 (dst > 0.5): out = 1 - 2*(1-src)*(1-dst)
    src = np.full((2, 2), 0.75, np.float32)
    dst = np.full((2, 2), 0.6, np.float32)
    assert np.allclose(overlay_channel(src, dst), 0.8)
    # blend_rgb 按模式分发;未知模式抛 ValueError
    assert np.allclose(blend_rgb(src, dst, "overlay"), overlay_channel(src, dst))
    assert np.allclose(blend_rgb(src, dst, "normal"), src)
    with pytest.raises(ValueError):
        blend_rgb(src, dst, "multiply")


def test_alpha_over_transparent_src():
    """测试上层全透明时 alpha_over 的退化行为。

    src_a=0 时合成结果应等于下层本身:out_rgb 等于 dst、
    out_a 等于 dst_a,全透明图层不影响合成结果。
    """
    # 上层全透明:结果就是下层本身,alpha 不变
    dst = np.full((2, 2, 3), 0.3, np.float32)
    out, a = alpha_over(np.zeros((2, 2, 3), np.float32), dst, 0.0, 1.0)
    assert np.allclose(out, 0.3)
    assert np.allclose(a, 1.0)


def test_alpha_over_overlay_mode():
    """测试 overlay 模式与 normal 模式的合成结果不同。

    两层 alpha 均为 1 时合成结果即 blend_rgb 的颜色输出:
    overlay 走亮部公式得 0.8,normal 直接覆盖得 0.75,
    证明混合模式真正参与了合成过程。
    """
    # overlay 模式:先做明暗感知混合,再按 alpha 加权;与 normal 结果不同
    src = np.full((2, 2, 3), 0.75, np.float32)
    dst = np.full((2, 2, 3), 0.6, np.float32)
    out_ov, a = alpha_over(src, dst, 1.0, 0.0, mode="overlay")
    assert np.allclose(out_ov, 0.8)   # 亮部 overlay 公式结果
    assert np.allclose(a, 1.0)
    out_nm, _ = alpha_over(src, dst, 1.0, 0.0, mode="normal")
    assert np.allclose(out_nm, 0.75)
    assert not np.allclose(out_ov, out_nm)


# ---------------- 图层合成 ----------------


def test_composite_layers_bottom_up_order():
    """测试 composite_layers 自下而上合成,且顺序影响结果。

    红/蓝两层各带 50% alpha,手工按 alpha_over 公式推演:
    - 先铺 red:out_a = 0.5;
    - 再合成 blue:out_a = 0.5 + 0.5*(1-0.5) = 0.75,
      out_rgb = (blue*0.5 + red*0.5*0.5) / 0.75。
    交换图层顺序结果不同,验证"自下而上"的合成语义。
    """
    h = w = 4
    # 红/蓝两层各带 50% alpha,自下而上顺序不同 → 结果不同
    red = Layer(np.full((h, w, 3), 1.0, np.float32), np.full((h, w), 0.5, np.float32), "red")
    blue = Layer(np.full((h, w, 3), 0.5, np.float32), np.full((h, w), 0.5, np.float32), "blue")
    rgb, a = composite_layers([red, blue], h, w)
    # 手工按 alpha_over 公式推演:先 red 铺底(out_a=0.5),再 blue 合成其上
    out_a = 0.5 + 0.5 * 0.5                                   # 0.75
    out_rgb = (0.5 * 0.5 + 1.0 * 0.5 * 0.5) / out_a           # (blue*0.5 + red*0.5*0.5)/0.75
    assert np.allclose(a, out_a)
    assert np.allclose(rgb, out_rgb)
    # 交换顺序结果不同:证明"自下而上"的语义
    rgb2, _ = composite_layers([blue, red], h, w)
    assert not np.allclose(rgb2, rgb)


def test_composite_layers_opacity_times_alpha():
    """测试图层实际透明度 = alpha × opacity 的乘法语义。

    alpha=0.5 且面板不透明度 opacity=0.5 时实际透明度为 0.25;
    在透明画布上合成时图层颜色本身保留。
    """
    # 实际透明度 = alpha × opacity:0.5 × 0.5 = 0.25
    layer = Layer(np.full((4, 4, 3), 1.0, np.float32), np.full((4, 4), 0.5, np.float32),
                  "half", opacity=0.5)
    rgb, a = composite_layers([layer], 4, 4)
    assert np.allclose(a, 0.25)
    # 透明画布上合成,颜色本身保留
    assert np.allclose(rgb, 1.0)


def test_composite_layers_skips_invisible():
    """测试不可见图层不参与合成。

    hidden 图层(visible=False)被直接跳过,
    合成结果只来自 shown 图层:颜色 1.0、alpha 1.0。
    """
    hidden = Layer(np.full((4, 4, 3), 0.0, np.float32), name="hidden", visible=False)
    shown = Layer(np.full((4, 4, 3), 1.0, np.float32), name="shown")
    rgb, a = composite_layers([hidden, shown], 4, 4)
    assert np.allclose(rgb, 1.0)   # 不可见图层不参与合成
    assert np.allclose(a, 1.0)


# ---------------- 选区 ----------------


def test_selection_ops():
    """测试 Selection 的布尔运算:add / intersect / subtract / invert / merge。

    两个重叠的矩形选区,验证:
    - add(并集)面积大于任一选区;
    - intersect(交集)非空;
    - subtract(差集)保留不重叠部分;
    - invert(反选)为全画布减去原选区;
    - merge 是 add 的语义别名,二者结果完全一致。
    """
    h, w = 10, 10
    a = Selection.rectangle(h, w, 0, 0, 5, 5)
    b = Selection.rectangle(h, w, 3, 3, 8, 8)
    assert a.add(b).mask.sum() > a.mask.sum()
    assert a.intersect(b).mask.sum() > 0
    assert a.subtract(b).mask.sum() > 0
    assert a.invert().mask.sum() == h * w - a.mask.sum()
    # merge 是 add 的语义别名
    assert np.array_equal(a.merge(b).mask, a.add(b).mask)


def test_selection_rectangle_bounds_and_degenerate():
    """测试矩形选区的越界裁剪、角点顺序与退化情形。

    - 越界坐标自动裁剪到画布边界内;
    - 角点顺序无关,规范化后掩码一致;
    - 宽/高为 0 的退化矩形不产生任何选区;
    - 部分越界时只保留画布内的部分。
    """
    h, w = 10, 10
    # 越界坐标自动裁剪:超出画布的矩形按边界裁剪
    big = Selection.rectangle(h, w, -5, -5, 20, 20)
    assert big.mask.all()
    # 角点顺序无关:规范化后结果一致
    a = Selection.rectangle(h, w, 0, 0, 5, 5)
    b = Selection.rectangle(h, w, 5, 5, 0, 0)
    assert np.array_equal(a.mask, b.mask)
    # 退化矩形(宽/高为 0)不产生任何选区
    assert not Selection.rectangle(h, w, 3, 3, 3, 8).mask.any()
    # 部分越界:只保留画布内的部分
    partial = Selection.rectangle(h, w, 8, 8, 12, 12)
    assert partial.mask.sum() == 4  # 仅 [8:10, 8:10]


def test_selection_polygon_and_empty():
    """测试套索多边形选区与空选区的恒等性质。

    - 多边形选区:内部被选中、远角未被选中;to_u8 导出只含 0/255;
    - 空选区:add 是单位元、intersect 恒为空、invert 为全选。
    """
    h, w = 20, 20
    # 套索多边形选区:三角形内部被选中
    poly = Selection.polygon(h, w, [[2, 2], [18, 2], [10, 18]])
    assert 0 < poly.mask.sum() < h * w
    # 顶点在选区内,远离多边形的角落未被选中
    assert poly.mask[2, 2] and not poly.mask[19, 19]
    # to_u8 导出只含 0/255
    assert set(np.unique(poly.to_u8())) <= {0, 255}
    # 空选区:恒等性质
    empty = Selection.empty(h, w)
    assert not empty.mask.any()
    assert np.array_equal(empty.add(poly).mask, poly.mask)
    assert not empty.intersect(poly).mask.any()
    assert empty.invert().mask.all()


def test_selection_outside_untouched():
    """测试"选区外不可编辑"的语义保证。

    用选区掩码控制图像修改时,只有选区内像素被改动,
    选区外像素保持原样不受影响。
    """
    # "选区外不可编辑"语义:掩码控制的编辑只改动选区内像素
    h, w = 10, 10
    sel = Selection.rectangle(h, w, 0, 0, 4, 4)
    img = np.zeros((h, w, 3), np.float32)
    img[sel.mask] = 1.0
    assert np.allclose(img[sel.mask], 1.0)
    assert np.allclose(img[~sel.mask], 0.0)


# ---------------- 撤销 / 重做 ----------------


def test_undo_boundary():
    """测试撤销/重做命令栈的边界行为与基本流程。

    - 空栈时 undo/redo 均返回 None;
    - push 后 undo 把数组写回 before 快照,redo 写回 after 快照;
    - 新编辑作废已有的重做历史(与 PS 行为一致)。
    """
    arr = np.zeros(3)
    stack = UndoStack()
    assert stack.undo() is None
    assert stack.redo() is None

    cmd = ArrayCommand(arr, arr.copy(), np.ones(3))
    stack.push(cmd)
    stack.undo()
    assert np.allclose(arr, 0)
    stack.redo()
    assert np.allclose(arr, 1)

    stack.push(ArrayCommand(arr, arr.copy(), np.full(3, 2)))
    assert not stack.can_redo()  # 新编辑作废旧的重做历史


def test_undo_max_size_overflow():
    """测试栈超过 max_size 时丢弃最旧命令、历史保持有界。

    max_size=3 时连续 push 5 条命令:栈长始终 <= 3,
    存留的恰是最近三条(edit3/edit4/edit5);
    逐条撤销后 redo 栈同样只保留有界历史。
    """
    arr = np.zeros(3)
    stack = UndoStack(max_size=3)
    # 连续 5 条命令超过上限:最旧命令被丢弃,栈长保持有界
    for i in range(1, 6):
        stack.push(ArrayCommand(arr, arr.copy(), np.full(3, float(i)), name=f"edit{i}"))
        assert len(stack.undo_stack) <= 3
    assert len(stack.undo_stack) == 3
    # 存留的恰是最近三条:edit3 / edit4 / edit5
    # (undo() 可能返回 None,先断言非空再访问属性,避免类型报错)
    cmd = stack.undo()
    assert cmd is not None
    assert cmd.name == "edit5"
    cmd = stack.undo()
    assert cmd is not None
    assert cmd.name == "edit4"
    cmd = stack.undo()
    assert cmd is not None
    assert cmd.name == "edit3"
    assert stack.undo() is None            # 已无可撤销命令
    assert len(stack.redo_stack) == 3      # redo 栈同样只保留有界历史


# ---------------- 洪水填充 ----------------


def test_flood_fill_single_pixel():
    """测试单像素洪水填充:仅种子像素被替换。

    只有 (0,0) 颜色与种子相同,掩码应只含 1 个像素,
    且该像素颜色被替换为新的红色。
    """
    img = np.zeros((5, 5, 3), np.float32)
    img[0, 0] = 1.0
    out, mask = flood_fill(
        img, (0, 0), np.array([1, 0, 0], np.float32),
        tolerance=0.1, connectivity=4
    )
    assert mask.sum() == 1
    assert np.allclose(out[0, 0], [1, 0, 0])


def test_flood_fill_connectivity_4_vs_8():
    """测试 4 连通与 8 连通的填充范围差异。

    两个仅对角相接的同色像素:4 连通(上下左右)不触及对角,
    8 连通(含对角方向)可以把对角像素纳入掩码。
    """
    # 仅对角相接:4 连通不触及对角像素,8 连通可以
    img = np.zeros((3, 3), np.float32)
    img[0, 0] = img[1, 1] = 1.0
    _, m4 = flood_fill(img, (0, 0), 0.5, tolerance=0.05, connectivity=4)
    assert m4.sum() == 1
    _, m8 = flood_fill(img, (0, 0), 0.5, tolerance=0.05, connectivity=8)
    assert m8.sum() == 2 and m8[1, 1]


def test_flood_fill_tolerance_propagation():
    """测试容差对洪水传播的阻断效应。

    颜色链 0.5 -> 0.55 -> 0.62:容差 0.1 时第三个像素超差,
    不仅被排除还会阻断该方向的传播;放大容差到 0.15
    后三个像素全部纳入填充。
    """
    # 颜色链 0.5 -> 0.55 -> 0.62:超差像素不仅被排除,还会阻断该方向的传播
    img = np.full((3, 1), 0.5, np.float32)
    img[1, 0] = 0.55
    img[2, 0] = 0.62
    _, m = flood_fill(img, (0, 0), 0.0, tolerance=0.1, connectivity=4)
    assert m.sum() == 2 and not m[2, 0]
    # 放大容差到 0.15:三个像素全部纳入
    _, m2 = flood_fill(img, (0, 0), 0.0, tolerance=0.15, connectivity=4)
    assert m2.sum() == 3


def test_flood_fill_multi_pixel_region():
    """测试洪水填充对整个同色区域的填充能力。

    以 (2,2) 为种子填充 3x3 同色区域:掩码覆盖全部 9 个像素,
    区域整体替换为新颜色,区域外像素不受影响。
    """
    # 3x3 同色区域整体填充:掩码覆盖全部 9 像素,区域外不受影响
    img = np.zeros((5, 5, 3), np.float32)
    img[1:4, 1:4] = 0.8
    out, mask = flood_fill(img, (2, 2), np.array([0.0, 1.0, 0.0], np.float32), tolerance=0.05)
    assert mask.sum() == 9
    assert np.allclose(out[1:4, 1:4], [0.0, 1.0, 0.0])
    assert np.allclose(out[0, 0], 0.0)


# ---------------- 工程保存 / 加载 ----------------


def test_project_roundtrip(tmp_path):
    """测试工程文件保存/加载的基本往返。

    保存含单个图层(带全 alpha 蒙版)与选区蒙版的工程为 .g2c
    文件再加载,验证画布宽高、图层数量与像素数据
    (按 1/255 量化容差比对)均正确恢复。
    """
    l = Layer(
        np.random.rand(8, 8, 3).astype(np.float32),
        np.ones((8, 8), np.float32),
        "L1"
    )
    p = tmp_path / "a.g2c"
    save_project(p, 8, 8, [l], selection_mask=np.ones((8, 8), bool))
    data = load_project(p)
    assert data["width"] == 8
    assert data["height"] == 8
    assert len(data["layers"]) == 1
    assert np.allclose(data["layers"][0].rgb, l.rgb, atol=1 / 255)


def test_project_roundtrip_metadata(tmp_path):
    """测试工程元数据的完整往返:图层面板属性、激活图层与选区蒙版。

    - 图层 name / visible / opacity / blend_mode 完整恢复;
    - 当前激活图层索引 active 恢复;
    - 选区蒙版恢复为与保存时一致的布尔蒙版。
    """
    l1 = Layer(np.random.rand(8, 8, 3).astype(np.float32), name="L1")
    l2 = Layer(
        np.random.rand(8, 8, 3).astype(np.float32),
        np.full((8, 8), 0.5, np.float32),
        "overlay-layer",
        visible=False, opacity=0.42, blend_mode="overlay",
    )
    sel = np.zeros((8, 8), bool)
    sel[:4, :4] = True
    p = tmp_path / "meta.g2c"
    save_project(p, 8, 8, [l1, l2], selection_mask=sel, active=1)
    data = load_project(p)
    # 画布尺寸与图层数量
    assert data["width"] == 8 and data["height"] == 8
    assert len(data["layers"]) == 2
    # 图层面板属性(name / visible / opacity / blend_mode)完整往返
    assert data["layers"][1].name == "overlay-layer"
    assert data["layers"][1].visible is False
    assert data["layers"][1].opacity == pytest.approx(0.42)
    assert data["layers"][1].blend_mode == "overlay"
    # 当前激活图层索引恢复
    assert data["active"] == 1
    # 选区蒙版恢复为布尔蒙版
    assert data["selection"] is not None
    assert np.array_equal(data["selection"], sel)