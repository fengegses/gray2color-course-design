import numpy as np
import pytest

from gray2color.color.rgb_xyz_lab import rgb_to_lab, lab_to_rgb
from gray2color.canvas.blend import alpha_over, blend_rgb, overlay_channel
from gray2color.canvas.selection import Selection
from gray2color.canvas.undo import UndoStack, ArrayCommand
from gray2color.canvas.layers import Layer, composite_layers
from gray2color.canvas.project_io import save_project, load_project
from gray2color.canvas.flood_fill import flood_fill


def test_lab_roundtrip():
    rgb = np.random.default_rng(0).random((16, 16, 3)).astype(np.float32)
    lab = rgb_to_lab(rgb)
    back = lab_to_rgb(lab)
    assert np.abs(back - rgb).mean() < 0.02


def test_blend_normal_formula():
    src = np.ones((2, 2, 3), np.float32)
    dst = np.zeros((2, 2, 3), np.float32)
    out, a = alpha_over(src, dst, 0.5, 0.5)
    assert np.allclose(a, 0.75)
    assert np.allclose(out, 2.0 / 3.0)


def test_blend_overlay_formula():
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
    # 上层全透明:结果就是下层本身,alpha 不变
    dst = np.full((2, 2, 3), 0.3, np.float32)
    out, a = alpha_over(np.zeros((2, 2, 3), np.float32), dst, 0.0, 1.0)
    assert np.allclose(out, 0.3)
    assert np.allclose(a, 1.0)


def test_alpha_over_overlay_mode():
    # overlay 模式:先做明暗感知混合,再按 alpha 加权;与 normal 结果不同
    src = np.full((2, 2, 3), 0.75, np.float32)
    dst = np.full((2, 2, 3), 0.6, np.float32)
    out_ov, a = alpha_over(src, dst, 1.0, 0.0, mode="overlay")
    assert np.allclose(out_ov, 0.8)   # 亮部 overlay 公式结果
    assert np.allclose(a, 1.0)
    out_nm, _ = alpha_over(src, dst, 1.0, 0.0, mode="normal")
    assert np.allclose(out_nm, 0.75)
    assert not np.allclose(out_ov, out_nm)


def test_composite_layers_bottom_up_order():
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
    # 实际透明度 = alpha × opacity:0.5 × 0.5 = 0.25
    layer = Layer(np.full((4, 4, 3), 1.0, np.float32), np.full((4, 4), 0.5, np.float32),
                  "half", opacity=0.5)
    rgb, a = composite_layers([layer], 4, 4)
    assert np.allclose(a, 0.25)
    # 透明画布上合成,颜色本身保留
    assert np.allclose(rgb, 1.0)


def test_composite_layers_skips_invisible():
    hidden = Layer(np.full((4, 4, 3), 0.0, np.float32), name="hidden", visible=False)
    shown = Layer(np.full((4, 4, 3), 1.0, np.float32), name="shown")
    rgb, a = composite_layers([hidden, shown], 4, 4)
    assert np.allclose(rgb, 1.0)   # 不可见图层不参与合成
    assert np.allclose(a, 1.0)


def test_selection_ops():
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
    # "选区外不可编辑"语义:掩码控制的编辑只改动选区内像素
    h, w = 10, 10
    sel = Selection.rectangle(h, w, 0, 0, 4, 4)
    img = np.zeros((h, w, 3), np.float32)
    img[sel.mask] = 1.0
    assert np.allclose(img[sel.mask], 1.0)
    assert np.allclose(img[~sel.mask], 0.0)


def test_undo_boundary():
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


def test_flood_fill_single_pixel():
    img = np.zeros((5, 5, 3), np.float32)
    img[0, 0] = 1.0
    out, mask = flood_fill(
        img, (0, 0), np.array([1, 0, 0], np.float32),
        tolerance=0.1, connectivity=4
    )
    assert mask.sum() == 1
    assert np.allclose(out[0, 0], [1, 0, 0])


def test_flood_fill_connectivity_4_vs_8():
    # 仅对角相接:4 连通不触及对角像素,8 连通可以
    img = np.zeros((3, 3), np.float32)
    img[0, 0] = img[1, 1] = 1.0
    _, m4 = flood_fill(img, (0, 0), 0.5, tolerance=0.05, connectivity=4)
    assert m4.sum() == 1
    _, m8 = flood_fill(img, (0, 0), 0.5, tolerance=0.05, connectivity=8)
    assert m8.sum() == 2 and m8[1, 1]


def test_flood_fill_tolerance_propagation():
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
    # 3x3 同色区域整体填充:掩码覆盖全部 9 像素,区域外不受影响
    img = np.zeros((5, 5, 3), np.float32)
    img[1:4, 1:4] = 0.8
    out, mask = flood_fill(img, (2, 2), np.array([0.0, 1.0, 0.0], np.float32), tolerance=0.05)
    assert mask.sum() == 9
    assert np.allclose(out[1:4, 1:4], [0.0, 1.0, 0.0])
    assert np.allclose(out[0, 0], 0.0)


def test_project_roundtrip(tmp_path):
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