"""图层管理纯函数(layer_ops)的测试。

约定(与项目其他测试一致):
- 像素为值域 [0, 1] 的 float32 数组;
- 所有操作返回新列表/新 Layer,绝不原地修改输入;
- 非法参数抛 ValueError。
"""

import numpy as np
import pytest

from gray2color.canvas.layers import Layer, composite_layers
from gray2color.canvas.layer_ops import (
    duplicate_layer,
    merge_down,
    move_layer,
    new_layer,
    remove_layer,
    set_layer_props,
)


def _layer(w, h, color, alpha=1.0, **props):
    """构造测试用图层的快捷函数。"""
    rgb = np.full((h, w, 3), color, dtype=np.float32)
    return Layer(rgb, np.full((h, w), alpha, dtype=np.float32), **props)


# ============================================================
# new_layer:尺寸 / dtype / 默认值 / 颜色与透明度的多种形态
# ============================================================

def test_new_layer_default_shape_dtype_and_values():
    """默认参数:形状 (H,W,3)/(H,W)、float32、白色不透明、名称 Layer。"""
    layer = new_layer(4, 6)
    assert layer.rgb.shape == (6, 4, 3)
    assert layer.alpha.shape == (6, 4)
    assert layer.rgb.dtype == np.float32
    assert layer.alpha.dtype == np.float32
    assert np.allclose(layer.rgb, 1.0)
    assert np.allclose(layer.alpha, 1.0)
    assert layer.name == "Layer"


def test_new_layer_scalar_color():
    """标量 color 广播到三个通道。"""
    layer = new_layer(3, 2, color=0.5)
    assert np.allclose(layer.rgb, 0.5)


def test_new_layer_tuple_color():
    """3 元组 color 逐通道填充。"""
    layer = new_layer(3, 2, color=(0.1, 0.2, 0.3))
    assert np.allclose(layer.rgb[..., 0], 0.1)
    assert np.allclose(layer.rgb[..., 1], 0.2)
    assert np.allclose(layer.rgb[..., 2], 0.3)


def test_new_layer_array_alpha():
    """(H,W) 数组 alpha 原样作为图层透明度。"""
    alpha = np.linspace(0.0, 1.0, 12, dtype=np.float32).reshape(4, 3)
    layer = new_layer(3, 4, alpha=alpha)
    assert np.allclose(layer.alpha, alpha)


def test_new_layer_invalid_size_raises():
    """宽/高 <= 0 抛 ValueError。"""
    with pytest.raises(ValueError):
        new_layer(0, 4)
    with pytest.raises(ValueError):
        new_layer(4, 0)
    with pytest.raises(ValueError):
        new_layer(-1, -1)


# ============================================================
# duplicate_layer:独立副本与属性复制
# ============================================================

def test_duplicate_layer_is_independent():
    """修改副本 rgb 不影响原图层,且不共享像素内存。"""
    orig = _layer(4, 4, 0.5)
    dup = duplicate_layer(orig)
    assert np.array_equal(dup.rgb, orig.rgb)  # 初始内容相同
    assert not np.shares_memory(dup.rgb, orig.rgb)  # 但内存独立
    assert not np.shares_memory(dup.alpha, orig.alpha)
    # 修改副本不影响原件
    dup.rgb[0, 0] = 0.0
    assert np.allclose(orig.rgb[0, 0], 0.5)


def test_duplicate_layer_copies_props():
    """默认名称为 '<name> copy',其余面板属性原样复制。"""
    orig = _layer(4, 4, 0.5, alpha=0.6, name="Red",
                  visible=False, opacity=0.8, blend_mode="overlay")
    dup = duplicate_layer(orig)
    assert dup.name == "Red copy"
    assert dup.visible is False
    assert dup.opacity == 0.8
    assert dup.blend_mode == "overlay"
    # 自定义名称同样生效
    assert duplicate_layer(orig, name="Mine").name == "Mine"


# ============================================================
# remove_layer:正常删除 / 越界 / 原列表不变
# ============================================================

def test_remove_layer_returns_new_list():
    """正常删除:返回新列表,原列表不变。"""
    a = _layer(2, 2, 0.1, name="a")
    b = _layer(2, 2, 0.2, name="b")
    c = _layer(2, 2, 0.3, name="c")
    layers = [a, b, c]
    result = remove_layer(layers, 1)
    assert [l.name for l in result] == ["a", "c"]
    assert len(layers) == 3  # 原列表未被修改
    assert layers[1] is b  # 原列表元素仍是同一批对象


def test_remove_layer_out_of_range_raises():
    """越界索引抛 ValueError(含负索引与超上限)。"""
    layers = [_layer(2, 2, 0.5)]
    with pytest.raises(ValueError):
        remove_layer(layers, 1)
    with pytest.raises(ValueError):
        remove_layer(layers, -1)


def test_remove_layer_can_empty():
    """允许删到空列表。"""
    layers = [_layer(2, 2, 0.5), _layer(2, 2, 0.6)]
    result = remove_layer(remove_layer(layers, 0), 0)
    assert result == []
    assert len(layers) == 2  # 原列表仍在


# ============================================================
# merge_down:与 composite_layers 一致 / 列表结构 / 非法输入
# ============================================================

def test_merge_down_matches_composite_formula():
    """两层半透明 normal 的合并结果 = composite_layers 公式。"""
    h, w = 8, 6
    # 下层:红色半透明;上层:蓝色半透明
    lower_rgb = np.zeros((h, w, 3), dtype=np.float32)
    lower_rgb[..., 0] = 0.8
    lower = Layer(lower_rgb, np.full((h, w), 0.5, dtype=np.float32), name="lower")
    upper_rgb = np.zeros((h, w, 3), dtype=np.float32)
    upper_rgb[..., 2] = 0.6
    upper = Layer(upper_rgb, np.full((h, w), 0.7, dtype=np.float32), name="upper")
    # 参考:两层单独合成的结果
    ref_rgb, ref_a = composite_layers([lower, upper], h, w)
    merged = merge_down([lower, upper], 1)[0]
    assert np.allclose(merged.rgb, ref_rgb)
    assert np.allclose(merged.alpha, ref_a)


def test_merge_down_list_structure_and_props():
    """合并后列表长度减 1、位置正确、新层属性 Merged/normal/1/可见。"""
    layers = [
        _layer(4, 4, 0.1, name="bg"),
        _layer(4, 4, 0.2, name="mid"),
        _layer(4, 4, 0.3, name="top"),
    ]
    result = merge_down(layers, 2)
    assert len(result) == 2
    assert [l.name for l in result] == ["bg", "Merged"]
    m = result[1]
    assert m.name == "Merged"
    assert m.blend_mode == "normal"
    assert m.opacity == 1.0
    assert m.visible is True
    assert result[0] is layers[0]  # 其余图层对象不变


def test_merge_down_invisible_upper_equals_lower():
    """上层不可见时合并结果等于下层单独合成的结果。"""
    lower = _layer(4, 4, 0.4, alpha=0.9, name="lower")
    upper = _layer(4, 4, 0.6, alpha=0.5, name="upper", visible=False)
    ref_rgb, ref_a = composite_layers([lower, upper], 4, 4)  # upper 被跳过
    merged = merge_down([lower, upper], 1)[0]
    assert np.allclose(merged.rgb, ref_rgb)
    assert np.allclose(merged.alpha, ref_a)
    # 且确实等于下层本身(下层 opacity=1 时)
    assert np.allclose(merged.rgb, lower.rgb)
    assert np.allclose(merged.alpha, lower.alpha)


def test_merge_down_invalid_index_raises():
    """index=0 或越界(或不足两层)抛 ValueError。"""
    layers = [_layer(4, 4, 0.1, name="only")]
    with pytest.raises(ValueError):
        merge_down([_layer(4, 4, 0.1), _layer(4, 4, 0.2)], 0)  # 无下层
    with pytest.raises(ValueError):
        merge_down(layers, 1)  # 越界
    with pytest.raises(ValueError):
        merge_down([], 1)  # 空列表


def test_merge_down_does_not_mutate_inputs():
    """不修改原 layers 列表,也不修改原 Layer 的像素。"""
    lower = _layer(4, 4, 0.3, alpha=0.5, name="lower")
    upper = _layer(4, 4, 0.5, alpha=0.6, name="upper")
    # 记录合并前的像素快照
    lower_rgb_snapshot = lower.rgb.copy()
    upper_rgb_snapshot = upper.rgb.copy()
    layers = [lower, upper]
    merge_down(layers, 1)
    assert len(layers) == 2  # 原列表未被修改
    assert layers[0] is lower and layers[1] is upper
    assert np.array_equal(lower.rgb, lower_rgb_snapshot)
    assert np.array_equal(upper.rgb, upper_rgb_snapshot)


# ============================================================
# set_layer_props:属性更新 / 原图层不变 / 非法值抛错
# ============================================================

def test_set_layer_props_updates():
    """更新 opacity/visible/blend_mode,未指定的属性保持原值。"""
    orig = _layer(4, 4, 0.5, alpha=0.7, name="L", opacity=1.0, blend_mode="normal")
    updated = set_layer_props(orig, opacity=0.5, visible=False, blend_mode="overlay")
    assert updated.opacity == 0.5
    assert updated.visible is False
    assert updated.blend_mode == "overlay"
    assert updated.name == "L"  # name 不变
    assert np.allclose(updated.rgb, orig.rgb)  # 像素相同
    assert not np.shares_memory(updated.rgb, orig.rgb)  # 但内存独立
    # 全部传 None:等价于拷贝,原值保持
    same = set_layer_props(orig)
    assert same.opacity == orig.opacity and same.visible == orig.visible


def test_set_layer_props_does_not_mutate_original():
    """原图层的属性不被修改。"""
    orig = _layer(4, 4, 0.5, name="L")
    set_layer_props(orig, opacity=0.2, blend_mode="overlay")
    assert orig.opacity == 1.0
    assert orig.blend_mode == "normal"


def test_set_layer_props_invalid_values_raise():
    """非法 opacity(出 [0,1])或非法 blend_mode 抛 ValueError。"""
    orig = _layer(4, 4, 0.5, name="L")
    with pytest.raises(ValueError):
        set_layer_props(orig, opacity=1.2)
    with pytest.raises(ValueError):
        set_layer_props(orig, opacity=-0.1)
    with pytest.raises(ValueError):
        set_layer_props(orig, blend_mode="multiply")
    with pytest.raises(ValueError):
        set_layer_props(orig, blend_mode="")


# ============================================================
# move_layer:上/下移动 / 越界容错 / 原列表不变
# ============================================================

def test_move_layer_up_and_down():
    """delta>0 向上(向列表尾部)、delta<0 向下(向列表头部)。"""
    layers = [_layer(2, 2, 0.25, name=n) for n in ["a", "b", "c", "d"]]
    # b 向上移一格:a c b d
    up = move_layer(layers, 1, 1)
    assert [l.name for l in up] == ["a", "c", "b", "d"]
    # b 向下移两格:b 贴底
    down = move_layer(layers, 1, -2)
    assert [l.name for l in down] == ["b", "a", "c", "d"]


def test_move_layer_clamps_at_edges():
    """目标位置越界时钳制贴边,不报错。"""
    layers = [_layer(2, 2, 0.25, name=n) for n in ["a", "b", "c"]]
    assert [l.name for l in move_layer(layers, 2, 5)] == ["a", "b", "c"]  # 已在顶部
    assert [l.name for l in move_layer(layers, 0, -5)] == ["a", "b", "c"]  # 已在底部,钳制贴底


def test_move_layer_out_of_range_index_is_tolerant():
    """index 越界:返回原列表的浅拷贝,不报错、不移动。"""
    layers = [_layer(2, 2, 0.25, name=n) for n in ["a", "b"]]
    result = move_layer(layers, 7, 1)
    assert [l.name for l in result] == ["a", "b"]
    assert result is not layers  # 是新列表(浅拷贝)
    assert result[0] is layers[0]  # 元素引用相同
    assert len(layers) == 2  # 原列表未被修改