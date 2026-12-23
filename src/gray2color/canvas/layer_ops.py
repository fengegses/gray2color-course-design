"""图层管理纯函数模块:对图层列表与单个图层的安全操作。

本模块提供一组纯函数风格的图层管理操作,遵循项目约定:
- 所有操作都返回新的列表或新的 Layer,绝不原地修改
  输入列表与输入 Layer 的像素数组(rgb / alpha);
- 图层像素为值域 [0, 1] 的 float32 数组,新建图层保持 float32;
- 非法参数(越界索引、非法尺寸、非法属性值)统一抛 ValueError。

函数一览:
- new_layer        : 创建空白图层(颜色/透明度可标量或数组);
- duplicate_layer  : 深拷贝出独立副本;
- remove_layer     : 从列表中删除指定索引图层(返回新列表);
- move_layer       : 移动图层位置(返回列表,越界索引容错);
- merge_down       : 把 layers[index] 合并到 layers[index-1],
                     走 composite_layers 的 alpha 合成语义;
- set_layer_props  : 返回带新面板属性的图层副本。

教学要点:merge_down 的核心是把两层交给 composite_layers
(自下而上 alpha 合成),因此合并结果与「把这两层单独合成
一张画布」完全一致 —— 图层系统里"合并图层"本质就是一次
两层合成 + 用结果替换原两层。
"""

import numpy as np

from .layers import Layer, composite_layers


def new_layer(width, height, name="Layer", color=(1.0, 1.0, 1.0), alpha=1.0):
    """创建空白图层:rgb 形状 (H, W, 3)、alpha 形状 (H, W),均为 float32。

    :param width: 图层宽度(列数),必须为正整数,否则抛 ValueError;
    :param height: 图层高度(行数),必须为正整数,否则抛 ValueError;
    :param name: 图层名称,默认 "Layer";
    :param color: 填充颜色,可为标量(广播)或 3 元组 (R, G, B);
    :param alpha: 透明度,可为标量(广播)或 (H, W) 数组;
    :return: 新的 Layer 对象,rgb/alpha 均为 float32、值域 [0, 1]
             (由 Layer 构造保证归一化与裁剪)。
    """
    if width <= 0 or height <= 0:
        raise ValueError(f"width and height must be > 0, got ({width}, {height})")

    # 颜色:标量广播成 (H, W, 3);长度为 3 的序列逐通道填充;其他形状拒绝
    rgb = np.full((height, width, 3), 0.0, dtype=np.float32)
    color_arr = np.asarray(color, dtype=np.float32)
    if color_arr.ndim == 0:
        rgb[:] = color_arr
    elif color_arr.ndim == 1 and color_arr.shape[0] == 3:
        rgb[:] = color_arr
    else:
        raise ValueError(
            f"color must be a scalar or a 3-element sequence, got shape {color_arr.shape}"
        )

    # 透明度:标量广播成 (H, W);已是 (H, W) 数组则校验形状后使用;其他拒绝
    if np.ndim(alpha) == 0:
        alpha_arr = np.full((height, width), float(alpha), dtype=np.float32)
    else:
        alpha_arr = np.asarray(alpha, dtype=np.float32)
        if alpha_arr.shape != (height, width):
            raise ValueError(
                f"alpha array shape {alpha_arr.shape} does not match ({height}, {width})"
            )

    # 交给 Layer 构造:自动做 float32 归一化与 [0, 1] 裁剪
    return Layer(rgb, alpha_arr, name=name)


def duplicate_layer(layer, name=None):
    """返回 layer 的独立副本:rgb/alpha 深拷贝,面板属性原样复制。

    副本与原件不共享任何像素内存(修改副本不影响原图层)。

    :param layer: 源 Layer 对象;
    :param name: 副本名称,None 时默认为 f"{layer.name} copy";
    :return: 新的 Layer 对象(与原 layer 完全独立)。
    """
    # 显式 .copy() 保证像素深拷贝,副本与原件不共享内存
    new_name = f"{layer.name} copy" if name is None else name
    return Layer(
        layer.rgb.copy(),
        layer.alpha.copy(),
        name=new_name,
        visible=layer.visible,
        opacity=layer.opacity,
        blend_mode=layer.blend_mode,
    )


def remove_layer(layers, index):
    """从图层列表中删除 index 处的图层,返回不含该图层的新列表。

    列表语义与 layers.py 一致:自下而上,index 0 是最底层。
    允许删到空列表;原列表不被修改。

    :param layers: Layer 列表(自下而上);
    :param index: 要删除图层的索引,越界抛 ValueError;
    :return: 新的 Layer 列表(元素与 layers 相同,顺序去掉被删项)。
    """
    n = len(layers)
    if not (0 <= index < n):
        raise ValueError(f"index {index} out of range for {n} layer(s)")
    # 切片生成新列表:原列表不被修改,允许删到空列表
    return layers[:index] + layers[index + 1:]


def move_layer(layers, index, delta):
    """把 index 处的图层沿列表移动 delta 个位置,返回新列表。

    列表为自下而上(与 layers.py / PS 图层面板一致):
    - delta > 0:向列表尾部移动,即「向上」移动(更接近画布顶层);
    - delta < 0:向列表头部移动,即「向下」移动(更接近画布底层);
    - 目标位置越界时钳制到 [0, len-1](贴边,不报错)。

    容错语义:index 越界时不报错,直接返回原列表的浅拷贝。
    原列表与图层对象本身均不被修改(浅拷贝保留同一批 Layer 引用)。

    :param layers: Layer 列表(自下而上);
    :param index: 要移动的图层索引;越界时返回浅拷贝且不抛错;
    :param delta: 移动步数,正数向上(向列表尾部)、负数向下;
    :return: 新的 Layer 列表(元素与 layers 相同,顺序被调整)。
    """
    n = len(layers)
    if not (0 <= index < n):
        # 越界索引:容错返回浅拷贝,不做任何移动
        return list(layers)
    out = list(layers)
    layer = out.pop(index)
    # 目标位置钳制到列表范围内:贴边而不越界
    target = min(max(index + delta, 0), n - 1)
    out.insert(target, layer)
    return out


def merge_down(layers, index):
    """把 layers[index](上层)合并到 layers[index-1](下层),返回新列表。

    合并走 composite_layers([lower, upper], h, w) 的 alpha 合成语义:
    - 不可见图层按 composite_layers 规则跳过;
    - 图层的 opacity 与 blend_mode 参与合成;
    - 合并结果成为新 Layer:name="Merged"、visible=True、
      opacity=1.0、blend_mode="normal"。

    新列表:删除原 index-1 与 index 两层,在 index-1 位置放入
    合并层,其余图层顺序不变。原列表与原 Layer 均不被修改。

    :param layers: Layer 列表(自下而上),至少 2 层才能合并;
    :param index: 上层图层的索引,必须满足 1 <= index < len(layers),
        否则抛 ValueError;
    :return: 新的 Layer 列表(长度比原列表少 1)。
    """
    n = len(layers)
    if not (1 <= index < n):
        raise ValueError(
            f"index {index} invalid: merge_down needs 1 <= index < {n} "
            f"(a lower layer at index-1 and an upper layer at index)"
        )
    lower = layers[index - 1]
    upper = layers[index]
    h, w = lower.rgb.shape[:2]
    # 两层合成:composite_layers 自下而上处理不可见/opacity/blend_mode
    out_rgb, out_a = composite_layers([lower, upper], h, w)
    # 合并后的新图层:固定面板属性(Merged / 可见 / 不透明度 1 / normal)
    merged = Layer(out_rgb, out_a, name="Merged", visible=True,
                   opacity=1.0, blend_mode="normal")
    # 新列表:index-1 位置放合并层,原两层被替换,其余顺序不变
    return layers[:index - 1] + [merged] + layers[index + 1:]


def set_layer_props(layer, opacity=None, visible=None, blend_mode=None):
    """返回带更新面板属性的新 Layer 副本;原图层不被修改。

    只更新显式提供的属性(传 None 的属性保持原值);
    rgb/alpha 为深拷贝,副本与原图层完全独立。

    :param layer: 源 Layer 对象;
    :param opacity: 新的不透明度,None 保持原值;必须在 [0, 1],否则抛 ValueError;
    :param visible: 新的可见性,None 保持原值(按真值存入);
    :param blend_mode: 新的混合模式,None 保持原值;
        只允许 "normal" / "overlay",其他值抛 ValueError;
    :return: 新的 Layer 对象(与原 layer 完全独立)。
    """
    # 先校验再拷贝:非法属性值立即拒绝,不产生副作用
    if opacity is not None and not (0.0 <= opacity <= 1.0):
        raise ValueError(f"opacity must be in [0, 1], got {opacity}")
    if blend_mode is not None and blend_mode not in ("normal", "overlay"):
        raise ValueError(f"blend_mode must be 'normal' or 'overlay', got {blend_mode!r}")

    return Layer(
        layer.rgb.copy(),
        layer.alpha.copy(),
        name=layer.name,
        visible=layer.visible if visible is None else visible,
        opacity=layer.opacity if opacity is None else float(opacity),
        blend_mode=layer.blend_mode if blend_mode is None else blend_mode,
    )