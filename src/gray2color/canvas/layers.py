"""
图层(Layer)与图层合成(Alpha Compositing)。

PS 的图层系统本质是「一组 RGBA 图像 + 一组元信息」,
本模块用最少的代码实现其中的核心机制:

1. Layer:图层对象
   - rgb / alpha:图层的颜色与透明度,统一为 [0, 1] 的 float32;
   - 构造时自动归一化:检测到数值 > 1 时按 0..255 处理除以 255,
     同时兼容用户传入 0..1 或 0..255 两种数据;
   - visible / opacity / blend_mode:图层的三个基本属性
     (可见开关、不透明度缩放、混合模式),对应 PS 图层面板。

2. composite_layers:自下而上的图层合成
   - 逐层调用 blend.alpha_over 与已有结果做 alpha 混合,
     前一层的合成结果作为背景、当前图层作为前景;
   - 图层的实际透明度 = alpha × opacity(两者相乘);
   - 不可见图层直接跳过,不参与合成。

教学要点:图层合成的核心是「源色、背景色、透明度」三者的
加权平均(见 blend.py 的 alpha_over),图层系统只是把这套
公式按顺序叠加;这也是 GPU 实时渲染中 blending 的雏形。
"""

import numpy as np

from .blend import alpha_over


class Layer:
    """单个图层:RGBA 图像数据 + 图层面板属性。"""

    def __init__(self, rgb, alpha=None, name="Layer",
                 visible=True, opacity=1.0, blend_mode="normal"):
        # 颜色数据:统一转为 float32 并做取值范围兼容
        rgb = np.asarray(rgb, dtype=np.float32)
        # 自动归一化:最大值超过 1 说明数据是 0..255 整数尺度
        if rgb.size and rgb.max() > 1.0:
            rgb = rgb / 255.0
        self.rgb = np.clip(rgb, 0.0, 1.0)

        # 透明度:未提供时默认完全不透明(alpha 全 1)
        if alpha is None:
            alpha = np.ones(self.rgb.shape[:2], dtype=np.float32)
        alpha = np.asarray(alpha, dtype=np.float32)
        # 同样做 0..255 → 0..1 的自动归一化
        if alpha.size and alpha.max() > 1.0:
            alpha = alpha / 255.0
        self.alpha = np.clip(alpha, 0.0, 1.0)

        # 图层面板属性:名称、可见开关、不透明度、混合模式
        self.name = name
        self.visible = bool(visible)
        self.opacity = float(opacity)
        self.blend_mode = blend_mode


def composite_layers(layers, h, w):
    """
    把所有图层自下而上合成为一张画布图像。

    layers 顺序为自下而上(第一个是最底层背景)。
    返回 (rgb, alpha):(h, w, 3) 颜色图与 (h, w) 覆盖 alpha。
    """
    # 合成初始状态:空白画布(黑色、透明)
    out_rgb = np.zeros((h, w, 3), dtype=np.float32)
    out_a = np.zeros((h, w), dtype=np.float32)

    # 逐层叠加:当前合成结果作为背景,图层作为前景
    for layer in layers:
        if not layer.visible:
            continue
        # 图层实际透明度 = 自身 alpha × 面板不透明度
        src_a = np.clip(layer.alpha * layer.opacity, 0.0, 1.0)
        out_rgb, out_a = alpha_over(
            layer.rgb, out_rgb, src_a, out_a, layer.blend_mode
        )

    return out_rgb, out_a