"""图层混合模块:图像图层的叠加与透明合成操作。

提供两种颜色混合模式:
- normal: 正常混合,上层 (src) 直接覆盖下层 (dst);
- overlay: Photoshop 风格"叠加"混合,暗部区域偏向下层、
  亮部区域偏向上层,保留两层各自的明暗纹理。

另提供 alpha_over:按"over"算子进行带 alpha 通道的标准合成,
支持逐像素 alpha,常用于画笔/选区图层与画布的合并。
"""

import numpy as np


def overlay_channel(src, dst):
    """叠加混合(逐通道),输入为两层 [0, 1] 范围的图像/数组。

    按下方 (dst) 亮度分段应用不同公式:
        dst <= 0.5:  out = 2 * src * dst          (暗部:结果偏暗,乘式混合)
        dst  > 0.5:  out = 1 - 2*(1-src)*(1-dst)  (亮部:结果偏亮,蒙式混合)

    :param src: 上层图像/数组,值域 [0, 1]
    :param dst: 下层图像/数组,值域 [0, 1]
    :return: 叠加混合结果,形状与输入一致(广播兼容)
    """
    # 两层都钳制到 [0, 1],防止越界值传播进混合公式
    src = np.clip(src, 0.0, 1.0)
    dst = np.clip(dst, 0.0, 1.0)
    # 按下层亮度逐像素选择公式:np.where 对条件数组逐元素分支
    return np.where(
        dst <= 0.5,
        2.0 * src * dst,
        1.0 - 2.0 * (1.0 - src) * (1.0 - dst)
    )


def blend_rgb(src, dst, mode="normal"):
    """按指定模式混合上下两层颜色。

    :param src: 上层(前景)图像
    :param dst: 下层(背景)图像
    :param mode: 混合模式,"normal"(直接覆盖)或 "overlay"(叠加混合)
    :return: 混合结果;未知模式抛出 ValueError
    """
    if mode == "normal":
        # 正常模式:上层直接覆盖下层(等价于不透明叠加)
        return src
    if mode == "overlay":
        # 叠加模式:逐通道做明暗感知的混合
        return overlay_channel(src, dst)
    raise ValueError(f"unsupported blend mode: {mode}")


def alpha_over(src_rgb, dst_rgb, src_a, dst_a, mode="normal"):
    """Alpha 合成("over"算子):按各自 alpha 把上层 src 合成到下层 dst 上。

    src 在上，dst 在下。
    out_a = src_a + dst_a * (1 - src_a)
    out_rgb = (blend(src,dst)*src_a + dst* dst_a*(1-src_a)) / out_a

    :param src_rgb: 上层 RGB 图像,(H, W, 3) 或逐通道 (H, W)
    :param dst_rgb: 下层 RGB 图像,形状与上层一致
    :param src_a: 上层 alpha,标量或 (H, W) / (H, W, 1),值域 [0, 1]
    :param dst_a: 下层 alpha,形状与上层 alpha 一致
    :param mode: 颜色混合模式,"normal" 或 "overlay",见 blend_rgb
    :return: 元组 (out_rgb, out_a),均为 float32;
        out_a 为 (H, W) 单通道合成 alpha
    """
    # 统一转为 float32,保证计算精度与输出 dtype 一致
    src_rgb = np.asarray(src_rgb, dtype=np.float32)
    dst_rgb = np.asarray(dst_rgb, dtype=np.float32)
    src_a = np.asarray(src_a, dtype=np.float32)
    dst_a = np.asarray(dst_a, dtype=np.float32)

    # 标量(0 维)alpha 先广播到与对应图像一致的空间尺寸 (H, W),
    # 再补通道维;二维 (H, W) alpha 同样补通道维,以便与 RGB 图像广播相乘
    if src_a.ndim == 0:
        src_a = np.broadcast_to(src_a, src_rgb.shape[:2])
    if src_a.ndim == 2:
        src_a = src_a[..., None]
    if dst_a.ndim == 0:
        dst_a = np.broadcast_to(dst_a, dst_rgb.shape[:2])
    if dst_a.ndim == 2:
        dst_a = dst_a[..., None]

    # alpha 钳制到 [0, 1],防止非法合成权重
    src_a = np.clip(src_a, 0.0, 1.0)
    dst_a = np.clip(dst_a, 0.0, 1.0)

    # 先按模式混合两层颜色,再按 alpha 权重加权合成
    blended = blend_rgb(src_rgb, dst_rgb, mode)
    # 合成 alpha:上层 alpha + 下层 alpha * (1 - 上层 alpha)
    out_a = src_a + dst_a * (1.0 - src_a)

    # 防除零:out_a 接近 0 时用 eps 兜底作分母
    eps = 1e-8
    out_rgb = (blended * src_a + dst_rgb * dst_a * (1.0 - src_a)) / np.maximum(out_a, eps)
    # 两层几乎全透明(out_a < eps)时,合成结果直接置 0
    out_rgb = np.where(out_a < eps, 0.0, out_rgb)

    # 输出统一为 float32;alpha 取通道维压回 (H, W) 单通道形状
    return out_rgb.astype(np.float32), out_a[..., 0].astype(np.float32)