"""选区色彩调整模块:只作用于选区掩码的纯函数色彩调整。

本模块提供三个纯函数,均遵循项目约定:
- 输入 rgb 为 (H, W, 3) 的 float32 数组,值域 [0, 1];
- 不原地修改输入,始终返回新的 float32 数组;
- mask 为 None 或 (H, W) 布尔数组(与 selection.Selection.mask 同构):
  mask=None 表示全图生效;mask 外像素与输入逐像素相同。

三个函数:
- adjust_brightness_contrast : 亮度偏移 + 对比度缩放(围绕 0.5 中点);
- adjust_hsv                 : OpenCV float32 HSV(H 0..360, S/V 0..1)
                               色相旋转 / 饱和度、明度缩放;
- adjust_levels              : 输入/输出色阶映射 + gamma 校正。
"""

import cv2
import numpy as np


def _validate(rgb, mask):
    """校验输入图像与选区掩码,返回用于写回的布尔掩码或 None。

    约定(与画布其他模块一致):
    - rgb 必须是形状 (H, W, 3) 的 float32 数组,否则抛 ValueError
      (不接受 float64/uint8 等,避免隐式精度或值域歧义);
    - mask 为 None(全图)或形状 (H, W) 的数组,形状不匹配抛 ValueError;
      非布尔 dtype 按真值转换为 bool。

    :param rgb: (H, W, 3) float32 图像
    :param mask: None 或 (H, W) 掩码
    :return: None 或 (H, W) bool 数组(与 rgb 同形状)
    """
    if rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError(f"rgb must be (H, W, 3), got shape {rgb.shape}")
    if rgb.dtype != np.float32:
        raise ValueError(f"rgb must be float32, got dtype {rgb.dtype}")
    if mask is None:
        return None
    if mask.shape != rgb.shape[:2]:
        raise ValueError(f"mask shape {mask.shape} does not match rgb {rgb.shape[:2]}")
    return np.asarray(mask, dtype=bool)


def _apply_masked(rgb, mask, adjusted):
    """把调整结果按掩码写回副本:mask 外逐像素保持原值,mask 内取 adjusted。

    不修改 rgb 本身(先 copy),保证纯函数语义。
    """
    if mask is None:
        # 全图生效:直接返回调整结果的新数组
        return adjusted.astype(np.float32)
    out = rgb.copy()
    out[mask] = adjusted[mask]
    return out.astype(np.float32)


def adjust_brightness_contrast(rgb, brightness=0.0, contrast=1.0, mask=None):
    """亮度/对比度调整:围绕中灰 0.5 做对比度缩放,再整体亮度偏移。

    公式:out = clip((rgb - 0.5) * contrast + 0.5 + brightness, 0, 1)。
    brightness 建议范围 [-1, 1],超界允许但输出被 clip 到 [0, 1]。

    :param rgb: (H, W, 3) float32 图像,值域 [0, 1]
    :param brightness: 亮度偏移,默认 0(恒等)
    :param contrast: 对比度系数,必须 >= 0,默认 1(恒等)
    :param mask: None 或 (H, W) 布尔选区;None 表示全图
    :return: 调整后的新 float32 数组;mask 外与输入逐像素相同
    """
    m = _validate(rgb, mask)
    if contrast < 0:
        raise ValueError(f"contrast must be >= 0, got {contrast}")
    # 围绕 0.5 缩放对比度,再叠加亮度偏移,最后钳制到合法值域
    adjusted = np.clip(
        (rgb - np.float32(0.5)) * np.float32(contrast) + np.float32(0.5) + np.float32(brightness),
        0.0, 1.0,
    )
    return _apply_masked(rgb, m, adjusted)


def adjust_hsv(rgb, hue_shift_deg=0.0, saturation_scale=1.0, value_scale=1.0, mask=None):
    """HSV 色彩调整:色相旋转(度)与饱和度/明度乘法缩放。

    使用 OpenCV float32 HSV 约定:H 值域 [0, 360],S/V 值域 [0, 1]。
    变换规则:
        H = (H + hue_shift_deg) mod 360
        S = clip(S * saturation_scale, 0, 1)
        V = clip(V * value_scale, 0, 1)
    再转回 RGB 并 clip 到 [0, 1]。

    :param rgb: (H, W, 3) float32 RGB 图像,值域 [0, 1]
    :param hue_shift_deg: 色相旋转角度(可为负,自动 mod 360),默认 0
    :param saturation_scale: 饱和度缩放系数,必须 >= 0,默认 1(恒等)
    :param value_scale: 明度缩放系数,必须 >= 0,默认 1(恒等)
    :param mask: None 或 (H, W) 布尔选区;None 表示全图
    :return: 调整后的新 float32 数组;mask 外与输入逐像素相同
    """
    m = _validate(rgb, mask)
    if saturation_scale < 0:
        raise ValueError(f"saturation_scale must be >= 0, got {saturation_scale}")
    if value_scale < 0:
        raise ValueError(f"value_scale must be >= 0, got {value_scale}")
    # float32 输入下 OpenCV 的 HSV 约定:H ∈ [0, 360),S/V ∈ [0, 1]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    # 色相旋转取模 360:负角度同样合法
    h = np.mod(hsv[..., 0] + np.float32(hue_shift_deg), np.float32(360.0))
    s = np.clip(hsv[..., 1] * np.float32(saturation_scale), 0.0, 1.0)
    v = np.clip(hsv[..., 2] * np.float32(value_scale), 0.0, 1.0)
    adjusted = cv2.cvtColor(np.stack((h, s, v), axis=-1), cv2.COLOR_HSV2RGB)
    adjusted = np.clip(adjusted, 0.0, 1.0)
    return _apply_masked(rgb, m, adjusted)


def adjust_levels(rgb, in_black=0.0, in_white=1.0, out_black=0.0, out_white=1.0,
                  gamma=1.0, mask=None):
    """色阶/levels 调整:输入色阶裁剪归一 + gamma 校正 + 输出色阶映射。

    公式:
        x   = clip((rgb - in_black) / (in_white - in_black), 0, 1)
        x   = x ** (1.0 / gamma)
        out = clip(out_black + x * (out_white - out_black), 0, 1)

    :param rgb: (H, W, 3) float32 图像,值域 [0, 1]
    :param in_black: 输入黑场,低于该值被压为 0
    :param in_white: 输入白场,高于该值被压为 1;必须 > in_black
    :param out_black: 输出黑场
    :param out_white: 输出白场
    :param gamma: gamma 校正系数,必须 > 0;> 1 提亮暗部,默认 1(恒等)
    :param mask: None 或 (H, W) 布尔选区;None 表示全图
    :return: 调整后的新 float32 数组;mask 外与输入逐像素相同
    """
    m = _validate(rgb, mask)
    if in_white <= in_black:
        raise ValueError(f"in_white ({in_white}) must be > in_black ({in_black})")
    if gamma <= 0:
        raise ValueError(f"gamma must be > 0, got {gamma}")
    # 输入色阶:先按 [in_black, in_white] 归一化并裁剪
    x = np.clip((rgb - np.float32(in_black)) / np.float32(in_white - in_black), 0.0, 1.0)
    # gamma 校正:x ** (1/gamma)
    x = np.power(x, np.float32(1.0 / gamma))
    # 输出色阶:线性映射到 [out_black, out_white] 并裁剪
    adjusted = np.clip(np.float32(out_black) + x * np.float32(out_white - out_black), 0.0, 1.0)
    return _apply_masked(rgb, m, adjusted)
