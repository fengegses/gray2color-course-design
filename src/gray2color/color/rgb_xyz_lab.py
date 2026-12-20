import numpy as np
from .srgb import srgb_to_linear, linear_to_srgb

'''
    不同色彩空间之间的矩阵和非线性转换
    主要用于在RGB、XYZ和Lab颜色空间之间进行转换。
    例如：RGB -> XYZ -> Lab

    完整转换链 (rgb_to_lab)：
        sRGB --(srgb_to_linear, 伽马解码)--> 线性RGB
             --(@ M_RGB2XYZ.T, 矩阵乘法)--> CIE XYZ
             --(除以白点 + 非线性函数 f)--> CIE L*a*b*
    (lab_to_rgb 为逆向链路：Lab -> XYZ -> 线性RGB -> sRGB)

    注意：
    - sRGB 是伽马编码的非线性颜色空间，矩阵计算只在线性光强下成立，
      因此做矩阵转换前必须先经 srgb_to_linear 线性化；
    - 全程统一使用 float32 数据类型，兼顾内存与精度。
'''
# ----------------------------------------------------------------------
# 模块级常量
# ----------------------------------------------------------------------

# sRGB(D65) -> XYZ
# sRGB 色度学的标准转换矩阵 (IEC 61966-2-1，基于 CIE D65 白点)，
# 线性 RGB 乘以该矩阵的转置即可得到 XYZ 三刺激值
M_RGB2XYZ = np.array([
    [0.4124564, 0.3575761, 0.1804375],  # X 通道：主要反映红、绿分量
    [0.2126729, 0.7151522, 0.0721750],  # Y 通道：亮度 (与 gray.py 中亮度加权一致)
    [0.0193339, 0.1191920, 0.9503041],  # Z 通道：主要反映蓝分量
], dtype=np.float32)

# XYZ -> sRGB 转换矩阵：直接由 M_RGB2XYZ 求逆得到，
# 保证正向与逆向转换在数值上严格互逆
M_XYZ2RGB = np.linalg.inv(M_RGB2XYZ).astype(np.float32)

# D65 白点的 XYZ 三刺激值 (Xn, Yn, Zn)，
# 转 Lab 时用它做归一化(除法)，转回时做反归一化(乘法)
WHITE = np.array([0.95047, 1.0, 1.08883], dtype=np.float32)

# CIE Lab 分段非线性函数 f(t) 的拐点常数：
# 归一化值大于 DELTA^3 (约 0.008856) 时使用立方根段，否则使用线性段
DELTA = 6.0 / 29.0


def _to_float01(rgb):
    """将颜色输入归一化为 [0, 1] 区间的浮点数组。

    处理逻辑：
    1. 统一转为 float32 数组；
    2. 若非空且存在大于 1.0 的元素，判定为 0~255 整数刻度，除以 255 归一化；
    3. 最后裁剪到 [0, 1]，消除越界值。

    :param rgb: 颜色值，可为 0~1 浮点或 0~255 刻度
    :return: 归一化到 [0, 1] 的 np.ndarray
    """
    arr = np.asarray(rgb, dtype=np.float32)
    if arr.size and arr.max() > 1.0:
        arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0)


def rgb_to_xyz(rgb):
    """将 sRGB 颜色转换为 CIE XYZ 颜色空间。

    转换链路：sRGB --srgb_to_linear--> 线性RGB --@ M_RGB2XYZ.T--> XYZ
    (lin @ M_RGB2XYZ.T 等价于对每个像素的 RGB 向量左乘 M_RGB2XYZ，
     便于最后一维为通道维的数组做批量向量化计算)

    :param rgb: sRGB 颜色值 (0~1 浮点或 0~255 刻度，自动归一化)
    :return: XYZ 颜色数组，最后一维为 (X, Y, Z)
    """
    rgb = _to_float01(rgb)
    # 伽马解码：sRGB 是非线性编码，必须先线性化才能参与矩阵运算
    lin = srgb_to_linear(rgb)
    # 线性 RGB -> XYZ：矩阵乘法得到三刺激值
    return (lin @ M_RGB2XYZ.T).astype(np.float32)


def xyz_to_lab(xyz):
    """将 CIE XYZ 颜色转换为 CIE L*a*b* 颜色空间。

    转换步骤：
    1. 各通道除以白点 WHITE 归一化，得到相对白色的比值；
    2. 应用 CIE 规定的分段非线性函数 f(t)（见内部函数定义）；
    3. 按定义计算：
       L = 116 * f(y) - 16        亮度，约 0~100
       a = 500 * (f(x) - f(y))    绿~红轴
       b = 200 * (f(y) - f(z))    蓝~黄轴

    :param xyz: XYZ 颜色数组，最后一维为 (X, Y, Z)
    :return: Lab 颜色数组，最后一维为 (L, a, b)
    """
    # 按白点归一化：Lab 以白色为参考，使用相对值
    xyz = np.asarray(xyz, dtype=np.float32) / WHITE

    def f(t):
        # CIE 分段非线性函数：
        # - t > DELTA^3：f(t) = t^(1/3)  立方根段（主体）
        # - t <= DELTA^3：f(t) = t/(3*DELTA^2) + 4/29  线性段，避免原点附近立方根斜率无穷大
        return np.where(
            t > DELTA ** 3,
            np.cbrt(t),
            t / (3.0 * DELTA ** 2) + 4.0 / 29.0
        )

    fxyz = f(xyz)
    # 亮度 L：仅由亮度分量 y 决定，映射到约 0~100
    L = 116.0 * fxyz[..., 1] - 16.0
    # a 轴：500 * (f(x) - f(y))，正值偏红、负值偏绿
    a = 500.0 * (fxyz[..., 0] - fxyz[..., 1])
    # b 轴：200 * (f(y) - f(z))，正值偏黄、负值偏蓝
    b = 200.0 * (fxyz[..., 1] - fxyz[..., 2])
    # 沿最后一维堆叠为 (..., 3) 形状的 Lab 数组
    return np.stack([L, a, b], axis=-1).astype(np.float32)


def rgb_to_lab(rgb):
    """将 sRGB 颜色直接转换为 CIE L*a*b* 颜色空间 (RGB -> XYZ -> Lab)。

    :param rgb: sRGB 颜色值 (0~1 浮点或 0~255 刻度)
    :return: Lab 颜色数组，最后一维为 (L, a, b)
    """
    return xyz_to_lab(rgb_to_xyz(rgb))


def lab_to_rgb(lab):
    """将 CIE L*a*b* 颜色转回 sRGB 颜色 (Lab -> XYZ -> 线性RGB -> sRGB)。

    转换步骤：
    1. 按 L/a/b 定义的逆运算还原出 f 的自变量 fx, fy, fz；
    2. 经逆函数 inv_f(t) 得到归一化 XYZ，再乘白点 WHITE 还原绝对值；
    3. 乘 M_XYZ2RGB.T 得到线性 RGB；
    4. 经 linear_to_srgb 伽马编码，最后裁剪到 [0, 1]
       （超出 sRGB 色域的颜色会被截断）。

    :param lab: Lab 颜色数组，最后一维为 (L, a, b)
    :return: [0, 1] 区间的 sRGB 颜色数组，最后一维为 (R, G, B)
    """
    lab = np.asarray(lab, dtype=np.float32)
    # 拆分三个通道
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]

    # 按 L, a, b 的定义反推 f 的自变量
    fy = (L + 16.0) / 116.0
    fx = fy + a / 500.0
    fz = fy - b / 200.0

    def inv_f(t):
        # f(t) 的分段逆函数：
        # - t > DELTA：inv_f(t) = t^3
        # - t <= DELTA：inv_f(t) = 3*DELTA^2 * (t - 4/29)
        return np.where(
            t > DELTA,
            t ** 3,
            3.0 * DELTA ** 2 * (t - 4.0 / 29.0)
        )

    # inv_f 输出为归一化 XYZ，乘白点还原为绝对 XYZ
    xyz = np.stack([inv_f(fx), inv_f(fy), inv_f(fz)], axis=-1) * WHITE
    # XYZ -> 线性 RGB
    lin = xyz @ M_XYZ2RGB.T
    # 线性 RGB -> sRGB（伽马编码）
    rgb = linear_to_srgb(lin)
    # 裁剪到 [0, 1]，保证输出合法
    return np.clip(rgb, 0.0, 1.0).astype(np.float32)