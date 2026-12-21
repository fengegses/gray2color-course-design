"""数据变换与增强模块。

本模块为灰度转彩色(gray2color)模型提供训练数据的预处理与增强流水线：

- resize_pair: 统一图像尺寸;
- random_photometric: 随机光度增强(对比度/亮度/饱和度),提升泛化能力;
- augment_pair: 组合上述操作,并将增强后的 RGB 图像拆分
  为 LAB 空间的 L(亮度,作为网络输入)与 a/b(色度,作为预测目标)
  两个通道,同时保留 RGB 原图用于可视化或评估。
"""

import cv2
import numpy as np

from gray2color.color.gray import rgb_to_gray
from gray2color.color.rgb_xyz_lab import rgb_to_lab


def resize_pair(rgb, size):
    """将 RGB 图像等比缩放并居中填充到正方形尺寸 (size, size)(letterbox)。

    处理逻辑:
    1. 以长边为基准计算缩放比例 scale = size / max(h, w),
       等比缩小图像,保持原始宽高比(矩形图不会被拉伸变形);
    2. 缩放后用 INTER_AREA 插值,缩小场景下混叠最少;
    3. 创建全零画布,把缩放结果居中放入,短边方向留黑边填充。

    :param rgb: 输入 RGB 图像,(H, W, 3) 数组
    :param size: 目标边长(正方形)
    :return: 填充后的 (size, size, 3) 图像,dtype 与输入一致
    """
    h, w = rgb.shape[:2]
    # 以长边为基准:保证缩放后两个方向都不超过 size,且比例不变
    scale = size / max(h, w)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    # 缩小用 INTER_AREA,避免 INTER_LINEAR 在大幅缩小时的混叠
    resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)

    # 全零画布(与输入同 dtype),缩放结果居中放置
    canvas = np.zeros((size, size, 3), dtype=resized.dtype)
    y0 = (size - nh) // 2
    x0 = (size - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = resized
    return canvas


def random_photometric(rgb, rng):
    """对 RGB 图像施加随机光度增强:对比度、亮度、饱和度。

    三步变换(均在 [0, 1] 浮点上运算):
    1. 对比度:以中点 0.5 为中心缩放,因子 ~ U(0.8, 1.2);
    2. 亮度:整体加偏移,偏移 ~ U(-0.1, 0.1);
    3. 饱和度:先转灰度 gray,再按因子 ~ U(0.8, 1.2) 在
       gray 与原色之间插值,模拟色彩浓淡变化。

    每步之后裁剪回 [0, 1],防止数值越界。

    :param rgb: 输入 RGB 图像,(H, W, 3),0~1 浮点或 0~255 刻度均可
    :param rng: numpy 随机数生成器 (np.random.Generator)
    :return: 增强后的 float32 RGB 图像,值域 [0, 1]
    """
    # 统一转为 float32,保证后续浮点运算精度一致
    rgb = rgb.astype(np.float32)

    # --- 对比度与亮度增强 ---
    # 对比度因子:围绕中点 0.5 拉伸/压缩
    contrast = rng.uniform(0.8, 1.2)
    # 亮度偏移量:整体提亮或压暗
    brightness = rng.uniform(-0.1, 0.1)
    # (rgb - 0.5) * contrast + 0.5: 以 0.5 为中心的缩放(对比度)
    # 再 + brightness: 整体平移(亮度),最后裁剪到合法范围
    rgb = np.clip((rgb - 0.5) * contrast + 0.5 + brightness, 0.0, 1.0)

    # --- 饱和度增强 ---
    saturation = rng.uniform(0.8, 1.2)
    # 计算灰度图并增加通道维,使其能与 (H, W, 3) 的 RGB 广播相加
    gray = rgb_to_gray(rgb)[..., None]
    # 在灰度图与原彩色图之间插值:
    # gray + (rgb - gray) * saturation
    # saturation > 1 提升色彩饱和度,< 1 使图像更接近灰度
    rgb = np.clip(gray + (rgb - gray) * saturation, 0.0, 1.0)

    return rgb


def augment_pair(rgb, size=256, augment=True, rng=None):
    """完整的单样本预处理/增强流水线,输出网络所需的训练三元组。

    处理流程:
    1. 缩放到统一尺寸 size(默认 256);
    2. 若 augment=True,进行几何与光度增强:
       - 以 50% 概率水平翻转(复制一份避免视图共享底层内存);
       - 施加随机光度增强 random_photometric;
    3. 将增强后的 RGB 转换为 CIELAB 色彩空间,拆分为
       L(亮度)与 a/b(色度)两个通道。

    :param rgb: 输入 RGB 图像,(H, W, 3) 数组
    :param size: 目标边长,默认 256
    :param augment: 是否执行增强(翻转 + 光度变换),默认 True
    :param rng: 随机数生成器,默认新建 np.random.default_rng()
    :return: 三元组 (L, ab, rgb),均为 float32:
        - L:  (H, W)    亮度通道,作为灰度输入(网络的"条件")
        - ab: (H, W, 2) 色度通道,作为网络要预测的目标
        - rgb: (H, W, 3) 增强后的彩色图,用于可视化/评估
    """
    # 若未传入随机数生成器,则新建一个(可复现性由调用方控制)
    rng = rng or np.random.default_rng()

    # 第 1 步:统一尺寸
    rgb = resize_pair(rgb, size)

    # 第 2 步:可选的数据增强(几何 + 光度)
    if augment:
        # 以 50% 概率水平翻转;
        # .copy() 使结果成为独立数组,避免与原图共享内存导致的副作用
        if rng.random() < 0.5:
            rgb = rgb[:, ::-1, :].copy()
        # 随机施加对比度/亮度/饱和度扰动
        rgb = random_photometric(rgb, rng)

    # 第 3 步:RGB -> LAB 色彩空间拆分
    lab = rgb_to_lab(rgb)
    # 亮度通道 L:灰度转彩色任务的输入条件
    L = lab[..., 0]
    # 色度通道 a/b:网络需要学习的预测目标
    ab = lab[..., 1:]

    # 统一转为 float32 后返回
    return L.astype(np.float32), ab.astype(np.float32), rgb.astype(np.float32)