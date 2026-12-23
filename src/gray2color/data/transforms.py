"""数据变换与增强模块。

本模块为灰度转彩色(gray2color)模型提供训练数据的预处理与增强流水线：

- resize_pair:        统一图像尺寸(letterbox 等比缩放 + 居中填充);
- random_geometric:   随机几何增强(小角度旋转 + 轻微缩放);
- random_photometric: 随机光度增强(对比度/亮度/饱和度/色相抖动);
- random_degradation: 随机退化模拟(高斯噪声/高斯模糊/JPEG 压缩);
- augment_pair:       组合上述操作,并将增强后的 RGB 图像拆分
  为 LAB 空间的 L(亮度,作为网络输入)与 a/b(色度,作为预测目标)
  两个通道,同时保留 RGB 原图用于可视化或评估。

所有增强均先在 RGB 空间作用,再统一转 LAB 拆分 L/ab,
因此输入与标签天然同源、保持同步。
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


def random_geometric(rgb, rng, max_angle=10.0, max_scale=1.05):
    """对 RGB 图像施加随机几何增强:小角度旋转 + 轻微缩放。

    以图像中心为锚点旋转/缩放,超出画布的部分按黑色(0)填充,
    模拟拍摄角度与轻微取景差异,提升模型对几何扰动的鲁棒性。

    :param rgb:       输入 RGB 图像,(H, W, 3) float32,值域 [0, 1]
    :param rng:       numpy 随机数生成器 (np.random.Generator)
    :param max_angle: 最大旋转角度(度),角度 ~ U(-max_angle, max_angle)
    :param max_scale: 最大缩放倍数,缩放 ~ U(1.0, max_scale)
    :return: 增强后的 (H, W, 3) float32 图像
    """
    h, w = rgb.shape[:2]
    # 小角度旋转(±10°)与轻微放大(1.0~1.05),避免破坏语义内容
    angle = float(rng.uniform(-max_angle, max_angle))
    scale = float(rng.uniform(1.0, max_scale))
    # 以图像中心 (w/2, h/2) 为锚点构造仿射矩阵
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    # 双线性插值重采样;越界区域按常数 0(黑色)填充
    return cv2.warpAffine(
        rgb, M, (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0
    )


def random_photometric(rgb, rng):
    """对 RGB 图像施加随机光度增强:对比度、亮度、饱和度、色相抖动。

    四步变换(均在 [0, 1] 浮点上运算):
    1. 对比度:以中点 0.5 为中心缩放,因子 ~ U(0.8, 1.2);
    2. 亮度:整体加偏移,偏移 ~ U(-0.1, 0.1);
    3. 饱和度:先转灰度 gray,再按因子 ~ U(0.8, 1.2) 在
       gray 与原色之间插值,模拟色彩浓淡变化;
    4. 色相抖动:转 HSV 后整体平移色相分量 H(±10°),
       模拟白平衡/光源色温差异。

    每步之后裁剪回 [0, 1],防止数值越界。

    :param rgb: 输入 RGB 图像,(H, W, 3),0~1 浮点或 0~255 刻度均可
    :param rng: numpy 随机数生成器 (np.random.Generator)
    :return: 增强后的 float32 RGB 图像,值域 [0, 1]
    """
    # 统一转为 float32,保证后续浮点运算精度一致
    rgb = np.asarray(rgb, dtype=np.float32)

    # --- 对比度与亮度增强 ---
    contrast = float(rng.uniform(0.8, 1.2))
    brightness = float(rng.uniform(-0.1, 0.1))
    # (rgb - 0.5) * contrast + 0.5: 以 0.5 为中心的缩放(对比度)
    # 再 + brightness: 整体平移(亮度),最后裁剪到合法范围
    rgb = np.clip((rgb - 0.5) * contrast + 0.5 + brightness, 0.0, 1.0)

    # --- 饱和度增强 ---
    saturation = float(rng.uniform(0.8, 1.2))
    # 计算灰度图并增加通道维,使其能与 (H, W, 3) 的 RGB 广播相加
    gray = rgb_to_gray(rgb)[..., None]
    # gray + (rgb - gray) * saturation:
    # saturation > 1 提升色彩饱和度,< 1 使图像更接近灰度
    rgb = np.clip(gray + (rgb - gray) * saturation, 0.0, 1.0)

    # --- 色相抖动 ---
    # 转 HSV:float32 输入下 H 取值 [0, 360),S/V 取值 [0, 1]
    hue_shift = float(rng.uniform(-10.0, 10.0))
    hsv = cv2.cvtColor(rgb.astype(np.float32), cv2.COLOR_RGB2HSV)
    # 平移色相分量后用 mod 回绕到 [0, 360)
    hsv[..., 0] = np.mod(hsv[..., 0] + hue_shift, 360.0)
    rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    return np.clip(rgb, 0.0, 1.0).astype(np.float32)


def random_degradation(rgb, rng):
    """对 RGB 图像施加随机退化:高斯噪声 / 高斯模糊 / JPEG 压缩。

    模拟低质量采集与压缩链路,让模型对退化输入更鲁棒。
    三个退化以独立概率触发:
    1. 高斯噪声(30%):加性噪声,幅度 sigma ~ U(0.005, 0.03);
    2. 高斯模糊(20%):3x3 核,sigma=0.6,模拟轻微失焦;
    3. JPEG 压缩(20%):质量因子 ~ U(40, 86) 编码再解码,
       引入量化块效应与色度 subsampling 失真。

    :param rgb: 输入 RGB 图像,(H, W, 3) float32,值域 [0, 1]
    :param rng: numpy 随机数生成器 (np.random.Generator)
    :return: 退化后的 float32 RGB 图像,值域 [0, 1]
    """
    # .copy() 避免与上游数组共享内存
    rgb = np.asarray(rgb, dtype=np.float32).copy()

    # --- 高斯噪声 ---
    if rng.random() < 0.3:
        sigma = float(rng.uniform(0.005, 0.03))
        rgb = np.clip(rgb + rng.normal(0.0, sigma, rgb.shape).astype(np.float32), 0.0, 1.0)

    # --- 高斯模糊 ---
    if rng.random() < 0.2:
        rgb = cv2.GaussianBlur(rgb, (3, 3), sigmaX=0.6)

    # --- JPEG 压缩退化 ---
    if rng.random() < 0.2:
        # 编码需要 uint8(OpenCV 约定 BGR 通道顺序)
        u8 = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
        bgr = cv2.cvtColor(u8, cv2.COLOR_RGB2BGR)
        quality = int(rng.integers(40, 86))
        ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        # 编码失败(极端情况)则跳过该退化
        if ok:
            # imdecode 失败时返回 None;解码失败同样跳过退化,保留原图
            dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
            if dec is not None:
                rgb = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    return np.clip(rgb, 0.0, 1.0).astype(np.float32)


def augment_pair(rgb, size=256, augment=True, rng=None):
    """完整的单样本预处理/增强流水线,输出网络所需的训练三元组。

    处理流程:
    1. 若输入为 0~255 刻度则先归一化到 [0, 1];
    2. 缩放到统一尺寸 size(默认 256);
    3. 若 augment=True,进行几何与光度增强及随机退化:
       - 以 50% 概率水平翻转(复制一份避免视图共享底层内存);
       - 以 50% 概率施加随机几何增强 random_geometric;
       - 以 70% 概率施加随机光度增强 random_photometric;
       - 施加随机退化 random_degradation(噪声/模糊/JPEG);
    4. 将增强后的 RGB 转换为 CIELAB 色彩空间,拆分为
       L(亮度)与 a/b(色度)两个通道。
    所有增强都在 RGB 上完成后才转 LAB,因此 L/ab 与 rgb 严格同源。

    :param rgb: 输入 RGB 图像,(H, W, 3) 数组,[0, 1] 或 [0, 255] 刻度均可
    :param size: 目标边长,默认 256
    :param augment: 是否执行增强(翻转 + 几何 + 光度 + 退化),默认 True
    :param rng: 随机数生成器,默认新建 np.random.default_rng()
    :return: 三元组 (L, ab, rgb),均为 float32:
        - L:  (H, W)    亮度通道,作为灰度输入(网络的"条件")
        - ab: (H, W, 2) 色度通道,作为网络要预测的目标
        - rgb: (H, W, 3) 增强后的彩色图,用于可视化/评估
    """
    # 若未传入随机数生成器,则新建一个(可复现性由调用方控制)
    rng = rng or np.random.default_rng()

    # 第 0 步:刻度归一化,输入若为 0~255 则映射到 [0, 1]
    rgb = np.asarray(rgb, dtype=np.float32)
    if rgb.size and rgb.max() > 1.0:
        rgb = rgb / 255.0

    # 第 1 步:统一尺寸
    rgb = resize_pair(rgb, size)

    # 第 2 步:可选的数据增强(几何 + 光度 + 退化)
    if augment:
        # 以 50% 概率水平翻转;
        # .copy() 使结果成为独立数组,避免与原图共享内存导致的副作用
        if rng.random() < 0.5:
            rgb = rgb[:, ::-1, :].copy()
        # 以 50% 概率施加小角度旋转 + 轻微缩放
        if rng.random() < 0.5:
            rgb = random_geometric(rgb, rng)
        # 以 70% 概率施加对比度/亮度/饱和度/色相抖动
        if rng.random() < 0.7:
            rgb = random_photometric(rgb, rng)
        # 施加随机退化(高斯噪声 / 模糊 / JPEG 压缩)
        rgb = random_degradation(rgb, rng)

    # 第 3 步:RGB -> LAB 色彩空间拆分(增强后统一转换,保证输入与标签同步)
    lab = rgb_to_lab(rgb)
    # 亮度通道 L:灰度转彩色任务的输入条件
    L = lab[..., 0]
    # 色度通道 a/b:网络需要学习的预测目标
    ab = lab[..., 1:]

    # 统一转为 float32 后返回
    return L.astype(np.float32), ab.astype(np.float32), rgb.astype(np.float32)