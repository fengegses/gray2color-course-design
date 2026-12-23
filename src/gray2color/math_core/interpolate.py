import numpy as np

'''
    计算插值相关函数
    在两个已知点/值之间，按比例平滑估算中间值。
'''
def nearest_resize(img, out_h, out_w):
    img = np.asarray(img)
    h, w = img.shape[:2]
    yi = np.clip((np.arange(out_h) * h / out_h).astype(int), 0, h - 1)
    xi = np.clip((np.arange(out_w) * w / out_w).astype(int), 0, w - 1)
    return img[yi][:, xi]


def bilinear_resize(img, out_h, out_w):
    img = np.asarray(img, dtype=np.float32)
    squeeze = False
    if img.ndim == 2:
        img = img[..., None]
        squeeze = True

    h, w, c = img.shape
    y = (np.arange(out_h) + 0.5) * h / out_h - 0.5
    x = (np.arange(out_w) + 0.5) * w / out_w - 0.5

    y0 = np.floor(y).astype(int)
    x0 = np.floor(x).astype(int)
    y1 = y0 + 1
    x1 = x0 + 1

    y0c = np.clip(y0, 0, h - 1)
    y1c = np.clip(y1, 0, h - 1)
    x0c = np.clip(x0, 0, w - 1)
    x1c = np.clip(x1, 0, w - 1)

    wy = (y - y0)[:, None, None]
    wx = (x - x0)[None, :, None]

    top = img[y0c][:, x0c] * (1 - wx) + img[y0c][:, x1c] * wx
    bot = img[y1c][:, x0c] * (1 - wx) + img[y1c][:, x1c] * wx
    out = top * (1 - wy) + bot * wy

    return out[..., 0] if squeeze else out


def _cubic_weights(t):
    # 立方卷积核 (Keys cubic) 的四个权重，t 为距目标点的偏移量：
    # w0+w1+w2+w3 恒等于 1（单位分解），保证常量输入经过缩放后仍是常量。
    # 参数 a=-0.5 时核在 [-1, 2] 上分段三次，且一阶导数连续，比线性插值更平滑。
    t2 = t * t
    t3 = t2 * t
    w0 = -0.5 * t3 + t2 - 0.5 * t
    w1 = 1.5 * t3 - 2.5 * t2 + 1.0
    w2 = -1.5 * t3 + 2.0 * t2 + 0.5 * t
    w3 = 0.5 * t3 - 0.5 * t2
    return np.stack([w0, w1, w2, w3], axis=-1).astype(np.float32)


def _resample_1d(arr, out_len, axis):
    # 沿指定 axis 做一维重采样：把 axis 移到第 0 维后统一处理。
    arr = np.asarray(arr, dtype=np.float32)
    moved = np.moveaxis(arr, axis, 0)
    length = moved.shape[0]
    rest = moved.shape[1:]

    # 半像素中心对齐的目标坐标（与 bilinear_resize 相同的坐标约定）
    coords = (np.arange(out_len, dtype=np.float32) + 0.5) * length / out_len - 0.5
    base = np.floor(coords).astype(int)
    # t 为目标点在相邻两采样点之间的相对位置，取值 [0, 1)
    t = coords - base
    # 四个权重，形状 (out_len, 4)
    w = _cubic_weights(t)

    # 立方卷积需要 base-1 ~ base+2 共 4 个采样点；越界处用边缘填充（clamp）
    taps = base[:, None] + np.array([-1, 0, 1, 2])[None, :]
    taps = np.clip(taps, 0, length - 1)

    # 取 4 邻域样本 (out_len, 4, *rest)，与权重逐点相乘后沿 4 求和
    gathered = moved[taps]
    w_reshaped = w.reshape((out_len, 4) + (1,) * len(rest))
    out = (gathered * w_reshaped).sum(axis=1)
    return np.moveaxis(out, 0, axis)


def bicubic_resize(img, out_h, out_w):
    # 手写双三次插值：先沿高度重采样，再沿宽度重采样（可分离卷积）。
    # 相比双线性使用 4x4 邻域，边缘过渡更平滑，缩放视觉质量更好。
    img = np.asarray(img, dtype=np.float32)
    squeeze = False
    if img.ndim == 2:
        img = img[..., None]
        squeeze = True

    # 两阶段可分离重采样：行方向 -> 列方向，复杂度 O(H*W) 而非 O(4^2*H*W)
    tmp = _resample_1d(img, out_h, axis=0)
    out = _resample_1d(tmp, out_w, axis=1)

    return out[..., 0] if squeeze else out