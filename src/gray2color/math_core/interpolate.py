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