import numpy as np

'''
    颜色空间相关函数
    主要用于在不同颜色空间之间进行转换。
    例如：sRGB <-> Linear RGB
'''
def srgb_to_linear(x):
    x = np.asarray(x, dtype=np.float32)
    return np.where(
        x <= 0.04045,
        x / 12.92,
        ((x + 0.055) / 1.055) ** 2.4
    ).astype(np.float32)


def linear_to_srgb(x):
    x = np.clip(np.asarray(x, dtype=np.float32), 0.0, 1.0)
    return np.where(
        x <= 0.0031308,
        x * 12.92,
        1.055 * (x ** (1.0 / 2.4)) - 0.055
    ).astype(np.float32)