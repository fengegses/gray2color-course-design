import numpy as np

'''
    灰度图像相关函数
    主要用于灰度图像的处理和转换。
    例如：RGB -> 灰度图像
'''
def rgb_to_gray(rgb):
    rgb = np.asarray(rgb, dtype=np.float32)
    if rgb.size and rgb.max() > 1.0:
        rgb = rgb / 255.0
    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    return np.clip(gray, 0.0, 1.0).astype(np.float32)