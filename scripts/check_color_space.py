import numpy as np
from skimage.color import rgb2lab as sk_rgb2lab
from gray2color.color.rgb_xyz_lab import rgb_to_lab, lab_to_rgb

'''
    测试颜色空间转换函数
    主要用于验证RGB <-> Lab颜色空间转换的准确性。
    例如：RGB -> Lab -> RGB
'''

rng = np.random.default_rng(0)
rgb = rng.random((64, 64, 3), dtype=np.float32)

lab = rgb_to_lab(rgb)
lab_ref = sk_rgb2lab(rgb)

diff = np.abs(lab - lab_ref)
print("LAB vs skimage MAE:", float(diff.mean()))
print("LAB vs skimage MAX:", float(diff.max()))

back = lab_to_rgb(lab)
print("RGB roundtrip MAE:", float(np.abs(back - rgb).mean()))
print("RGB roundtrip MAX:", float(np.abs(back - rgb).max()))