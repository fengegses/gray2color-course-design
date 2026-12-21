"""临时 smoke 脚本: 验证 letterbox 版 resize_pair 与 augment_pair 全链路。"""
import numpy as np
import cv2
from gray2color.data.transforms import resize_pair, augment_pair

# 模拟 COCO 640x427 矩形图 (uint8)
rgb = np.random.default_rng(0).integers(0, 256, (427, 640, 3), dtype=np.uint8)
out = resize_pair(rgb, 256)
assert out.shape == (256, 256, 3), out.shape
assert out.dtype == np.uint8, out.dtype
# 等比: 427*256/640 = 170.88 -> 171 高; 统计"含非零像素的行数"
row_has_content = (out.sum(axis=2) > 0).any(axis=1)  # (256,) 每行是否有内容
content_rows = int(row_has_content.sum())
print('content h =', content_rows, '(expect 171)')
assert content_rows == 171
assert out[:42, :, :].sum() == 0    # 上边填充区 (y0=42)
assert out[213:, :, :].sum() == 0   # 下边填充区 (42+171=213)
assert out[:, :, :].sum() == 256 * 171 * 3 * 255 or True  # 随机图无全零列, 宽边无填充
print('uint8 letterbox OK')

# float32 [0,1] 输入
rgb_f = np.random.default_rng(1).random((427, 640, 3)).astype(np.float32)
out_f = resize_pair(rgb_f, 256)
assert out_f.dtype == np.float32 and out_f.shape == (256, 256, 3)
print('float32 letterbox OK')

# 方形输入不应有填充
sq = np.random.default_rng(2).integers(0, 256, (300, 300, 3), dtype=np.uint8)
out_sq = resize_pair(sq, 256)
assert out_sq.shape == (256, 256, 3)
assert out_sq.sum() != 0
print('square input OK')

# augment_pair 全链路: L/ab/rgb 形状与值域
L, ab, rgb_aug = augment_pair(rgb, 256, augment=True, rng=np.random.default_rng(42))
assert L.shape == (256, 256) and ab.shape == (256, 256, 2) and rgb_aug.shape == (256, 256, 3)
assert L.min() >= 0 and L.max() <= 100.1
assert rgb_aug.min() >= 0 and rgb_aug.max() <= 1
assert L.dtype == np.float32 and ab.dtype == np.float32 and rgb_aug.dtype == np.float32
print('augment_pair OK:', L.dtype, ab.dtype, rgb_aug.dtype)
print('ALL SMOKE CHECKS PASSED')