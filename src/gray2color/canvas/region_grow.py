"""区域增长模块:基于颜色相似度的区域生长(泛洪填充)算法。

region_grow 以种子像素为起点做广度优先搜索(BFS),向外扩散;
只要像素颜色与种子颜色的欧氏距离不超过容差阈值,就纳入生长
区域,最终返回 (H, W) 布尔掩码标记该区域。

支持灰度 (H, W) 与彩色 (H, W, C) 图像,以及 4-连通 / 8-连通
两种邻接模式,常用于交互式编辑中的"点击某像素选中整块同色区域"。
"""

from collections import deque

import numpy as np


def _neighbors(y, x, h, w, connectivity):
    """生成 (y, x) 的图像边界内邻居像素坐标。

    :param y, x: 当前像素的行、列坐标
    :param h, w: 图像高、宽,用于过滤越界的邻居
    :param connectivity: 邻接类型;4 为四连通(上下左右),8 为八连通(含对角)
    :return: 生成器,依次产出边界内的邻居坐标 (ny, nx)
    """
    # 四连通:上、下、左、右
    if connectivity == 4:
        offsets = ((1, 0), (-1, 0), (0, 1), (0, -1))
    # 八连通:包括四个对角方向在内的全部 8 个方向
    elif connectivity == 8:
        offsets = (
            (-1, -1), (-1, 0), (-1, 1),
            (0, -1),           (0, 1),
            (1, -1),  (1, 0),  (1, 1),
        )
    else:
        raise ValueError("connectivity must be 4 or 8")

    # 先做边界检查再产出:只有边界内的邻居才会被生成
    for dy, dx in offsets:
        ny, nx = y + dy, x + dx
        if 0 <= ny < h and 0 <= nx < w:
            yield ny, nx


def region_grow(image, seed, tolerance=10.0, connectivity=4):
    """区域增长:从种子像素出发,收集与之颜色相似的连通像素。

    :param image: 图像数组,(H, W) 灰度或 (H, W, C) 彩色;
        float32(0..1)或 uint8(0..255)均可
    :param seed: 种子像素坐标 (y, x),行在前、列在后
    :param tolerance: 与种子颜色的欧氏距离阈值,距离在该值以内的
        像素纳入区域。若 image 为 0..255,常用 10~40;
        若 image 为 0..1,常用 0.04~0.15。
    :param connectivity: 连通模式,4(四连通)或 8(八连通)
    :return: (H, W) 布尔掩码,True 表示像素属于生长出的区域
    """
    # 统一转为 float32,便于后续距离计算
    img = np.asarray(image, dtype=np.float32)
    # 灰度图补一个通道维,与彩色图统一按 (H, W, C) 处理
    if img.ndim == 2:
        img = img[..., None]

    h, w = img.shape[:2]
    # 取出种子像素的整数行、列索引
    sy, sx = int(seed[0]), int(seed[1])

    # 种子越界属于输入错误,立即抛出异常
    if not (0 <= sy < h and 0 <= sx < w):
        raise ValueError("seed out of bounds")

    # 以种子像素的颜色作为相似度比较基准
    seed_color = img[sy, sx]
    # visited: 是否已访问过(防止重复入队);mask: 是否纳入生长区域
    visited = np.zeros((h, w), dtype=bool)
    mask = np.zeros((h, w), dtype=bool)

    # BFS 队列:种子像素最先入队并标记已访问
    q = deque([(sy, sx)])
    visited[sy, sx] = True

    # BFS 主循环:每次从队首取出一个像素
    while q:
        y, x = q.popleft()
        # 颜色与种子色的距离在容差内,才纳入区域;
        # 注意:只有纳入的像素才会向外扩展邻居,
        # 超差的像素会终止该方向的传播路径
        if np.linalg.norm(img[y, x] - seed_color) <= tolerance:
            mask[y, x] = True
            # 向未访问的邻居扩展,将其加入队列继续探索
            for ny, nx in _neighbors(y, x, h, w, connectivity):
                if not visited[ny, nx]:
                    visited[ny, nx] = True
                    q.append((ny, nx))

    return mask