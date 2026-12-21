"""选区模块:基于布尔掩码的图像选区表示与运算。

本模块实现 Selection 类,用于交互式编辑(如局部着色/修补)中的
"选区"抽象:每个选区是一个 (H, W) 的布尔掩码,True 表示被选中的像素。

支持两种构造方式:
- rectangle: 矩形选区(坐标自动排序与越界裁剪);
- polygon:   任意多边形选区(借助 OpenCV 的多边形填充)。

并提供集合运算:加(add/merge)、减(subtract)、交(intersect)、
反演(invert),以及导出为 0/255 整型掩码的 to_u8。
"""

import cv2
import numpy as np


class Selection:
    """图像选区:封装一个 (H, W) 布尔掩码,标记哪些像素被选中。

    所有构造与运算均返回新的 Selection 实例(不可变风格),
    便于在交互编辑中链式组合选区。

    :param mask: 选区掩码,任意可转为 (H, W) 布尔数组的输入
    """

    def __init__(self, mask):
        # 统一转为布尔数组:非零值视为选中,零值视为未选中
        self.mask = np.asarray(mask, dtype=bool)

    @classmethod
    def empty(cls, h, w):
        """创建一个指定尺寸的全空选区(所有像素均未选中)。

        :param h: 图像高度
        :param w: 图像宽度
        :return: 掩码全为 False 的 Selection
        """
        return cls(np.zeros((h, w), dtype=bool))

    @classmethod
    def rectangle(cls, h, w, x0, y0, x1, y1):
        """创建矩形选区,由两个角点 (x0, y0) 与 (x1, y1) 界定。

        容错处理:
        - 角点顺序任意:先排序保证 x0 <= x1、y0 <= y0;
        - 越界裁剪:坐标被限制在 [0, w) / [0, h) 内;
        - 退化矩形(宽或高为 0)不产生任何选区。

        :param h: 图像高度
        :param w: 图像宽度
        :param x0, y0: 第一个角点横、纵坐标
        :param x1, y1: 第二个角点横、纵坐标
        :return: 矩形区域掩码为 True 的 Selection
        """
        # 初始化为全空掩码
        m = np.zeros((h, w), dtype=bool)
        # 排序角点,使两个角点无论输入顺序如何都规范化
        x0, x1 = sorted((int(x0), int(x1)))
        y0, y1 = sorted((int(y0), int(y1)))
        # 裁剪到图像边界内,防止索引越界或选区溢出
        x0 = max(0, x0)
        y0 = max(0, y0)
        x1 = min(w, x1)
        y1 = min(h, y1)
        # 仅当矩形有效(宽、高均大于 0)时填充选区
        if x1 > x0 and y1 > y0:
            m[y0:y1, x0:x1] = True
        return cls(m)

    @classmethod
    def polygon(cls, h, w, points):
        """创建多边形选区,由任意多边形轮廓围成的区域被选中。

        借助 cv2.fillPoly 填充多边形:先在 uint8 掩码上填 255,
        再以 > 0 判定转成布尔掩码。

        :param h: 图像高度
        :param w: 图像宽度
        :param points: 多边形顶点序列,形如 [[x1, y1], [x2, y2], ...],
            顺序即轮廓顶点顺序,无需首尾闭合
        :return: 多边形内部掩码为 True 的 Selection
        """
        # 用 uint8 掩码承载填充结果(0 未选中 / 255 选中)
        m = np.zeros((h, w), dtype=np.uint8)
        # fillPoly 要求形状为 (N, 1, 2) 的整型顶点数组,
        # 因此先转 int32 再 reshape 成单列点集
        pts = np.asarray(points, dtype=np.int32).reshape(-1, 1, 2)
        # 填充多边形内部为 255
        cv2.fillPoly(m, [pts], 255)
        # 转回布尔掩码:填充过的像素(>0)视为选中
        return cls(m > 0)

    def add(self, other):
        """选区并集:返回选中"本选区或另一选区"的新选区。

        :param other: 另一个 Selection
        :return: 掩码按位或 (|) 后的新 Selection
        """
        return Selection(self.mask | other.mask)

    def subtract(self, other):
        """选区差集:从本选区中挖去与另一选区重叠的部分。

        :param other: 另一个 Selection
        :return: 掩码为 self & ~other 的新 Selection
        """
        return Selection(self.mask & ~other.mask)

    def intersect(self, other):
        """选区交集:仅保留两个选区都选中的像素。

        :param other: 另一个 Selection
        :return: 掩码按位与 (&) 后的新 Selection
        """
        return Selection(self.mask & other.mask)

    def merge(self, other):
        """合并选区(等价于 add,语义别名)。"""
        return self.add(other)

    def invert(self):
        """反选:选中区域与未选中区域互换。

        :return: 掩码取反 (~) 后的新 Selection
        """
        return Selection(~self.mask)

    def to_u8(self):
        """导出为 OpenCV 可用的 0/255 整型掩码。

        True -> 255(选中),False -> 0(未选中),
        可直接用于 cv2 的掩码绘制、copyTo 等操作。

        :return: (H, W) 的 uint8 数组,取值 {0, 255}
        """
        return (self.mask.astype(np.uint8) * 255)