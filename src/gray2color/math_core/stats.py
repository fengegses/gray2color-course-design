import numpy as np

'''
    统计学相关函数
    用于统计图像/数组的分布特征。
    例如：直方图统计、均值与标准差。
'''

def histogram(img, bins=256, value_range=None):
    '''
        计算图像的灰度直方图。
        :param img: 输入图像（任意形状，会被展平为一维统计）
        :param bins: 直方图的区间数量，默认 256（对应 8 位灰度级）
        :param value_range: 统计的取值范围 (min, max)，None 表示自动根据数据确定
        :return: (hist, edges)
                 hist  —— 每个区间内的像素计数，长度为 bins
                 edges —— bins+1 个区间边界值
    '''
    img = np.asarray(img)
    # 展平为一维后再统计，支持任意形状（灰度图 / 彩色图 / 通道图）
    hist, edges = np.histogram(img.ravel(), bins=bins, range=value_range)
    return hist, edges


def mean_std(img):
    '''
        计算图像的均值和标准差，常用于衡量整体亮度与对比度。
        :param img: 输入图像，先转为 float32 避免整数溢出/精度问题
        :return: (mean, std)，均为 Python 浮点数
                 mean —— 所有像素的平均值
                 std  —— 所有像素的标准差
    '''
    img = np.asarray(img, dtype=np.float32)
    return float(img.mean()), float(img.std())