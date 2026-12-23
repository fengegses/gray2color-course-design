import numpy as np

'''
    统计学相关函数
    用于统计图像/数组的分布特征。
    例如：直方图统计、均值与标准差、逐轴统计量、分位数与协方差矩阵。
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


def mean_var_std(img, axis=None):
    '''
        计算均值、方差、标准差（三件套），可按 axis 逐轴统计。
        :param img: 输入图像/数组，转为 float32
        :param axis: None 表示对整体统计；指定轴时对该轴压缩、
                     其余维度保留（如 axis=0 得到逐通道的统计量）
        :return: (mean, var, std)，形状与统计结果一致
    '''
    img = np.asarray(img, dtype=np.float32)
    mean = img.mean(axis=axis)
    # 方差：偏差平方的平均（衡量离散程度）
    var = img.var(axis=axis)
    # 标准差：方差的平方根，与数据同量纲
    std = img.std(axis=axis)
    return mean, var, std


def percentiles(img, qs=(1, 5, 50, 95, 99)):
    '''
        计算一组分位数，常用于稳健统计与数据归一化基准。
        例如 50 分位是中位数，1/99 分位可抑制极端异常值的影响。
        :param img: 输入图像/数组，转为 float32
        :param qs:  要求分位数的列表（0~100），默认 (1, 5, 50, 95, 99)
        :return: dict，键为分位点（int），值为对应的 float 值
    '''
    img = np.asarray(img, dtype=np.float32)
    return {int(q): float(np.percentile(img, q)) for q in qs}


def covariance(x):
    '''
        计算协方差矩阵：衡量各特征维之间的线性相关性。
        :param x: (N, D) 样本矩阵（N 个样本、D 维特征），一维会被视为单特征
        :return: (D, D) 协方差矩阵，rowvar=False 表示每行是一个样本
                 对角线为各特征的方差，非对角线为特征两两之间的协方差
    '''
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        # 一维输入视为 (N, 1)：单特征，协方差退化为方差
        x = x[:, None]
    return np.cov(x, rowvar=False)