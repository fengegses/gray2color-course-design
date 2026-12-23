"""线性代数工具模块。

为几何变换与数值计算提供基础工具：

- affine_matrix: 构造二维仿射变换矩阵（旋转 + 缩放 + 平移，齐次坐标）；
- apply_affine:  对一批二维点应用仿射矩阵；
- solve_linear:  求解线性方程组 A x = b。
"""

import numpy as np


def affine_matrix(angle_deg=0.0, scale=1.0, tx=0.0, ty=0.0):
    """构造二维仿射变换矩阵（3x3，齐次坐标）。

    矩阵结构（列向量约定，即 p' = M @ p）：

        | scale*cos  -scale*sin  tx |
        | scale*sin   scale*cos  ty |
        |    0          0         1 |

    旋转按数学正向（逆时针）进行，缩放为各向同性，tx/ty 为 x/y 方向平移量。

    :param angle_deg: 旋转角度（度），默认 0（不旋转）
    :param scale:     缩放倍数，默认 1（不缩放）
    :param tx:        x 方向平移量，默认 0
    :param ty:        y 方向平移量，默认 0
    :return: (3, 3) float32 变换矩阵
    """
    theta = np.deg2rad(angle_deg)
    # 旋转矩阵的余弦/正弦分量
    c, s = np.cos(theta), np.sin(theta)
    return np.array([
        [scale * c, -scale * s, tx],
        [scale * s,  scale * c, ty],
        [0.0,        0.0,       1.0],
    ], dtype=np.float32)


def apply_affine(points_xy, M):
    """对一批二维点应用仿射矩阵，返回变换后的坐标。

    采用行向量齐次坐标约定：每个点 (x, y) 末尾补 1 组成 (N, 3) 矩阵，
    计算 out = P @ M.T，取前两列即为变换后的 (x, y)。
    等价于对每个点作为列向量左乘 M。

    :param points_xy: (N, 2) 点坐标数组，如 [[x1, y1], [x2, y2], ...]
    :param M:         (3, 3) 仿射矩阵（通常由 affine_matrix 生成）
    :return: (N, 2) float32 变换后的点坐标
    """
    pts = np.asarray(points_xy, dtype=np.float32)
    # 补一列 1 构成齐次坐标：(N, 2) -> (N, 3)
    ones = np.ones((pts.shape[0], 1), dtype=np.float32)
    homo = np.hstack([pts, ones])
    # 行向量约定：P @ M.T 等价于对每个点作为列向量左乘 M
    out = homo @ M.T
    # 丢弃齐次分量（第三列，恒为 1），只保留 (x, y)
    return out[:, :2]


def solve_linear(A, b):
    """求解线性方程组 A x = b。

    统一转为 float64 再求解，避免 float32 矩阵求逆带来的数值误差。

    :param A: (N, N) 系数矩阵
    :param b: (N,)   右端向量
    :return: (N,) 解 x，满足 A @ x = b
    """
    return np.linalg.solve(np.asarray(A, np.float64), np.asarray(b, np.float64))