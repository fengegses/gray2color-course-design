测试成功运行，输出结果已确认。下面给出完整讲解。

---

# `check_color_space.py` 测试讲解：算法与数学计算

`scripts/check_color_space.py`测试的是`src/gray2color/color/rgb_xyz_lab.py` 中自己实现的 RGB ↔ Lab 颜色空间转换。

## 一、测试整体流程

脚本的测试思路是经典的"**双基准验证**"：

```
                    ┌─→ 自实现 rgb_to_lab ──┐
随机 RGB 图像 ──────┤                        ├── 比较 MAE / MAX 误差
                    └─→ skimage rgb2lab ────┘   （交叉验证正确性）

自实现 Lab ──→ 自实现 lab_to_rgb ──→ 与原始 RGB 比较（往返测试 roundtrip）
```

对应代码的关键步骤：

| 步骤 | 代码 | 目的 |
|---|---|---|
| ① 造测试数据 | `rng = np.random.default_rng(0)`；`rgb = rng.random((64,64,3), float32)` | 固定种子 0 保证可复现；生成 64×64=4096 个像素、每像素 3 通道的均匀分布随机 RGB（[0,1] 范围） |
| ② 交叉验证 | 自实现 `rgb_to_lab(rgb)` vs `sk_rgb2lab(rgb)` | 用 skimage 的成熟实现作参考基准 |
| ③ 误差度量 | `np.abs(lab - lab_ref)` 后取 `mean()` 和 `max()` | MAE（平均绝对误差）衡量整体偏差，MAX 衡量最坏单点偏差 |
| ④ 往返测试 | `back = lab_to_rgb(lab)`，再与原始 `rgb` 比 | 验证正变换和逆变换严格互逆 |

实测输出（我刚才运行验证过）：

```
LAB vs skimage MAE:  0.00134
LAB vs skimage MAX:  0.00480
RGB roundtrip MAE:   8.8e-08
RGB roundtrip MAX:   4.3e-06
```

误差极小（千分之一量级、往返误差仅 1e-8），说明实现正确，残余差异来自 float32 精度和与 skimage 内部实现细节（如白点取值、中间舍入）的微小不同。

## 二、涉及的算法与数学计算

### 1. sRGB 伽马解码 / 编码（`srgb.py`）

sRGB 是**非线性**颜色空间：存储值经过伽马压缩以匹配人眼感知特性。而所有线性光学运算（矩阵乘法、加权求和）只在**线性光强**下成立，所以必须先解码。

**解码（sRGB → 线性），即 EOTF（电→光转换函数）：**

$$
x_{linear} = \begin{cases} x / 12.92 & x \le 0.04045 \\ \left(\dfrac{x + 0.055}{1.055}\right)^{2.4} & x > 0.04045 \end{cases}
$$

**编码（线性 → sRGB），即 OETF，是上面的逆函数：**

$$
x_{srgb} = \begin{cases} 12.92\, x & x \le 0.0031308 \\ 1.055\, x^{1/2.4} - 0.055 & x > 0.0031308 \end{cases}
$$

注意两个阈值的对应关系：0.0031308 ≈ 0.04045/12.92，两个分段严格互逆。代码用 `np.where` 实现逐元素的向量化分段计算，避免 Python 循环。

### 2. 线性 RGB → CIE XYZ（`M_RGB2XYZ` 矩阵）

这是 IEC 61966-2-1 标准定义的 sRGB(D65) → XYZ 线性变换（基于 CIE 1931 三刺激值）：

$$
\begin{pmatrix} X \\ Y \\ Z \end{pmatrix} = 
\begin{pmatrix}
0.4124564 & 0.3575761 & 0.1804375 \\
0.2126729 & 0.7151522 & 0.0721750 \\
0.0193339 & 0.1191920 & 0.9503041
\end{pmatrix}
\begin{pmatrix} R_{lin} \\ G_{lin} \\ B_{lin} \end{pmatrix}
$$

- **物理含义**：XYZ 是"三刺激值"，表示颜色刺激人眼的三个量；Y 通道近似人眼亮度响应（0.7151522 的绿系数与 `gray.py` 中的 0.299/0.587/0.114 亮度加权同源）。
- **向量化技巧**：代码写成 `lin @ M_RGB2XYZ.T`。对形状 `(4096, 3)` 的数组，右乘转置矩阵在数学上等价于对每个像素的 RGB 列向量左乘 M，但利用 numpy 的批量矩阵乘法一次算完所有 4096 个像素，无需 for 循环。
- **逆向矩阵** `M_XYZ2RGB = np.linalg.inv(M_RGB2XYZ)`：用数值求逆而非硬编码，保证正反变换在数值上严格互逆（这对往返测试至关重要）。

### 3. XYZ → CIE L\*a\*b\*（核心非线性数学）

分三步：

**① 白点归一化**——Lab 以"理想白"为参考，所以各分量除以 D65 白点的 XYZ 值：

$$
(x_n, y_n, z_n) = \left(\frac{X}{0.95047},\ \frac{Y}{1.0},\ \frac{Z}{1.08883}\right)
$$

得到"相对白色"的比值。

**② CIE 规定的分段非线性函数 f(t)**——这是 Lab 算法的灵魂：

$$
f(t) = \begin{cases} t^{1/3} & t > \delta^3 \\ \dfrac{t}{3\delta^2} + \dfrac{4}{29} & t \le \delta^3 \end{cases}, \qquad \delta = \frac{6}{29} \approx 0.2069
$$

- 立方根段（主体）：立方根压缩动态范围，符合人眼对亮度的对数感知特性；
- 线性段：因为 t^(1/3) 在 t→0 处斜率无穷大，数值上不稳定且不符合 CIE 定义，所以原点附近（阈值 δ³ ≈ 0.008856，即约 0.88% 的归一化值）改用斜率有限的线性段；
- 代码用 `np.where(t > DELTA**3, np.cbrt(t), t/(3*DELTA**2) + 4/29)` 实现。

**③ 按定义组合三个轴**：

$$
L^* = 116\, f(y_n) - 16 \quad (\text{亮度}, \approx 0\text{–}100)
$$
$$
a^* = 500\,[f(x_n) - f(y_n)] \quad (\text{红绿轴}, +\text{红}/-\text{绿})
$$
$$
b^* = 200\,[f(y_n) - f(z_n)] \quad (\text{黄蓝轴}, +\text{黄}/-\text{蓝})
$$

500/200/116 这些系数是 CIE 人为规定的缩放，使各轴数值落在便于使用的量级。最后 `np.stack([L,a,b], axis=-1)` 沿最后一维堆叠成 `(..., 3)`。

### 4. 逆变换 Lab → RGB（往返测试的另一半）

每一步都是上面公式的精确逆运算：

```
L,a,b ──定义反推──→ fy=(L+16)/116,  fx=fy+a/500,  fz=fy−b/200
      ──inv_f──→   fx³ / 线性段还原
      ──×WHITE──→  绝对 XYZ
      ──@ M_XYZ2RGB.T──→ 线性 RGB
      ──linear_to_srgb──→ sRGB
      ──clip(0,1)──→ 合法输出（超出 sRGB 色域的颜色被截断）
```

逆函数分段：

$$
f^{-1}(t) = \begin{cases} t^3 & t > \delta \\ 3\delta^2\left(t - \dfrac{4}{29}\right) & t \le \delta \end{cases}
$$

注意分段阈值从 δ³（在 f 的自变量侧）变成了 δ（在 f 的值侧），因为 t³ 与 δ³ 互为逆运算的边界。

### 5. 误差度量指标（测试用的数学）

- **MAE（Mean Absolute Error，平均绝对误差）**：
  $$\text{MAE} = \frac{1}{N}\sum_{i=1}^{N} |p_i - q_i|$$
  代码：`float(np.abs(lab - lab_ref).mean())`，对全部 12288 个元素（4096 像素 × 3 通道）取平均，反映整体一致性。
- **MAX 误差**：`np.abs(...).max()`，取最坏单点偏差，用于发现局部系统性问题（MAE 会被大量"正确"像素稀释）。
- **往返测试（roundtrip）**：验证 `lab_to_rgb(rgb_to_lab(rgb)) ≈ rgb`。往返误差（1e-8 量级）比与 skimage 的对比误差（1e-3 量级）小得多，说明自实现内部正反变换是自洽互逆的，而与 skimage 的差异主要来自 float32 精度和实现细节，不是算法错误。

## 三、其他工程细节

- **全程 float32**：模块注释里明确说明，兼顾内存与精度（对 64×64×3 这种测试规模足够；若生产环境追求更高精度可用 float64）。
- **`_to_float01` 归一化**：自动识别 0~255 刻度（`arr.max() > 1.0` 时除以 255），并 `np.clip` 到 [0,1]，让函数对两种常见输入格式都健壮。
- **`np.random.default_rng(0)`**：NumPy 新一代随机 API（PCG64 算法），固定种子使测试每次运行结果一致，这是"可复现测试"的标准做法。

## 总结

这个测试本质上是**数值正确性验证**：用 skimage 作独立参考基准检验自实现的 sRGB→XYZ→Lab 链路（涉及伽马解码、3×3 矩阵变换、白点归一化、分段立方根非线性函数），再用往返测试检验整条逆变换链的互逆性。所有运算都通过 NumPy 向量化完成（`np.where` 分段、批量矩阵乘、`np.stack` 堆叠），无任何像素级循环，MAE≈0.0013、往返误差≈1e-8 的结果证明实现与 CIE/IEC 标准数学一致。