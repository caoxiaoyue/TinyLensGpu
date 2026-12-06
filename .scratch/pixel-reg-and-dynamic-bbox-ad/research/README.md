# 像素化源正则化单位（`pixel` vs `angular`）系统调研与实验报告

> **Historical Pre-Removal Evidence**: All experiments and retained JSON/PNG results in this directory were produced on baseline commit `499c6814cf691e6dc56ceac54a4e47261f2aad6c` (before `regularization_units="angular"` and `differentiate_source_bbox=False` / `detach_bbox` were removed from `TinyLensGpu`). Because the scripts explicitly pass `regularization_units="angular"` and `differentiate_source_bbox=...` to compare pre-removal behavior, re-running them requires checking out that baseline commit. See [`../spec.md`](../spec.md) for the implemented removal specification.

本文档围绕 `examples/pix_src_demo_operator/simple/pix_src_epl_sh_lens_light/fit_lens_src_pos_like.py` 与 `TinyLensGpu/PhysicalModel/LensImage/Pixelized/Light/pixelized_source.py`，从**底层数学原理、2D 连续统分辨率标度、贝叶斯边缘化与先验偏置、多阶段固定 $\lambda$ 偏置、自动微分与优化、数值精度，以及静态源框等价性**六个维度，系统对比 `regularization_units="pixel"` 与 `"angular"`，并评估广义上移除 `"angular"` 的可行性与迁移注意事项。

![Pixel vs Angular Regularization Units Diagnostics](reg_unit_diagnostics.png)

---

## 一、核心结论

1. **动态源框下应当使用 `pixel` 单位（强烈赞同）**：
   - 在质量片变换（MST）及 EPL 斜率 $\gamma$ 变化下，动态源框宽度 $W(\gamma) \propto (\gamma - 1)$ 与像平面射线同步缩放，使源像素坐标上的映射矩阵 $F$ 与源像素强度 $s$ 近似不变。
   - `pixel` 单位直接保持先验精度 $H_{\rm pix} = \lambda_{\rm pix} Q_0$ 与 $W(\gamma)$ 解耦，因此最优 $\ln\lambda_{\rm pix}^*(\gamma)$ 几乎不随 $\gamma$ 漂移；在完整 15D Nautilus 联合采样中，一阶正则的 $(\gamma, \ln\lambda)$ 后验相关性从 `angular` 的 **`+0.334`** 降至 `pixel` 的 **`-0.009`**（完全正交），二阶正则从 **`+0.470`** 降至 **`+0.125`**。
2. **一个重要的数学细微之处（必须严格区分“理论等价”与“实际偏置”）**：
   - 精确恒等式 $\ln\mathcal{E}_{\rm ang}(\theta, \ln\lambda_{\rm ang}) \equiv \ln\mathcal{E}_{\rm pix}\bigl(\theta, \ln\lambda_{\rm ang} - p\ln\Delta\beta(\theta)\bigr)$（$p=0,2,4$，实验 1 实测 Float64 误差 $\le 7.3\times 10^{-12}$）的雅可比行列式为 $|\partial \ln\lambda_{\rm pix}/\partial \ln\lambda_{\rm ang}| \equiv 1$。
   - 因此，**当且仅当** $\ln\lambda$ 自由采样、采用**严格平坦（对 $\ln\lambda$ 均匀）**先验、且后验**完全不触碰先验边界**时，两者给出的边际后验 $p(\gamma\mid d)$ 和轮廓似然 $\max_{\ln\lambda}\ln\mathcal{E}$ **严格相同**（实验 2 五个场景均验证偏差 `0.0000`；实验 4 完整 15D Nautilus `1st_pixel_ex` vs `1st_angular_ex`：`gamma = 2.3049 ± 0.0210` vs `2.3048 ± 0.0215`，`log Z = 3078.48` vs `3078.49`）。
   - **但在实际建模中，只要以下任一条件出现，`angular` 就会立即引入严重 $\gamma$ 系统偏置或误差低估，而 `pixel` 全面免疫**：
     1. **默认/常规先验下界截断（灾难性正向偏置 `+5.5σ ~ +18.2σ`）**：`PixelizedSourceModel` 当前的**库默认配置**是 `regularization_type="second-order"` + `regularization_units="angular"` + 默认先验 $[\ln 10^{-4}, \ln 10^4] = [-9.21, +9.21]$。在基准算例（$n=40$）上，`angular` 的真实最优值 $\ln\lambda_{\rm ang}^* = -10.37$ 已远低于 `-9.21`；完整 15D Nautilus 中 **99.9% 后验权重钉死在下界 `-9.21`**，导致 **$\gamma = 2.4422 \pm 0.0171$（相对无截断偏置 `+0.1206` / `+5.7σ`，相对真值 `2.30` 偏置 `+6.9σ`）**！即便在一阶正则下，对致密源（$\sigma_s=0.05''$），`angular` 仍触发 **`+7.4σ`**（默认先验）至 **`+18.2σ`**（示例先验 `[-6.91, 6.91]`）偏置。同一组先验下，`pixel` 全部位于 $[-3.2, +3.5]$ 中心区间，**零截断、`0.00σ` 偏置**。
     2. **固定 $\lambda$ 的多阶段建模（强拉向校准点偏置 `1.4σ ~ 3.6σ`）**：在常见的“先用 SIE ($\gamma=2.0$) 标定 $\lambda$ 并固定、再测 EPL $\gamma$”流程中，`pixel` 在全部 5 个场景下几乎零偏（`-0.12σ ~ 0.00σ`），而 `angular` 在全部 5 个场景下把 $\gamma$ 强烈拉回 `2.0`：**`-1.41σ`**（基准 1 阶）、**`-3.56σ`**（基准 2 阶）、**`+2.45σ`**（浅斜率 $\gamma=1.7$）、**`-2.78σ`**（致密源）、**`-2.41σ`**（$n=80$ 高分辨率）。即便把 $\lambda$ 固定在真值 $\gamma_{\rm true}=2.3$ 处，二阶 `angular` 仍会人为压缩 $\sigma_\gamma$ **15.3%**（`0.847×` vs `pixel` `0.997×`）。
     3. **非均匀先验（阶段传递高斯先验 / 线性 $\lambda$ 均匀先验）**：从 SIE 传递高斯先验 $\mathcal{N}(\mu_{\rm SIE}, 0.2^2)$ 时，`pixel` 偏置 `-0.03σ ~ 0.00σ`，`angular` 偏置 `-0.20σ ~ -0.98σ`。
     4. **默认 `differentiate_source_bbox=False` 下的自动微分梯度误差**：偏离最优 $\lambda^*(\gamma)$ 脊线时，`angular` 因丢弃额外项 $-p\,W^{-1}(\partial W/\partial\gamma)(\partial\ln\mathcal{E}/\partial\ln\lambda)$，使 $\partial\ln\mathcal{E}/\partial\gamma$ 相对误差飙升至 **67%–106%**（1 阶）和 **223%**（2 阶），并使 L-BFGS-B 停在更低的 $\ln\mathcal{E}$ 与更大的真实梯度范数上。
3. **击破保留 `angular` 的唯一常见直觉——2D 连续统分辨率标度**：
   - 过去保留 `angular` 的初衷是“除以 $\Delta\beta$ 后正则强度应与网格分辨率 $n$ 无关”。**理论与实验证明这是错误的**：2D 离散正则二次型是对格点求和而未乘以面积元 $(\Delta\beta)^2$：
     - **一阶正则（$k=1$）**：$\sum_{i,j} [(\Delta_x s)^2 + (\Delta_y s)^2] \to \iint |\nabla s|^2\,dx\,dy$。**`pixel` 单位本身才是精确的 2D 连续统 Dirichlet 能量**，同时具备**分辨率不变性**与 **2D 共形/MST 缩放不变性**！实验 1 验证：$n=40 \to 80$ 时，$\ln\lambda_{\rm pix}^*$ 仅微变 `0.17`（`+0.659 -> +0.831`），而 `angular` 随 $(n-1)^{-1.56 \to -2}$ 急剧下坠（`-4.62 -> -6.81`）。
     - **二阶正则（$k=2$）**：连续统能量 $\iint (s_{xx}^2+s_{yy}^2)\,dx\,dy \approx (\Delta\beta)^{-2}\sum (\Delta^2 s)^2$，而 `angular` 乘了 $(\Delta\beta)^{-4}$，多出 $(\Delta\beta)^{-2}$！实验 1 验证：`angular` 随 $(n-1)^{-1.92}$ 下坠至 $10^{-6}\text{--}10^{-9}$，`pixel` 随 $(n-1)^{+2.08}$ 温和增长且在 $n\in[20,80]$ 始终停留在 $O(1\text{--}35)$。
     - **零阶正则（$k=0$）**：代码中 `angular` 与 `pixel` 的 `_spacing_factor` 本就同为 `1.0`，完全无区别。
4. **静态源框（`fixed_source_bbox`）下两者完全等价**：
   - 实验 3 验证：静态源框下 $W$ 为常数，两者仅相差一个与 $\gamma$ 无关的常数平移 $\Delta\ln\lambda = p\ln\bigl((n-1)/W\bigr)$（基准算例下 1 阶 `6.2243`、2 阶 `12.4486`），重构像素差异 $\le 1.2\times 10^{-7}$、证据差异 $\le 5\times 10^{-5}$（仅来自固定框的 float32 存储舍入）。
5. **广义上是否可以删除 `angular` 单位？**
   - **科学上完全支持删除 `angular`、全库统一为 `pixel` 单位**：没有任何场景下 `angular` 优于 `pixel`（静态框下等价，动态框下全面劣于 `pixel`，连分辨率标度直觉也已被 2D 连续统分析证伪）。
   - **工程迁移时的唯一注意事项**：
     1. 切换为 `pixel` 后，最优 $\ln\lambda_{\rm pix}^*$ 会整体上移 $+p\ln\bigl((n-1)/W\bigr)$（约 `+5 ~ +7` 对 1 阶、`+10 ~ +14` 对 2 阶）；
     2. 在采样先验下界设置上，`pixel` 下极小值（如 `1e-3` 即 `-6.91`）对应的物理正则远弱于 `angular` 下的 `1e-3`（等效 $\lambda_{\rm eff} \approx 0.5$），在 Nautilus 初始宽先验探索期会增加 PCG 迭代次数（实验 4 中 `1st_pixel_ex` 耗时 `465s` vs `1st_angular_ex` `273s`）。采用更贴合 `pixel` 量级的默认先验范围（如 $[\ln 10^{-2}, \ln 10^4]$ 或 $[\ln 10^{-3}, \ln 10^4]$，结合源振幅量级）可同时兼顾零截断与高效 PCG 收敛；
     3. 若直接删除 `regularization_units="angular"`，需同步更新库内若干硬编码旧 $\ln\lambda$ 的示例脚本（如 `euclid_dr1_pipe.py`、`pix_src_epl_sh_lens_light_compact` 中曾被迫下调至 `1e-5` 的先验区间）及相关单元测试，并明确破坏性变更/弃用策略。

---

## 二、数学原理：恒等式、雅可比与 2D 连续统标度

在 `TinyLensGpu/utils/inversion/regularization.py`（L462–L468）中，两种单位仅相差一个标量因子：
$$s_f(\theta) = \begin{cases} 1, & \text{pixel 或 zero-order} \\ \Delta\beta(\theta)^{-p} = \left(\dfrac{n-1}{W(\theta)}\right)^p, & \text{angular},\quad p=\begin{cases}2 & \text{first-order}\\ 4 & \text{second-order}\end{cases} \end{cases}$$

因此，任意质量参数 $\theta$ 与正则超参 $\eta = \ln\lambda$ 下：
$$H_{\rm ang}(\theta, \eta_{\rm ang}) = e^{\eta_{\rm ang}}\Delta\beta(\theta)^{-p}\, D Q_0 D \equiv H_{\rm pix}\!\bigl(\eta_{\rm ang} - p\ln\Delta\beta(\theta)\bigr)$$

由此直接导出四条核心推论：

1. **单位雅可比边缘化定理**：对固定 $\theta$ 做变量替换 $\eta_{\rm pix} = \eta_{\rm ang} - p\ln\Delta\beta(\theta)$，雅可比 $|\partial\eta_{\rm pix}/\partial\eta_{\rm ang}| \equiv 1$。故当先验 $\pi(\eta) = \text{const}$ 且无边界截断时：
   $$\int \mathcal{L}_{\rm ang}(\theta, \eta_{\rm ang})\,d\eta_{\rm ang} \equiv \int \mathcal{L}_{\rm pix}(\theta, \eta_{\rm pix})\,d\eta_{\rm pix}.$$
2. **MST / 动态框脊线斜率**：在爱因斯坦半径附近 $\beta(r)\approx(\gamma-1)(r-\theta_E)$，动态框宽度 $W(\gamma)\propto(\gamma-1)$，源在像素坐标中的尺度 $M = (n-1)R_s/W$ 近似不变。故 $\frac{d\ln\lambda_{\rm pix}^*}{d\gamma}\approx 0$，而：
   $$\frac{d\ln\lambda_{\rm ang}^*}{d\gamma} \approx \frac{p}{W}\frac{dW}{d\gamma} \approx \frac{p}{\gamma-1} \quad (\gamma=2.3\text{ 时：1 阶 }\approx +1.5,\; \text{2 阶 }\approx +3.1).$$
3. **2D 连续统能量标度**：设光滑源 $s(x,y) = f(x/R_s, y/R_s)$ 离散在间隔 $\Delta\beta = W/(n-1)$ 的 $n\times n$ 网格上（$M=R_s/\Delta\beta$），由 MacKay 证据方程 $\lambda^* (s^T R s) \approx N_{\rm eff}(\text{独立于 }n)$：
   - **一阶正则**：$s^T Q_0^{(1)} s \approx \iint |\nabla f|^2\,du\,dv \propto M^0 \implies \lambda_{\rm pix}^* \propto n^0 W^0$（**分辨率与缩放双不变**），而 $\lambda_{\rm ang}^* \propto (\Delta\beta)^2 \propto W^2 / (n-1)^2$。
   - **二阶正则**：$s^T Q_0^{(2)} s \approx M^{-2}\iint (f_{uu}^2+f_{vv}^2)\,du\,dv \implies \lambda_{\rm pix}^* \propto (n-1)^2 (R_s/W)^2$（MST 下不变），而 $\lambda_{\rm ang}^* \propto (\Delta\beta)^4 M^2 \propto W^2 R_s^2 / (n-1)^2$（**既不具备分辨率不变性，又在 MST 下按 $\kappa^4$ 剧烈漂移**）。
4. **Detached-bbox 额外梯度误差**：当 `differentiate_source_bbox=False`（库默认）冻结 $W$ 反传时，`angular` 相比 `pixel` 额外丢失：
   $$\Delta_{\rm ang-pix}\!\left(\frac{\partial\ln\mathcal{E}}{\partial\gamma}\right) = -\frac{p}{W}\frac{\partial W}{\partial\gamma}\cdot \frac{\partial\ln\mathcal{E}}{\partial\ln\lambda}.$$

---

## 三、定量实验结果汇总

所有实验脚本与原始 JSON 数据均保存在本目录：
- [`exp1_ridge_and_mst.py`](./exp1_ridge_and_mst.py) → [`exp1_results.json`](./exp1_results.json)
- [`exp2_prior_and_fixed_lambda_bias.py`](./exp2_prior_and_fixed_lambda_bias.py) → [`exp2_results.json`](./exp2_results.json)
- [`exp3_grad_opt_precision.py`](./exp3_grad_opt_precision.py) → [`exp3_results.json`](./exp3_results.json)
- [`exp4_nautilus_sampling.py`](./exp4_nautilus_sampling.py) → [`exp4_results.json`](./exp4_results.json) 与 `nautilus_runs/`
- [`make_plots.py`](./make_plots.py) → [`reg_unit_diagnostics.png`](./reg_unit_diagnostics.png)

### 实验 1：精确恒等式、$(\gamma, \ln\lambda)$ 脊线与网格分辨率 $n$ 标度

1. **精确恒等式检验（Float64 稠密 Cholesky，$\gamma \in \{1.7, 2.0, 2.3, 2.6\}$）**：
   - `zero-order` / `first-order` / `second-order` 在 `rho=0` 与自适应 `rho=4` 下，`max |logE_ang - logE_pix|` 均为 **`1.8e-12 ~ 7.3e-12`**。
2. **网格分辨率标度（$\gamma=2.3$，$n = 20, 30, 40, 60, 80$）**：

| $n$ | $\Delta\beta$ (`"`) | 1 阶 $\ln\lambda_{\rm pix}^*$ | 1 阶 $\ln\lambda_{\rm ang}^*$ | 2 阶 $\ln\lambda_{\rm pix}^*$ | 2 阶 $\ln\lambda_{\rm ang}^*$ |
|---:|---:|---:|---:|---:|---:|
| 20 | 0.0914 | `+0.166` (`1.18`) | `-4.620` (`9.86e-3`) | `+0.547` (`1.73`) | `-9.025` (`1.20e-4`) |
| 30 | 0.0599 | `+0.534` (`1.71`) | `-5.098` (`6.11e-3`) | `+1.492` (`4.45`) | **`-9.772`**（越过 `-9.21`!） |
| 40 | 0.0445 | `+0.659` (`1.93`) | `-5.566` (`3.83e-3`) | `+2.084` (`8.04`) | **`-10.365`**（越过 `-9.21`!） |
| 60 | 0.0294 | `+0.767` (`2.15`) | `-6.285` (`1.86e-3`) | `+2.933` (`18.8`) | **`-11.171`**（越过 `-9.21`!） |
| 80 | 0.0220 | `+0.831` (`2.29`) | `-6.806` (`1.11e-3`) | `+3.531` (`34.2`) | **`-11.741`**（越过 `-9.21`!） |
| 拟合幂律 $\lambda^* \propto (n-1)^\alpha$ | — | **$\alpha = +0.44$（趋近 0）** | **$\alpha = -1.56$（趋近 -2）** | **$\alpha = +2.08$（理论 +2）** | **$\alpha = -1.92$（理论 -2）** |

### 实验 2：五种建模场景下的 $\gamma$ 系统偏置矩阵（全质量+剪切轮廓化 + 精确 2D 数值边缘化）

下表报告各配置相对于**无截断平坦 $\ln\lambda$ 边际后验**的斜率偏移 $\Delta\gamma$（及其以无截断 $\sigma_\gamma$ 计的显著性）：

| 场景（$n$, 阶数, $\gamma_{\rm true}$） | 单位 | 最优 $\ln\lambda^*$ | 无截断平坦先验 | 库默认 `[-9.21, 9.21]` | 示例 `[-6.91, 6.91]` | SIE 高斯传递 ($\sigma=0.2$) | 固定 $\lambda$ 于 SIE ($\gamma=2.0$) | 固定 $\lambda$ 于真值（$\sigma_\gamma$ 缩水比） |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **基准 1 阶** (`40, 1st, 2.3`) | `pixel` | `+0.657` | `0.00σ` | `0.00σ` | `0.00σ` | `0.00σ` | **`0.00σ`** | `0.00σ` (`1.000×`) |
| | `angular` | `-5.567` | `0.00σ` | `0.00σ` | `0.00σ` | `-0.21σ` | **`-1.41σ`** (`-0.0313`) | `-0.14σ` (`1.004×`) |
| **基准 2 阶（库默认）** (`40, 2nd, 2.3`) | `pixel` | `+2.080` | `0.00σ` | **`0.00σ`** | **`0.00σ`** | `-0.03σ` | **`-0.12σ`** | `0.00σ` (`0.997×`) |
| | `angular` | `-10.369` | `0.00σ` | **`+5.54σ`** (`+0.1142`) | **`+11.07σ`** (`+0.2281`) | **`-0.98σ`** | **`-3.56σ`** (`-0.0733`) | `-0.08σ` (**`0.847×`**) |
| **浅斜率 1 阶** (`40, 1st, 1.7`) | `pixel` | `+1.040` | `0.00σ` | `0.00σ` | `0.00σ` | `0.00σ` | **`0.00σ`** | `0.00σ` (`0.999×`) |
| | `angular` | `-5.362` | `0.00σ` | `0.00σ` | `0.00σ` | `+0.25σ` | **`+2.45σ`** (`+0.0218`, $\sigma$ 缩至 `0.63×`) | `+0.16σ` (`0.969×`) |
| **致密源 1 阶** ($\sigma_s=0.05''$, `40, 1st, 2.3`) | `pixel` | `-3.220` | `0.00σ` | **`0.00σ`** | **`0.00σ`** | `0.00σ` | **`-0.05σ`** | `+0.02σ` (`0.997×`) |
| | `angular` | `-9.931` | `0.00σ` | **`+7.44σ`** (`+0.1151`) | **`+18.15σ`** (`+0.2806`) | `-0.20σ` | **`-2.78σ`** (`-0.0430`) | `+0.62σ` (`0.974×`) |
| **高分辨率 1 阶** (`80, 1st, 2.3`, PCG+SLQ) | `pixel` | `+0.829` | `0.00σ` | `0.00σ` | `0.00σ` | `0.00σ` | **`0.00σ`** | `0.00σ` (`0.999×`) |
| | `angular` | `-6.806` | `0.00σ` | `0.00σ` | `+0.08σ`（触边） | `-0.22σ` | **`-2.41σ`** (`-0.0554`) | `+0.28σ` (`0.964×`) |

### 实验 3：自动微分梯度误差、9D L-BFGS-B 优化、Float32 精度与静态框检验

1. **默认 `differentiate_source_bbox=False` 下的 $\partial\ln\mathcal{E}/\partial\gamma$ 相对误差**：
   - 1 阶正则：`truth_on_ridge`（`pixel` 24.8% vs `angular` 31.7%），偏离脊线 $\Delta\ln\lambda=+1$（`pixel` **6.3%** vs `angular` **67.0%**），$\Delta\ln\lambda=-1$（`pixel` **54.4%** vs `angular` **106.1%**）。
   - 2 阶正则：`truth_on_ridge`（`pixel` 8.7% vs `angular` 16.7%），$\Delta\ln\lambda=-1$（`pixel` **27.0%** vs `angular` **223.0%**）。
2. **9D L-BFGS-B 联合优化（3 组初值 $\gamma_0 \in \{1.85, 2.00, 2.55\}$ 平均）**：
   - 开启完整框导数（`differentiate_source_bbox=True`）：`pixel` 与 `angular` 均收敛到同一全局最优（1 阶 `gamma=2.31375`, `logE=3146.118`；2 阶 `gamma=2.32777`, `logE=3358.994`），`pixel` 函数调用略少（`65.3 vs 66.7`、`50.0 vs 54.7`）。
   - 默认截断框导数（`differentiate_source_bbox=False`）：`angular` 停在更低 $\ln\mathcal{E}$（1 阶 `3145.281` vs `3145.542`）和更大真实梯度范数（`19.6` vs `9.1`）。
3. **Float32 算子精度（PCG+SLQ 与 Block）**：
   - 即便在 $n=80, \gamma=1.6$, 2 阶 `angular` 下 `scale_factor` 高达 $5.77\times 10^7$，当前库中 `z`-空间/归一化 CR-SLQ 路径仍保持良好数值稳定性（SLQ Float32 相对 Float64 误差：`pixel` `-0.0562` vs `angular` `-0.0582`，PCG 迭代均为 24 步）；`block` 证据在 $n=80$ 存在至多 `0.021` 的额外 float32 差异。
4. **静态源框（`fixed_source_bbox`）严格等价检验（$\gamma \in [1.7, 2.6]$）**：
   - 只需固定常数平移（1 阶 `6.2243`，2 阶 `12.4486`，与 $\gamma$ 完全无关），两者在全部 $\gamma$ 点上重构源像素差 $\le 1.2\times 10^{-7}$，对数证据差 $\le 5.0\times 10^{-5}$（仅受固定框 float32 存储精度限制）。

### 实验 4：完整 15D Nautilus 联合采样（直接复现 `fit_lens_src_pos_like.py`）

配置与 `fit_lens_src_pos_like.py` 一致（15 个动态参数：EPL+Shear+Sersic 透镜光+`log_lambda_reg`，`PixelizedImageProbModelOperator(solver_type="pcg")`，`n_live=150, n_eff=600, n_batch=100, seed=42`）：

| 实验配置 | $\ln\lambda$ 先验区间 | $\gamma$ 中位数 [16%, 84%] | $\sigma_\gamma$ | $\ln\lambda$ 中位数 | 下界钉死比例 | $\mathrm{Corr}(\gamma, \ln\lambda)$ | 斜率 $d\ln\lambda/d\gamma$ | $\log Z$ | 调用数 / 耗时 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`1st_pixel_ex`** | `[-6.91, +6.91]` | **2.3049** `[2.2836, 2.3255]` | 0.0210 | `+0.6490` | **0.0%** | **`-0.0088`** | **`-0.029`** | `3078.48` | `36600 / 465s` |
| **`1st_angular_ex`** | `[-6.91, +6.91]` | **2.3048** `[2.2831, 2.3258]` | 0.0215 | `-5.5682` | 0.0% | **`+0.3337`** | **`+1.175`** | `3078.49` | `35500 / 273s` |
| **`2nd_pixel_default`** | `[-9.21, +9.21]` | **2.3213** `[2.3007, 2.3417]` | 0.0205 | `+2.0813` | **0.0%** | **`+0.1252`** | **`+0.596`** | `3291.64` | `36700 / 535s` |
| **`2nd_angular_default`** | `[-9.21, +9.21]` | **`2.4422`** `[2.4257, 2.4595]` | 0.0171 | **`-9.2056`** | **99.9%!** | `+0.0487` | `+0.022` | **`3227.63`** | `36300 / 250s` |
| **`2nd_angular_wide`** | `[-18.42, +9.21]` | **2.3216** `[2.3002, 2.3436]` | 0.0210 | `-10.3097` | 0.0% | **`+0.4695`** | **`+2.455`** | `3291.19`* | `35500 / 430s` |

> *注：`2nd_angular_wide` 的先验宽度为 `27.63`（`2nd_pixel_default` 为 `18.42`），两者先验体积差为 $\ln(27.63/18.42)=\ln 1.5=0.4055$，与实测 $\log Z$ 差值 `3291.64 - 3291.19 = 0.45` 完全吻合。另外，官方既有参考运行 `examples/.../output_single/run_85zcwanw`（1 阶 `angular`）的实测相关性为 `+0.3175`（斜率 `+1.146`），与本次 `1st_angular_ex` 高度一致。

---

## 四、代码库影响面与工程建议

全库检索 `regularization_units` / `"angular"` / `_spacing_factor` 表明，当前仅极少数模块直接引用该开关：
- **核心库**：
  - `TinyLensGpu/PhysicalModel/LensImage/Pixelized/Light/pixelized_source.py`（默认 `regularization_units="angular"`）
  - `TinyLensGpu/utils/inversion/regularization.py`（`VALID_REGULARIZATION_UNITS`、`_spacing_factor`）
  - `TinyLensGpu/ObservationModel/LensImage/pixelized_image_model.py` & `pixelized_image_model_operator.py`（透传给 `FiniteDifferenceRegularization`）
  - `TinyLensGpu/utils/gmg_preconditioner.py`（L289–L294 中 `scale_factor=None` 时的旧 angular 回退分支）
  - `TinyLensGpu/example_support/adaptation.py`（导出元数据）
- **需要同步核查的调用点**：
  - 所有硬编码 `log_lambda_reg` 先验或定值的示例（如 `euclid_dr1_pipe.py` 中曾被迫下调至 `1e-5` 的 `F_LOG_LAMBDA_BOUNDS`、`pix_src_epl_sh_lens_light_compact` 中的 `[log(1e-5), log(1e1)]`、`pix_src_epl_sh_lens_light` 中的 `[log(1e-3), log(1e3)]`）；
  - 单元测试 `tests/test_regularization.py`、`tests/test_overlap_evidence.py`、`tests/test_pixelized_operator.py` 及少量使用硬编码 `log_lambda_reg=-2.5 / -3.2` 的测试。

**推荐落地方案**：
1. **将像素化源有限差分正则化统一为 `pixel` 单位（移除 `"angular"` 缩放分支）**，彻底消除 `scale_factor = ((n-1)/W)^p` 带来的默认先验截断偏置、固定 $\lambda$ 多阶段偏置、人为 $(\gamma, \ln\lambda)$ 相关性以及 detached-bbox 额外梯度误差。
2. **同步校准默认 `log_lambda_reg` 先验区间**：考虑到 `pixel` 单位下典型 $\lambda_{\rm pix}^* \sim O(10^{-2}\text{--}10^2)$，且在极弱正则（$\lambda_{\rm pix} \lesssim 10^{-3}$）区 PCG 迭代更慢，建议默认先验围绕 `pixel` 单位设置（例如 `[log(1e-3), log(1e4)]` 或 `[log(1e-2), log(1e4)]`），既覆盖致密源与高分辨率 $n=80$ 二阶正则，又避免初始采样浪费在极病态弱正则区。
