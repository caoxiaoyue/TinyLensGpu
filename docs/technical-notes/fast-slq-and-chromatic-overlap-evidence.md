# FastSLQ 与 ChromaticOverlap 贝叶斯证据优化实验总结

本技术笔记记录了针对算子后端 [`PixelizedImageProbModelOperator`](../../TinyLensGpu/ObservationModel/LensImage/pixelized_image_model_operator.py) 中源像素对数行列式比 $\log|A_s| - \log|\lambda R|$ 的瓶颈诊断、原型算法设计、精度–平滑性–自动微分验证及 GPU 吞吐边界实验。

**复现脚本入口**：[`../../.scratch/fast-slq-chromatic-overlap/experiments/reproduce_pareto.py`](../../.scratch/fast-slq-chromatic-overlap/experiments/reproduce_pareto.py)（使用 [`synthetic_fixture.py`](../../.scratch/fast-slq-chromatic-overlap/experiments/synthetic_fixture.py) 生成的自包含合成强透镜数据，零外部路径依赖）。

> **实验配置归属（Provenance）**  
> 除非另有说明，以下全部数值来自：NVIDIA RTX 5080 (16 GB VRAM)、JAX 0.7.1、Float32 默认算符（`XLA_PYTHON_CLIENT_PREALLOCATE=false`）、仓库基线提交 `3876e63`；测试对象为 100×100 合成像素级强透镜模型（`dpix=0.05"`，SIE 偏折真值 $\theta_E=1.0'', e_1=0.1, e_2=0.0$，可选 EPL 斜率 $\gamma=2.0$，Gaussian 源 $\sigma=0.15''$，可选 Sérsic 透镜光 $R_{\rm eff}=1.0'', n=4.0$，15×15 Gaussian PSF $\sigma=0.05''$ 或宽 PSF $\sigma=0.15''$，外半径 $1.90''$ 环形掩膜后 `N_fit = 4548` 有效拟合像素，`nsub=4` 亚像素积分，`cubic_hermite` 源插值，固定方形源网格框 `(-0.3, 0.5, -0.3, 0.5)`）。

---

## 1. 核心结论与选型图谱

此前算子后端的三种 `evidence_logdet` 选项存在明显的“速度–精度–正则阶数”断层：

1. **`"block"` (`Block-10`)**：速度极快，**完全确定性且局部光滑**，但存在严重的**参数相关系统倾斜**（`80×80` 一阶正则对 $\ln\lambda$ 相对 RMSE 高达 **`350.77`**；`40×40` 将最优 $\ln\lambda^*$ 推偏 `+0.25`、EPL 斜率 $\gamma^*$ 推偏 `-0.020`）。
2. **`"overlap"` (现有 `OverlapLogdet(tile=10)`)**：一阶与质量几何敏感性极准，但通过 `lax.scan` 串行循环 49 个窗口共执行 **19,600 次全图 2D FFT**，在 RTX 5080 上单点达 **`46.46 ms`**（端到端 ~`18 prop/s`）。
3. **`"slq"` (现有 `ProbingSLQLogdet`)**：支持零/一/二阶全阶高精度，但当前默认路径在 `80×80` 上独立耗时 **`43.92 ms`**（端到端一阶 `32.7/s`、二阶 `20.5/s`）。

通过原型实现并在精确 Dense Cholesky（`40×40` 为 `1600×1600`、`80×80` 为 `6400×6400`）真值上标定，两条互补优化路径同时突破了上述瓶颈：

- **`ChromaticOverlap`（`compact_gemm`）直接取代/加速 `"overlap"`**：用**一次批处理周期着色 FFT PSF 卷积 + $C^1$ 升余弦平滑光晕 + 稀疏活跃像素紧致 GEMM + 全矢量化 4 批容斥原理 Cholesky**，在 `80×80` 上把 `"overlap"` 从 **`46.46 ms` 压到 `1.23–1.77 ms`（`26×–38×` 加速）**：
  - `ChrOv(5,18,h3-5.5)` 端到端一阶吞吐达 **`347.5/s`**（快过旧版默认 `Block-10` 的 `326.1/s`），一阶 `ln λ` RMSE 从 `350.77` 降至 **`6.87`**（`51×`），`theta_E` RMSE 从 `5.62` 降至 **`0.20`**（`28×`）。
  - `ChrOv(8,22,h2.5-4.5)` 端到端一阶 **`259.9/s`**，一阶 RMSE **`4.06`**（`86×`），宽 PSF（$0.15''$）RMSE **`3.08`**（优于原版 `Overlap10` 的 `3.59`），`theta_E` RMSE **`0.12`**、`gamma` RMSE **`0.20`**，且 100% 确定性无蒙特卡洛方差。
- **`FastSLQ`（解耦 `map4` + 轻量化探针调度）加速 `"slq"`**：对 [`_slq_krylov.py`](../../TinyLensGpu/ObservationModel/LensImage/_slq_krylov.py) 用 `jax.custom_vjp` 解耦前向与反向探针调度（保留全部 Golub–Kahan、Daleckii–Krein VJP 与 BQR 安全网），结合轻量 `P3` 探针：
  - `P3(9, k=8)` 在 `80×80` 上实现 `3.99 ms`（`vmap24` `3.05 ms/pt`），二阶 `ln λ` RMSE 仅为 **`0.96`**（远胜 `Overlap10` 的 `8.34`），二阶端到端吞吐 **`204.2/s`**（比现有 `HEAD SLQ` 快 **`10×`**）。
  - `P3(9, k=12)` 在 `80×80` 上实现一阶 RMSE **`1.48`**、二阶 **`0.96`**、宽 PSF **`3.09`**、端到端 `155.8–168.9/s`，成为全阶通吃的精确高速方案。

---

## 2. 现有路径根因诊断

### 2.1 `Block-10`：确定性光滑，但存在物理机制导致的系统倾斜
在 `40×40` 极细步长（$\Delta\gamma = 0.001$）与 `80×80` 扫描中验证，`Block-10` **不会发生随机数值跳变**（连续调用零方差，$\gamma \in [1.990, 2.015]$ 上最大二阶差分 `max_d2_kink = 0.00879`，比 `Exact` 的 `0.01074` 更光滑）。其参数估计偏差来自三重近似叠加：
1. **忽略亚像素 `nsub` 权重**：`build_data_blocks` 仅使用单射线投影。
2. **忽略 PSF 非对角低通相关（主因）**：PSF 卷积抑制高频模式而保留低频平滑模式；仅用对角矩阵 $W_{\rm diag}$ 会系统高估高频自由度，导致 `80×80` 一阶在弱先验 $\ln\lambda=-13.3$ 处出现 **`-975.07 nats`** 偏差、在 $\ln\lambda=-9.23$ 处翻转为 `+32.76`。
3. **非重叠 `10×10` 硬切割**：同时切断了窗口边界上的数据相关性与正则矩阵 $R$ 耦合，使 `80×80` $\theta_E \in [0.85, 1.15]$ 产生 `-15.34` 倾斜、EPL $\gamma \in [1.80, 2.20]$ 产生 **`-23.86`** 倾斜。

### 2.2 原版 `OverlapLogdet(tile=10)`：串行扫描导致的 19,600 次 FFT
在 `n=80, tile=10` 下共有 $(80/10-1)^2 = 49$ 个 `20×20` 最大窗口。[`_overlap_logdet.py`](../../TinyLensGpu/ObservationModel/LensImage/_overlap_logdet.py) 的 [`_group_difference`](../../TinyLensGpu/ObservationModel/LensImage/_overlap_logdet.py#L116-L146) 使用 `lax.scan(jax.checkpoint(term), ...)` 串行遍历这 49 个窗口，且每次调用 `_panel_gram` 对窗口内 `400` 个源像素列逐列执行全图 2D `rfft2/irfft2` 卷积——总计 **`49 × 400 = 19,600` 次 FFT**，导致单点耗时 `46.46 ms`，且在 [`build_likelihood.py`](../../TinyLensGpu/Inference/build_likelihood.py#L51-L52) 中只能将默认批量分块设为 `chunk=1`。

### 2.3 现有 `HEAD SLQ` (`evidence_logdet="slq"`)：4 项可拆解开销
1. **一阶默认探针与步数过重**：[`pixelized_image_model_operator.py`](../../TinyLensGpu/ObservationModel/LensImage/pixelized_image_model_operator.py#L395-L400) 为一阶设置了 `slq_probing_stride=6`（36 探针）× `slq_lanczos_steps=16`（576 Krylov 步），相比 `P3(9, k=12)`（108 步）和 `P3(9, k=8)`（72 步）计算量多 `5.3×–8×`。
2. **前向与反向未解耦的 `lax.map(..., batch_size=4)`**：[`_slq_krylov.py`](../../TinyLensGpu/ObservationModel/LensImage/_slq_krylov.py#L389-L396) 为防止 `jax.grad` / `vmap(grad)` 在展开正交基时突破 16 GB 显存限制（高 `k` 或 `k_zero=48` 时），对 `k >= 12 & n_probes > 4` 强制按 `batch_size=4` 串行切批执行 `jax.checkpoint(one_probe)`，连纯前向采样评估也被拖慢 `2×–3×`。
3. **增广双对角化 Golub–Kahan（GK）**：[`_slq_logdet.py`](../../TinyLensGpu/ObservationModel/LensImage/_slq_logdet.py#L1007-L1035) 在 `(N_d + 2 N_s)` 维执行二次重正交化 GK 以将 Float32 动态范围从 $1/\varepsilon$ 扩展至 $1/\varepsilon^2$，**此安全机制在极端低噪声/高条件数工况下不可移除**。
4. **`make_likelihood` 分块上限与二阶 CR 回退 BQR**：[`build_likelihood.py`](../../TinyLensGpu/Inference/build_likelihood.py#L55-L62) 对一阶使用 `chunk=4`、二阶使用 `chunk=1`（因二阶行配对 CR 因子分解在大 chunk 上触发寄存器溢出悬崖）；且当 Float32 二阶 CR 未通过 `second_order_cr_accuracy_ok` 校验时，[`_slq_logdet.py`](../../TinyLensGpu/ObservationModel/LensImage/_slq_logdet.py#L840-L860) 会回退到串行行级 `factor_2nd_order_bqr`。

---

## 3. ChromaticOverlap 算法设计与关键发现

### 3.1 核心流水线
1. **周期图着色与单次批卷积**：选定着色步幅 $p$（颜色数 $C = p^2$），为源网格节点 $(y, x)$ 赋予周期颜色 $c = (y \bmod p) p + (x \bmod p)$，越界索引 `n^2` 丢弃到颜色槽 `C`。通过预置换插值权重 `(w_perm, i_perm)` 将源基一次散射成 `(C, n_render)`，**仅调用一次 batched FFT `psf_response.forward`** 并用 `noise_1d` 白化，得到 $Y \in \mathbb{R}^{C \times N_d}$（`80×80` 上仅需 **`0.16–0.28 ms`**）。
2. **$C^1$ 连续升余弦半权重光晕（严禁 `sqrt(mask)`）**：利用实时传入的已追踪拟合像素偏转坐标 `beta_active` 映射至连续源坐标 $(u_{x,c}, u_{y,c}) \in [0, n-1]^2$。对覆盖 $[x_0, x_1]\times[y_0, y_1]$（边长 $2b$）的窗口，按距窗口边缘的轴向距离 $d_x, d_y \ge 0$ 直接构造 $C^1$ 半权重：
   $$t_x = \operatorname{clip}\!\left(\frac{d_x - r_{\rm in}}{r_{\rm out} - r_{\rm in}}, 0, 1\right), \quad w_x = \tfrac{1}{2}(1 + \cos(\pi t_x)), \quad w_{\rm half} = w_x w_y \in [0, 1]$$
   直接计算 $Y_w = Y_{\rm colors} \cdot w_{\rm half}^T$ 并组装 $G_W = Y_w Y_w^T$，在 $w_{\rm half}=0$ 边界处一阶导数也为零，完全避开 $\mathrm{d}\sqrt{m}/\mathrm{d}m \to \infty$ 的 `NaN` 梯度问题。为避免同色像素跨窗口混叠，须满足：
   $$p \ge 2b + 2r_{\rm out} + \Delta_{\rm psf,src}$$
3. **稀疏活跃像素压缩（`compact_gemm`）与 TF32**：局部窗口仅 `530–783 / 4548` 个拟合像素满足 $w_{\rm half} > 0$。末尾填充零列后用 `idx = lax.stop_gradient(jnp.nonzero(wh > 0, size=compact_k, fill_value=Nd)[0])` 抽取紧致局部矩阵执行 `Precision.DEFAULT` GEMM。因为升余弦半权重在支撑边缘值与一阶导同时为零，`stop_gradient(nonzero)` 不影响梯度连续性。`80×80` 上该阶段从 `masked_gemm` 的 `3.93–5.97 ms`（`ChrOv(8,20)` 在 `vmap24` OOM）降至 **`0.59–0.61 ms`**（零 OOM），TF32 与 FP32 `HIGHEST` 的最大 $|0.5 \Delta\log\det|$ 差仅 **`1.4e-5`–`1.4e-3`**。
4. **全矢量化 4 批容斥原理**：无分支批量计算每个形状组内的 `(2b)^2` 主窗口以及 `top` (`b×2b`)、`left` (`2b×b`)、`corner` (`b×b`) 交集主子阵的 Cholesky 对数行列式差，完成 $\sum W - \sum T - \sum L + \sum C$。

---

## 4. 关键定量基准汇总

### 4.1 表 1：`80×80`（`Ns=6400`, `nsub=4`, `cubic_hermite`）综合 Pareto 对照 Exact Dense Cholesky

| 方法 | 独立耗时 (`1pt` / `vmap24`) | `Src1` 端到端 | `Joint Sersic` 端到端 | `Src2` 端到端 | 1 阶 `lnλ` RMSE | 2 阶 `lnλ` RMSE | `WidePSF` (0.15") | `theta_E` RMSE | `gamma` RMSE (`tilt`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Block10` (`HEAD` / `FastGMG`)** | `4.16 / 0.69 ms` | `326.1 / 562.9/s` | `340.2 / 404.7/s` | `557.4 / 569.7/s` | `350.77` | `16.73` | `135.20` | `5.62` | `6.57` (`-23.86`) |
| **`ChrOv(4,16,h3-5.5)`** | **`1.06 / 0.91 ms`** | **`391.0/s`** | `306.8/s` *(FrS)* | `390.0/s` | `8.60` | `15.67` | `14.68` | `1.22` | `0.64` (`-2.30`) |
| **`ChrOv(5,18,h3-5.5)`** | **`1.23 / 1.24 ms`** | **`347.5/s`** | `279.1/s` *(FrS)* / `83.3/s` *(ExS)* | `339.4/s` | **`6.87`** (51×) | `14.69` | `8.18` | **`0.20`** (28×) | `0.55` (`-1.79`) |
| **`ChrOv(8,22,h2.5-4.5)`** | **`1.77 / 2.18 ms`** | **`259.9/s`** | `220.5/s` *(FrS)* | `259.4/s` | **`4.06`** (86×) | `10.72` | **`3.08`** | **`0.12`** (47×) | **`0.20`** (`-0.68`) |
| **`ChrOv(8,24,h3.5-6.0)`** | `1.95 / 2.40 ms` | — | — | — | **`3.97`** | `10.74` | **`3.43`** | **`0.065`** | `0.21` (`-0.70`) |
| **`ChrOv(10,26,h3-5.5)`** | `3.19 / 3.68 ms` | `187.7/s` | `165.9/s` *(FrS)* | `186.5/s` | `5.29` | `8.28` | `3.97` | `0.44` | **`0.10`** (`-0.21`) |
| **`FastSLQ P2(4,k8)`** | `3.00 / 2.72 ms` | `239.2/s` | `203.5/s` *(FrS)* | `221.9/s` | `4.96` | **`1.77`** | `14.62` | `1.14` | `0.92` (`+3.30`, $g^*$ `+0.03`) |
| **`FastSLQ P3(9,k8)`** | `3.99 / 3.05 ms` | `222.9/s` | `191.0/s` *(FrS)* | **`204.2/s`** | `5.78` | **`0.96`** | `12.32` | **`0.33`** | **`0.26`** (`-0.72`) |
| **`FastSLQ P3(9,k12)`** | `5.47 / 4.44 ms` | `168.9/s` | `151.2/s` *(FrS)* | **`155.8/s`** | **`1.48`** | **`0.96`** | **`3.09`** | **`0.32`** | **`0.26`** (`-0.72`) |
| **`HEAD SLQ (P6,k16)`** | `43.92 / 34.88 ms` | `32.7/s` (`c=4`) | `31.2/s` (`c=4`) | `20.5/s` (`c=1`) | — | — | — | — | — |
| **`Overlap10` (gold)** | `46.46 ms / c=1` | — | `18.0/s` *(ExS)* | — | `2.19` | `8.34` | `3.59` | `0.04` | `0.09` (`-0.30`) |

> 补充发现（供后续评估）：`Joint Sersic` 下单轮 GMG V-cycle 的 `Free GMG-Schur` (`FrS`) 与 `Exact QR Schur` (`ExS`) 在 $\ln\lambda=-9.23$ 处 $\ln E$ 仅差 **`0.098 nats`**（`-3276.835` vs `-3276.737`），吞吐可从 `83.3/s` 升至 `279.1/s`（`3.35×`）；但共线 `MGE-20` 不可近似，且本轮里程碑优先保持既有 `ExS` 契约，将 `FrS` 留作独立可选后续项。

### 4.2 表 2：`80×80` `ChromaticOverlap` 分阶段耗时拆解（单点 ms）

| 方案与装配模式 | `(a) Color+PSF` (ms) | `(b) Grams` (ms) | `(c) Chol+IE` (ms) | 融合总计 (ms) | `vmap24` (ms/pt) |
|---|---:|---:|---:|---:|---:|
| `ChrOv(5,14)` `masked_gemm` (4548 px) | `0.130` | `3.927` | `0.520` | `4.572` | `3.925` |
| `ChrOv(8,20)` `masked_gemm` (4548 px) | `0.208` | `5.965` | `1.245` | `6.698` | OOM |
| `ChrOv(4,16)` `compact_gemm` (`k=768`, TF32) | `0.137` | `0.682` | `0.286` | **`1.056`** | **`0.915`** |
| `ChrOv(5,18)` `compact_gemm` (`k=1024`, TF32) | `0.163` | **`0.590`** | `0.525` | **`1.230`** | **`1.240`** |
| `ChrOv(8,22)` `compact_gemm` (`k=1024`, TF32) | `0.279` | **`0.605`** | `1.242` | **`1.774`** | **`2.183`** |
| `ChrOv(10,26)` `compact_gemm` (`k=1536`, TF32) | `0.379` | `1.104` | `2.352` | `3.191` | `3.678` |

### 4.3 表 3：`40×40` 4 工况精度、最优参数恢复及无裁剪 `compact_gemm` 自动微分复核

- 单元测试对照：`psf_forward_conv2d` vs `psf_response.forward` `max_abs_diff = 6.56e-7`；无屏蔽全色 `ChrOv(b=5, p=40, inf-halo)` vs `OverlapLogdet(b=5)` 差 **`1.22e-4`**；`ChrOv(5,14)` 5 次连续调用极差 `7.32e-4`。
- `40×40` 相对 Dense 真值 RMSE 与最优参数恢复（Exact：$\ln\lambda^*=-8.25, \gamma^*=2.07$）：
  - `Block10`: 1 阶 `363.69` / 2 阶 `25.16` / Wide `242.79` / Adapt($\rho=3$) `138.65` | $\ln\lambda^*$ 偏移 `+0.25`, $\gamma^*$ 偏移 `-0.020`, $\theta_E$ RMSE `18.193`
  - `ChrOv(5,14)`: 1 阶 `5.10` / 2 阶 `9.45` / Wide `5.28` / Adapt `4.50` | $\ln\lambda^*$ 偏移 **`0.00`**, $\gamma^*$ 偏移 **`0.000`**, $\theta_E$ RMSE `1.728`（`h2-4` 为 **`0.508`**）
  - `ChrOv(8,20)`: 1 阶 **`1.42`** / 2 阶 `4.95` / Wide **`2.69`** / Adapt `1.84` | $\ln\lambda^*$ 偏移 **`0.00`**, $\gamma^*$ 偏移 **`0.000`**
  - `Overlap10`: 1 阶 `0.33` / 2 阶 `3.04` / Wide `0.65` / Adapt `0.60` | $\ln\lambda^*$ 偏移 `0.00`, $\gamma^*$ 偏移 `0.000`, $\theta_E$ RMSE `0.00026`
  - `FastSLQ P3(9,k12)`: 1 阶 `11.16` / 2 阶 **`0.24`** / Wide `15.76` / Adapt `5.20` | $\ln\lambda^*$ 偏移 `0.00`, $\theta_E$ RMSE `0.824`
  - `FastSLQ P4(16,k12)`: 1 阶 `8.88` / 2 阶 **`0.31`** / Wide `15.46` / Adapt `1.98` | $\ln\lambda^*$ 偏移 `0.00`, $\theta_E$ RMSE **`0.258`**
- 无裁剪 `compact_gemm` 平滑性与 `jax.grad`（vs 中心差分 `eps=1e-3`）复核：

| 网格 | 无裁剪配置 | 实测 `max_nnz` | 选用 `compact_k` | 细网格 `max_d2_kink` | `jax.grad` 全有限 | `AD vs FD` 相对误差 |
|---|---|---:|---:|---:|:---:|---:|
| `40×40` | `ChrOv(5,14,h1.5-3)` | `906` | `1152` | `0.0019` | `True` | **`6.172e-04`** |
| `40×40` | `ChrOv(8,20,h1.5-3)` | `1731` | `2176` | `0.0021` | `True` | **`5.909e-04`** |
| `80×80` | `ChrOv(5,18,h3-5.5)` | `682` | `896` | `0.0013` | `True` | **`2.559e-03`** |
| `80×80` | `ChrOv(8,22,h2.5-4.5)` | `682` | `896` | `0.0012` | `True` | **`2.075e-03`** |

---

## 5. 已证伪方案与关键工程陷阱（请勿重复）

| 已证伪路线 / 陷阱 | 定量表现与问题 | 结论 |
|---|---|---|
| `SubBlk10`（0-FFT 亚像素块） | `80×80` 1 阶 RMSE 仍达 `109.09` | 缺 PSF 非对角相关，无效 |
| `ChrBlk10` & `ChrBlk10-2sh`（不重叠块） | `80×80` RMSE 仍 `52.75 / 53.84`，`40×40` $\ln\lambda^*$ 偏 `+0.25` | 必须用重叠窗口容斥修正先验边缘截断 |
| `tile_gram_hard` / `tile_gram_bilinear` | 若 $p < 4b$ 则严重混叠（RMSE `100.6–201.8`）；若 $p \ge 4b$（如 `4,16`）则 `4.37 ms` 且 `vmap24` OOM | `compact_gemm` 在精度、速度与显存上全面胜出 |
| `psf_forward_conv2d` | 精度等价（`6.56e-7`），但 `80×80` 耗时 `0.224 ms` 慢于 FFT `0.130 ms` | 直接保留 `PixelizedPSFResponse` 的 FFT 管线 |
| 硬截断 `0`-halo (`r_in=r_out=0`) | `40×40` 二阶差分跳变 `max_d2_kink = 0.435`，1 阶误差 `66.51` | 必须使用 $C^1$ 升余弦平滑光晕 |
| **`jit` 内隐式冻结偏转角（致命陷阱）** | `jit` 函数未接收动态 `beta_active` 或内部未 `fill_params`，常量折叠会触发 `+31..+56` 假 $\theta_E$ 倾斜 | **必须显式传递经 `jit` 追踪的 `beta_active`** |
| **`compact_k` 静默截断（致命陷阱）** | 若 `compact_k < max_nnz`（如 `40×40` 误用 `k=768/1024`），`max_d2_kink` 恶化至 `0.11–0.19`、`AD vs FD` 恶化至 `1.4–9.0e-2` | 生产必须自动估算容量并检测运行时 `overflow`，小图切换 `masked_gemm` |
| **对光晕掩膜取 `jnp.sqrt`** | 在零权重边界出现 $\mathrm{d}\sqrt{x}/\mathrm{d}x = \infty$ 导致 `jax.grad` 返回 `NaN` | 直接构建并相乘平滑半权重 `w_half` |
| **光晕宽度物理缩放** | `h1.5-3` 在 `40×40` 正常，到 `80×80` 因物理角宽度减半而截断 PSF（1 阶误差 `+61.5`） | 默认 `(r_in, r_out, p)` 必须按源网格角分辨率与 PSF 宽度物理定标 |
| **Caskade 与正则数据结构惯例** | 必须先 `import TinyLensGpu` 再 `import caskade`；`RegData` 为 3-tuple；`adaptive_reg_rho` 需用 `adaptive_reg_enabled` 判别 | 集成进主库时严格复用 [`_pixelized_regularization.py`](../../TinyLensGpu/ObservationModel/LensImage/_pixelized_regularization.py) 契约 |
