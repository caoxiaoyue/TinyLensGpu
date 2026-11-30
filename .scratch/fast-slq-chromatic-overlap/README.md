# FastSLQ 与 ChromaticOverlap 证据加速规划与复现档案

本目录记录在 [`PixelizedImageProbModelOperator`](../../TinyLensGpu/ObservationModel/LensImage/pixelized_image_model_operator.py) 中同时落地 **`FastSLQ`**（提速 `evidence_logdet="slq"`）与 **`ChromaticOverlap`**（直接取代并加速现有 `evidence_logdet="overlap"`）的正式规格、执行工单以及零外部路径依赖的自包含复现实验。

## 导航与核心资料

- **完整技术笔记（现象诊断 + 基准数据 + 避坑清单）**：[FastSLQ and ChromaticOverlap Bayesian evidence acceleration](../../docs/technical-notes/fast-slq-and-chromatic-overlap-evidence.md)
- **正式研发规格**：[spec.md](spec.md)
- **实现工单**：[issues/](issues/)
  - [01: Decouple SLQ forward probe parallelism from checkpointed VJP](issues/01-decouple-slq-forward-vjp.md)（可立即开工）
  - [02: Recalibrate SLQ default probe budgets and vectorized chunking](issues/02-recalibrate-slq-defaults-and-chunking.md)（依赖 `01`）
  - [03: Accelerate source-only Overlap evidence with ChromaticOverlap](issues/03-accelerate-source-only-overlap-evidence.md)（可立即开工）
  - [04: Support joint semi-linear inversion, autodiff, and batched chunking on accelerated Overlap](issues/04-joint-autodiff-and-batching-accelerated-overlap.md)（依赖 `03`）
  - [05: Qualify FastSLQ and ChromaticOverlap accuracy, throughput, and VRAM on GPU](issues/05-gpu-qualification-fast-slq-and-chromatic-overlap.md)（依赖 `02`, `04`）
- **自包含原型与复现脚本**：[experiments/](experiments/)
  - [`experiments/synthetic_fixture.py`](experiments/synthetic_fixture.py)：合成 SIE/EPL + Sérsic + PSF 强透镜配置与计时工具
  - [`experiments/prototypes.py`](experiments/prototypes.py)：纯 JAX `ChromaticOverlap` (`masked_gemm`/`compact_gemm`) 与 `FastSLQ` 原型实现
  - [`experiments/reproduce_pareto.py`](experiments/reproduce_pareto.py)：端到端准确性、平滑度、自动微分与吞吐复现入口

## 作用域与已锁定的产品决策

1. **双线交付且直接加速 `"overlap"`**：本工作包同时包含 `FastSLQ` 与 `ChromaticOverlap`；其中 `ChromaticOverlap` 直接取代/加速现有 `evidence_logdet="overlap"` 的底层实现，同时在小网格 / 全着色条件下自动保留精确主窗口语义。
2. **暂不运行真实透镜预检**：真实数据集（如 `J0946+1006` 与 `Euclid VIS`）的专项校验推迟到主库核心实现后的独立验收阶段。
3. **`Free GMG-Schur` 暂缓**：单透镜光组件近似 Schur 优化保留在技术笔记中供后续评估，本里程碑保持既有联合透镜光 Exact QR Schur 契约不变。
4. **`B1938+666` 严格超出作用域**：不得引用或修改任何 `B1938+666` 工作流、模型或测试。

## 复现实验运行方法

在仓库根目录激活 `tinylens_gpu` 环境后运行（自包含，无外部目录依赖）：

```bash
source ~/anaconda3/bin/activate && conda activate tinylens_gpu
export PYTHONPATH="$PWD" XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2

# 快速烟雾 + 精度 + 自动微分复现（约 20-40s）
python -u .scratch/fast-slq-chromatic-overlap/experiments/reproduce_pareto.py --mode quick

# 完整 40x40 + 80x80 Pareto 复现
python -u .scratch/fast-slq-chromatic-overlap/experiments/reproduce_pareto.py --mode full
```
