# FlashMoE on Ascend 910C: 从细粒度专家到高效算子

细粒度 MoE 希望用更小的专家单元扩大模型容量, 让每个 token 能够组合出更贴合自身需求的计算路径. 它带来的代价也很直接: 专家空间更大, 路由选择更复杂, 权重访问更离散, 单次专家计算又小到难以充分利用硬件.

本文记录 FlashMoE 在 Ascend 910C 上的适配过程. 说明三个问题如何被转化为可复用的算子设计: 如何在不物化完整笛卡尔积的情况下完成路由, 如何围绕活跃专家组织计算, 以及如何在精度约束下控制调度和临时显存.

最终实现基于 FlagTree Triton, 覆盖 MLP, Router 和 Expert 的前向与反向.

---

## 结论

FlashMoE 在 Ascend 910C 上的收益来自三项相互配合的设计.

- **Router 不再展开完整专家空间.** 两个因子路由分别取 top-k, 再通过批量 exact k-way merge 得到组合专家, 避免物化规模为 $N^2$ 的候选矩阵.
- **Expert 围绕活跃专家调度.** 前向使用 persistent worker 提高权重访问局部性; 大专家数反向只遍历实际活跃专家, 避免扫描完整专家空间.
- **精度, 性能和显存一起设计.** 所有优化都必须通过 BF16 最大相对误差 `1e-4`, 同时控制 program 数量和临时 buffer 生命周期.

在统一的 kernel 计时口径下, 结果如下.

| 算子 | Forward SpeedUp | Backward SpeedUp | 通过并快于 PyTorch |
|---|---:|---:|---:|
| MLP | 1.20x–1.89x | 1.06x–1.36x | 8/8 |
| Router | 1.34x–20.08x | 1.19x–4.86x | 12/12 |
| Expert | 1.25x–1.85x | 1.02x–1.23x | 8/8 |
| **合计** | — | — | **28/28** |

Expert forward 和 backward 相对 H20 的几何平均绝对性能分别为 137.0% 和 119.8%. 在 OmniMoE 800M-A200M 的 8 卡对照中, Ascend 910C 的训练吞吐为 H20 的 1.32 倍, Prefill 吞吐为 1.055 倍.


## 细粒度 MoE 的三类开销

### 大专家空间让路由选择本身成为瓶颈

OmniMoE 使用两个较小的因子空间组合出完整专家空间. 若每个因子包含 $N$ 个候选, 则组合空间包含 $N^2$ 个专家. 直接构造全部组合分数虽然简单, 却会产生大量没有进入最终 top-k 的中间结果.

对两个因子分数 $s^{(x)}$ 和 $s^{(y)}$, 组合专家定义为:

$$
s_{i,j}=s_i^{(x)}+s_j^{(y)}, \qquad e_{i,j}=iN+j.
$$

真正需要的只是最大的 $K$ 个组合.

### 专家计算太细, 容易被访存和调度淹没

细粒度专家不再是一整个 FFN, 而是一对长度为 hidden size 的向量. 单个专家的计算量较小, 若按照 token 顺序逐项访问, 权重读取近似随机, kernel launch 和归约成本会迅速超过有效计算.

细粒度专家输出为:

$$
y_{\mathrm{expert}}=\sum_{k=1}^{K}r_k\,
\mathrm{SiLU}(\langle W^{\mathrm{up}}_{e_k},x\rangle)
W^{\mathrm{down}}_{e_k}.
$$

因此, 性能关键不是增加更多独立 program, 而是把访问同一专家的 routed pairs 组织到一起, 并让有限数量的 persistent worker 持续处理工作.

### 归约顺序会直接影响精度

在 BF16 下, 改变累加顺序, 提前转型或引入原子归约都可能产生可见误差. 要求最大逐元素相对误差不超过 `1e-4`, 意味着性能优化不能只追求数学等价, 还要尽量保持参考实现的舍入和归约语义.


## 从瓶颈到设计

### 只生成最终需要的数据

Router 先分别计算两个因子空间的 top-k. 由于每一行已经有序, 组合 top-k 可以转化为多路有序序列合并. Ascend 特化 kernel 以 32 个 token 为一批执行 exact k-way merge, 每轮只在各序列的当前头部中选择最大值.

这将每轮归约规模从 `top_k²` 降为 `top_k`, 同时保持与参考实现一致的 score 和展平 index. 后续优化又将两路 indices cast 融合为一个 kernel, 并让 `tl.max` 一次返回 score 和 index, 减少重复归约.

### 让调度围绕数据局部性展开

Expert forward 使用固定数量的 persistent worker 处理 token–expert pair, 避免 program 数随专家空间无限增长. Backward 先构建按 expert 排序的 routing plan; 大专家数场景下, 稀疏 persistent reducer 只遍历实际活跃专家, 并按照稳定的 routed-pair 顺序累加权重梯度.

这种设计带来两个收益: 权重访问更集中, 空专家不再消耗归约工作. 对于 65,536 个专家的 backward, Triton latency 从优化前的 1.275 ms 降到 1.004 ms, 同时没有增加峰值显存.

### 把临时显存看作调度设计的一部分

Ascend runtime 会为大量并行 program 和中间结果保留 workspace. 使用 persistent worker 限制并行 program 数, 并在 backward 后及时释放临时 buffer.

Expert forward/backward 的 Triton transient memory 分别为 2.861 MiB 和 2.190 MiB。按各平台 Triton 相对 PyTorch 的降低比例计算, 910C 相对 H20 的达成率几何平均分别为 98.23% 和 100.53%。

### 用精度约束筛选优化

BF16 contribution 先按目标 dtype 舍入, 再进入单个 FP32 accumulator 顺序归约. Router scores 使用最大相对误差校验, indices 则要求逐元素完全一致. 任何 mismatch 都直接让 pytest 失败.


## 昇腾 Quick Start

### 环境

| 环境 | 配置 |
|---|---|
| NPU | Ascend 910C |
| CPU 架构 | ARM64 / AArch64 |
| 宿主机 OS | openEuler 22.03 LTS-SP4 |
| 容器 OS | Ubuntu 22.04.5 LTS |
| CANN / 驱动 | CANN 9.0.0 / Driver 25.5.0 |
| PyTorch / torch_npu | 2.10.0 / 2.10.0 |
| Triton | FlagTree 0.7.0, 基于 Triton 3.5.1 |
| FlagTree 源码 | [`triton_v3.5.x` Ascend 分支](https://github.com/flagos-ai/FlagTree/tree/triton_v3.5.x) |

测试使用以下镜像:

```text
harbor.baai.ac.cn/flagtree/flagtree-ascend3.5-910c-py311-cann9.0.0-ubuntu22.04-aarch64:202608-torch2.10.0-vllm0.20.2
```

镜像已经包含 CANN, PyTorch, torch_npu 和 FlagTree. Ascend kernel 需要与 CANN 和 torch_npu 匹配的编译器与 runtime.

### 安装

```bash
docker pull \
  harbor.baai.ac.cn/flagtree/flagtree-ascend3.5-910c-py311-cann9.0.0-ubuntu22.04-aarch64:202608-torch2.10.0-vllm0.20.2

git clone https://github.com/flash-algo/omni-moe.git
cd omni-moe
pip install -e .
pip install pytest
```

如需从源码重建 FlagTree:

```bash
git clone --branch triton_v3.5.x \
  https://github.com/flagos-ai/FlagTree.git
cd FlagTree

apt-get update
apt-get install -y zlib1g zlib1g-dev libxml2 libxml2-dev nlohmann-json3-dev
python3 -m pip install -r python/requirements.txt

export FLAGTREE_BACKEND=ascend
python3 -m pip install . --no-build-isolation -v
```

验证软件栈:

```bash
python3 - <<'PY'
import torch
import torch_npu
import triton

print("torch:", torch.__version__)
print("torch_npu:", torch_npu.__version__)
print("triton:", triton.__version__)
print("NPU available:", torch.npu.is_available())
print("NPU count:", torch.npu.device_count())
PY
```

### 最小运行示例

下面的示例串联 Router, Expert 和共享 MLP, 展示完整数据流.

```python
import torch
import torch_npu

from omni_moe.ops.triton import (
    triton_omni_expert_func,
    triton_omni_mlp_func,
    triton_omni_router_func,
)

device = torch.device("npu:0")
dtype = torch.bfloat16
num_tokens = 1024
hidden_size = 1024
num_expert_sqrt = 64
num_experts = num_expert_sqrt**2
top_k = 16

logits_x = torch.randn(num_tokens, num_expert_sqrt, device=device, dtype=dtype)
logits_y = torch.randn(num_tokens, num_expert_sqrt, device=device, dtype=dtype)
scores, indices = triton_omni_router_func(
    logits_x, logits_y, num_expert_sqrt, top_k
)

x = torch.randn(num_tokens, hidden_size, device=device, dtype=dtype)
up_embed = torch.randn(num_experts, hidden_size, device=device, dtype=dtype)
down_embed = torch.randn(num_experts, hidden_size, device=device, dtype=dtype)
routing_weights = torch.softmax(scores.float(), dim=-1).to(dtype)
expert_out = triton_omni_expert_func(
    x, up_embed, down_embed, routing_weights, indices
)

intermediate_size = 4096
gate_weight = torch.randn(intermediate_size, hidden_size, device=device, dtype=dtype)
up_weight = torch.randn(intermediate_size, hidden_size, device=device, dtype=dtype)
down_weight = torch.randn(hidden_size, intermediate_size, device=device, dtype=dtype)
mlp_out = triton_omni_mlp_func(x, gate_weight, up_weight, down_weight)

out = mlp_out + expert_out
print(out.shape)  # torch.Size([1024, 1024])
```

模块级接口也可以直接使用:

```python
import torch
import torch_npu

from omni_moe.modules.omni_moe import OmniMoE, OmniMoEConfig

config = OmniMoEConfig(
    hidden_size=1024,
    intermediate_size=4096,
    hidden_act="silu",
    num_experts=4096,
    num_experts_per_token=16,
)
model = OmniMoE(config).to(device="npu:0", dtype=torch.bfloat16)
x = torch.randn(1, 1024, 1024, device="npu:0", dtype=torch.bfloat16)

with torch.no_grad():
    y = model(x)

print(y.shape)  # torch.Size([1, 1024, 1024])
```

`num_experts` 当前应为完全平方数, 例如 4,096, 16,384 或 65,536.

### 运行测试

```bash
export ASCEND_VISIBLE_DEVICES=0
export TRITON_ALL_BLOCKS_PARALLEL=1

python3 -m pytest \
  tests/test_mlp.py \
  tests/test_router.py \
  tests/test_expert.py -s
```


## API

三个公开函数都支持 PyTorch autograd. 运行在 NPU 时, 接口会自动分发到 `omni_moe/ops/triton/ascend/` 下的实现; CUDA 环境使用公共 Triton 实现.

### Shared MLP

```python
triton_omni_mlp_func(x, gate_weight, up_weight, down_weight) -> torch.Tensor
```

该接口计算标准 SwiGLU 分支:

$$
y_{\mathrm{mlp}}=W_{\mathrm{down}}
\left(\mathrm{SiLU}(xW_{\mathrm{gate}}^T)\odot xW_{\mathrm{up}}^T\right).
$$

| 参数 | Shape | dtype | 含义 |
|---|---|---|---|
| `x` | `(num_tokens, hidden_size)` | BF16 | 输入 token states |
| `gate_weight` | `(intermediate_size, hidden_size)` | BF16 | gate projection |
| `up_weight` | `(intermediate_size, hidden_size)` | BF16 | up projection |
| `down_weight` | `(hidden_size, intermediate_size)` | BF16 | down projection |
| 返回值 | `(num_tokens, hidden_size)` | BF16 | MLP 输出 |

### Cartesian Product Router

```python
scores, indices = triton_omni_router_func(
    router_logits_x,
    router_logits_y,
    num_expert_sqrt,
    num_experts_per_token,
)
```

| 参数 | Shape / 类型 | 含义 |
|---|---|---|
| `router_logits_x` | `(num_tokens, num_expert_sqrt)`, BF16 | 第一个因子 logits |
| `router_logits_y` | `(num_tokens, num_expert_sqrt)`, BF16 | 第二个因子 logits |
| `num_expert_sqrt` | `int` | 单个因子空间大小 |
| `num_experts_per_token` | `int` | 每个 token 选择的专家数 |
| `scores` | `(num_tokens, top_k)`, BF16 | 选中组合专家的分数 |
| `indices` | `(num_tokens, top_k)`, `int32` | 展平专家 index |

当前 benchmark 覆盖 `num_expert_sqrt=64/128/256` 和 `top_k=16/32`. Router backward 返回两组输入 logits 的梯度; 整数 indices 不参与求导.

### Fine-grained Expert

```python
y = triton_omni_expert_func(
    x, up_weight, down_weight, routing_weights, indices
)
```

| 参数 | Shape | dtype | 含义 |
|---|---|---|---|
| `x` | `(num_tokens, hidden_size)` | BF16 | 输入 token states |
| `up_weight` | `(num_experts, hidden_size)` | BF16 | 专家上投影向量 |
| `down_weight` | `(num_experts, hidden_size)` | BF16 | 专家下投影向量 |
| `routing_weights` | `(num_tokens, top_k)` | BF16 | 路由权重 |
| `indices` | `(num_tokens, top_k)` | `int32` | 选中的专家 index |
| 返回值 | `(num_tokens, hidden_size)` | BF16 | 稀疏专家输出 |

该接口支持对输入, 两组专家权重和路由权重求梯度, indices 不参与求导. 所有 tensor 应位于同一设备; Router 的两组 logits 必须具有相同 shape; indices 必须位于 `[0, num_experts)`.


## 精度验证

BF16 前向和反向统一使用最大逐元素相对误差:

$$
\max_i\frac{|y_i-y_i^{\mathrm{ref}}|}{|y_i^{\mathrm{ref}}|}\le 10^{-4}.
$$

当参考值为 0 时, 只有输出也严格为 0 才算通过. Router indices 使用逐元素完全一致校验.

| 测试组 | Case 数 | 结果 |
|---|---:|---:|
| MLP forward/backward | 8 | 8/8 passed |
| Router forward/backward | 12 | 12/12 passed |
| Expert forward/backward | 8 | 8/8 passed |
| **合计** | **28** | **28/28 passed** |


## 算子性能

### 测量口径

所有 microbenchmark 使用 `num_tokens=1024`, `hidden_size=1024` 和 BF16. NPU 通过 `triton.backends.ascend.testing.do_bench_npu` 累计纯设备 kernel 时间; H20 使用 `triton.testing.do_bench`. 两边均 warmup 25 次, 重复 100 次.

显存使用 PyTorch allocator 的 peak allocated memory. Expert transient memory 额外采用:

```text
live_delta      = after - before
transient_delta = peak - max(before, after)
```

### MLP

MLP 在全部测试 shape 上均快于 PyTorch. 大 intermediate size 更容易摊薄调度开销; 最小收益出现在 backward, `intermediate_size=4096`, 仍为 1.06x.

| Direction | Intermediate Size | Torch Latency (ms) | Triton Latency (ms) | Speed Up | Torch Memory (MiB) | Triton Memory (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| Forward | 1,024 | 0.060 | 0.047 | **1.28x** | 54.01 | 44.01 |
| Forward | 4,096 | 0.142 | 0.118 | **1.20x** | 174.01 | 128.01 |
| Forward | 16,384 | 0.825 | 0.436 | **1.89x** | 654.01 | 464.01 |
| Forward | 65,536 | 5.932 | 3.641 | **1.63x** | 2,574.01 | 2,286.01 |
| Backward | 1,024 | 0.179 | 0.159 | **1.13x** | 112.02 | 102.03 |
| Backward | 4,096 | 0.425 | 0.399 | **1.06x** | 406.02 | 360.02 |
| Backward | 16,384 | 2.149 | 1.640 | **1.31x** | 1,582.02 | 1,332.03 |
| Backward | 65,536 | 9.208 | 6.769 | **1.36x** | 6,286.02 | 5,488.03 |

### Router

Router 的收益随专家空间扩大而增加. PyTorch reference 需要处理更多组合候选, 而 Triton 路径始终只维护必要的 top-k frontier. 65,536 专家, top-k 16 时, forward 达到 20.08x.

| Direction | Experts / Top K | Torch Latency (ms) | Triton Latency (ms) | Speed Up | Torch Memory (MiB) | Triton Memory (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| Forward | 4,096 / 16 | 0.470 | 0.211 | **2.23x** | 43.04 | 1.76 |
| Forward | 4,096 / 32 | 0.481 | 0.361 | **1.34x** | 43.51 | 2.51 |
| Forward | 16,384 / 16 | 1.231 | 0.209 | **5.89x** | 166.95 | 2.76 |
| Forward | 16,384 / 32 | 1.240 | 0.362 | **3.42x** | 167.51 | 3.51 |
| Forward | 65,536 / 16 | 4.481 | 0.223 | **20.08x** | 653.51 | 4.76 |
| Forward | 65,536 / 32 | 4.603 | 0.376 | **12.21x** | 658.01 | 5.51 |
| Backward | 4,096 / 16 | 0.169 | 0.088 | **1.93x** | 29.23 | 3.61 |
| Backward | 4,096 / 32 | 0.177 | 0.148 | **1.19x** | 29.70 | 3.95 |
| Backward | 16,384 / 16 | 0.252 | 0.052 | **4.86x** | 57.98 | 6.86 |
| Backward | 16,384 / 32 | 0.258 | 0.086 | **2.99x** | 58.45 | 7.20 |
| Backward | 65,536 / 16 | 0.495 | 0.118 | **4.18x** | 163.48 | 13.36 |
| Backward | 65,536 / 32 | 0.499 | 0.261 | **1.91x** | 163.95 | 13.70 |

### Expert

Expert forward 和 backward 在所有 shape 上均快于 PyTorch. 大专家数 backward 的稀疏 persistent reducer 是关键: 它将工作量从“遍历所有专家”改为“遍历实际出现的专家”.

| Direction | Number of Experts | Torch Latency (ms) | Triton Latency (ms) | Speed Up | Torch Memory (MiB) | Triton Memory (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| Forward | 1,024 | 0.522 | 0.417 | **1.25x** | 160.83 | 37.62 |
| Forward | 4,096 | 0.524 | 0.417 | **1.26x** | 208.83 | 85.62 |
| Forward | 16,384 | 0.567 | 0.417 | **1.36x** | 400.83 | 277.62 |
| Forward | 65,536 | 0.771 | 0.418 | **1.85x** | 1,168.83 | 1,045.62 |
| Backward | 1,024 | 0.878 | 0.854 | **1.03x** | 592.60 | 186.15 |
| Backward | 4,096 | 0.885 | 0.871 | **1.02x** | 682.60 | 293.90 |
| Backward | 16,384 | 0.937 | 0.764 | **1.23x** | 1,042.60 | 726.09 |
| Backward | 65,536 | 1.079 | 1.004 | **1.08x** | 2,546.60 | 2,454.84 |

### 与 NVIDIA H20 的同口径比较

H20 环境为 PyTorch 2.10.0, CUDA 12.8 和 Triton 3.6.0. 为了区分“实际 kernel 有多快”和“相对平台 baseline 优化得有多好”, 本文使用两个指标:

```text
Absolute Performance = H20 Triton Latency / 910C Triton Latency × 100%
Speedup Attainment    = 910C SpeedUp / H20 SpeedUp × 100%
```

逐 shape 结果使用几何平均汇总.

| Operator | Direction | 910C Absolute Performance | Speedup Attainment |
|---|---|---:|---:|
| MLP | Forward | **152.3%** | **115.9%** |
| MLP | Backward | **108.5%** | **110.7%** |
| Router | Forward | 32.1% | 85.75% |
| Router | Backward | 82.9% | **187.0%** |
| Expert | Forward | **137.0%** | **508.1%** |
| Expert | Backward | **119.8%** | **150.1%** |

Expert forward/backward 的绝对 kernel 性能和平台归一化加速比都高于 H20. Router forward 的归一化达成率为 85.75%, 差距主要来自 4,096 专家的两个小 shape; 当专家空间扩大到 65,536 时, 达成率分别为 114.9% 和 99.1%.

### Expert transient memory

allocator 总峰值包含输入, 权重和输出. 采用以下归一化指标:

```text
Memory Reduction = (Torch Transient - Triton Transient) / Torch Transient
Attainment = 910C Memory Reduction / H20 Memory Reduction
```

| Experts | Direction | 910C Torch | 910C Triton | 910C Reduction | H20 Torch | H20 Triton | H20 Reduction | Attainment |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | Forward | 128.127 | 2.861 | 97.77% | 128.125 | 0.567 | 99.56% | **98.20%** |
| 4,096 | Forward | 128.127 | 2.861 | 97.77% | 128.125 | 0.578 | 99.55% | **98.21%** |
| 16,384 | Forward | 128.127 | 2.861 | 97.77% | 128.125 | 0.617 | 99.52% | **98.24%** |
| 65,536 | Forward | 128.127 | 2.861 | 97.77% | 128.125 | 0.661 | 99.48% | **98.27%** |
| 1,024 | Backward | 159.006 | 2.190 | 98.62% | 127.513 | 2.125 | 98.33% | **100.29%** |
| 4,096 | Backward | 153.006 | 2.190 | 98.57% | 121.513 | 2.125 | 98.25% | **100.32%** |
| 16,384 | Backward | 129.006 | 2.190 | 98.30% | 97.513 | 2.125 | 97.82% | **100.49%** |
| 65,536 | Backward | 97.006 | 2.190 | 97.74% | 65.513 | 2.125 | 96.76% | **101.02%** |


## 端到端验证

使用 OmniMoE 800M-A200M, 在 8×H20 和 8×Ascend 910C 上比较训练与 Prefill 吞吐.

| 项目 | 配置 |
|---|---|
| 模型 | OmniMoE 800M-A200M |
| 层数 / Hidden size | 16 / 1,024 |
| Shared MLP intermediate size | 1,024 |
| 专家数 / Top K | 16,384 / 32 |
| 精度 | BF16 |
| 每卡输入 | 1,024 tokens |
| 硬件 | 8×H20; 8×Ascend 910C |
| Training 策略 | DP8 |
| Prefill 策略 | 每卡 1,024-token forward, 汇总 8 卡 |

| 场景 | 8×H20 | 8×Ascend 910C | 910C / H20 |
|---|---:|---:|---:|
| Training | 103k tok/s | 135k tok/s | **1.32×** |
| Prefill inference | 352k tok/s | 371k tok/s | **1.055×** |

在该配置下, Ascend 910C 的训练吞吐比 H20 高约 32%, Prefill 吞吐高约 5.5%.


## 总结

FlashMoE 在 Ascend 910C 上的适配表明, 细粒度 MoE 的性能问题不能靠单一矩阵乘优化解决. Router 需要避免无效候选, Expert 需要围绕活跃专家和权重局部性组织计算, Backward 还需要同时考虑归约顺序和临时显存.

这套实现最终形成了完整的 BF16 前向与反向路径: 28 个核心 case 全部通过严格精度校验并快于 PyTorch, Expert 的实际 kernel 性能超过 H20, 端到端训练与 Prefill 吞吐也达到或超过 H20.
