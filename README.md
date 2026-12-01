# ds4 for Volta

把 ds4（DeepSeek V4.1-Flash 专用推理引擎）移植到 NVIDIA **Volta（sm_70，Tesla V100 / SXM2）**。

> English original: [README.en.md](README.en.md)

- 上游：[antirez/ds4](https://github.com/antirez/ds4)（DwarfStar）
- 本仓库：[ludan0312/ds4-for-Volta](https://github.com/ludan0312/ds4-for-Volta)，项目名 **ds4 for Volta**
- 目标机型：浪潮 NF5468M5（737-MAX 10），8×SXM2 V100

本项目只做**硬件适配**，不改变模型语义、不引入新算子、不改作者代码风格。所有改动都留在 `volta` 分支，`main` 保持与上游同步，便于 rebase。

## 当前状态（2026-12-01）

| 阶段 | 内容 | 状态 |
|---|---|---|
| Phase 0 | 开发机交叉编译 `CUDA_ARCH=sm_70` | ✅ 零错误、零 warning |
| Phase 1 | 数值验证（≥4×V100 最小 forward） | ⏳ 等硬件到位 |
| Phase 2 | 多卡层放置（`--gpu-devices`） | ⏳ 等硬件到位 |
| Phase 3 | TP 对模式（`--cuda-tensor-parallel`） | ⏳ 等硬件到位 |
| Phase 4 | 性能基线与归档 | ⏳ 等硬件到位 |

Phase 0 结论：**内核代码零改动即可编译出 sm_70 SASS**（`ds4_cuda.sm_70.cubin`）。唯一的仓库改动是 `Makefile` 中把 Volta 目标下的架构类告警静音，详见下文。

## 构建方法

```sh
make cuda CUDA_ARCH=sm_70 \
     CUDA_HOME=/usr/local/cuda-12.8 \
     NVCC="/usr/local/cuda-12.8/bin/nvcc -ccbin /usr/bin/g++-13"
```

产出的二进制：`ds4`、`ds4-server`、`ds4-bench`、`ds4-eval`、`ds4-agent`。

要点：

- **必须用 CUDA 12.8**。CUDA 13 已移除 sm_70 离线编译，12.8 是最后一个原生支持 Volta 的 LTS 工具链。
- **编译不需要 GPU 在场**，可在无卡机器上交叉编译；硬件到位后在目标机上用 `-arch=native` 复编，与本交叉编译并行不悖。
- **宿主编译器必须是 gcc ≤ 14**。nvcc 12.8 拒绝 gcc 15；本项目验证组合为 `g++-13`。
- 不要用预编译二进制兜底：Volta 在 12.8 有原生支持，源码编译路径是唯一需要维护的路径。

## 构建环境已知坑（Ubuntu 26.04 + CUDA 12.8）

1. **glibc 2.42 与 CUDA 12.8 头文件冲突**：glibc 2.42 给 `rsqrt/rsqrtf/sinpi/sinpif/cospi/cospif` 加了 `noexcept(true)`，而 CUDA 12.8 的 `crt/math_functions.h` 声明没有，C++17 下报 *exception specification is incompatible*。处理：给这 6 处声明补 `noexcept (true)`（原地备份 `math_functions.h.orig-glibc242`）。在 CUDA 12.8 官方支持的发行版（如 Ubuntu 24.04）上不需要此补丁。
2. **CUDA runfile 安装器依赖 `libxml2.so.2`**，而 Ubuntu 26.04 只提供 `libxml2.so.16`；需要建一个兼容符号链接才能运行安装器。
3. 安装器需要用 `--override --no-opengl-libs --toolkit` 跳过 OS 版本检查，并**不要安装驱动**——WSL 下的驱动由宿主提供。

## Volta 适配状态（静态审查结论）

| 能力 | 结论 |
|---|---|
| Volta MMA（`m8n8k4`） | 上游完整保留，`VOLTA_MMA_AVAILABLE` 精确匹配 cc 700 |
| MMQ 量化矩阵乘 | Volta 走 DP4A 路径（`__CUDA_ARCH__ >= 700`），非 MMA 路径 |
| BF16 | **纯软件舍入**（`dsv41_bf16()` 位操作），全程不依赖 `__nv_bfloat16` 硬件指令 |
| `cp.async` / `ldmatrix` / `m16n8k16` | 全部包在 `#if __CUDA_ARCH__ >= 800` 内，均有编译期降级或运行期门控 |
| MXFP4 内核 | `#ifdef DS4_CUDA_HAVE_MXF4`，仅 sm_120a/121a 定义，sm_70 整段剔除 |
| 多卡 P2P | 初始化时做多尺寸、多轮往返校验，失败自动回退 pinned-host 中转 |
| Spark 专用路径 | `ds4_gpu_device_is_spark()`（cc 12.1）门控，非 Spark 机器走通用 kernel |

运行期架构门控（V100 上会自动落到降级实现）：`cuda_q4_mma_ok()` 要求 cc ≥ 7.5；`ds4_cuda_attn_tokentile_arch_ok()` 要求 cc ≥ 8.0。

## 分支与回退

```
main    —— 跟随 antirez/ds4，不含适配改动
volta   —— 全部适配改动（当前仅 Makefile 一处）
tag baseline-upstream-20261201 —— 干净上游基线
```

`volta` 在任何时刻都应可编译；翻车即 `git reset --hard baseline-upstream-20261201` 回到基线重来。

## 与上游的关系

- 英文 `README.en.md` 是上游 README 的原文，一字未改；中文说明与适配事项集中放在本文件（`README.md`）。
- 所有改动采用守卫式最小 diff，只增不删上游逻辑，便于跟随上游持续 rebase。
- 若改动累积到值得回馈上游的程度，再单独讨论是否发 PR。

### rebase 约定（维护成本）

中文 `README.md` 现在是仓库门面，而上游仍在改它自己的 `README.md`，所以每次 rebase 上游 main 时本文件必然冲突。固定解法：

1. 冲突时**保住中文内容**，不要把 `README.md` 换成上游英文版；
2. 把上游 `README.md` 的增量手动搬进 `README.en.md`，保持与上游逐字一致；
3. 该次 rebase commit 的 message 注明同步来源，例如 `Sync README.en.md with antirez/ds4@<sha>`。

代价是每次 rebase 多一次人工同步；收益是 GitHub 落地即中文，且英文原文始终可查。

## 参考

- 项目立项交接包与阶段验收记录保存在仓库外的项目档案中（`ds4-for-volta-handoff.md`）。
