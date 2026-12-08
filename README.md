# Splash · DeepSeek-V4.1-Flash on M5 Ultra

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-Apple%20M5%20Ultra-black.svg)](docs/deploy-m5-ultra.md)

本仓库是 [incoai/splash](https://github.com/incoai/splash) 的分支。分支 `feat/ds41-1.7.7` 基于上游 1.7.7，专门优化单台 Mac Studio M5 Ultra 运行 **DeepSeek-V4.1-Flash-1017** 原生权重：目标模型、DSpark 块投机草稿和视觉塔全部在一台机器上运行。对外提供 OpenAI 和 Anthropic 兼容 API。

上游 Splash 的通用说明（其他模型家族、桌面应用、Homebrew 安装等）见[上游 README](https://github.com/incoai/splash#readme) 和 [docs/](docs/README.md)。本文只描述本分支的当前版本。

- [当前版本](#当前版本)
- [模型与精度](#模型与精度)
- [性能](#性能)
- [质量](#质量)
- [优化内容](#优化内容)
- [部署](#部署)
- [已知限制](#已知限制)

## 当前版本

| 项目 | 值 |
| --- | --- |
| 引擎提交 | `e7301b4a`（`feat/ds41-1.7.7`），2026-12-08 起在生产运行 |
| 上游基线 | Splash 1.7.7（`26e237fd`） |
| 硬件 | Mac Studio M5 Ultra：36 核 CPU，80 核 GPU，512 GB 统一内存；macOS 27.2 |
| 目标模型 | [`Infatoshi/DeepSeek-V4.1-Flash-1017-MXFP4-uncensored`](https://huggingface.co/Infatoshi/DeepSeek-V4.1-Flash-1017-MXFP4-uncensored) @ `f07d8148`，原生 safetensors，510 GB |
| 投机草稿 | 同仓库的 DSpark 块草稿，无损提取为 GGUF（8.0 GB），每块 5 个 token |
| 视觉 | 同仓库的 DeepSeek-V4.1 视觉塔，每个请求最多 64 张图 |
| 上下文 | 服务上限 1,048,576 token（模型原生窗口）；单请求实测到 519,953 token |
| 并发 | 8 路（`--max-concurrent-requests 8`），开启 OEA 批内专家重路由 |
| API | OpenAI Chat Completions / Responses / Completions，Anthropic Messages；支持流式、思考、工具调用、JSON Schema、图片；带鉴权 |
| 缓存 | 前缀缓存，含跨重启持久化的 SSD 缓存 |

## 模型与精度

DeepSeek-V4.1-Flash 共 40 层，隐藏维度 5,120，词表 129,280。每层有 384 个路由专家，每个 token 选 6 个，另有 1 个共享专家。注意力采用稀疏隐注意力加索引器，层间用 mHC（流形超连接），并配有 Engram n-gram 表。

本分支直接加载原生权重，加载时不做重新量化：

| 部分 | 检查点格式 | 引擎内格式 | 说明 |
| --- | --- | --- | --- |
| 路由专家 | MXFP4（E2M1，每 32 元素一个 E8M0 缩放） | MXFP4 原样 | 无损 |
| 稠密投影、共享专家 | FP8 E4M3，32×32 块 E8M0 缩放 | MXFP8 | 按行展开块缩放，逐位无损 |
| lm_head、路由器、压缩器 | BF16 | BF16 | 原样 |
| Engram 表（约 189 GiB） | FP8 | FP8，SSD 流式读取，32 GiB 内存行缓存 | 原样 |
| 隐 KV 缓存 | — | FP4 打包页（每页 64 KiB） | 与未打包表示逐位一致，体积缩小到 1/4 |
| 视觉塔 | safetensors | 原样 | |
| DSpark 草稿 | 原生 MXFP4 专家 + 稠密层 | 专家 MXFP4；稠密层能用 F16 精确表示时存 F16，否则存 F32 | 无损提取 |
| DSpark 输出头 | 复用目标模型的 BF16 lm_head | 加载时量化出一份 MXFP4 副本，只给草稿用 | 有损，只影响草稿 |

计算路径中有意保留的有损环节，测得的 KL 见[质量](#质量)：

- 预填充 MoE 使用 INT8 激活乘 MXFP4 权重的融合内核（`--activations auto`）。其中 down 投影把相邻两个 32 元素块的 E8M0 缩放合并成 64 元素一组。
- 隐注意力的 values 用 FP16 存储和计算。
- 多路解码时，OEA 会对批内专家做近似重路由。
- 草稿输出头用 MXFP4。目标模型的输出分布不受影响，最终 token 始终由目标模型决定。

## 性能

所有数据都在上表这台 M5 Ultra 上测得。如无特别说明，均关闭思考、temperature 0，并且测试期间独占机器（已核对服务端请求计数，没有混入其他请求）。

### API 端到端解码

8 道不同的 Go 代码题，经 HTTP API 测量。指标为整批输出 token 数除以墙钟时间。构建为 `f7172192`（2026-12-07）。

| 负载 | 本分支 | 12-04 Splash（GGUF 权重） | oMLX 0.8.4 | TTFT（本分支） |
| --- | ---: | ---: | ---: | ---: |
| 1 路 × 256 token | **114.8 tok/s** | 82.4 | 70.6 | 0.13 s |
| 1 路 × 512 token | **121.1 tok/s** | 93.4 | 81.0 | 0.12 s |
| 4 路 × 256 token | **237.9 tok/s** | 158.0 | 120.2 | 0.33 s |
| 4 路 × 512 token | **238.3 tok/s** | 159.0 | 142.9 | 0.34 s |
| 8 路 × 256 token | **286.3 tok/s** | 144.7 | 147.9 | 0.50 s |
| 8 路 × 512 token | **306.0 tok/s** | 146.2 | 153.3 | 0.50 s |

之后的 `7d44f0c3` 和 `e7301b4a` 又降低了解码周期耗时（见下一节），但还没有用 API 重测这张表。

### 引擎内解码（decode-profile）

单路，用 `decode-profile` 统计 GPU 时间，tok/s 按 GPU 时间折算，比较 `e7301b4a` 与 `7d44f0c3`。

| 指标 | `7d44f0c3` | `e7301b4a` | 变化 |
| --- | ---: | ---: | ---: |
| 每个解码周期的 GPU 时间（8K 上下文，散文提示，400 周期） | 43.0 ms | 41.5 ms | −3.4% |
| 每周期接受的 token 数（同上） | 2.32 | 2.38 | +2.3% |
| 解码速度（同上） | 54.0 tok/s | 57.1 tok/s | +5.7% |
| Go 代码（512 token 提示，输出 4,096 token） | — | 113 tok/s | |
| 中文长文（512 token 提示） | — | 56.6 tok/s | |

代码类输出的草稿命中率高，每周期能接受约 5 个 token；散文和中文只有约 2.2–2.4 个。所以速度差异主要来自输出内容，不在上下文长度。

### 投机解码与多路并发

| 场景（构建 `fff22a44`，单轮） | tok/s |
| --- | ---: |
| 照抄代码并改名 | 224.3 |
| 原样照抄 | 233.1 |
| 删除注释 | 191.8 |
| 新写 Go 代码 | 99.6 |
| 新写文章 | 61.6 |
| 8 路混合任务 | 263.1 |

| OEA 对照：8 道不同的新写代码题并发，每路 512 token，3 轮 | 中位数总吞吐 |
| --- | ---: |
| OEA 关闭 | 246.1 tok/s |
| `SPLASH_DS41_OEA=4,12,9`（生产配置） | **278.1 tok/s（+13.0%）** |

### 预填充与缓存

| 场景 | 结果 |
| --- | --- |
| 128K（131,072 token）预填充，引擎内 | 31.4 s → **30.4 s**（约 4,310 tok/s），`7d44f0c3` 起 |
| 209,344 token 冷预填充，经 API | 56.15 s（约 3,730 tok/s），`f7172192` |
| 同一 209K 对话续轮，命中内存缓存 | 1.84–2.07 s |
| 服务重启后续轮，从 SSD 持久缓存恢复 | **1.92 s**（440 MB，命中 209,376 token） |
| 519,953 token 冷预填充（12-04 GGUF 构建，历史数据） | 159.4 s（3,262 tok/s），解码 82.4 tok/s |
| 同一 520K 请求原样重发 | 首 token 0.16 s |

### 真实负载

2026-12-04 至 12-06 期间，生产共处理 3,283 个上下文在 32K–256K 之间的请求，其中 2,993 个运行时并发数的中位数为 8 路。单请求解码速度中位数为 17.9 tok/s；同类请求单独运行时为 75.1 tok/s。

### 带宽分析

M5 Ultra 实测顺序读峰值为 930–975 GB/s。GPU 空闲后内存会降频：空闲 0.5 ms 后约 615 GB/s，需要连续负载 3–4 ms 才能恢复。

单路、8K 上下文时，每个解码周期从 DRAM 读约 27.4 GB 权重，周期耗时 42.6 ms，构成如下：

- 读权重的内核稳态合计约 32.4 ms，平均 846 GB/s。其中 MoE 专家内核达到 881 GB/s，约为峰值的 93%。
- 不读权重的小内核约 6.6 ms：mHC、注意力与索引、旋转、路由等。
- 约 1,379 次串行派发屏障，加上周期间升频损失，约 3.7 ms。

`e7301b4a` 的小内核融合和 MXFP4 草稿头，就是针对后两项和草稿重读 lm_head 的那 1.6 ms。

## 质量

### 数值偏差（teacher-forced KL）

方法：同一组 300 个位置（代码、散文、中文），用 `/v1/splash/score` 原始打分接口导出整行 logits。计算 KL(参考‖测试)、top-1 一致率，以及真实下一 token 的 NLL。新构建在 teacher-forced 打分下是确定性的：同一构建的融合开、关两臂 KL 恰好为 0。

| 改动 | 对照 | 平均 KL | top-1 一致 | 说明 |
| --- | --- | ---: | ---: | --- |
| mHC post/pre-norm 融合、解码 mHC 混合融合、旋转融合、E2M1 查表 | 关闭该项 | 0 | 100% | 逐位一致 |
| Split-K 隐注意力（`7d44f0c3`） | 合并前 | 0.00008 | 100% | 求和顺序不同 |
| MoE INT8 down 64 元素 E8M0 折叠 | 不折叠 | 0.0076 | 96.3% | NLL 0.8986 → 0.9002；中文 0.0147（top-1 92%），散文 0.00075 |
| FP16 隐注意力 values（12-04 测） | FP32 values | 代码 6e-6，长文 2.2e-4，散文 7.4e-4，中文工具调用 0.021 | 94–100% | 四个窗口，每个 33 个位置 |
| OEA `4,12,8`（12-04 测） | 关闭 | 代码 1.7e-6，散文 2.3e-4 | 100% | 只在多路解码时触发 |
| MXFP4 草稿输出头 | BF16 草稿头 | — | — | 只改变草稿提议，目标分布不变 |

12-07 合并上游 1.7.7 后，与 12-05 的旧构建相比 KL 为 0.023（top-1 96.3%），原因尚未查明。旧构建存在 latent softmax 竞争（已在 `f45c9b37` 修复），本身就不确定：同构建两次运行的 KL 为 0.0033。

### 功能验收

- **Metal 验收：** 合并 1.7.7 后共 54 项，全部通过，开启 shader validation，运行前后哈希校验一致。`e7301b4a` 改动涉及的 `deepseek41-kernels`、`gguf-preparation` 和 `dspark-markov-trainer` 三项在 M5 上复测通过。
- **真实生成：** `f45c9b37`、`fff22a44` 和 `f7172192` 上线时都经局域网验收了 OpenAI 和 Anthropic 的真实生成（17×19 = 323）、思考与 SSE 流式输出、工具调用往返，以及单张和 64 张图片识别。`e7301b4a` 上线时验收了真实生成 323 和无密钥返回 401。
- **长上下文检索：** 209K 对话中插入的三条记录 3/3 全部检出，服务重启并从 SSD 缓存恢复后仍然正确。520K 请求的冷请求和缓存命中请求各检索 3 条，共 6/6 正确（12-04 GGUF 构建）。
- **参考：** 同一份权重在其他推理引擎（SGLang、vLLM）上的 75 题 qeval 得分为 70–71/75。这一结果反映的是权重本身，不是本引擎的测试结果。

### 输出确定性

单个请求的 greedy 输出不保证每次逐位相同。`--verify-rows auto` 会按实测开销选择验证行数，而草稿配置和并发请求会改变批内数值，接近平局的 token 就可能翻转。上表的 KL 都是在 teacher-forced 条件下测得的，不受这一因素影响。

## 优化内容

下面按领域列出本分支相对上游的主要改动，括号内为提交号。

### 原生权重与内存

- 无损加载原生 FP8/MXFP4 权重：FP8 Engram、视觉塔，以及 MXFP4+MXFP8 混合 MoE（`0afe8812`、`630791ab`）。
- Engram 表从 SSD 流式读取，解码时 Engram 暂存与层计算重叠（`4d6e103f`），Engram 缩放常驻内存（`b366fd95`）。
- FP4 KV 页逐位无损打包，KV 体积缩小到 1/4（`81163610`）。
- 启用持久前缀缓存：209K 对话在服务重启后 1.92 s 恢复。

### 预填充

- Metal 4 NAX：浮点投影与 1024 行注意力瓦片（`3b0b7d6f`），大瓦片隐注意力（`099a0ec0`），多行隐索引器（`6c41f5e2`），只处理候选块的索引器（`021d9ff5`）。
- MXFP4 与 MXFP4+Q8_0 的 INT8 MoE 内核（`2150dfec`）：BM=64 融合（`1c9a5c23`），E8M0 64 组折叠（`f0acd747`），8192 行分组 M64（`266d9ca2`）。
- 去掉 NAX 预填充中的主机同步等待，outputA 的旋转和拼接改为零拷贝（`dfe47cda`）；CED 有界解码器重放（`2c891a82`）。
- mHC post 与下一子层的 pre-norm 融合：4,096 行从 3.63 ms 降到 2.41 ms，结果逐位一致（`f493cf35`）。
- MoE INT8 的 E2M1 查表放进线程组内存，并恢复 down 投影的 64 元素折叠：8,192 行的单层从 40.6 ms 降到 37.5 ms（`15e31362`）。与 mHC 融合合计，128K 预填充从 31.4 s 降到 30.4 s。

### 解码

- 单遍 FP16 隐注意力、多路批量解码、索引器上提（`d6e54d70`）；单遍 256 线程 latent softmax，mHC post 按行流式处理（`59868830`）。
- mHC、旋转和 Engram 向量化；Ultra 专用 M32 解码与草稿 NAX（`50efab12`）。
- 分组投影、合并 FP16 权重、FP4 向量化解码，以及 Split-K NAX 隐注意力（`7d44f0c3`）：解码周期在 128K 单路时 −3.4%，8K 8 路时 −8.4%。
- 解码小内核融合（`c2e0fee7`）：mHC 混合合成单个内核，隐空间旋转与提交合并。结果逐位一致，每周期省 0.36 ms。

### DSpark 投机解码

- DSpark 块草稿接入服务（`6d75be7d`）；验证预算使用自身先验（`4e0c7574`）；`--verify-rows auto` 按实测开销选择验证行数。
- 每路验证 16 行（`fff22a44`）。对照过 32 行：照抄类任务更快，新写代码和文章反而变慢，所以生产保留 16 行。
- 草稿输出头量化为 MXFP4（`c2e0fee7`）：草稿不再每周期重读 1.3 GB 的 BF16 lm_head，每周期快约 1 ms。
- DSpark Markov 头在线学习（`c2e0fee7`、`e7301b4a`）：后台训练器用验证后的 GPU Top-64 候选做受信任域约束的 AdamW，按滑动窗口决定提升或回滚。实测没有稳定收益，而且共享的学习状态会让各请求互相影响，所以默认关闭。

### 多路并发

- OEA 批内专家重路由（`5dcf4f1b`），用 `SPLASH_DS41_OEA=4,12,9` 开启：8 路新写代码的总吞吐提高 13%。

### 正确性修复

- Metal 验收发现的竞争和数值问题（`f45c9b37`）：latent softmax 的峰值和指数和改用独立数组；稠密注意力 M64 的 `any_rescale` 改为按块奇偶交替；NVFP4 分组累计拆成两次 32 行；暂时移除导致逐位测试失败的 MoE INT8 down 折叠（之后在 `15e31362` 中作为有损优化重新启用，KL 见[质量](#质量)）；卷积与残差混合精度修正。
- 视觉：预热缓冲区按 DS41 的边界符计数分配（`37ca154d`）；原生权重的图片跨度校验与 3×3 下采样一致（`630791ab`）。
- Anthropic 接口兼容客户端发送的各种思考预算写法（`de624449`）。

### 工具

- `/v1/splash/score` 原始 token 打分接口，可导出整行 logits，用于 KL/NLL 测试（`c6e2884e`）。
- `decode-profile`：逐周期 token 日志（`--step-log on`）、管线稳态 census、真实路由的 MoE 基准（`8d3bf2ab`、`e7301b4a`）。

## 部署

完整步骤见 **[docs/deploy-m5-ultra.md](docs/deploy-m5-ultra.md)**，包括编译、权重校验、DSpark 提取、模型装配、launchd 常驻、验收、升级与回退，以及运行时开关。简要流程：

```bash
git clone https://github.com/HNRow/splash.git && cd splash
git checkout feat/ds41-1.7.7 && make -j8
python3.12 -m venv ~/llm/splash-venv && ~/llm/splash-venv/bin/pip install -r install/requirements.txt
# 下载并校验权重，提取 DSpark GGUF，然后装配模型目录
PYTHONPATH=$PWD HF_HUB_OFFLINE=1 ~/llm/splash-venv/bin/python3 -P -m install.local \
  --models ~/llm/splash-models-native --draft-model <DSpark.gguf> -- <权重目录>
# 用 server.server 启动（参数见部署文档），验收真实生成
```

调用示例：

```bash
curl http://<主机>:8000/v1/chat/completions \
  -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
  -d '{"model": "deepseek-v4.1-flash",
       "messages": [{"role": "user", "content": "用一句话解释投机解码。"}],
       "chat_template_kwargs": {"thinking": false}}'
```

思考默认开启，强度为 `high`，可选 `low`、`high`、`max`。Chat 接口用 `"reasoning_effort": "none"` 或 `"chat_template_kwargs": {"thinking": false}` 关闭；Anthropic Messages 用 `thinking` 字段控制。API 细节见 [docs/api.md](docs/api.md)。

## 已知限制

- 只在 512 GB 的 M5 Ultra 上验证过。上游的流式专家模式可以在小内存 Mac 上运行 GGUF 版本，但本分支没有测试那条路径。
- 只支持单模型。两份 500 GB 级权重不能同时驻留，部署和测试都必须先停掉旧实例。
- 草稿对散文和中文的命中率低（每周期约 2.3 个 token），新写文章只有约 60 tok/s。要提升，需要用散文数据重新蒸馏 DSpark，引擎侧已经没有可调项。
- 每个请求最多 64 张图片。
- 长上下文只验证到单请求 520K，1M 和多路长上下文同时运行未验证。
- 上表 API 解码速度来自 `f7172192`，`e7301b4a` 尚未用 API 重测。

## 许可

[Apache-2.0](LICENSE)。GGUF 内核包含来自 llama.cpp 的 MIT 许可代码，见 [third-party notices](THIRD_PARTY_NOTICES)。模型权重各自保留其许可。
