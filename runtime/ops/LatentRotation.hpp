#pragma once

// Latent rotation (kernels/shared/latent_rotation.metal), DeepSeek-V4.1's:
// vectors RMS normalized or not, their last pairs rotated by their row's
// position, forward or back, and rounded to an FP8 or FP4 grid or not, as
// bf16. The model's window latents, compressed latents, indexer queries and
// keys and attention output each take a combination of them
// (metal/abi/LatentRotation.h).

#include "metal/CommandGraph.hpp"
#include "metal/abi/LatentRotation.h"

#include <cstdint>

namespace splash::ops {

enum class LatentRounding : uint32_t {
  None = LATENT_ROUND_NONE,
  Fp8 = LATENT_ROUND_FP8,
  Fp4E4m3Scale = LATENT_ROUND_FP4_E4M3_SCALE,
  Fp4Pow2Scale = LATENT_ROUND_FP4_POW2_SCALE,
};

// `vectors` vectors of `width` values per row, the last ropePairs pairs of
// each rotated, back where inverse; each RMS normalized first where
// normalize, by weights of `width` values and normEpsilon.
struct LatentRotationShape final {
  uint32_t vectors = 0;
  uint32_t width = 0;
  uint32_t ropePairs = 0;
  bool inverse = false;
  LatentRounding rounding = LatentRounding::None;
  bool normalize = false;
  float normEpsilon = 0.0f;
  // 输出分组数（1 为默认行主序；> 1 时直接按分组主序写出供 outputA 零拷贝读取）。
  uint32_t outputGroups = 1;
  // 分组主序输出时每组行步长（0 表示等于 rows）。
  uint32_t outputRowStride = 0;
};

struct LatentRotation final {
  // output = bf16 [rows][vectors][width] of input (bf16, or fp32 where
  // floatInput) of the same shape: normalized by `norm` (fp32 [width],
  // unread unless shape.normalize), rotated by positions[row] (uint32
  // [rows]) times frequencies[pair] (fp32 [ropePairs]), and rounded.
  static void add(metal::CommandGraph &graph, metal::MetalBuffer input, bool floatInput, metal::MetalBuffer norm,
                  metal::MetalBuffer frequencies, metal::MetalBuffer positions, metal::MetalBuffer output,
                  LatentRotationShape shape, uint32_t rows);
  // 功能：共享一次 FP32 输入与 RMSNorm，同时输出仅归一化的 normOutput 与完成旋转舍入的 rotOutput（用于 KV 压缩器）。
  // 参数：graph 计算图；input FP32 输入；norm 归一化权重；frequencies 旋转频率；positions 位置缓冲；
  //      normOutput 仅归一化 BF16 输出；rotOutput 旋转舍入 BF16 输出；shape 旋转与舍入形状；rows 行数。
  // 返回值：无。
  static void addDualOut(metal::CommandGraph &graph, metal::MetalBuffer input, metal::MetalBuffer norm,
                         metal::MetalBuffer frequencies, metal::MetalBuffer positions, metal::MetalBuffer normOutput,
                         metal::MetalBuffer rotOutput, LatentRotationShape shape, uint32_t rows);
  // 解码步单层 KV + 查询头原地尾部 RoPE + 可选索引器查询头三合一旋转输入缓冲集合。
  struct QkvBuffers final {
    metal::MetalBuffer kvRaw;
    metal::MetalBuffer kvNorm;
    metal::MetalBuffer kvOut;
    metal::MetalBuffer qInOut;
    metal::MetalBuffer idxIn{};
    metal::MetalBuffer idxOut{};
    metal::MetalBuffer qkvFrequencies;
    metal::MetalBuffer idxFrequencies{};
    metal::MetalBuffer positions;
  };
  // 功能：单次派发合并执行解码步 KV 隐向量归一化旋转舍入、查询头原地末尾 RoPE 与可选索引器查询头旋转舍入。
  // 参数：graph 计算图；buffers 缓冲集合；rows 行数；qHeads 查询头数；qkvWidth 查询/KV 头宽；idxHeads 索引器头数（无则为 0）；
  //      idxWidth 索引器头宽；ropePairs 旋转对数；normEpsilon KV RMSNorm epsilon。
  // 返回值：无。
  static void addFusedQkv(metal::CommandGraph &graph, QkvBuffers buffers, uint32_t rows, uint32_t qHeads,
                          uint32_t qkvWidth, uint32_t idxHeads, uint32_t idxWidth, uint32_t ropePairs,
                          float normEpsilon);
  // 功能：查询隐空间旋转与提交融合开关（默认开启，设 SPLASH_DS41_FUSED_ROTATION=0/off/false 可关闭对照）。
  // 参数：无。
  // 返回值：启用返回 true，显式关闭返回 false。
  [[nodiscard]] static bool fusedEnabled() noexcept;
};

} // namespace splash::ops
