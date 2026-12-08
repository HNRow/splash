#include "ops/LatentRotation.hpp"

#include "ops/BufferExtent.hpp"

#include <cstdlib>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace splash::ops {

bool LatentRotation::fusedEnabled() noexcept {
  const char *env = std::getenv("SPLASH_DS41_FUSED_ROTATION");
  if (!env || !env[0]) return true;
  const std::string_view value(env);
  return value != "0" && value != "false" && value != "off" && value != "FALSE" && value != "OFF";
}

// 功能：执行隐空间向量归一化、RoPE 正/逆旋转及 FP8/FP4 网格舍入，并支持按分组主序直接写出以消除 outputA 前置拷贝。
// 参数：graph 计算图；input 输入缓冲；floatInput 是否 FP32 输入；norm 归一化权重；frequencies 旋转频率；
//      positions 位置缓冲；output 输出缓冲；shape 旋转与分组形状；rows 行数。
// 返回值：无。
void LatentRotation::add(metal::CommandGraph &graph, metal::MetalBuffer input, bool floatInput,
                         metal::MetalBuffer norm, metal::MetalBuffer frequencies, metal::MetalBuffer positions,
                         metal::MetalBuffer output, LatentRotationShape shape, uint32_t rows) {
  // Each lane holds whole pairs of a vector's values, and a rounding block
  // whole lanes or a lane whole blocks.
  const uint32_t perLane = shape.width / 32;
  const uint32_t outputGroups = shape.outputGroups ? shape.outputGroups : 1u;
  const uint32_t outputRowStride = shape.outputRowStride ? shape.outputRowStride : rows;
  if (!rows || !shape.vectors || !shape.width || shape.width % 64 || shape.width > LATENT_ROTATION_MAX_WIDTH ||
      2 * shape.ropePairs > shape.width || shape.vectors % outputGroups ||
      (outputGroups > 1u && outputRowStride < rows))
    throw std::invalid_argument("invalid latent rotation shape");
  const uint32_t block = shape.rounding == LatentRounding::Fp4E4m3Scale ? 16 : 32;
  if (shape.rounding != LatentRounding::None && perLane % block && block % perLane)
    throw std::invalid_argument("a latent rotation's rounding blocks do not fit its lanes");
  const uint64_t values = uint64_t{rows} * shape.vectors * shape.width;
  const uint64_t outputValues =
      outputGroups > 1u ? uint64_t{outputRowStride} * shape.vectors * shape.width : values;
  requireBytes(input, values * (floatInput ? sizeof(float) : sizeof(uint16_t)), "latent rotation input");
  if (shape.normalize) requireBytes(norm, uint64_t{shape.width} * sizeof(float), "latent rotation norm");
  requireBytes(frequencies, uint64_t{shape.ropePairs} * sizeof(float), "latent rotation frequencies");
  requireBytes(positions, uint64_t{rows} * sizeof(uint32_t), "latent rotation positions");
  requireBytes(output, outputValues * sizeof(uint16_t), "latent rotation output");
  const LatentRotationParams params{rows,
                                    shape.vectors,
                                    shape.width,
                                    shape.ropePairs,
                                    shape.inverse ? 1u : 0u,
                                    static_cast<uint32_t>(shape.rounding),
                                    shape.normalize ? 1u : 0u,
                                    shape.normEpsilon,
                                    outputGroups,
                                    outputGroups > 1u ? outputRowStride : rows};
  // An unnormalized rotation binds its frequencies in the norm's slot.
  metal::MetalBuffer weights = shape.normalize ? std::move(norm) : frequencies;
  graph.add(floatInput ? "latent_rotation_f32" : "latent_rotation_bf16",
            {std::move(input), std::move(weights), std::move(frequencies), std::move(positions), std::move(output)},
            params, {rows, shape.vectors, 1}, {32, 1, 1});
}

void LatentRotation::addDualOut(metal::CommandGraph &graph, metal::MetalBuffer input, metal::MetalBuffer norm,
                                metal::MetalBuffer frequencies, metal::MetalBuffer positions,
                                metal::MetalBuffer normOutput, metal::MetalBuffer rotOutput,
                                LatentRotationShape shape, uint32_t rows) {
  if (!fusedEnabled()) {
    add(graph, input, true, norm, frequencies, positions, std::move(normOutput),
        {shape.vectors, shape.width, 0, false, LatentRounding::None, shape.normalize, shape.normEpsilon}, rows);
    add(graph, std::move(input), true, std::move(norm), std::move(frequencies), std::move(positions),
        std::move(rotOutput), shape, rows);
    return;
  }
  const uint32_t perLane = shape.width / 32;
  if (!rows || !shape.vectors || !shape.width || shape.width % 64 || shape.width > LATENT_ROTATION_MAX_WIDTH ||
      2 * shape.ropePairs > shape.width || shape.outputGroups > 1u)
    throw std::invalid_argument("invalid dual latent rotation shape");
  const uint32_t block = shape.rounding == LatentRounding::Fp4E4m3Scale ? 16 : 32;
  if (shape.rounding != LatentRounding::None && perLane % block && block % perLane)
    throw std::invalid_argument("a dual latent rotation's rounding blocks do not fit its lanes");
  const uint64_t values = uint64_t{rows} * shape.vectors * shape.width;
  requireBytes(input, values * sizeof(float), "dual latent rotation input");
  if (shape.normalize) requireBytes(norm, uint64_t{shape.width} * sizeof(float), "dual latent rotation norm");
  requireBytes(frequencies, uint64_t{shape.ropePairs} * sizeof(float), "dual latent rotation frequencies");
  requireBytes(positions, uint64_t{rows} * sizeof(uint32_t), "dual latent rotation positions");
  requireBytes(normOutput, values * sizeof(uint16_t), "dual latent rotation normalized output");
  requireBytes(rotOutput, values * sizeof(uint16_t), "dual latent rotation rotated output");
  const LatentRotationParams params{rows,
                                    shape.vectors,
                                    shape.width,
                                    shape.ropePairs,
                                    shape.inverse ? 1u : 0u,
                                    static_cast<uint32_t>(shape.rounding),
                                    shape.normalize ? 1u : 0u,
                                    shape.normEpsilon,
                                    1u,
                                    rows};
  metal::MetalBuffer weights = shape.normalize ? std::move(norm) : frequencies;
  graph.add("latent_rotation_f32_dual_out",
            {std::move(input), std::move(weights), std::move(frequencies), std::move(positions),
             std::move(normOutput), std::move(rotOutput)},
            params, {rows, shape.vectors, 1}, {32, 1, 1});
}

void LatentRotation::addFusedQkv(metal::CommandGraph &graph, QkvBuffers buffers, uint32_t rows, uint32_t qHeads,
                                 uint32_t qkvWidth, uint32_t idxHeads, uint32_t idxWidth, uint32_t ropePairs,
                                 float normEpsilon) {
  if (!rows || !qHeads || !qkvWidth || qkvWidth % 64 || qkvWidth > LATENT_ROTATION_MAX_WIDTH ||
      2 * ropePairs > qkvWidth || (idxHeads && (!idxWidth || idxWidth % 64 || idxWidth > LATENT_ROTATION_MAX_WIDTH ||
                                                2 * ropePairs > idxWidth)))
    throw std::invalid_argument("invalid fused QKV latent rotation shape");
  requireBytes(buffers.kvRaw, uint64_t{rows} * qkvWidth * sizeof(uint16_t), "fused QKV kvRaw");
  requireBytes(buffers.kvNorm, uint64_t{qkvWidth} * sizeof(float), "fused QKV kvNorm");
  requireBytes(buffers.kvOut, uint64_t{rows} * qkvWidth * sizeof(uint16_t), "fused QKV kvOut");
  requireBytes(buffers.qInOut, uint64_t{rows} * qHeads * qkvWidth * sizeof(uint16_t), "fused QKV qInOut");
  requireBytes(buffers.qkvFrequencies, uint64_t{ropePairs} * sizeof(float), "fused QKV frequencies");
  requireBytes(buffers.positions, uint64_t{rows} * sizeof(uint32_t), "fused QKV positions");
  if (idxHeads) {
    requireBytes(buffers.idxIn, uint64_t{rows} * idxHeads * idxWidth * sizeof(float), "fused QKV idxIn");
    requireBytes(buffers.idxOut, uint64_t{rows} * idxHeads * idxWidth * sizeof(uint16_t), "fused QKV idxOut");
    requireBytes(buffers.idxFrequencies, uint64_t{ropePairs} * sizeof(float), "fused QKV idxFrequencies");
  }
  metal::MetalBuffer idxIn = idxHeads ? std::move(buffers.idxIn) : buffers.kvNorm;
  metal::MetalBuffer idxOut = idxHeads ? std::move(buffers.idxOut) : buffers.kvOut;
  metal::MetalBuffer idxFreqs = idxHeads ? std::move(buffers.idxFrequencies) : buffers.qkvFrequencies;
  const LatentQkvRotationParams params{rows, qHeads, idxHeads, qkvWidth, idxWidth, ropePairs, normEpsilon, 0u};
  graph.add("latent_rotation_qkv",
            {std::move(buffers.kvRaw), std::move(buffers.kvNorm), std::move(buffers.kvOut), std::move(buffers.qInOut),
             std::move(idxIn), std::move(idxOut), std::move(buffers.qkvFrequencies), std::move(idxFreqs),
             std::move(buffers.positions)},
            params, {rows, 1u + qHeads + idxHeads, 1u}, {32, 1, 1});
}

} // namespace splash::ops
