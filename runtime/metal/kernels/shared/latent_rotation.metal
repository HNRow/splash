#include "metal/abi/LatentRotation.h"
#include "metal/kernels/common/latent_round.h"

#include <metal_stdlib>

using namespace metal;

// Latent rotation (metal/abi/LatentRotation.h, DeepSeek-V4.1's), as
// dev/tools/deepseek41_reference.py computes it: rms_norm,
// rotate (the last rope_pairs pairs, interleaved) and fp8_round or fp4_round,
// in fp32 with the reference's separate roundings: no contraction into fma,
// and exact divisions where a scale is no power of two. One simdgroup per
// vector; each lane holds width / 32 consecutive values.

constant constexpr uint kMaxValues = LATENT_ROTATION_MAX_WIDTH / 32;
constant constexpr float kFp8Max = kLatentFp8Max;
constant constexpr float kFp4Max = kLatentFp4Max;

template <typename In>
inline void latent_rotate(device const In *input, device const float *norm, device const float *frequencies,
                          device const uint *positions, device bfloat *output, LatentRotationParams p,
                          uint2 group, uint lane) {
#pragma clang fp contract(off)
  const uint row = group.x, vector = group.y;
  if (row >= p.rows || vector >= p.vectors) return;
  const uint n = p.width / 32;
  const uint first = lane * n;
  const ulong base = (ulong(row) * p.vectors + vector) * p.width + first;
  float v[kMaxValues];
  if ((n & 3u) == 0u) {
    // 每通道宽度为 4 的倍数（DeepSeek-V4.1 的 128/512/1280 均满足）：按 4 元素向量化合并读取，逐比特等价标量路径。
    for (uint i = 0; i < n; i += 4u) {
      const float4 q = float4(*reinterpret_cast<device const vec<In, 4> *>(input + base + i));
      v[i + 0u] = q.x;
      v[i + 1u] = q.y;
      v[i + 2u] = q.z;
      v[i + 3u] = q.w;
    }
  } else {
    for (uint i = 0; i < n; ++i) v[i] = float(input[base + i]);
  }
  if (p.normalize) {
    float squares = 0.0f;
    for (uint i = 0; i < n; ++i) squares += v[i] * v[i];
    const float inverse = precise::divide(1.0f, precise::sqrt(simd_sum(squares) / float(p.width) + p.norm_epsilon));
    for (uint i = 0; i < n; ++i) v[i] = v[i] * inverse * norm[first + i];
  }
  // The rotated pairs, interleaved: pair j holds values tail + 2j and tail + 2j + 1.
  const uint tail = p.width - 2 * p.rope_pairs;
  const float position = float(positions[row]);
  for (uint i = 0; i < n; i += 2) {
    if (first + i < tail) continue;
    const float angle = position * frequencies[(first + i - tail) / 2];
    const float cosine = precise::cos(angle), sine = p.inverse ? -precise::sin(angle) : precise::sin(angle);
    const float even = v[i], odd = v[i + 1];
    v[i] = even * cosine - odd * sine;
    v[i + 1] = even * sine + odd * cosine;
  }
  if (p.rounding != LATENT_ROUND_NONE) {
    const uint block = p.rounding == LATENT_ROUND_FP4_E4M3_SCALE ? 16 : 32;
    // A lane holds n / block whole blocks, or a block spans block / n lanes.
    const uint span = n >= block ? block : n;
    for (uint at = 0; at < n; at += span) {
      float amax = 0.0f;
      for (uint i = at; i < at + span; ++i) amax = max(amax, fabs(v[i]));
      for (uint lanes = 1; lanes * n < block; lanes <<= 1) amax = max(amax, simd_shuffle_xor(amax, ushort(lanes)));
      if (p.rounding == LATENT_ROUND_FP8) {
        const float scale = latent_ceil_pow2(precise::divide(max(amax, 1e-4f), kFp8Max));
        for (uint i = at; i < at + span; ++i)
          v[i] = latent_round_e4m3(clamp(v[i] / scale, -kFp8Max, kFp8Max)) * scale;
      } else {
        const bool e4m3 = p.rounding == LATENT_ROUND_FP4_E4M3_SCALE;
        const float floor = e4m3 ? kFp4Max * 0x1p-9f : kFp4Max * 0x1p-126f;
        const float ratio = precise::divide(max(amax, floor), kFp4Max);
        const float scale = e4m3 ? latent_round_e4m3(ratio) : latent_ceil_pow2(ratio);
        for (uint i = at; i < at + span; ++i)
          v[i] = latent_round_e2m1(clamp(precise::divide(v[i], scale), -kFp4Max, kFp4Max)) * scale;
      }
    }
  }
  ulong out_base = base;
  if (p.output_groups > 1u) {
    const uint vpg = p.vectors / p.output_groups;
    const uint g = vector / vpg;
    const uint vg = vector - g * vpg;
    const uint stride = p.output_row_stride ? p.output_row_stride : p.rows;
    out_base = ((ulong(g) * stride + row) * vpg + vg) * p.width + first;
  }
  if ((n & 3u) == 0u) {
    for (uint i = 0; i < n; i += 4u)
      *reinterpret_cast<device bfloat4 *>(output + out_base + i) =
          bfloat4(float4(v[i + 0u], v[i + 1u], v[i + 2u], v[i + 3u]));
  } else {
    for (uint i = 0; i < n; ++i) output[out_base + i] = bfloat(v[i]);
  }
}

#define LATENT_ROTATION_ENTRY(Name, In)                                                                         \
  kernel void Name(device const In *input [[buffer(0)]], device const float *norm [[buffer(1)]],               \
                   device const float *frequencies [[buffer(2)]], device const uint *positions [[buffer(3)]], \
                   device bfloat *output [[buffer(4)]], constant LatentRotationParams &p [[buffer(5)]],       \
                   uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {    \
    latent_rotate<In>(input, norm, frequencies, positions, output, p, group, lane);                             \
  }
LATENT_ROTATION_ENTRY(latent_rotation_bf16, bfloat)
LATENT_ROTATION_ENTRY(latent_rotation_f32, float)
#undef LATENT_ROTATION_ENTRY

// 功能：KV 压缩器共享一次 FP32 输入与 RMSNorm，同时输出仅归一化的 groupNormalized（bf16）及完成尾部 RoPE 与舍入的 compressed（bf16），
//      与两次独立调用 latent_rotation_f32 逐比特一致。
// 参数：input FP32 池化输入；norm RMSNorm 权重；frequencies RoPE 频率；positions 行位置；norm_output 仅归一化输出；
//      rot_output 旋转并舍入输出；p 旋转与舍入参数；group/lane 线程坐标。
// 返回值：无。
kernel void latent_rotation_f32_dual_out(device const float *input [[buffer(0)]],
                                         device const float *norm [[buffer(1)]],
                                         device const float *frequencies [[buffer(2)]],
                                         device const uint *positions [[buffer(3)]],
                                         device bfloat *norm_output [[buffer(4)]],
                                         device bfloat *rot_output [[buffer(5)]],
                                         constant LatentRotationParams &p [[buffer(6)]],
                                         uint2 group [[threadgroup_position_in_grid]],
                                         uint lane [[thread_index_in_simdgroup]]) {
#pragma clang fp contract(off)
  const uint row = group.x, vector = group.y;
  if (row >= p.rows || vector >= p.vectors) return;
  const uint n = p.width / 32;
  const uint first = lane * n;
  const ulong base = (ulong(row) * p.vectors + vector) * p.width + first;
  float v[kMaxValues];
  if ((n & 3u) == 0u) {
    for (uint i = 0; i < n; i += 4u) {
      const float4 q = *reinterpret_cast<device const float4 *>(input + base + i);
      v[i + 0u] = q.x;
      v[i + 1u] = q.y;
      v[i + 2u] = q.z;
      v[i + 3u] = q.w;
    }
  } else {
    for (uint i = 0; i < n; ++i) v[i] = input[base + i];
  }
  if (p.normalize) {
    float squares = 0.0f;
    for (uint i = 0; i < n; ++i) squares += v[i] * v[i];
    const float inverse = precise::divide(1.0f, precise::sqrt(simd_sum(squares) / float(p.width) + p.norm_epsilon));
    for (uint i = 0; i < n; ++i) v[i] = v[i] * inverse * norm[first + i];
  }
  if ((n & 3u) == 0u) {
    for (uint i = 0; i < n; i += 4u)
      *reinterpret_cast<device bfloat4 *>(norm_output + base + i) =
          bfloat4(float4(v[i + 0u], v[i + 1u], v[i + 2u], v[i + 3u]));
  } else {
    for (uint i = 0; i < n; ++i) norm_output[base + i] = bfloat(v[i]);
  }
  const uint tail = p.width - 2 * p.rope_pairs;
  const float position = float(positions[row]);
  for (uint i = 0; i < n; i += 2) {
    if (first + i < tail) continue;
    const float angle = position * frequencies[(first + i - tail) / 2];
    const float cosine = precise::cos(angle), sine = p.inverse ? -precise::sin(angle) : precise::sin(angle);
    const float even = v[i], odd = v[i + 1];
    v[i] = even * cosine - odd * sine;
    v[i + 1] = even * sine + odd * cosine;
  }
  if (p.rounding != LATENT_ROUND_NONE) {
    const uint block = p.rounding == LATENT_ROUND_FP4_E4M3_SCALE ? 16 : 32;
    const uint span = n >= block ? block : n;
    for (uint at = 0; at < n; at += span) {
      float amax = 0.0f;
      for (uint i = at; i < at + span; ++i) amax = max(amax, fabs(v[i]));
      for (uint lanes = 1; lanes * n < block; lanes <<= 1) amax = max(amax, simd_shuffle_xor(amax, ushort(lanes)));
      if (p.rounding == LATENT_ROUND_FP8) {
        const float scale = latent_ceil_pow2(precise::divide(max(amax, 1e-4f), kFp8Max));
        for (uint i = at; i < at + span; ++i)
          v[i] = latent_round_e4m3(clamp(v[i] / scale, -kFp8Max, kFp8Max)) * scale;
      } else {
        const bool e4m3 = p.rounding == LATENT_ROUND_FP4_E4M3_SCALE;
        const float floor = e4m3 ? kFp4Max * 0x1p-9f : kFp4Max * 0x1p-126f;
        const float ratio = precise::divide(max(amax, floor), kFp4Max);
        const float scale = e4m3 ? latent_round_e4m3(ratio) : latent_ceil_pow2(ratio);
        for (uint i = at; i < at + span; ++i)
          v[i] = latent_round_e2m1(clamp(precise::divide(v[i], scale), -kFp4Max, kFp4Max)) * scale;
      }
    }
  }
  if ((n & 3u) == 0u) {
    for (uint i = 0; i < n; i += 4u)
      *reinterpret_cast<device bfloat4 *>(rot_output + base + i) =
          bfloat4(float4(v[i + 0u], v[i + 1u], v[i + 2u], v[i + 3u]));
  } else {
    for (uint i = 0; i < n; ++i) rot_output[base + i] = bfloat(v[i]);
  }
}

// 功能：解码步三合一隐空间旋转核：group.y == 0 处理 KV 隐向量（RMSNorm + RoPE + FP8 舍入）；
//      1 <= group.y <= q_heads 对 queryB 直接写入 q_inout 的各头仅原地旋转末尾 2*rope_pairs 维（前 448 维零读写）；
//      group.y > q_heads 处理索引器查询头（FP32 输入 + YaRN RoPE + FP4 2^k 舍入）。与三次独立派发逐比特一致。
// 参数：kv_raw/kv_norm/kv_out KV 输入、归一化权重与输出；q_inout 原地旋转查询缓冲；idx_in/idx_out 索引器查询输入与输出；
//      qkv_freqs/idx_freqs 层 RoPE 频率与索引器 YaRN 频率；positions 行位置；p 参数；group/lane 线程坐标。
// 返回值：无。
kernel void latent_rotation_qkv(device const bfloat *kv_raw [[buffer(0)]],
                                device const float *kv_norm [[buffer(1)]],
                                device bfloat *kv_out [[buffer(2)]],
                                device bfloat *q_inout [[buffer(3)]],
                                device const float *idx_in [[buffer(4)]],
                                device bfloat *idx_out [[buffer(5)]],
                                device const float *qkv_freqs [[buffer(6)]],
                                device const float *idx_freqs [[buffer(7)]],
                                device const uint *positions [[buffer(8)]],
                                constant LatentQkvRotationParams &p [[buffer(9)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]]) {
#pragma clang fp contract(off)
  const uint row = group.x, vec = group.y;
  if (row >= p.rows || vec >= 1u + p.q_heads + p.idx_heads) return;
  if (vec == 0u) {
    const LatentRotationParams kvParams{p.rows, 1u, p.qkv_width, p.rope_pairs, 0u, LATENT_ROUND_FP8, 1u,
                                        p.norm_epsilon, 1u, p.rows};
    latent_rotate<bfloat>(kv_raw, kv_norm, qkv_freqs, positions, kv_out, kvParams, uint2(row, 0u), lane);
    return;
  }
  if (vec <= p.q_heads) {
    const uint h = vec - 1u;
    const uint n = p.qkv_width / 32u;
    const uint first = lane * n;
    const uint tail = p.qkv_width - 2u * p.rope_pairs;
    if (first + n <= tail) return;
    const ulong base = (ulong(row) * p.q_heads + h) * p.qkv_width + first;
    const float position = float(positions[row]);
    for (uint i = 0; i < n; i += 2u) {
      if (first + i < tail) continue;
      const float angle = position * qkv_freqs[(first + i - tail) / 2u];
      const float cosine = precise::cos(angle), sine = precise::sin(angle);
      const float even = float(q_inout[base + i]), odd = float(q_inout[base + i + 1u]);
      q_inout[base + i] = bfloat(even * cosine - odd * sine);
      q_inout[base + i + 1u] = bfloat(even * sine + odd * cosine);
    }
    return;
  }
  const uint ih = vec - 1u - p.q_heads;
  const LatentRotationParams idxParams{p.rows, p.idx_heads, p.idx_width, p.rope_pairs, 0u,
                                       LATENT_ROUND_FP4_POW2_SCALE, 0u, 0.0f, 1u, p.rows};
  latent_rotate<float>(idx_in, kv_norm, idx_freqs, positions, idx_out, idxParams, uint2(row, ih), lane);
}
