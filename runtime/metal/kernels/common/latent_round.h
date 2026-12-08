#pragma once

#include <metal_stdlib>

using namespace metal;

constant constexpr float kLatentFp8Max = 448.0f;
constant constexpr float kLatentFp4Max = 6.0f;

// 功能：计算大于零浮点数 x 的 2^ceil(log2(x))，与参考实现中的 frexp/ldexp 舍入逐比特一致。
// 参数：x 正浮点数。
// 返回值：不小于 x 的最小 2 的整数次幂。
inline float latent_ceil_pow2(float x) {
  int exponent;
  const float mantissa = frexp(x, exponent);
  return ldexp(1.0f, mantissa == 0.5f ? exponent - 1 : exponent);
}

// 功能：将浮点数 x 按最近偶数舍入（RNE）投影至 E4M3 网格（3 位尾数，正规数始于 2^-6，亚正规步长 2^-9）。
// 参数：x 待舍入浮点数。
// 返回值：E4M3 网格上的浮点值。
inline float latent_round_e4m3(float x) {
  int exponent;
  frexp(max(fabs(x), 0.015625f), exponent);
  const float step = ldexp(1.0f, exponent - 4);
  return copysign(rint(fabs(x) / step) * step, x);
}

// 功能：将浮点数 x 按最近偶数舍入（RNE）投影至 E2M1 网格（0, 0.5, 1, 1.5, 2, 3, 4, 6）。
// 参数：x 待舍入浮点数。
// 返回值：E2M1 网格上的浮点值。
inline float latent_round_e2m1(float x) {
  const float magnitude = fabs(x);
  const float step = magnitude < 2.0f ? 0.5f : (magnitude < 4.0f ? 1.0f : 2.0f);
  return copysign(rint(magnitude / step) * step, x);
}
