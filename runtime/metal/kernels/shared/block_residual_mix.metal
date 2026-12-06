#pragma clang fp reassociate(off)
#include "metal/abi/BlockResidualMix.h"
#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/block_residual_mix_row.h"
#include "metal/kernels/common/lane_bindings.h"
#include "metal/kernels/common/rms_inverse.h"

#include <metal_stdlib>

using namespace metal;

// Block residual mixes (metal/abi/BlockResidualMix.h): a threadgroup of
// kMixThreads threads a row and query (grid y, a dispatch's mixes' queries
// one after another), each thread the columns
// tid + kMixThreads i, in fp32 from the bf16 stack planes and the current
// rows, bf16 (a layer's input) or fp32 (a residual inside a layer): Current,
// the instance's element type, the fp32 one suffixed _f32. A threadgroup
// runs in phases, each a function out of line, which hand over through
// threadgroup memory alone: the row's states' norms and its query's weights
// of the normalized states, then its query's output from those and the
// states.
// Each query's threadgroup computes the same row norms. The scoring and
// output phases keep their partials, norms and weights in threadgroup memory
// across barriers.
constant constexpr uint kMixThreads = BLOCK_RESIDUAL_MIX_THREADS;
constant constexpr uint kMixSimdgroups = kMixThreads / 32;
constant constexpr uint kStates = BLOCK_RESIDUAL_MIX_MAXIMUM_STATES;
constant constexpr uint kNorms = BLOCK_RESIDUAL_MIX_MAXIMUM_NORMS;

// What a threadgroup's phases share in threadgroup memory: a partial per
// simdgroup of each sum (each state's squares, the query's dot with each
// state, the output's squares), and each state's inverse RMS without weights
// and the query's softmax weight of each state.
struct BlockResidualMixShared {
  float partials[(2 * kStates + 1) * kMixSimdgroups];
  float inverse[kStates];
  float weights[kStates];
};
static_assert(kMixSimdgroups == 32, "a slot's partials are one a lane of a simdgroup");

// A slot's total over the threadgroup's simdgroups, past the barrier after
// their partials: a simdgroup's partial a lane, added by simd_sum, alike in
// every simdgroup.
inline float block_residual_mix_total(threadgroup const float *slot, uint lane) { return simd_sum(slot[lane]); }

// Query q's output at column d from the weights and norms: the weighted sum
// of the normalized states (block_residual_mix_output's sum).
template <class Current>
inline float block_residual_mix_query_output(BlockResidualMixRow<Current> mix, uint d,
                                             threadgroup const float *weights, threadgroup const float *inverse) {
  float sum = 0.0f;
  for (uint s = 0; s < mix.states(); ++s) sum += weights[s] * (mix.state(s, d) * inverse[s]);
  return sum;
}

// Output phase of block_residual_mix: the query's output as fp32 rows; with
// `normalized`, each thread's columns' squares, their total past a barrier,
// and the output, as the thread wrote it, times its inverse RMS without
// weights into bf16 (the message gates' input normalization,
// kernels/common/message_gate_normalize.h, from the mix's own sums).
template <class Current>
__attribute__((noinline)) void block_residual_mix_outputs(BlockResidualMixRow<Current> mix, device float *output,
                                                          device bfloat *normalized,
                                                          constant BlockResidualMixParams &p, uint tid, uint lane,
                                                          uint sg, threadgroup BlockResidualMixShared &shared) {
  float squares = 0.0f;
  for (uint d = tid; d < p.hidden; d += kMixThreads) {
    const float o = block_residual_mix_query_output(mix, d, shared.weights, shared.inverse);
    output[d] = o;
    squares += o * o;
  }
  if (!normalized) return;
  threadgroup float *slot = shared.partials + 2 * kStates * kMixSimdgroups;
  squares = simd_sum(squares);
  if (lane == 0) slot[sg] = squares;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inverse = rsqrt(block_residual_mix_total(slot, lane) / p.hidden + kRmsEpsilon);
  for (uint d = tid; d < p.hidden; d += kMixThreads) normalized[d] = bfloat(output[d] * inverse);
}

// Output phase of block_residual_mix_norm: the query's output's inverse RMS,
// then its normalized and weighted bf16 row.
template <class Current>
__attribute__((noinline)) void block_residual_mix_norm_outputs(BlockResidualMixRow<Current> mix,
                                                               device const float *norm, device bfloat *output,
                                                               constant BlockResidualMixParams &p, uint tid,
                                                               uint lane, uint sg,
                                                               threadgroup BlockResidualMixShared &shared) {
  threadgroup float *slot = shared.partials + 2 * kStates * kMixSimdgroups;
  float squares = 0.0f;
  for (uint d = tid; d < p.hidden; d += kMixThreads) {
    const float o = block_residual_mix_query_output(mix, d, shared.weights, shared.inverse);
    squares += o * o;
  }
  squares = simd_sum(squares);
  if (lane == 0) slot[sg] = squares;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inverse = rsqrt(block_residual_mix_total(slot, lane) / p.hidden + kRmsEpsilon);
  for (uint d = tid; d < p.hidden; d += kMixThreads)
    output[d] = bfloat((block_residual_mix_query_output(mix, d, shared.weights, shared.inverse) * inverse) *
                       norm[d]);
}

// Each query's output of each of the dispatch's mixes as fp32 rows
// [rows][queries][hidden], mix m's into output m, and with mixes.normalized
// each through the message gates' input normalization into normalized m: the
// message gates' inputs and the loop's messages. Grid: (rows, the first
// mix's queries then the second's). Without a second mix its slots bind the
// first's, and without normalized outputs those slots the outputs.
template <class Current>
[[max_total_threads_per_threadgroup(BLOCK_RESIDUAL_MIX_THREADS)]]
kernel void block_residual_mix(device const bfloat *stack0 [[buffer(0)]], device const Current *current0 [[buffer(1)]],
                               device const float *queries0 [[buffer(2)]], device float *output0 [[buffer(3)]],
                               device bfloat *normalized0 [[buffer(4)]], device const bfloat *stack1 [[buffer(5)]],
                               device const Current *current1 [[buffer(6)]], device const float *queries1 [[buffer(7)]],
                               device float *output1 [[buffer(8)]], device bfloat *normalized1 [[buffer(9)]],
                               constant BlockResidualMixesParams &mixes [[buffer(10)]],
                               uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup BlockResidualMixShared shared;
  const uint m = group.y < mixes.mix[0].queries ? 0 : 1, row = group.x, q = m ? group.y - mixes.mix[0].queries : group.y;
  if (m >= mixes.mixes) return;
  constant BlockResidualMixParams &p = mixes.mix[m];
  if (row >= p.rows || q >= p.queries) return;
  const BlockResidualMixRow<Current> mix{(m ? stack1 : stack0) + ulong(row) * p.hidden,
                                         (m ? current1 : current0) + ulong(row) * p.hidden, p.stack, p.stack_plane};
  const ulong out = (ulong(row) * p.queries + q) * p.hidden;
  block_residual_mix_normalized_scores<kMixThreads, 1>(
      mix, (m ? queries1 : queries0) + ulong(q) * p.hidden, 1, p, tid, lane, sg, shared);
  block_residual_mix_outputs(mix, (m ? output1 : output0) + out,
                             mixes.normalized ? (m ? normalized1 : normalized0) + out : nullptr, p, tid, lane, sg,
                             shared);
}

// Each query's output through its weighted RMS norm (F32 weights, as a GGUF
// stores its norms) into its own bf16 rows: the input of the projections
// after the mix, which prepare their own tables, as after the
// hyper-connection mix (shared/hyper_connection.metal). Unused norm and
// output slots bind the first. Grid: (rows, queries).
template <class Current>
[[max_total_threads_per_threadgroup(BLOCK_RESIDUAL_MIX_THREADS)]]
kernel void block_residual_mix_norm(device const bfloat *stack [[buffer(0)]],
                                    device const Current *current [[buffer(1)]],
                                    device const float *queries [[buffer(2)]], device const float *norm0 [[buffer(3)]],
                                    device const float *norm1 [[buffer(4)]], device const float *norm2 [[buffer(5)]],
                                    device bfloat *output0 [[buffer(6)]], device bfloat *output1 [[buffer(7)]],
                                    device bfloat *output2 [[buffer(8)]],
                                    constant BlockResidualMixesParams &mixes [[buffer(9)]],
                                    uint2 group [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup BlockResidualMixShared shared;
  constant BlockResidualMixParams &p = mixes.mix[0];
  const uint row = group.x, q = group.y;
  if (row >= p.rows || q >= p.queries || q >= kNorms) return;
  const BlockResidualMixRow<Current> mix{stack + ulong(row) * p.hidden, current + ulong(row) * p.hidden, p.stack,
                                         p.stack_plane};
  block_residual_mix_normalized_scores<kMixThreads, 1>(
      mix, queries + ulong(q) * p.hidden, 1, p, tid, lane, sg, shared);
  device const float *norm = q == 0 ? norm0 : q == 1 ? norm1 : norm2;
  device bfloat *output = q == 0 ? output0 : q == 1 ? output1 : output2;
  block_residual_mix_norm_outputs(mix, norm, output + ulong(row) * p.hidden, p, tid, lane, sg, shared);
}

// A decode step's mix of one query whose fp32 current rows are its mixer's
// output convolution (metal/abi/BlockResidualMix.h,
// BlockResidualMixConvolutionParams): each row's threadgroup first convolves
// its row into `current` (block_residual_mix_convolve; a row of no lane is
// not convolved), then mixes it, Norm false as block_residual_mix (`out` its
// fp32 output, and with normalized outputs `normalized` its bf16 rows the
// message gate reads), Norm true as block_residual_mix_norm (`norm` its
// norm, `normalized` its bf16 rows). Grid: (rows, 1).
template <bool Norm>
[[max_total_threads_per_threadgroup(BLOCK_RESIDUAL_MIX_THREADS)]]
kernel void block_residual_mix_convolved(
    device const bfloat *stack [[buffer(0)]], device float *current [[buffer(1)]],
    device const float *queries [[buffer(2)]], device float *out [[buffer(3)]], device const float *norm [[buffer(4)]],
    device bfloat *normalized [[buffer(5)]], device const bfloat *input [[buffer(6)]],
    device const bfloat *state_in0 [[buffer(7)]], device const bfloat *state_in1 [[buffer(8)]],
    device const bfloat *state_in2 [[buffer(9)]], device const bfloat *state_in3 [[buffer(10)]],
    device const bfloat *state_in4 [[buffer(11)]], device const bfloat *state_in5 [[buffer(12)]],
    device const bfloat *state_in6 [[buffer(13)]], device const bfloat *state_in7 [[buffer(14)]],
    device const float *taps [[buffer(15)]], device const bfloat *residual [[buffer(16)]],
    device const SplashLaneRows *layout [[buffer(17)]], device const SplashTreeRow *tree [[buffer(18)]],
    device bfloat *tape [[buffer(19)]], constant BlockResidualMixConvolutionParams &params [[buffer(20)]],
    uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup BlockResidualMixShared shared;
  constant BlockResidualMixParams &p = params.mixes.mix[0];
  constant ShortConvolutionParams &c = params.convolution;
  const uint row = group.x;
  if (row >= p.rows || group.y) return;
  const uint s = block_residual_mix_lane(layout, c.sequences, row);
  if (s < SPLASH_MAXIMUM_BATCH_WIDTH)
    block_residual_mix_convolve<kMixThreads>(
        input, SPLASH_LANE_BINDING(s, state_in0, state_in1, state_in2, state_in3, state_in4, state_in5, state_in6,
                                   state_in7),
        taps, residual, current, layout[s], tree, tape, c, row, tid);
  const BlockResidualMixRow<float> mix{stack + ulong(row) * p.hidden, current + ulong(row) * p.hidden, p.stack,
                                       p.stack_plane};
  block_residual_mix_normalized_scores<kMixThreads, 1>(mix, queries, 1, p, tid, lane, sg, shared);
  const ulong at = ulong(row) * p.hidden;
  if (Norm) {
    block_residual_mix_norm_outputs(mix, norm, normalized + at, p, tid, lane, sg, shared);
    return;
  }
  block_residual_mix_outputs(mix, out + at, params.mixes.normalized ? normalized + at : nullptr, p, tid, lane, sg,
                             shared);
}

// The instances: bf16 current rows (a layer's input), and fp32 (_f32, the
// residual inside a layer).
#define BLOCK_RESIDUAL_MIX_INSTANCES(Current, suffix)                                                          \
  using BlockResidualMixKernel##Current =                                                                             \
      void(device const bfloat *, device const Current *, device const float *, device float *, device bfloat *,    \
           device const bfloat *, device const Current *, device const float *, device float *, device bfloat *,    \
           constant BlockResidualMixesParams &, uint2, uint, uint, uint);                                            \
  using BlockResidualMixNormKernel##Current =                                                                         \
      void(device const bfloat *, device const Current *, device const float *, device const float *,               \
           device const float *, device const float *, device bfloat *, device bfloat *, device bfloat *,            \
           constant BlockResidualMixesParams &, uint2, uint, uint, uint);                                            \
  template [[host_name("block_residual_mix" suffix)]] kernel BlockResidualMixKernel##Current                         \
      block_residual_mix<Current>;                                                                                    \
  template [[host_name("block_residual_mix_norm" suffix)]] kernel BlockResidualMixNormKernel##Current               \
      block_residual_mix_norm<Current>;
BLOCK_RESIDUAL_MIX_INSTANCES(bfloat, "")
BLOCK_RESIDUAL_MIX_INSTANCES(float, "_f32")
#undef BLOCK_RESIDUAL_MIX_INSTANCES

// The convolved instances (fp32 current rows): block_residual_mix's and
// block_residual_mix_norm's.
using BlockResidualMixConvolvedKernel =
    void(device const bfloat *, device float *, device const float *, device float *, device const float *,
         device bfloat *, device const bfloat *, device const bfloat *, device const bfloat *, device const bfloat *,
         device const bfloat *, device const bfloat *, device const bfloat *, device const bfloat *,
         device const bfloat *, device const float *, device const bfloat *, device const SplashLaneRows *,
         device const SplashTreeRow *, device bfloat *, constant BlockResidualMixConvolutionParams &, uint2, uint,
         uint, uint);
template [[host_name("block_residual_mix_convolved")]] kernel BlockResidualMixConvolvedKernel
    block_residual_mix_convolved<false>;
template [[host_name("block_residual_mix_norm_convolved")]] kernel BlockResidualMixConvolvedKernel
    block_residual_mix_convolved<true>;
