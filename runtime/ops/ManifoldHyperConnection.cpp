#include "ops/ManifoldHyperConnection.hpp"

#include "ops/BufferExtent.hpp"

#include <cstdlib>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace splash::ops {
namespace {

constexpr uint32_t kThreads = MHC_THREADS;
// 单行流式核（含融合核）的行数下限（预填充大批量）。
constexpr uint32_t kWideRows = 128;

void requireShape(ManifoldHyperShape shape, uint32_t rows) {
  if (!rows || !shape.hidden || shape.hidden > MHC_MAX_HIDDEN || !shape.iterations)
    throw std::invalid_argument("invalid manifold hyper-connection shape");
}

void requireStreams(const metal::MetalBuffer &streams, ManifoldHyperShape shape, uint32_t rows) {
  requireBytes(streams, uint64_t{rows} * shape.width() * sizeof(float), "manifold hyper-connection streams");
}

void requireMixes(const metal::MetalBuffer &mixes, uint32_t rows) {
  requireBytes(mixes, uint64_t{rows} * MHC_MIXES * sizeof(float), "manifold hyper-connection mixes");
}

ManifoldHyperParams params(ManifoldHyperShape shape, uint32_t rows, uint32_t counterOffset = 0) {
  return {rows, shape.hidden, shape.iterations, shape.hcEpsilon, shape.normEpsilon, counterOffset};
}

} // namespace

// 功能：将输入嵌入复制初始化为 4 路流形状态；当 hidden 为 4 的倍数时启用 float4 向量核。
// 参数：graph 计算图；embedding 嵌入缓冲；streams 目标流形状态；shape 形状参数；rows 行数。
// 返回值：无。
void ManifoldHyperConnection::addInit(metal::CommandGraph &graph, metal::MetalBuffer embedding,
                                      metal::MetalBuffer streams, ManifoldHyperShape shape, uint32_t rows) {
  requireShape(shape, rows);
  requireBytes(embedding, uint64_t{rows} * shape.hidden * sizeof(uint16_t), "manifold hyper-connection embedding");
  requireStreams(streams, shape, rows);
  if (shape.hidden % 4 == 0) {
    const uint32_t hidden4 = shape.hidden / 4;
    graph.add("mhc_init_vec4", {std::move(embedding), std::move(streams)}, params(shape, rows),
              {rows, (hidden4 + kThreads - 1) / kThreads, 1}, {kThreads, 1, 1});
    return;
  }
  graph.add("mhc_init", {std::move(embedding), std::move(streams)}, params(shape, rows),
            {rows, (shape.hidden + kThreads - 1) / kThreads, 1}, {kThreads, 1, 1});
}

void ManifoldHyperConnection::addStreamMean(metal::CommandGraph &graph, metal::MetalBuffer streams,
                                            metal::MetalBuffer out, uint32_t stride, uint32_t offset,
                                            ManifoldHyperShape shape, uint32_t rows) {
  requireShape(shape, rows);
  if (uint64_t{offset} + shape.hidden > stride) throw std::invalid_argument("invalid manifold hyper-connection mean");
  requireStreams(streams, shape, rows);
  requireBytes(out, (uint64_t{rows - 1} * stride + offset + shape.hidden) * sizeof(uint16_t),
               "manifold hyper-connection mean");
  graph.add("mhc_stream_mean", {std::move(streams), std::move(out)}, MhcMeanParams{rows, shape.hidden, stride, offset},
            {rows, (shape.hidden + kThreads - 1) / kThreads, 1}, {kThreads, 1, 1});
}

// 功能：计算流形超连接混合所需暂存字节数（包含部分和与尾部 128 字节对齐的跨块归约原子计数器区）。
// 参数：shape 流形超连接形状；rows 最大行数。
// 返回值：总暂存字节数。
uint64_t ManifoldHyperConnection::mixScratchBytes(ManifoldHyperShape shape, uint32_t rows) noexcept {
  const uint64_t chunks = (uint64_t{shape.width()} + MHC_MIX_CHUNK - 1) / MHC_MIX_CHUNK;
  const uint64_t partialBytes = uint64_t{rows} * chunks * MHC_MIX_ROW_PARTIALS * sizeof(float);
  const uint64_t groups = (uint64_t{rows} + MHC_MIX_ROWS - 1) / MHC_MIX_ROWS;
  const uint64_t counterBytes = ((groups * sizeof(uint32_t) + 127) / 128) * 128;
  return partialBytes + counterBytes;
}

// 功能：计算流形超连接混合权重（默认单核融合 mhc_mix_fused，SPLASH_MHC_FUSED_MIX=0 时回退两阶段核）。
// 参数：graph 计算图；streams 流形状态；fn/scale/base 混合投影与参数；chunks 部分和及尾部计数暂存；mixes 输出；shape 形状；rows 行数。
// 返回值：无。
void ManifoldHyperConnection::addMix(metal::CommandGraph &graph, metal::MetalBuffer streams, metal::MetalBuffer fn,
                                     metal::MetalBuffer scale, metal::MetalBuffer base, metal::MetalBuffer chunks,
                                     metal::MetalBuffer mixes, ManifoldHyperShape shape, uint32_t rows) {
  requireShape(shape, rows);
  requireStreams(streams, shape, rows);
  requireBytes(fn, uint64_t{MHC_MIXES} * shape.width() * sizeof(float), "manifold hyper-connection projection");
  requireBytes(scale, 3 * sizeof(float), "manifold hyper-connection scale");
  requireBytes(base, MHC_MIXES * sizeof(float), "manifold hyper-connection base");
  requireBytes(chunks, mixScratchBytes(shape, rows), "manifold hyper-connection partial sums");
  requireMixes(mixes, rows);
  const uint32_t count = (shape.width() + MHC_MIX_CHUNK - 1) / MHC_MIX_CHUNK;
  const uint32_t groups = (rows + MHC_MIX_ROWS - 1) / MHC_MIX_ROWS;
  if (mixFusionEnabled()) {
    // 计数器固定置于 chunks 缓冲最末端，确保同一缓冲在不同 rows 间复用时绝不与前部脏部分和重叠。
    const auto counterOffset = static_cast<uint32_t>(chunks.sizeBytes() / sizeof(uint32_t) - groups);
    graph.add("mhc_mix_fused",
              {std::move(streams), std::move(fn), std::move(chunks), std::move(scale), std::move(base),
               std::move(mixes)},
              params(shape, rows, counterOffset), {groups, count, 1}, {kThreads, 1, 1});
    return;
  }
  graph.add("mhc_mix_partial", {std::move(streams), std::move(fn), chunks}, params(shape, rows), {groups, count, 1},
            {kThreads, 1, 1});
  graph.add("mhc_mix_finish", {std::move(chunks), std::move(scale), std::move(base), std::move(mixes)},
            params(shape, rows), {rows, 1, 1}, {32, 1, 1});
}

// 功能：计算流形超连接前混合与 RMSNorm；当 hidden 为 4 的倍数时启用 float4/bfloat4 向量核。
// 参数：graph 计算图；streams 流形状态；mixes 混合权重；norm 归一化权重；output 输出缓冲；shape 形状参数；rows 行数。
// 返回值：无。
void ManifoldHyperConnection::addPreNorm(metal::CommandGraph &graph, metal::MetalBuffer streams,
                                         metal::MetalBuffer mixes, metal::MetalBuffer norm,
                                         metal::MetalBuffer output, ManifoldHyperShape shape, uint32_t rows) {
  requireShape(shape, rows);
  requireStreams(streams, shape, rows);
  requireMixes(mixes, rows);
  requireBytes(norm, uint64_t{shape.hidden} * sizeof(float), "manifold hyper-connection norm");
  requireBytes(output, uint64_t{rows} * shape.hidden * sizeof(uint16_t), "manifold hyper-connection input");
  graph.add(shape.hidden % 4 == 0 ? "mhc_pre_norm_vec4" : "mhc_pre_norm",
            {std::move(streams), std::move(mixes), std::move(norm), std::move(output)}, params(shape, rows),
            {rows, 1, 1}, {kThreads, 1, 1});
}

// 功能：原地更新流形超连接子层后残差；hidden 为 4 的倍数时大批量（rows >= 128）启用单行 256 线程流式向量核，
//      小批量启用 128 线程列切分向量核（均逐比特等价标量核）。
// 参数：graph 计算图；streams 流形状态；branch 子层输出；mixes 混合权重；shape 形状参数；rows 行数。
// 返回值：无。
void ManifoldHyperConnection::addPost(metal::CommandGraph &graph, metal::MetalBuffer streams,
                                      metal::MetalBuffer branch, metal::MetalBuffer mixes, ManifoldHyperShape shape,
                                      uint32_t rows) {
  requireShape(shape, rows);
  requireStreams(streams, shape, rows);
  requireBytes(branch, uint64_t{rows} * shape.hidden * sizeof(uint16_t), "manifold hyper-connection output");
  requireMixes(mixes, rows);
  if (shape.hidden % 4 == 0) {
    if (rows >= kWideRows) {
      graph.add("mhc_post_vec4_row", {std::move(streams), std::move(branch), std::move(mixes)}, params(shape, rows),
                {rows, 1, 1}, {kThreads, 1, 1});
      return;
    }
    constexpr uint32_t kPostThreads = 128;
    const uint32_t hidden4 = shape.hidden / 4;
    graph.add("mhc_post_vec4", {std::move(streams), std::move(branch), std::move(mixes)}, params(shape, rows),
              {rows, (hidden4 + kPostThreads - 1) / kPostThreads, 1}, {kPostThreads, 1, 1});
    return;
  }
  graph.add("mhc_post", {std::move(streams), std::move(branch), std::move(mixes)}, params(shape, rows),
            {rows, (shape.hidden + kThreads - 1) / kThreads, 1}, {kThreads, 1, 1});
}

// 功能：子层后残差更新并接下一子层前混合 RMSNorm；hidden 为 4 的倍数时全行数（含解码与预填充）单核融合（每行只读一次四流），
//      否则依次派发 addPost 与 addPreNorm。两种路径逐比特一致。
// 参数：graph 计算图；streams 流形状态；branch 子层输出；mixes 混合权重；norm 下一子层归一化权重；
//      output 下一子层输入；shape 形状参数；rows 行数。
// 返回值：无。
void ManifoldHyperConnection::addPostPreNorm(metal::CommandGraph &graph, metal::MetalBuffer streams,
                                             metal::MetalBuffer branch, metal::MetalBuffer mixes,
                                             metal::MetalBuffer norm, metal::MetalBuffer output,
                                             ManifoldHyperShape shape, uint32_t rows) {
  if (shape.hidden % 4 != 0 || !postPreNormFusionEnabled()) {
    addPost(graph, streams, std::move(branch), mixes, shape, rows);
    addPreNorm(graph, std::move(streams), std::move(mixes), std::move(norm), std::move(output), shape, rows);
    return;
  }
  requireShape(shape, rows);
  requireStreams(streams, shape, rows);
  requireBytes(branch, uint64_t{rows} * shape.hidden * sizeof(uint16_t), "manifold hyper-connection output");
  requireMixes(mixes, rows);
  requireBytes(norm, uint64_t{shape.hidden} * sizeof(float), "manifold hyper-connection norm");
  requireBytes(output, uint64_t{rows} * shape.hidden * sizeof(uint16_t), "manifold hyper-connection input");
  graph.add("mhc_post_pre_norm_vec4_row",
            {std::move(streams), std::move(branch), std::move(mixes), std::move(norm), std::move(output)},
            params(shape, rows), {rows, 1, 1}, {kThreads, 1, 1});
}

// 功能：混合单核融合开关，默认开启；SPLASH_MHC_FUSED_MIX=0 关闭（用于对照与回退）。
// 参数：无。
// 返回值：启用单核混合返回 true，否则返回 false。
bool ManifoldHyperConnection::mixFusionEnabled() noexcept {
  const char *value = std::getenv("SPLASH_MHC_FUSED_MIX");
  return !value || (std::string_view(value) != "0" && std::string_view(value) != "off" &&
                    std::string_view(value) != "false" && std::string_view(value) != "OFF" &&
                    std::string_view(value) != "FALSE");
}

// 功能：残差后更新+前归一化融合开关，默认开启；SPLASH_MHC_POST_PRE_NORM=0 关闭（用于对照与回退）。
// 参数：无。
// 返回值：启用融合返回 true，否则返回 false。
bool ManifoldHyperConnection::postPreNormFusionEnabled() noexcept {
  const char *value = std::getenv("SPLASH_MHC_POST_PRE_NORM");
  return !value || (std::string_view(value) != "0" && std::string_view(value) != "off" &&
                    std::string_view(value) != "false" && std::string_view(value) != "OFF" &&
                    std::string_view(value) != "FALSE");
}

} // namespace splash::ops
