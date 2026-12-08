#include "ops/DSparkMarkov.hpp"

namespace splash::ops {

// 功能：派发 DSpark 马尔可夫链单步提案、置信度打分及可选的零额外访存 Top-64 候选提取。
// 参数：graph 计算图；buffers 步内缓冲（topCandidates 非空且 record_candidates 非 0 时写出候选）；params 步参数。
// 返回值：无。
void DSparkMarkov::addStep(metal::CommandGraph &graph, const DSparkStepBuffers &buffers,
                           const DSparkStepParams &params) {
  DSparkStepParams stepParams = params;
  if (!buffers.topCandidates) stepParams.record_candidates = 0;
  metal::MetalBuffer cand = buffers.topCandidates ? buffers.topCandidates : buffers.proposedTokens;
  // A threadgroup per lane.
  graph.add("dspark_markov_step",
            {buffers.logits, buffers.bias, buffers.streams, buffers.mixes, buffers.markov, buffers.confidenceHead,
             buffers.proposedTokens, buffers.confidence, buffers.previous, std::move(cand)},
            stepParams, {stepParams.lanes, 1, 1}, {DSPARK_STEP_THREADS, 1, 1});
}

void DSparkMarkov::addTrees(metal::CommandGraph &graph, const DSparkTreeBuffers &buffers,
                            const DSparkTreeParams &params) {
  graph.add("dspark_tree",
            {buffers.proposedTokens, buffers.confidence, buffers.chainTokens, buffers.chainRates, buffers.treeTokens,
             buffers.trees,
             buffers.treeScores, buffers.treeSizes, buffers.treeDraws, buffers.treeCaps},
            params, {1, 1, 1}, {32, 1, 1});
}

} // namespace splash::ops
