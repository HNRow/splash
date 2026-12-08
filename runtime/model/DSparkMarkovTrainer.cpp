#include "model/DSparkMarkovTrainer.hpp"

#include "StderrLine.hpp"
#include "metal/abi/QuantFormat.h"
#include "ops/Weights.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace splash::model {
namespace {

constexpr int kEvalModeBase = 0;
constexpr int kEvalModeActive = 1;
constexpr int kEvalModeCandidate = 2;
// 晋升/回退日志的最小间隔。
constexpr std::chrono::seconds kLogInterval{60};

// 功能：将 BF16 位模式无损展宽为 FP32。
// 参数：bits 16 位 BF16 编码。
// 返回值：对应的 FP32 浮点数。
inline float widenBf16(uint16_t bits) noexcept {
  return std::bit_cast<float>(static_cast<uint32_t>(bits) << 16);
}

// 功能：将 FP32 按最近偶数舍入（RNE）转换为 BF16 位模式。
// 参数：value 待舍入的 FP32 浮点数。
// 返回值：16 位 BF16 编码。
inline uint16_t roundBf16(float value) noexcept {
  uint32_t bits = std::bit_cast<uint32_t>(value);
  if ((bits & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
  bits += 0x7FFFu + ((bits >> 16) & 1u);
  return static_cast<uint16_t>(bits >> 16);
}

// 功能：将 IEEE-754 FP16 位模式转换为 FP32。
// 参数：bits 16 位 FP16 编码。
// 返回值：对应的 FP32 浮点数。
inline float widenF16(uint16_t bits) noexcept {
  const uint32_t sign = static_cast<uint32_t>(bits & 0x8000u) << 16;
  const uint32_t exp = (bits >> 10) & 0x1Fu;
  const uint32_t mant = bits & 0x03FFu;
  if (exp == 0) {
    if (mant == 0) return std::bit_cast<float>(sign);
    const float mag = std::ldexp(static_cast<float>(mant), -24);
    return (bits & 0x8000u) ? -mag : mag;
  }
  if (exp == 31) {
    return std::bit_cast<float>(sign | 0x7F800000u | (mant << 13));
  }
  return std::bit_cast<float>(sign | ((exp + 112u) << 23) | (mant << 13));
}

// 功能：将 OCP E4M3 字节解码为 FP32。
// 参数：bits 8 位 E4M3 编码。
// 返回值：对应的 FP32 浮点数。
inline float widenE4m3(uint8_t bits) noexcept {
  const int exp = (bits >> 3) & 0x0F;
  const int mant = bits & 0x07;
  if (exp == 15 && mant == 7) return 0.0f;
  const float mag = exp ? std::ldexp(static_cast<float>(8 + mant), exp - 10) : std::ldexp(static_cast<float>(mant), -9);
  return (bits & 0x80u) ? -mag : mag;
}

// 功能：按指定格式解码整张权重表 [rows][cols] 为 BF16 行主序数组。
// 参数：src 源字节指针；formatId 存储格式；rows 行数；cols 列数；dst 目标 BF16 数组（长度 rows * cols）。
// 返回值：无。
void decodeTableToBf16(const uint8_t *src, uint32_t formatId, uint32_t rows, uint32_t cols, uint16_t *dst) {
  const uint64_t total = uint64_t{rows} * cols;
  if (formatId == GGUF_FMT_BF16) {
    std::memcpy(dst, src, total * sizeof(uint16_t));
    return;
  }
  if (formatId == GGUF_FMT_F16) {
    for (uint64_t i = 0; i < total; ++i) {
      uint16_t h = 0;
      std::memcpy(&h, src + 2 * i, 2);
      dst[i] = roundBf16(widenF16(h));
    }
    return;
  }
  if (formatId == ops::QuantizedSegment::kFloat32) {
    for (uint64_t i = 0; i < total; ++i) {
      float f = 0.0f;
      std::memcpy(&f, src + 4 * i, 4);
      dst[i] = roundBf16(f);
    }
    return;
  }
  if (formatId == GGUF_FMT_Q80) {
    const uint64_t blocks = total / 32;
    for (uint64_t b = 0; b < blocks; ++b) {
      const uint8_t *blk = src + b * 34;
      uint16_t dBits = 0;
      std::memcpy(&dBits, blk, 2);
      const float d = widenF16(dBits);
      const auto *qs = reinterpret_cast<const int8_t *>(blk + 2);
      uint16_t *out = dst + b * 32;
      for (uint32_t j = 0; j < 32; ++j) out[j] = roundBf16(d * static_cast<float>(qs[j]));
    }
    return;
  }
  if (formatId == GGUF_FMT_MXFP8) {
    const uint64_t blocks = total / 32;
    for (uint64_t b = 0; b < blocks; ++b) {
      const uint8_t *blk = src + b * 33;
      const float scale = std::ldexp(1.0f, static_cast<int>(blk[0]) - 127);
      uint16_t *out = dst + b * 32;
      for (uint32_t j = 0; j < 32; ++j) out[j] = roundBf16(scale * widenE4m3(blk[1 + j]));
    }
    return;
  }
  if (formatId == GGUF_FMT_MXFP4) {
    static constexpr float kE2m1[8] = {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f};
    const uint64_t blocks = total / 32;
    for (uint64_t b = 0; b < blocks; ++b) {
      const uint8_t *blk = src + b * 17;
      const uint8_t e = blk[0];
      const uint32_t halfScaleBits = e < 2 ? (0x00200000u << e) : (static_cast<uint32_t>(e - 1) << 23);
      const float halfScale = std::bit_cast<float>(halfScaleBits);
      uint16_t *out = dst + b * 32;
      for (uint32_t l = 0; l < 16; ++l) {
        const uint8_t byte = blk[1 + l];
        const uint8_t lo = byte & 0x0Fu, hi = byte >> 4;
        const float vLo = ((lo & 8u) ? -halfScale : halfScale) * kE2m1[lo & 7u];
        const float vHi = ((hi & 8u) ? -halfScale : halfScale) * kE2m1[hi & 7u];
        out[l] = roundBf16(vLo);
        out[16 + l] = roundBf16(vHi);
      }
    }
    return;
  }
  throw std::invalid_argument("unsupported Markov weight format for online trainer");
}

// 功能：计算两行 BF16 向量的精确 FP32 点积（与 GPU gguf_float_bf16_f32 运算精度一致）。
// 参数：a 第一行 BF16 指针；b 第二行 BF16 指针；rank 向量长度。
// 返回值：FP32 点积结果。
inline float dotBf16Rows(const uint16_t *a, const uint16_t *b, uint32_t rank) noexcept {
  float sum = 0.0f;
  for (uint32_t d = 0; d < rank; ++d) sum += widenBf16(a[d]) * widenBf16(b[d]);
  return sum;
}

} // namespace

bool DSparkMarkovTrainer::enabledFromEnv() noexcept {
  const char *env = std::getenv("SPLASH_DS41_ONLINE_MARKOV");
  // 默认关闭：M5 实测无稳定收益，且共享的学习状态让各请求互相影响接受率（多租户下的计时侧信道）。
  if (!env) return false;
  const std::string_view value(env);
  return value == "1" || value == "on" || value == "true" || value == "ON" || value == "TRUE";
}

bool DSparkMarkovTrainer::supportsFormat(uint32_t formatId, uint32_t rank) noexcept {
  if (!rank || rank > kMaxRank) return false;
  if (formatId == GGUF_FMT_BF16 || formatId == GGUF_FMT_F16 || formatId == ops::QuantizedSegment::kFloat32) return true;
  if (formatId == GGUF_FMT_Q80 || formatId == GGUF_FMT_MXFP8 || formatId == GGUF_FMT_MXFP4) return rank % 32 == 0;
  return false;
}

DSparkMarkovTrainer::DSparkMarkovTrainer(const uint8_t *baseW1Bytes, uint32_t baseW1Format,
                                         const uint8_t *baseW2Bytes, uint32_t baseW2Format,
                                         std::array<uint16_t *, 2> slotW1, std::array<uint16_t *, 2> slotW2,
                                         uint32_t vocabulary, uint32_t rank, uint32_t blockSize,
                                         DSparkMarkovTrainerConfig config)
    : vocabulary_(vocabulary), rank_(rank), blockSize_(blockSize), config_(config), slotW1_(slotW1), slotW2_(slotW2) {
  if (!vocabulary || !supportsFormat(baseW1Format, rank) || !supportsFormat(baseW2Format, rank) || !slotW1[0] ||
      !slotW1[1] || !slotW2[0] || !slotW2[1] || !baseW1Bytes || !baseW2Bytes) {
    throw std::invalid_argument("invalid DSparkMarkovTrainer initialization arguments");
  }
  const uint64_t totalElems = uint64_t{vocabulary} * rank;
  const uint64_t totalBytes = totalElems * sizeof(uint16_t);
  // 底表一律自持副本（BF16 也拷贝）：权重镜像内存可被释放/恢复，后台线程不能别名读取。
  ownedBaseW1_.resize(totalElems);
  decodeTableToBf16(baseW1Bytes, baseW1Format, vocabulary, rank, ownedBaseW1_.data());
  baseW1_ = ownedBaseW1_.data();
  ownedBaseW2_.resize(totalElems);
  decodeTableToBf16(baseW2Bytes, baseW2Format, vocabulary, rank, ownedBaseW2_.data());
  baseW2_ = ownedBaseW2_.data();
  for (int s = 0; s < 2; ++s) {
    std::memcpy(slotW1_[s], baseW1_, totalBytes);
    std::memcpy(slotW2_[s], baseW2_, totalBytes);
    dirtyBitsW1_[s].assign(vocabulary, 0);
    dirtyBitsW2_[s].assign(vocabulary, 0);
  }
  evalRing_.assign(std::max<uint32_t>(config_.evalWindow, 1u), {});
  if (config_.backgroundWorker) {
    worker_ = std::thread([this] { workerLoop(); });
  }
}

DSparkMarkovTrainer::~DSparkMarkovTrainer() {
  if (worker_.joinable()) {
    {
      std::lock_guard<std::mutex> lock(wakeMutex_);
      stop_ = true;
    }
    wakeCv_.notify_one();
    worker_.join();
  }
  if (processedSamples_.load(std::memory_order_relaxed)) logState("final", 0, 0, 0);
}

// 功能：打印在线学习累计状态（事件、样本数、更新步数、晋升/回退次数、槽位、活跃行数及当前窗口三路接受数）。
// 参数：event 事件名；sumBase/sumActive/sumCandidate 当前评估窗口内基线/在线槽/候选的累计接受数。
// 返回值：无。
void DSparkMarkovTrainer::logState(const char *event, int32_t sumBase, int32_t sumActive,
                                   int32_t sumCandidate) const noexcept {
  const DSparkMarkovTrainerStats s = stats();
  logLine("DSpark online Markov ", event, ": samples ", s.processedSamples, ", steps ", s.gradientSteps,
          ", promotions ", s.promotions, ", rollbacks ", s.rollbacks, ", staged slot ", s.stagedSlot, ", rows ",
          poolW1_.size(), "/", poolW2_.size(),
          sumBase || sumActive || sumCandidate
              ? ", window accepted base/active/candidate " + std::to_string(sumBase) + "/" + std::to_string(sumActive) +
                    "/" + std::to_string(sumCandidate)
              : std::string());
}

bool DSparkMarkovTrainer::enqueueFromUnifiedMemory(uint32_t anchorToken, std::span<const uint32_t> targetTokens,
                                                   const float *rowLogits, uint64_t rowLogitsStride,
                                                   const DSparkCandidate *stepCandidates) noexcept {
  if (!rowLogits || !stepCandidates || targetTokens.empty() || anchorToken >= vocabulary_) return false;
  const uint32_t steps =
      std::min<uint32_t>({blockSize_, SPLASH_DRAFT_PROPOSAL_TOKENS, static_cast<uint32_t>(targetTokens.size())});
  if (!steps) return false;

  DSparkMarkovSample sample;
  sample.anchorToken = anchorToken;
  sample.stepCount = steps;
  for (uint32_t k = 0; k < steps; ++k) {
    const uint32_t y = targetTokens[k];
    if (y >= vocabulary_) return false;
    const float *logitsRow = rowLogits + uint64_t{k} * rowLogitsStride;
    const float yBaseLogit = logitsRow[y];
    if (!std::isfinite(yBaseLogit)) return false;
    DSparkMarkovStepSample &dst = sample.steps[k];
    dst.trueToken = y;
    dst.candidates[0] = {y, yBaseLogit};
    uint32_t count = 1;
    const DSparkCandidate *src = stepCandidates + uint64_t{k} * DSPARK_TOP_CANDIDATES;
    for (uint32_t c = 0; c < DSPARK_TOP_CANDIDATES; ++c) {
      const uint32_t tok = src[c].token;
      const float base = src[c].base_logit;
      if (tok >= vocabulary_ || !std::isfinite(base)) continue;
      bool seen = false;
      for (uint32_t j = 0; j < count; ++j) {
        if (dst.candidates[j].token == tok) {
          seen = true;
          break;
        }
      }
      if (!seen) dst.candidates[count++] = {tok, base};
    }
    dst.candidateCount = count;
  }
  return enqueueSample(sample);
}

bool DSparkMarkovTrainer::enqueueSample(const DSparkMarkovSample &sample) noexcept {
  if (!sample.stepCount || sample.anchorToken >= vocabulary_) return false;
  const size_t tail = tail_.load(std::memory_order_relaxed);
  const size_t next = (tail + 1) % kQueueCapacity;
  if (next == head_.load(std::memory_order_acquire)) return false;
  queue_[tail] = sample;
  tail_.store(next, std::memory_order_release);
  if (config_.backgroundWorker) wakeCv_.notify_one();
  return true;
}

// 功能：后台单线程循环消费 SPSC 队列中的在线验证样本。
// 参数：无。
// 返回值：无。
void DSparkMarkovTrainer::workerLoop() {
  for (;;) {
    size_t head = head_.load(std::memory_order_relaxed);
    const size_t tail = tail_.load(std::memory_order_acquire);
    if (head == tail) {
      std::unique_lock<std::mutex> lock(wakeMutex_);
      wakeCv_.wait(lock, [this] {
        return stop_ || head_.load(std::memory_order_relaxed) != tail_.load(std::memory_order_acquire);
      });
      if (stop_ && head_.load(std::memory_order_relaxed) == tail_.load(std::memory_order_acquire)) return;
      continue;
    }
    while (head != tail_.load(std::memory_order_acquire)) {
      DSparkMarkovSample sample = queue_[head];
      head = (head + 1) % kQueueCapacity;
      head_.store(head, std::memory_order_release);
      processSample(sample);
    }
  }
}

float DSparkMarkovTrainer::dotBase(uint32_t prevToken, uint32_t nextToken) const noexcept {
  return dotBf16Rows(baseW1_ + uint64_t{prevToken} * rank_, baseW2_ + uint64_t{nextToken} * rank_, rank_);
}

float DSparkMarkovTrainer::dotSlot(int slot, uint32_t prevToken, uint32_t nextToken) const noexcept {
  if (slot < 0 || slot > 1) return dotBase(prevToken, nextToken);
  return dotBf16Rows(slotW1_[slot] + uint64_t{prevToken} * rank_, slotW2_[slot] + uint64_t{nextToken} * rank_, rank_);
}

float DSparkMarkovTrainer::dotCandidate(uint32_t prevToken, uint32_t nextToken) const noexcept {
  const auto it1 = poolW1_.find(prevToken);
  const auto it2 = poolW2_.find(nextToken);
  if (it1 == poolW1_.end() && it2 == poolW2_.end()) return dotBase(prevToken, nextToken);
  const uint16_t *b1 = baseW1_ + uint64_t{prevToken} * rank_;
  const uint16_t *b2 = baseW2_ + uint64_t{nextToken} * rank_;
  float sum = 0.0f;
  if (it1 != poolW1_.end() && it2 != poolW2_.end()) {
    const float *w1 = it1->second.w.data();
    const float *w2 = it2->second.w.data();
    // 按写回 GPU 后的真实 BF16 量化值评估点积，杜绝先序评估与实际推理间的舍入偏差。
    for (uint32_t d = 0; d < rank_; ++d) sum += widenBf16(roundBf16(w1[d])) * widenBf16(roundBf16(w2[d]));
  } else if (it1 != poolW1_.end()) {
    const float *w1 = it1->second.w.data();
    for (uint32_t d = 0; d < rank_; ++d) sum += widenBf16(roundBf16(w1[d])) * widenBf16(b2[d]);
  } else {
    const float *w2 = it2->second.w.data();
    for (uint32_t d = 0; d < rank_; ++d) sum += widenBf16(b1[d]) * widenBf16(roundBf16(w2[d]));
  }
  return sum;
}

int32_t DSparkMarkovTrainer::simulateAccepted(const DSparkMarkovSample &sample, int mode, int activeSlot) const noexcept {
  uint32_t prev = sample.anchorToken;
  int32_t accepted = 0;
  for (uint32_t k = 0; k < sample.stepCount; ++k) {
    const DSparkMarkovStepSample &step = sample.steps[k];
    if (!step.candidateCount) break;
    float bestScore = -std::numeric_limits<float>::infinity();
    uint32_t bestToken = UINT32_MAX;
    for (uint32_t c = 0; c < step.candidateCount; ++c) {
      const uint32_t tok = step.candidates[c].token;
      const float bias = mode == kEvalModeCandidate ? dotCandidate(prev, tok)
                         : mode == kEvalModeActive  ? dotSlot(activeSlot, prev, tok)
                                                    : dotBase(prev, tok);
      const float score = step.candidates[c].base_logit + bias;
      if (score > bestScore || (score == bestScore && tok < bestToken)) {
        bestScore = score;
        bestToken = tok;
      }
    }
    if (bestToken != step.trueToken) break;
    ++accepted;
    prev = step.trueToken;
  }
  return accepted;
}

void DSparkMarkovTrainer::markDirty(std::array<std::vector<uint8_t>, 2> &dirtyBits,
                                    std::array<std::vector<uint32_t>, 2> &dirtyList, uint32_t token) {
  for (int s = 0; s < 2; ++s) {
    if (!dirtyBits[s][token]) {
      dirtyBits[s][token] = 1;
      dirtyList[s].push_back(token);
    }
  }
}

DSparkMarkovTrainer::ActiveRow &DSparkMarkovTrainer::touchRow(
    std::unordered_map<uint32_t, ActiveRow> &pool, const uint16_t *baseTable,
    std::array<std::vector<uint8_t>, 2> &dirtyBits, std::array<std::vector<uint32_t>, 2> &dirtyList, uint32_t token) {
  auto it = pool.find(token);
  if (it != pool.end()) {
    it->second.lastTouch = ++touchClock_;
    return it->second;
  }
  if (pool.size() >= config_.maxActiveRows && !pool.empty()) {
    auto oldest = pool.begin();
    for (auto cur = pool.begin(); cur != pool.end(); ++cur) {
      if (cur->second.lastTouch < oldest->second.lastTouch) oldest = cur;
    }
    const uint32_t evictedToken = oldest->first;
    pool.erase(oldest);
    markDirty(dirtyBits, dirtyList, evictedToken);
  }
  ActiveRow row;
  row.lastTouch = ++touchClock_;
  row.w.resize(rank_);
  row.m.assign(rank_, 0.0f);
  row.v.assign(rank_, 0.0f);
  const uint16_t *base = baseTable + uint64_t{token} * rank_;
  float sq = 0.0f;
  for (uint32_t d = 0; d < rank_; ++d) {
    const float val = widenBf16(base[d]);
    row.w[d] = val;
    sq += val * val;
  }
  row.baseNorm = std::sqrt(sq);
  return pool.emplace(token, std::move(row)).first->second;
}

void DSparkMarkovTrainer::applyAdamW(ActiveRow &row, const float *grad, const uint16_t *baseRow) noexcept {
  ++row.step;
  const float bc1 = 1.0f - std::pow(config_.beta1, static_cast<float>(row.step));
  const float bc2 = 1.0f - std::pow(config_.beta2, static_cast<float>(row.step));
  const float lr = config_.learningRate;
  const float b1 = config_.beta1, b2 = config_.beta2, eps = config_.epsilon, decay = config_.anchorDecay;
  float diffSq = 0.0f;
  for (uint32_t d = 0; d < rank_; ++d) {
    const float g = grad[d];
    const float m = b1 * row.m[d] + (1.0f - b1) * g;
    const float v = b2 * row.v[d] + (1.0f - b2) * g * g;
    row.m[d] = m;
    row.v[d] = v;
    const float mHat = m / bc1;
    const float vHat = v / bc2;
    const float w0 = widenBf16(baseRow[d]);
    const float wNew = row.w[d] - lr * (mHat / (std::sqrt(vHat) + eps) + decay * (row.w[d] - w0));
    row.w[d] = wNew;
    const float delta = wNew - w0;
    diffSq += delta * delta;
  }
  const float maxRadius = std::max(config_.trustRatio * row.baseNorm, config_.trustFloor);
  if (diffSq > maxRadius * maxRadius) {
    const float scale = maxRadius / std::sqrt(diffSq);
    for (uint32_t d = 0; d < rank_; ++d) {
      const float w0 = widenBf16(baseRow[d]);
      row.w[d] = w0 + (row.w[d] - w0) * scale;
    }
  }
}

void DSparkMarkovTrainer::syncDirtyToSlot(int writeSlot) noexcept {
  for (const uint32_t tok : dirtyListW1_[writeSlot]) {
    dirtyBitsW1_[writeSlot][tok] = 0;
    uint16_t *dst = slotW1_[writeSlot] + uint64_t{tok} * rank_;
    const auto it = poolW1_.find(tok);
    if (it == poolW1_.end()) {
      std::memcpy(dst, baseW1_ + uint64_t{tok} * rank_, rank_ * sizeof(uint16_t));
    } else {
      for (uint32_t d = 0; d < rank_; ++d) dst[d] = roundBf16(it->second.w[d]);
    }
  }
  dirtyListW1_[writeSlot].clear();

  for (const uint32_t tok : dirtyListW2_[writeSlot]) {
    dirtyBitsW2_[writeSlot][tok] = 0;
    uint16_t *dst = slotW2_[writeSlot] + uint64_t{tok} * rank_;
    const auto it = poolW2_.find(tok);
    if (it == poolW2_.end()) {
      std::memcpy(dst, baseW2_ + uint64_t{tok} * rank_, rank_ * sizeof(uint16_t));
    } else {
      for (uint32_t d = 0; d < rank_; ++d) dst[d] = roundBf16(it->second.w[d]);
    }
  }
  dirtyListW2_[writeSlot].clear();
}

void DSparkMarkovTrainer::decayCandidateTowardBase() noexcept {
  for (auto &[tok, row] : poolW1_) {
    const uint16_t *base = baseW1_ + uint64_t{tok} * rank_;
    for (uint32_t d = 0; d < rank_; ++d) {
      const float w0 = widenBf16(base[d]);
      row.w[d] = 0.5f * (row.w[d] + w0);
      row.m[d] *= 0.5f;
    }
    markDirty(dirtyBitsW1_, dirtyListW1_, tok);
  }
  for (auto &[tok, row] : poolW2_) {
    const uint16_t *base = baseW2_ + uint64_t{tok} * rank_;
    for (uint32_t d = 0; d < rank_; ++d) {
      const float w0 = widenBf16(base[d]);
      row.w[d] = 0.5f * (row.w[d] + w0);
      row.m[d] *= 0.5f;
    }
    markDirty(dirtyBitsW2_, dirtyListW2_, tok);
  }
}

void DSparkMarkovTrainer::processSample(const DSparkMarkovSample &sample) {
  if (!sample.stepCount || sample.anchorToken >= vocabulary_) return;

  // 1) 先序评估（Pre-quential Evaluation）：在对该样本做梯度更新前，统计基线、当前在线槽及候选槽的因果接受数。
  const int curStaged = stagedSlot_.load(std::memory_order_acquire);
  const int curActive = activeSlot_.load(std::memory_order_acquire);
  const int evalSlot = curActive >= 0 ? curActive : curStaged;
  const int32_t accBase = simulateAccepted(sample, kEvalModeBase, -1);
  const int32_t accActive = evalSlot < 0 ? accBase : simulateAccepted(sample, kEvalModeActive, evalSlot);
  const int32_t accCand = simulateAccepted(sample, kEvalModeCandidate, -1);

  const auto winSize = static_cast<uint32_t>(evalRing_.size());
  evalRing_[evalCursor_] = {accBase, accActive, accCand};
  evalCursor_ = (evalCursor_ + 1) % winSize;
  evalCount_ = std::min(evalCount_ + 1, winSize);
  ++samplesSinceTransition_;

  // 2) 评估滑动窗口晋升与自动回退门控。
  if (evalCount_ >= config_.minPromoteSamples && samplesSinceTransition_ >= config_.minPromoteSamples) {
    int32_t sumBase = 0, sumActive = 0, sumCand = 0;
    const uint32_t span = std::min(evalCount_, winSize);
    for (uint32_t i = 0; i < span; ++i) {
      const uint32_t idx = (evalCursor_ + winSize - 1 - i) % winSize;
      sumBase += evalRing_[idx].baseAccepted;
      sumActive += evalRing_[idx].activeAccepted;
      sumCand += evalRing_[idx].candidateAccepted;
    }
    const char *event = nullptr;
    if (curStaged >= 0 && sumActive + config_.rollbackDeficit <= sumBase) {
      stagedSlot_.store(-1, std::memory_order_release);
      rollbacks_.fetch_add(1, std::memory_order_relaxed);
      samplesSinceTransition_ = 0;
      event = "rollback";
      if (sumCand + config_.rollbackDeficit <= sumBase) decayCandidateTowardBase();
    } else if (sumCand >= std::max(sumBase, sumActive) + config_.promoteAdvantage) {
      const int liveActive = activeSlot_.load(std::memory_order_acquire);
      const int liveStaged = stagedSlot_.load(std::memory_order_acquire);
      // 仅当主线程已消费上一次发布的 stagedSlot（或两者均为 -1）时才写另一空闲乒乓槽，保证与在途 GPU 零竞争。
      if (liveActive == liveStaged || liveActive < 0) {
        const int busy = std::max(liveActive, liveStaged);
        const int writeSlot = busy == 0 ? 1 : 0;
        syncDirtyToSlot(writeSlot);
        std::atomic_thread_fence(std::memory_order_release);
        stagedSlot_.store(writeSlot, std::memory_order_release);
        promotions_.fetch_add(1, std::memory_order_relaxed);
        samplesSinceTransition_ = 0;
        event = "promotion";
      }
    }
    const auto now = std::chrono::steady_clock::now();
    if (event && (!lastLog_ || now - *lastLog_ >= kLogInterval)) {
      lastLog_ = now;
      logState(event, sumBase, sumActive, sumCand);
    }
  }

  // 3) 因果前缀教师强制稀疏间隔交叉熵（Margin-Gated Candidate Softmax）+ 锚定 AdamW 更新。
  std::array<float, DSPARK_TOP_CANDIDATES + 1> scores{};
  std::array<float, DSPARK_TOP_CANDIDATES + 1> probs{};
  std::array<float, kMaxRank> w1Snap{};
  std::array<float, kMaxRank> gradW1{};
  std::array<float, kMaxRank> gradW2{};

  uint32_t prev = sample.anchorToken;
  for (uint32_t k = 0; k < sample.stepCount; ++k) {
    const DSparkMarkovStepSample &step = sample.steps[k];
    if (step.candidateCount < 2 || prev >= vocabulary_) {
      prev = step.trueToken;
      continue;
    }
    ActiveRow &rowU = touchRow(poolW1_, baseW1_, dirtyBitsW1_, dirtyListW1_, prev);
    std::memcpy(w1Snap.data(), rowU.w.data(), rank_ * sizeof(float));

    float maxComp = -std::numeric_limits<float>::infinity();
    float maxAll = -std::numeric_limits<float>::infinity();
    for (uint32_t c = 0; c < step.candidateCount; ++c) {
      const uint32_t tok = step.candidates[c].token;
      float dot = 0.0f;
      if (const auto it2 = poolW2_.find(tok); it2 != poolW2_.end()) {
        for (uint32_t d = 0; d < rank_; ++d) dot += w1Snap[d] * it2->second.w[d];
      } else {
        const uint16_t *b2 = baseW2_ + uint64_t{tok} * rank_;
        for (uint32_t d = 0; d < rank_; ++d) dot += w1Snap[d] * widenBf16(b2[d]);
      }
      const float s = step.candidates[c].base_logit + dot;
      scores[c] = s;
      maxAll = std::max(maxAll, s);
      if (c > 0) maxComp = std::max(maxComp, s);
    }
    if (scores[0] - maxComp >= config_.margin) {
      prev = step.trueToken;
      continue;
    }

    float denom = 0.0f;
    for (uint32_t c = 0; c < step.candidateCount; ++c) {
      probs[c] = std::exp(scores[c] - maxAll);
      denom += probs[c];
    }
    const float invDenom = 1.0f / denom;
    std::fill_n(gradW1.data(), rank_, 0.0f);

    for (uint32_t c = 0; c < step.candidateCount; ++c) {
      const float p = probs[c] * invDenom;
      const float delta = c == 0 ? (p - 1.0f) : p;
      if (std::fabs(delta) < 1.0e-3f) continue;
      const uint32_t tok = step.candidates[c].token;
      ActiveRow &rowV = touchRow(poolW2_, baseW2_, dirtyBitsW2_, dirtyListW2_, tok);
      // 先用更新前的 w_{2,v} 累加 g_{1,u}，再用更新前的 w1Snap 更新 w_{2,v}。
      for (uint32_t d = 0; d < rank_; ++d) {
        gradW1[d] += delta * rowV.w[d];
        gradW2[d] = delta * w1Snap[d];
      }
      applyAdamW(rowV, gradW2.data(), baseW2_ + uint64_t{tok} * rank_);
      markDirty(dirtyBitsW2_, dirtyListW2_, tok);
    }
    applyAdamW(rowU, gradW1.data(), baseW1_ + uint64_t{prev} * rank_);
    markDirty(dirtyBitsW1_, dirtyListW1_, prev);
    gradientSteps_.fetch_add(1, std::memory_order_relaxed);
    prev = step.trueToken;
  }

  processedSamples_.fetch_add(1, std::memory_order_relaxed);
}

DSparkMarkovTrainerStats DSparkMarkovTrainer::stats() const noexcept {
  return {
      .processedSamples = processedSamples_.load(std::memory_order_relaxed),
      .gradientSteps = gradientSteps_.load(std::memory_order_relaxed),
      .promotions = promotions_.load(std::memory_order_relaxed),
      .rollbacks = rollbacks_.load(std::memory_order_relaxed),
      .activeSlot = activeSlot_.load(std::memory_order_relaxed),
      .stagedSlot = stagedSlot_.load(std::memory_order_relaxed),
  };
}

} // namespace splash::model
