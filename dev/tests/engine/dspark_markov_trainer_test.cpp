// DSpark 草稿马尔可夫头在线训练器（model::DSparkMarkovTrainer）的 CPU 单测：
// 各存储格式（BF16/F16/F32/Q8_0/MXFP8/MXFP4）解码进两个乒乓槽后与手算参考逐位一致；
// 同步模式下学习固定转移，满最少样本数前不晋升，晋升后只有被训练行偏离预训练值、
// 偏移不超信赖域，另一槽保持预训练值；转移反转后在线槽回退至预训练权重（Slot -1）；
// 非法样本与满队列被拒；后台线程消费队列并在析构时退出。
#include "TestChecks.hpp"
#include "metal/abi/QuantFormat.h"
#include "model/DSparkMarkovTrainer.hpp"
#include "ops/Weights.hpp"

#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using splash::model::DSparkMarkovSample;
using splash::model::DSparkMarkovTrainer;
using splash::model::DSparkMarkovTrainerConfig;
using splash::test::rejects;
using splash::test::require;

namespace {

constexpr uint32_t kRank = 32;

// 功能：FP32 按最近偶数舍入为 BF16 位模式（测试侧独立参考）。
// 参数：value 输入浮点数。
// 返回值：BF16 编码。
uint16_t bf16(float value) {
  const uint32_t bits = std::bit_cast<uint32_t>(value);
  return static_cast<uint16_t>((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
}

float f32(uint16_t bits) { return std::bit_cast<float>(static_cast<uint32_t>(bits) << 16); }

// 测试自持的两组乒乓槽内存。
struct Slots final {
  std::array<std::vector<uint16_t>, 2> w1, w2;
  Slots(uint32_t vocabulary) {
    for (auto *table : {&w1, &w2})
      for (auto &slot : *table) slot.assign(size_t(vocabulary) * kRank, 0xFFFFu);
  }
  std::array<uint16_t *, 2> p1() { return {w1[0].data(), w1[1].data()}; }
  std::array<uint16_t *, 2> p2() { return {w2[0].data(), w2[1].data()}; }
};

DSparkMarkovTrainerConfig syncConfig() {
  DSparkMarkovTrainerConfig config;
  config.backgroundWorker = false;
  config.evalWindow = 12;
  config.minPromoteSamples = 12;
  return config;
}

// 功能：以同一编码表作 W1/W2 构造训练器，校验两槽两表都等于期望 BF16。
// 参数：name 格式名；formatId 格式；bytes 编码字节；expected 期望 BF16（行主序 rows × kRank）。
// 返回值：无。
void checkDecode(const char *name, uint32_t formatId, const std::vector<uint8_t> &bytes,
                 const std::vector<uint16_t> &expected) {
  const auto rows = static_cast<uint32_t>(expected.size() / kRank);
  Slots slots(rows);
  DSparkMarkovTrainer trainer(bytes.data(), formatId, bytes.data(), formatId, slots.p1(), slots.p2(), rows, kRank, 5,
                              syncConfig());
  for (int s = 0; s < 2; ++s) {
    require(slots.w1[s] == expected, std::string(name) + ": W1 槽 " + std::to_string(s) + " 解码与参考不一致");
    require(slots.w2[s] == expected, std::string(name) + ": W2 槽 " + std::to_string(s) + " 解码与参考不一致");
  }
}

void formatDecodeTest() {
  constexpr uint32_t rows = 4;
  std::vector<uint16_t> want(size_t(rows) * kRank);

  // BF16：原样别名。
  std::vector<uint8_t> bytes(want.size() * 2);
  for (size_t i = 0; i < want.size(); ++i) want[i] = bf16(float(i) * 0.03125f - 1.0f);
  std::memcpy(bytes.data(), want.data(), bytes.size());
  checkDecode("BF16", GGUF_FMT_BF16, bytes, want);

  // F16：规格化、负数、次正规、最大有限值、负零与需舍入值。
  constexpr std::array<std::pair<uint16_t, float>, 6> halves{
      {{0x3C00, 1.0f}, {0xC000, -2.0f}, {0x0001, 0x1p-24f}, {0x7BFF, 65504.0f}, {0x8000, -0.0f},
       {0x3555, 1365.0f / 4096.0f}}};
  for (size_t i = 0; i < want.size(); ++i) {
    const auto &[code, value] = halves[i % halves.size()];
    std::memcpy(bytes.data() + 2 * i, &code, 2);
    want[i] = bf16(value);
  }
  checkDecode("F16", GGUF_FMT_F16, bytes, want);

  // F32：含两个正好落在 BF16 中点的值，验证向偶数舍入。
  bytes.assign(want.size() * 4, 0);
  for (size_t i = 0; i < want.size(); ++i) {
    float value = 1.0f + float(i) * 1.0e-3f;
    if (i == 3) value = std::bit_cast<float>(0x3F808000u);
    if (i == 4) value = std::bit_cast<float>(0x3F818000u);
    std::memcpy(bytes.data() + 4 * i, &value, 4);
    want[i] = bf16(value);
  }
  want[3] = 0x3F80, want[4] = 0x3F82;
  checkDecode("F32", splash::ops::QuantizedSegment::kFloat32, bytes, want);

  // Q8_0：每行一块，f16 缩放 0.5，整数 j - 16 + r。
  bytes.assign(size_t(rows) * 34, 0);
  for (uint32_t r = 0; r < rows; ++r) {
    const uint16_t half = 0x3800;
    std::memcpy(bytes.data() + r * 34, &half, 2);
    for (uint32_t j = 0; j < 32; ++j) {
      const int q = int(j) - 16 + int(r);
      bytes[r * 34 + 2 + j] = static_cast<uint8_t>(static_cast<int8_t>(q));
      want[size_t(r) * kRank + j] = bf16(0.5f * float(q));
    }
  }
  checkDecode("Q8_0", GGUF_FMT_Q80, bytes, want);

  // MXFP8：E8M0 缩放 2^(r-1)，E4M3 取 1、2、-1、0、最小次正规、最大有限值、1.5。
  constexpr std::array<std::pair<uint8_t, float>, 7> e4m3{
      {{0x38, 1.0f}, {0x40, 2.0f}, {0xB8, -1.0f}, {0x00, 0.0f}, {0x01, 0x1p-9f}, {0x7E, 448.0f}, {0x3C, 1.5f}}};
  bytes.assign(size_t(rows) * 33, 0);
  for (uint32_t r = 0; r < rows; ++r) {
    bytes[r * 33] = static_cast<uint8_t>(126 + r);
    for (uint32_t j = 0; j < 32; ++j) {
      const auto &[code, value] = e4m3[(j + r) % e4m3.size()];
      bytes[r * 33 + 1 + j] = code;
      want[size_t(r) * kRank + j] = bf16(std::ldexp(value, int(r) - 1));
    }
  }
  checkDecode("MXFP8", GGUF_FMT_MXFP8, bytes, want);

  // MXFP4：低半字节为前 16 个、高半字节为后 16 个；缩放指数含 0、1 两个次正规路径。
  constexpr std::array<float, 8> e2m1{0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  constexpr std::array<uint8_t, rows> exponents{127, 130, 1, 0};
  bytes.assign(size_t(rows) * 17, 0);
  for (uint32_t r = 0; r < rows; ++r) {
    bytes[r * 17] = exponents[r];
    for (uint32_t l = 0; l < 16; ++l) {
      const uint8_t lo = static_cast<uint8_t>((l + r) % 16), hi = static_cast<uint8_t>(15 - l);
      bytes[r * 17 + 1 + l] = static_cast<uint8_t>(lo | (hi << 4));
      for (const auto [at, code] : {std::pair<uint32_t, uint8_t>{l, lo}, {16 + l, hi}}) {
        const float magnitude = std::ldexp(e2m1[code & 7u], int(exponents[r]) - 127);
        want[size_t(r) * kRank + at] = bf16((code & 8u) ? -magnitude : magnitude);
      }
    }
  }
  checkDecode("MXFP4", GGUF_FMT_MXFP4, bytes, want);
  std::cout << "PASS formats decode bit-exact into both slots\n";
}

void argumentTest() {
  require(DSparkMarkovTrainer::supportsFormat(GGUF_FMT_BF16, 33), "BF16 任意秩可用");
  require(!DSparkMarkovTrainer::supportsFormat(GGUF_FMT_Q80, 33), "Q8_0 秩须整块");
  require(DSparkMarkovTrainer::supportsFormat(GGUF_FMT_MXFP4, 256), "MXFP4 秩 256 可用");
  require(!DSparkMarkovTrainer::supportsFormat(GGUF_FMT_BF16, 0), "秩 0 拒绝");
  require(!DSparkMarkovTrainer::supportsFormat(GGUF_FMT_BF16, DSparkMarkovTrainer::kMaxRank + 1), "秩超上限拒绝");
  require(!DSparkMarkovTrainer::supportsFormat(GGUF_FMT_PQ20, 32), "不支持的格式拒绝");

  Slots slots(4);
  const std::vector<uint16_t> base(size_t(4) * kRank, 0x3F80);
  const auto *bytes = reinterpret_cast<const uint8_t *>(base.data());
  rejects(
      [&] {
        DSparkMarkovTrainer(bytes, GGUF_FMT_BF16, bytes, GGUF_FMT_BF16, {slots.w1[0].data(), nullptr}, slots.p2(), 4,
                            kRank, 5, syncConfig());
      },
      "invalid DSparkMarkovTrainer", "缺少槽指针应拒绝");
  rejects(
      [&] {
        DSparkMarkovTrainer(bytes, GGUF_FMT_Q80, bytes, GGUF_FMT_BF16, slots.p1(), slots.p2(), 4, 31, 5, syncConfig());
      },
      "invalid DSparkMarkovTrainer", "非整块秩的 Q8_0 应拒绝");

  unsetenv("SPLASH_DS41_ONLINE_MARKOV");
  require(!DSparkMarkovTrainer::enabledFromEnv(), "未设环境变量时默认关闭");
  setenv("SPLASH_DS41_ONLINE_MARKOV", "0", 1);
  require(!DSparkMarkovTrainer::enabledFromEnv(), "设为 0 时关闭");
  setenv("SPLASH_DS41_ONLINE_MARKOV", "1", 1);
  require(DSparkMarkovTrainer::enabledFromEnv(), "设为 1 时开启");
  setenv("SPLASH_DS41_ONLINE_MARKOV", "yes", 1);
  require(!DSparkMarkovTrainer::enabledFromEnv(), "无法识别的值按关闭处理");
  unsetenv("SPLASH_DS41_ONLINE_MARKOV");
  std::cout << "PASS formats, arguments and switch\n";
}

// 随机预训练表与按 BF16 精确计算的偏置点积。
struct Markov final {
  static constexpr uint32_t kVocabulary = 16;
  std::vector<uint16_t> w1, w2;
  explicit Markov(uint32_t seed) : w1(size_t(kVocabulary) * kRank), w2(w1.size()) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.0f, 0.25f);
    for (uint16_t &v : w1) v = bf16(normal(rng));
    for (uint16_t &v : w2) v = bf16(normal(rng));
  }
  static float dot(const std::vector<uint16_t> &a, const std::vector<uint16_t> &b, uint32_t prev, uint32_t next) {
    float sum = 0.0f;
    for (uint32_t d = 0; d < kRank; ++d) sum += f32(a[size_t(prev) * kRank + d]) * f32(b[size_t(next) * kRank + d]);
    return sum;
  }
  const uint8_t *bytes1() const { return reinterpret_cast<const uint8_t *>(w1.data()); }
  const uint8_t *bytes2() const { return reinterpret_cast<const uint8_t *>(w2.data()); }
};

// 上下文 a 后三个候选 b、c、d：预训练偏置下 c 以 0.2 领先 b，d 远落后。
constexpr uint32_t kA = 3, kB = 5, kC = 7, kD = 9;

struct Logits final {
  float b, c, d;
  explicit Logits(const Markov &m) {
    b = 0.0f;
    c = Markov::dot(m.w1, m.w2, kA, kB) - Markov::dot(m.w1, m.w2, kA, kC) + 0.2f;
    d = Markov::dot(m.w1, m.w2, kA, kB) - Markov::dot(m.w1, m.w2, kA, kD) - 3.0f;
  }
  float of(uint32_t token) const { return token == kB ? b : token == kC ? c : d; }
};

// 功能：构造单步样本，candidates[0] 为真值。
DSparkMarkovSample sampleOf(const Logits &logits, uint32_t truth) {
  DSparkMarkovSample sample;
  sample.anchorToken = kA;
  sample.stepCount = 1;
  auto &step = sample.steps[0];
  step.trueToken = truth;
  step.candidateCount = 3;
  uint32_t at = 0;
  step.candidates[at++] = {truth, logits.of(truth)};
  for (const uint32_t token : {kB, kC, kD})
    if (token != truth) step.candidates[at++] = {token, logits.of(token)};
  return sample;
}

// 功能：按给定 W1/W2 表求上下文 a 下三候选的贪心胜者。
uint32_t winner(const Logits &logits, const std::vector<uint16_t> &w1, const std::vector<uint16_t> &w2) {
  uint32_t best = kB;
  float bestScore = -std::numeric_limits<float>::infinity();
  for (const uint32_t token : {kB, kC, kD}) {
    const float score = logits.of(token) + Markov::dot(w1, w2, kA, token);
    if (score > bestScore) bestScore = score, best = token;
  }
  return best;
}

float rowNorm(const std::vector<uint16_t> &table, uint32_t row, const std::vector<uint16_t> *minus = nullptr) {
  float sq = 0.0f;
  for (uint32_t d = 0; d < kRank; ++d) {
    const size_t i = size_t(row) * kRank + d;
    const float v = f32(table[i]) - (minus ? f32((*minus)[i]) : 0.0f);
    sq += v * v;
  }
  return std::sqrt(sq);
}

// 功能：槽内每行偏移不超 max(0.5·||w0||, 0.25)（加 BF16 舍入余量），返回最大偏移/半径比。
float trustRatio(const std::vector<uint16_t> &slot, const std::vector<uint16_t> &base) {
  float worst = 0.0f;
  for (uint32_t row = 0; row < Markov::kVocabulary; ++row) {
    const float radius = std::max(0.5f * rowNorm(base, row), 0.25f);
    worst = std::max(worst, rowNorm(slot, row, &base) / radius);
  }
  return worst;
}

void promoteRollbackTest() {
  const Markov m(7);
  const Logits logits(m);
  require(winner(logits, m.w1, m.w2) == kC, "构造：预训练偏置下 c 获胜");
  Slots slots(Markov::kVocabulary);
  DSparkMarkovTrainer trainer(m.bytes1(), GGUF_FMT_BF16, m.bytes2(), GGUF_FMT_BF16, slots.p1(), slots.p2(),
                              Markov::kVocabulary, kRank, 5, syncConfig());
  require(trainer.acquireActiveSlot() == -1, "初始只用预训练权重");

  // 阶段一：真值恒为 b，学会后晋升；满 12 个样本前不得晋升。
  const DSparkMarkovSample toB = sampleOf(logits, kB);
  uint32_t used = 0;
  while (trainer.stats().promotions == 0 && used < 200) {
    trainer.processSample(toB);
    ++used;
    if (used < 12) require(trainer.stats().promotions == 0, "满最少样本数前晋升");
  }
  auto stats = trainer.stats();
  require(stats.promotions == 1 && stats.stagedSlot == 0 && stats.activeSlot == -1, "学会 b 后应晋升到槽 0");
  require(stats.processedSamples == used && stats.gradientSteps > 0, "统计计数");
  require(winner(logits, slots.w1[0], slots.w2[0]) == kB, "槽 0 在上下文 a 下应选 b");
  require(slots.w1[1] == m.w1 && slots.w2[1] == m.w2, "未发布的槽 1 保持预训练值");
  for (uint32_t row = 0; row < Markov::kVocabulary; ++row) {
    const bool w1Same = std::memcmp(&slots.w1[0][size_t(row) * kRank], &m.w1[size_t(row) * kRank], kRank * 2) == 0;
    const bool w2Same = std::memcmp(&slots.w2[0][size_t(row) * kRank], &m.w2[size_t(row) * kRank], kRank * 2) == 0;
    require(w1Same == (row != kA), "W1 只有上下文行 a 被改写");
    if (row != kB && row != kC && row != kD) require(w2Same, "W2 未参与候选的行保持预训练值");
  }
  require(trustRatio(slots.w1[0], m.w1) <= 1.01f && trustRatio(slots.w2[0], m.w2) <= 1.01f, "偏移超出信赖域");
  require(trainer.acquireActiveSlot() == 0 && trainer.stats().activeSlot == 0, "主线程取到槽 0");

  // 阶段二：真值反转为 c（预训练偏置本就选 c），在线槽落后基线，第 12 个样本时回退。
  const DSparkMarkovSample toC = sampleOf(logits, kC);
  for (uint32_t i = 1; i <= 12; ++i) {
    trainer.processSample(toC);
    require(trainer.stats().rollbacks == (i == 12 ? 1u : 0u), "回退时机错误（样本 " + std::to_string(i) + "）");
  }
  require(trainer.stats().stagedSlot == -1 && trainer.acquireActiveSlot() == -1, "回退后只用预训练权重");
  std::cout << "PASS learn, promote to slot 0 within trust region, roll back to base\n";
}

// 大学习率下单步即越界：信赖域必须把偏移夹在半径上。
void trustRegionTest() {
  const Markov m(11);
  const Logits logits(m);
  Slots slots(Markov::kVocabulary);
  DSparkMarkovTrainerConfig config = syncConfig();
  config.learningRate = 0.5f;
  DSparkMarkovTrainer trainer(m.bytes1(), GGUF_FMT_BF16, m.bytes2(), GGUF_FMT_BF16, slots.p1(), slots.p2(),
                              Markov::kVocabulary, kRank, 5, config);
  for (uint32_t i = 0; i < 200 && trainer.stats().promotions == 0; ++i) trainer.processSample(sampleOf(logits, kB));
  require(trainer.stats().promotions == 1, "大学习率下应晋升");
  const float ratio = trustRatio(slots.w1[0], m.w1);
  require(ratio <= 1.01f && ratio >= 0.95f, "信赖域应生效并被顶满（比值 " + std::to_string(ratio) + "）");
  require(trustRatio(slots.w2[0], m.w2) <= 1.01f, "W2 偏移超出信赖域");
  std::cout << "PASS trust region clamps a large step\n";
}

void rejectionTest() {
  const Markov m(3);
  const Logits logits(m);
  Slots slots(Markov::kVocabulary);
  DSparkMarkovTrainer trainer(m.bytes1(), GGUF_FMT_BF16, m.bytes2(), GGUF_FMT_BF16, slots.p1(), slots.p2(),
                              Markov::kVocabulary, kRank, 5, syncConfig());
  DSparkMarkovSample empty;
  trainer.processSample(empty);
  DSparkMarkovSample outside = sampleOf(logits, kB);
  outside.anchorToken = Markov::kVocabulary;
  trainer.processSample(outside);
  require(trainer.stats().processedSamples == 0, "非法样本不得处理");
  require(!trainer.enqueueSample(empty) && !trainer.enqueueSample(outside), "非法样本不得入队");

  const std::vector<float> rowLogits(size_t(5) * Markov::kVocabulary, 0.0f);
  std::vector<DSparkCandidate> candidates(size_t(5) * DSPARK_TOP_CANDIDATES, {Markov::kVocabulary, 0.0f});
  const std::vector<uint32_t> good{kB, kC}, badToken{kB, Markov::kVocabulary};
  require(!trainer.enqueueFromUnifiedMemory(kA, good, nullptr, Markov::kVocabulary, candidates.data()), "空 logits");
  require(!trainer.enqueueFromUnifiedMemory(kA, good, rowLogits.data(), Markov::kVocabulary, nullptr), "空候选");
  require(!trainer.enqueueFromUnifiedMemory(kA, {}, rowLogits.data(), Markov::kVocabulary, candidates.data()),
          "空真值");
  require(!trainer.enqueueFromUnifiedMemory(Markov::kVocabulary, good, rowLogits.data(), Markov::kVocabulary,
                                            candidates.data()),
          "锚点越界");
  require(!trainer.enqueueFromUnifiedMemory(kA, badToken, rowLogits.data(), Markov::kVocabulary, candidates.data()),
          "真值越界");
  std::vector<float> nanLogits = rowLogits;
  nanLogits[kB] = std::numeric_limits<float>::quiet_NaN();
  require(!trainer.enqueueFromUnifiedMemory(kA, good, nanLogits.data(), Markov::kVocabulary, candidates.data()),
          "真值 logit 非有限");

  // 同步模式无人消费：环形队列可容 kQueueCapacity - 1 个，之后丢弃。
  const DSparkMarkovSample valid = sampleOf(logits, kB);
  for (size_t i = 0; i + 1 < DSparkMarkovTrainer::kQueueCapacity; ++i)
    require(trainer.enqueueSample(valid), "队列未满时应入队");
  require(!trainer.enqueueSample(valid), "队列满时应丢弃");
  std::cout << "PASS invalid samples and a full queue rejected\n";
}

// 后台线程：从统一内存样本入队（真值多于块长、候选含重复与非有限值），线程处理后析构退出。
void workerTest() {
  const Markov m(5);
  Slots slots(Markov::kVocabulary);
  DSparkMarkovTrainerConfig config = syncConfig();
  config.backgroundWorker = true;
  DSparkMarkovTrainer trainer(m.bytes1(), GGUF_FMT_BF16, m.bytes2(), GGUF_FMT_BF16, slots.p1(), slots.p2(),
                              Markov::kVocabulary, kRank, 5, config);
  std::vector<float> rowLogits(size_t(5) * Markov::kVocabulary);
  for (size_t i = 0; i < rowLogits.size(); ++i) rowLogits[i] = float(i % 7) * 0.25f;
  std::vector<DSparkCandidate> candidates(size_t(5) * DSPARK_TOP_CANDIDATES, {Markov::kVocabulary, 0.0f});
  for (uint32_t k = 0; k < 5; ++k) {
    DSparkCandidate *step = candidates.data() + size_t(k) * DSPARK_TOP_CANDIDATES;
    step[0] = {kB, 1.0f}, step[1] = {kB, 1.0f}, step[2] = {kC, 2.0f};
    step[3] = {kD, std::numeric_limits<float>::infinity()};
  }
  const std::vector<uint32_t> targets{kB, kC, kD, kB, kC, kD, kB};
  require(trainer.enqueueFromUnifiedMemory(kA, targets, rowLogits.data(), Markov::kVocabulary, candidates.data()),
          "有效样本应入队");
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(int(splash::test::timeBound(2000.0)));
  while (trainer.stats().processedSamples == 0 && std::chrono::steady_clock::now() < deadline)
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  require(trainer.stats().processedSamples == 1, "后台线程未处理样本");
  std::cout << "PASS background worker drains the queue and joins\n";
}

} // namespace

int main() {
  try {
    formatDecodeTest();
    argumentTest();
    promoteRollbackTest();
    trustRegionTest();
    rejectionTest();
    workerTest();
  } catch (const std::exception &error) {
    std::cerr << "FAIL " << error.what() << '\n';
    return 1;
  }
  return 0;
}
