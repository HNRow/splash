#pragma once

#include "metal/abi/DSpark.h"
#include "metal/abi/ExecutionGeometry.h"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <optional>
#include <span>
#include <thread>
#include <unordered_map>
#include <vector>

namespace splash::model {

// 单步马尔可夫在线监督样本：candidates[0] 固定为目标模型真值 token 及其草稿一元基础 logit，
// candidates[1..candidateCount-1] 为去重后的草稿偏置胜者与原始基础 logit 高分竞争者。
struct DSparkMarkovStepSample final {
  uint32_t trueToken = 0;
  uint32_t candidateCount = 0;
  std::array<DSparkCandidate, DSPARK_TOP_CANDIDATES + 1> candidates{};
};

// 单道单周期因果前缀样本（覆盖全部已接受草稿步及首个被拒草稿步，长度 1..blockSize）。
struct DSparkMarkovSample final {
  uint32_t anchorToken = 0;
  uint32_t stepCount = 0;
  std::array<DSparkMarkovStepSample, SPLASH_DRAFT_PROPOSAL_TOKENS> steps{};
};

struct DSparkMarkovTrainerConfig final {
  float learningRate = 0.02f;
  float beta1 = 0.9f;
  float beta2 = 0.98f;
  float epsilon = 1.0e-8f;
  // 朝向预训练初始权重的近端锚定衰减强度，防止遗忘低频转移。
  float anchorDecay = 0.01f;
  // 相对预训练行范数的最大偏移比例上限（||w - w0||_2 <= max(trustRatio * ||w0||_2, trustFloor)）。
  float trustRatio = 0.5f;
  float trustFloor = 0.25f;
  // 正确 token 领先最强竞争者的免更新安全间隔。
  float margin = 1.0f;
  // 滑动先序评估（pre-quential）窗口大小与最小晋升样本数。
  uint32_t evalWindow = 32;
  uint32_t minPromoteSamples = 12;
  // 候选槽相对 max(基线, 当前在线槽) 所需的净增接受 token 门槛。
  int32_t promoteAdvantage = 2;
  // 在线槽落后预训练基线达到该阈值时立即无锁回退至 Slot -1。
  int32_t rollbackDeficit = 2;
  uint32_t maxActiveRows = 8192;
  bool backgroundWorker = true;
};

struct DSparkMarkovTrainerStats final {
  uint64_t processedSamples = 0;
  uint64_t gradientSteps = 0;
  uint64_t promotions = 0;
  uint64_t rollbacks = 0;
  int activeSlot = -1;
  int stagedSlot = -1;
};

class DSparkMarkovTrainer final {
public:
  static constexpr uint32_t kMaxRank = 512;
  static constexpr size_t kQueueCapacity = 256;

  // 功能：检查环境变量 SPLASH_DS41_ONLINE_MARKOV 是否启用草稿马尔可夫头在线学习（默认关闭）。
  // 参数：无。
  // 返回值：显式设为 1/on/true 返回 true，否则返回 false。
  [[nodiscard]] static bool enabledFromEnv() noexcept;

  // 功能：检查给定的存储格式与秩宽是否支持解码为 BF16 供在线自适应使用。
  // 参数：formatId GGUF_FMT_* 或 QuantizedSegment::kFloat32；rank 马尔可夫低秩维度。
  // 返回值：支持返回 true，否则返回 false。
  [[nodiscard]] static bool supportsFormat(uint32_t formatId, uint32_t rank) noexcept;

  // 功能：构造草稿马尔可夫头在线训练器，将预训练 W1/W2 解码初始化至双缓冲槽并按配置启动后台工作线程。
  // 参数：baseW1Bytes/baseW1Format 预训练 markov_w1 原始字节与格式；baseW2Bytes/baseW2Format 预训练 markov_w2 原始字节与格式；
  //      slotW1/slotW2 两个统一内存 BF16 乒乓缓冲首地址；vocabulary 词表大小；rank 低秩维度；blockSize 草稿块长；config 超参数。
  DSparkMarkovTrainer(const uint8_t *baseW1Bytes, uint32_t baseW1Format, const uint8_t *baseW2Bytes,
                      uint32_t baseW2Format, std::array<uint16_t *, 2> slotW1, std::array<uint16_t *, 2> slotW2,
                      uint32_t vocabulary, uint32_t rank, uint32_t blockSize, DSparkMarkovTrainerConfig config = {});
  ~DSparkMarkovTrainer();

  DSparkMarkovTrainer(const DSparkMarkovTrainer &) = delete;
  DSparkMarkovTrainer &operator=(const DSparkMarkovTrainer &) = delete;

  // 功能：在每轮解码提交草稿图前由主线程无锁读取最新就绪权重槽并登记为当前 GPU 活跃槽（-1 表示只读预训练权重，0/1 表示乒乓缓冲）。
  // 参数：无。
  // 返回值：本轮 GPU 应绑定的槽号（-1、0 或 1）。
  [[nodiscard]] int acquireActiveSlot() noexcept {
    const int slot = stagedSlot_.load(std::memory_order_acquire);
    activeSlot_.store(slot, std::memory_order_release);
    return slot;
  }

  // 功能：主线程在 GPU 验证完成后组装单道因果前缀样本并无锁推入 SPSC 环形队列（队列满时直接丢弃，绝不阻塞主线程）。
  // 参数：anchorToken 本周期锚点 token；targetTokens 目标验证产出的真值序列；rowLogits 草稿一元 logits 首地址；
  //      rowLogitsStride 相邻步草稿 logits 元素步长；stepCandidates GPU 提取的每步 Top-64 候选首地址。
  // 返回值：成功入队返回 true，样本无效或队列已满返回 false。
  bool enqueueFromUnifiedMemory(uint32_t anchorToken, std::span<const uint32_t> targetTokens, const float *rowLogits,
                                uint64_t rowLogitsStride, const DSparkCandidate *stepCandidates) noexcept;

  // 功能：直接将已构造的样本推入 SPSC 环形队列并唤醒后台线程（供测试或主线程调用）。
  // 参数：sample 待入队样本。
  // 返回值：成功入队返回 true，队列满返回 false。
  bool enqueueSample(const DSparkMarkovSample &sample) noexcept;

  // 功能：在调用线程同步处理一条样本（执行三路先序评估、稀疏锚定 AdamW 更新、脏行同步及晋升/回退判定）。
  // 参数：sample 待处理样本。
  // 返回值：无。
  void processSample(const DSparkMarkovSample &sample);

  // 功能：读取训练器累计统计指标（仅供诊断与单元测试使用）。
  // 参数：无。
  // 返回值：当前统计快照。
  [[nodiscard]] DSparkMarkovTrainerStats stats() const noexcept;

private:
  struct ActiveRow final {
    uint32_t step = 0;
    uint64_t lastTouch = 0;
    float baseNorm = 0.0f;
    std::vector<float> w;
    std::vector<float> m;
    std::vector<float> v;
  };

  struct EvalRecord final {
    int32_t baseAccepted = 0;
    int32_t activeAccepted = 0;
    int32_t candidateAccepted = 0;
  };

  void workerLoop();
  [[nodiscard]] int32_t simulateAccepted(const DSparkMarkovSample &sample, int mode, int activeSlot) const noexcept;
  [[nodiscard]] float dotBase(uint32_t prevToken, uint32_t nextToken) const noexcept;
  [[nodiscard]] float dotSlot(int slot, uint32_t prevToken, uint32_t nextToken) const noexcept;
  [[nodiscard]] float dotCandidate(uint32_t prevToken, uint32_t nextToken) const noexcept;
  ActiveRow &touchRow(std::unordered_map<uint32_t, ActiveRow> &pool, const uint16_t *baseTable,
                      std::array<std::vector<uint8_t>, 2> &dirtyBits,
                      std::array<std::vector<uint32_t>, 2> &dirtyList, uint32_t token);
  void applyAdamW(ActiveRow &row, const float *grad, const uint16_t *baseRow) noexcept;
  void markDirty(std::array<std::vector<uint8_t>, 2> &dirtyBits, std::array<std::vector<uint32_t>, 2> &dirtyList,
                 uint32_t token);
  void syncDirtyToSlot(int writeSlot) noexcept;
  void decayCandidateTowardBase() noexcept;
  void logState(const char *event, int32_t sumBase, int32_t sumActive, int32_t sumCandidate) const noexcept;

  uint32_t vocabulary_ = 0;
  uint32_t rank_ = 0;
  uint32_t blockSize_ = 0;
  DSparkMarkovTrainerConfig config_{};

  std::vector<uint16_t> ownedBaseW1_;
  std::vector<uint16_t> ownedBaseW2_;
  const uint16_t *baseW1_ = nullptr;
  const uint16_t *baseW2_ = nullptr;
  std::array<uint16_t *, 2> slotW1_{nullptr, nullptr};
  std::array<uint16_t *, 2> slotW2_{nullptr, nullptr};

  // 无锁乒乓槽状态：activeSlot_ 为最近一次 GPU 绑定的槽，stagedSlot_ 为后台已发布就绪的槽。
  std::atomic<int> activeSlot_{-1};
  std::atomic<int> stagedSlot_{-1};

  // 无锁 SPSC 环形样本队列（主线程单写，后台线程单读）。
  std::array<DSparkMarkovSample, kQueueCapacity> queue_{};
  alignas(64) std::atomic<size_t> head_{0};
  alignas(64) std::atomic<size_t> tail_{0};

  std::mutex wakeMutex_;
  std::condition_variable wakeCv_;
  bool stop_ = false;
  std::thread worker_;

  // 以下状态仅由 worker 线程（或 backgroundWorker == false 时的同步调用方）独占访问。
  uint64_t touchClock_ = 0;
  std::unordered_map<uint32_t, ActiveRow> poolW1_;
  std::unordered_map<uint32_t, ActiveRow> poolW2_;
  std::array<std::vector<uint8_t>, 2> dirtyBitsW1_;
  std::array<std::vector<uint32_t>, 2> dirtyListW1_;
  std::array<std::vector<uint8_t>, 2> dirtyBitsW2_;
  std::array<std::vector<uint32_t>, 2> dirtyListW2_;

  std::vector<EvalRecord> evalRing_;
  uint32_t evalCursor_ = 0;
  uint32_t evalCount_ = 0;
  uint32_t samplesSinceTransition_ = 0;
  // 晋升/回退日志节流：首次事件立即打印，之后至少间隔 kLogInterval。
  std::optional<std::chrono::steady_clock::time_point> lastLog_;

  std::atomic<uint64_t> processedSamples_{0};
  std::atomic<uint64_t> gradientSteps_{0};
  std::atomic<uint64_t> promotions_{0};
  std::atomic<uint64_t> rollbacks_{0};
};

} // namespace splash::model
