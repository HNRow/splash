#include "model/DSpark.hpp"

#include "model/GgufImage.hpp"
#include "model/GgufPreparation.hpp"
#include "model/GgufTarget.hpp"
#include "model/QwenTargetLoader.hpp"
#include "model/SafetensorsCheckpoint.hpp"

#include <algorithm>
#include <cstdlib>
#include <functional>
#include <memory>
#include <string>
#include <string_view>

namespace splash::model {
namespace {

// 功能：读取环境变量 SPLASH_DSPARK_LM_HEAD 指定的草稿专用词表头量化格式（默认 MXFP4）。
// 参数：无。
// 返回值：GGUF_FMT_MXFP4、GGUF_FMT_MXFP8，或禁用独立量化头时的 GGUF_FMT_COUNT。
uint32_t dsparkLmHeadFormat() noexcept {
  const char *env = std::getenv("SPLASH_DSPARK_LM_HEAD");
  if (!env || !env[0]) return GGUF_FMT_MXFP4;
  const std::string_view value(env);
  if (value == "mxfp4" || value == "MXFP4") return GGUF_FMT_MXFP4;
  if (value == "mxfp8" || value == "MXFP8") return GGUF_FMT_MXFP8;
  if (value == "target" || value == "bf16" || value == "BF16" || value == "0" || value == "off" || value == "OFF" ||
      value == "false" || value == "FALSE")
    return GGUF_FMT_COUNT;
  return GGUF_FMT_MXFP4;
}

struct PlannedDSparkLmHead final {
  std::optional<SafetensorsCheckpoint> checkpoint;
  std::optional<OpenGguf> gguf;
  gguf::Image image;

  void checkUnchanged() const {
    if (checkpoint) checkpoint->checkUnchanged();
    if (gguf) gguf->checkUnchanged();
  }
};

// 功能：从目标模型的 16 位词表头（safetensors head.weight 或 GGUF output.weight）规划 DSpark 草稿专用量化词表头镜像。
// 参数：targetDirectory 目标权重目录；targetIsGguf 目标是否为 GGUF；layout DSpark 布局。
// 返回值：需独立构建量化头时返回持有打开源与镜像规划的共享指针，否则返回空指针（回退复用目标 logitsProjection）。
std::shared_ptr<PlannedDSparkLmHead> planDSparkLmHead(const std::filesystem::path &targetDirectory, bool targetIsGguf,
                                                      const DSparkLayout &layout) {
  const uint32_t fmt = dsparkLmHeadFormat();
  const DeepSeek41Layout &g = layout.layers;
  if (fmt == GGUF_FMT_COUNT || g.hiddenSize % 32 != 0) return nullptr;
  auto planned = std::make_shared<PlannedDSparkLmHead>();
  gguf::TensorRows stored;
  if (targetIsGguf) {
    planned->gguf.emplace(findTargetGgufs(targetDirectory));
    const GgufFile &file = planned->gguf->file();
    const GgufTensor *tensor = file.find("output.weight");
    if (!tensor || (tensor->type != ggml::kBF16 && tensor->type != ggml::kF16) ||
        tensor->rows() != g.vocabularySize || tensor->columns() != g.hiddenSize)
      return nullptr;
    const uint64_t rawRowBytes = uint64_t{g.hiddenSize} * 2;
    if (uint64_t{g.vocabularySize} * rawRowBytes != tensor->bytes) return nullptr;
    stored = {tensor->name, tensor->type, tensor->offset, g.vocabularySize, rawRowBytes, {},
              &file.source(tensor->file)};
  } else {
    planned->checkpoint.emplace(targetDirectory);
    const SafetensorsCheckpoint &cp = *planned->checkpoint;
    const std::string prefix = cp.find("layers.0.attn_norm.weight")                  ? ""
                               : cp.find("language_model.layers.0.attn_norm.weight") ? "language_model."
                                                                                     : "";
    const std::string stem = prefix + "head";
    // 若目标词表头本身已是 FP8/MXFP8（存在 .scale 或 .scales），直接复用目标头即可。
    if (cp.find(stem + ".scale") || cp.find(stem + ".scales")) return nullptr;
    const SourceTensor *weight = cp.find(stem + ".weight");
    if (!weight || (weight->dtype != "BF16" && weight->dtype != "F16") ||
        weight->shape != std::vector<uint64_t>{g.vocabularySize, g.hiddenSize})
      return nullptr;
    const uint32_t float16Type = weight->dtype == "BF16" ? ggml::kBF16 : ggml::kF16;
    const uint64_t rawRowBytes = uint64_t{g.hiddenSize} * 2;
    if (uint64_t{g.vocabularySize} * rawRowBytes != weight->bytes) return nullptr;
    stored = {stem + ".weight", float16Type, weight->offset, g.vocabularySize, rawRowBytes, {}, weight->file};
  }
  stored.float16Type = stored.type;
  stored.float16RowBytes = stored.rowBytes;
  stored.lossyFloat16 = true;
  stored.rowBytes = ggufRowBytes(kQuantFormats[fmt], g.hiddenSize);
  stored.type = kQuantFormats[fmt].ggml_type;

  gguf::ImageBuilder builder("dspark-lm-head.bin", g.layers + 1, 2u, false);
  gguf::Repack repack = builder.planes(fmt, g.vocabularySize, g.hiddenSize, "dspark.lm_head");
  repack.sources.push_back(std::move(stored));
  builder.repack(std::move(repack));
  planned->image = builder.finish();
  return planned;
}

} // namespace

// 功能：从草稿 GGUF 文件读取 DSpark 布局（兼容 llama.cpp 的 dflash 与 ds4 的 deepseek41-dspark 架构）。
// 参数：file 草稿 GGUF 文件；target 对应的 DeepSeek-V4.1 目标模型布局。
// 返回值：完整校验后的 DSparkLayout 配置。
DSparkLayout readDSparkLayout(const GgufFile &file, const DeepSeek41Layout &target) {
  const GgufMetadata &metadata = file.metadata();
  const std::string arch = metadata.architecture();
  const bool ds4 = arch == "deepseek41-dspark";
  if (!ds4 && arch != "dflash")
    throw GgufError("GGUF architecture is " + arch + ", but a DSpark draft's is dflash or deepseek41-dspark");
  const auto value = [&](const std::string &key) {
    const std::optional<uint64_t> found = metadata.unsignedValue(key);
    if (!found) throw GgufError("a DSpark GGUF states no " + key);
    return *found;
  };
  DSparkLayout layout;
  DeepSeek41Layout &layers = layout.layers;
  layers = target;
  if (ds4) {
    if (metadata.stringValue("dspark.target_architecture") != "deepseek41")
      throw GgufError("a ds4 DSpark GGUF's target_architecture is not deepseek41");
    uint32_t blockCount = 0;
    while (file.find("mtp." + std::to_string(blockCount) + ".attn_norm.weight")) ++blockCount;
    layers.layers = blockCount;
    layers.experts = static_cast<uint32_t>(value("dspark.n_routed_experts"));
    layers.expertsPerToken = static_cast<uint32_t>(value("dspark.num_experts_per_tok"));
  } else {
    layers.layers = static_cast<uint32_t>(value("dflash.block_count"));
    layers.experts = static_cast<uint32_t>(value("dflash.expert_count"));
    layers.expertsPerToken = static_cast<uint32_t>(value("dflash.expert_used_count"));
    layers.expertIntermediateSize = static_cast<uint32_t>(value("dflash.expert_feed_forward_length"));
    if (const std::optional<double> base = metadata.floatValue("dflash.rope.freq_base"))
      layers.rotaryTheta = static_cast<float>(*base);
  }
  if (!layers.layers || layers.layers >= 64) throw GgufError("a DSpark GGUF's block_count is out of range");
  const uint64_t every = (uint64_t{1} << layers.layers) - 1;
  layers.slidingLayers = every;
  DeepSeek41Dimensions &d = layers.deepseek;
  d.compressedLayers = d.pairedLayers = d.compressorLayers = d.indexerLayers = d.engramLayers = 0;
  requireDeepSeek41Layout(layers);

  layout.blockSize = static_cast<uint32_t>(value(ds4 ? "dspark.block_size" : "dflash.block_size"));
  layout.noiseToken = static_cast<uint32_t>(value(ds4 ? "dspark.noise_token_id" : "tokenizer.ggml.mask_token_id"));
  const std::string markovName =
      ds4 ? "mtp." + std::to_string(layers.layers - 1) + ".markov_head.markov_w1.weight" : "markov_w1.weight";
  const GgufTensor *markov = file.find(markovName);
  if (!markov) throw GgufError("a DSpark GGUF holds no " + markovName);
  layout.markovRank = static_cast<uint32_t>(markov->columns());
  if (ds4 && value("dspark.markov_rank") != layout.markovRank)
    throw GgufError("a ds4 DSpark GGUF's markov_rank does not match " + markovName);
  const auto targets = file.numericArray(ds4 ? "dspark.target_layer_ids" : "dflash.target_layers");
  if (!targets || targets->empty() || targets->size() > layout.targetLayerValues.size())
    throw GgufError("a DSpark GGUF's target_layers are out of range");
  for (const double layer : *targets) {
    if (layer < 0 || layer >= target.layers || layer != static_cast<uint32_t>(layer) ||
        (layout.targetLayerCount && layer <= layout.targetLayerValues[layout.targetLayerCount - 1]))
      throw GgufError("a DSpark GGUF's target_layers are not ascending layers of its target");
    layout.targetLayerValues[layout.targetLayerCount++] = static_cast<uint32_t>(layer);
  }
  if (!layout.blockSize || layout.blockSize > ExecutionLimits::draftProposalTokens ||
      layout.noiseToken >= target.vocabularySize || !layout.markovRank)
    throw GgufError("a DSpark GGUF's block size, noise token or Markov rank is out of range");
  return layout;
}

DFlashDraftLayout dsparkDraftLayout(const DSparkLayout &layout) {
  const DeepSeek41Layout &layers = layout.layers;
  DFlashDraftLayout result{.kind = DraftKind::DSpark,
                           .layers = layers.layers,
                           .hiddenSize = layers.hiddenSize,
                           .vocabularySize = layers.vocabularySize,
                           .attentionHeadDimension = layers.attentionHeadDimension,
                           .rotaryTheta = layers.rotaryTheta,
                           .kvHeads = layers.attentionKvHeads,
                           .targetLayerCount = layout.targetLayerCount,
                           .blockSize = layout.blockSize};
  std::ranges::copy(layout.targetLayers(), result.targetLayers.begin());
  return result;
}

std::optional<std::filesystem::path> findDSparkGguf(const std::filesystem::path &directory) {
  std::optional<std::filesystem::path> found;
  if (!std::filesystem::is_directory(directory)) return found;
  for (const std::filesystem::directory_entry &entry : std::filesystem::directory_iterator(directory)) {
    if (entry.path().extension() != ".gguf") continue;
    if (found) throw GgufError("a draft directory holds more than one GGUF: " + directory.string());
    found = entry.path();
  }
  return found;
}

// 功能：计算 DSpark 草稿专用量化 lm_head 镜像的规划字节数；复用目标头时返回 0。
// 参数：targetDirectory 目标权重目录；targetIsGguf 目标是否为 GGUF；layout DSpark 布局。
// 返回值：草稿专用 lm_head 镜像字节数。
uint64_t dsparkLmHeadImageBytes(const std::filesystem::path &targetDirectory, bool targetIsGguf,
                                const DSparkLayout &layout) {
  const auto planned = planDSparkLmHead(targetDirectory, targetIsGguf, layout);
  return planned ? planned->image.bytes : 0;
}

// 功能：从草稿 GGUF 加载 DSpark 全部层、头、Markov 嵌入及可选的草稿专用量化 lm_head 镜像。
// 参数：backend Metal 后端；images 权重镜像管理器；path 草稿 GGUF 路径；layout DSpark 布局；targetDirectory 可选目标权重目录；targetIsGguf 目标是否为 GGUF。
// 返回值：加载完成的 DSparkWeights。
DSparkWeights loadDSparkWeights(metal::MetalBackend &backend, WeightImages &images,
                                const std::filesystem::path &path, const DSparkLayout &layout,
                                const std::filesystem::path *targetDirectory, bool targetIsGguf) {
  const DeepSeek41Layout &layers = layout.layers;
  GgufTargetLoader loader(
      backend, images, {path},
      [&](const GgufFile &file) {
        return gguf::planDSparkImages(file, layers, layout.targetLayerCount, layout.markovRank);
      },
      layers.layers, "draft/");
  const MoeExperts experts = openMoeExperts(backend, QwenTargetFiles{std::ref(loader)}, layers);
  const BlockTargetFormat format;
  DSparkWeights result;
  result.layout = layout;
  result.expertSlots = experts.resident;
  for (uint32_t index = 0; index < layers.layers; ++index) {
    WeightFile file = loader.layer(index);
    result.layers.push_back(readDeepSeek41Layer(file, format, layers, experts, index));
    file.finish();
    result.files.push_back(file.record());
  }
  {
    WeightFile file = loader.head();
    result.mainNorm = format.norm(file, layers.hiddenSize, "main-norm");
    result.mainProjection =
        format.projection(file, layers.hiddenSize, layout.targetLayerCount * layers.hiddenSize, "main-projection");
    result.outputNorm = format.norm(file, layers.hiddenSize, "output-norm");
    result.markovHead = format.projection(file, layers.vocabularySize, layout.markovRank, "markov-head");
    result.markovHead.destination = ops::FloatOutput::Float32;
    result.confidence =
        file.section(uint64_t{layers.hiddenSize + layout.markovRank} * kFloat32Bytes, "confidence");
    file.finish();
    result.files.push_back(file.record());
  }
  {
    WeightFile file = loader.embedding();
    result.markovEmbedding = format.embedding(file, layers.vocabularySize, layout.markovRank);
    file.finish();
    result.files.push_back(file.record());
  }
  if (targetDirectory) {
    if (const auto planned = planDSparkLmHead(*targetDirectory, targetIsGguf, layout)) {
      WeightFile file = loadImage(backend, images, "draft/",
                                  std::shared_ptr<const gguf::Image>(planned, &planned->image),
                                  [planned] { planned->checkUnchanged(); });
      ops::Projection head = format.projection(file, layers.vocabularySize, layers.hiddenSize, "dspark-logits");
      head.destination = ops::FloatOutput::Float32;
      file.finish();
      result.files.push_back(file.record());
      result.lmHead.emplace(std::move(head));
    }
  }
  return result;
}

} // namespace splash::model
