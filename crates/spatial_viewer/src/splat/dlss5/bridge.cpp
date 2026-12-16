// C-ABI multi-application bridge around OpenDLSS-NR for spatial_viewer.
// Runs 1..N sequential DLSS 5 Neural Rendering passes on the Vulkan compute
// queue inside one submission, with independent temporal history ping-pong
// surfaces per pass and linear HDR RGBA16F I/O.

#include <volk.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "kernels.h"
#include "nr_graph.h"
#include "nr_model.h"
#include "numeric.h"
#include "reference.h"
#include "vk_context.h"

#if defined(_WIN32)
#define DLSS5_API __declspec(dllexport)
#else
#define DLSS5_API __attribute__((visibility("default")))
#endif

namespace {

constexpr uint32_t kMaxPasses = 8;

struct ParamsBlock {
  uint32_t fullWidth, fullHeight, validWidth, validHeight;
  uint32_t sourceWidth, sourceHeight;
  float autoMask, paperWhite, colorStrength, intensity, localTone, localStructure, skinStructure, style;
  uint32_t historyValid, seed, nrEnabled, pad0;
  float blendScale, pad1;
  float styleExposure, styleContrast, styleGamma, styleSaturation;
  float styleHue, styleVibrance, styleStrength;
  uint32_t styleMode;
};

struct GpuImage {
  VkImage image = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  VkImageView view = VK_NULL_HANDLE;
  VkFormat format = VK_FORMAT_UNDEFINED;
  VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
};

thread_local std::string g_lastError;

void setError(const std::string& msg) { g_lastError = msg; }

struct Engine {
  std::unique_ptr<vk::Context> context;
  std::unique_ptr<nr::Model> model;
  std::unique_ptr<nr::Kernels> kernels;
  std::string viewerShaderDir;
  float blendScale = 1.0f;

  VkSampler linearSampler = VK_NULL_HANDLE;
  VkSampler nearestSampler = VK_NULL_HANDLE;
  VkDescriptorSetLayout computeSetLayout = VK_NULL_HANDLE;
  VkPipelineLayout computeLayout = VK_NULL_HANDLE;
  VkPipeline preprocessPipeline = VK_NULL_HANDLE;
  VkPipeline compositePipeline = VK_NULL_HANDLE;
  VkDescriptorPool descPool = VK_NULL_HANDLE;

  uint32_t width = 0;
  uint32_t height = 0;
  nr::Geometry geometry{};
  std::unique_ptr<nr::Graph> graph;
  nr::Activation* features = nullptr;

  GpuImage pingColor{};
  GpuImage pongColor{};
  GpuImage motionImg{};
  // Per-pass double-buffered neural history surfaces so multi-application
  // passes maintain coherent temporal history at every stage.
  std::array<std::array<GpuImage, 2>, kMaxPasses> history{};
  std::array<vk::Buffer, kMaxPasses> paramBuffers{};

  // Reusable host-visible staging buffers for RGBA16F color and RGBA16F motion.
  vk::Buffer colorStaging{};
  vk::Buffer motionStaging{};

  uint32_t frameIndex = 0;
  uint32_t framesSinceReset = 0;
  uint32_t lastPassCount = 0;
  double lastGpuMs = 0.0;

  Engine(const char* modelDir, const char* kernelDir, const char* viewerShaders)
      : viewerShaderDir(viewerShaders) {
    context = std::make_unique<vk::Context>();
    model = std::make_unique<nr::Model>(*context, modelDir, false);
    kernels = std::make_unique<nr::Kernels>(*context, kernelDir);
    kernels->setSiluTable(ref::siluTable());
    const nr::Tensor& blend = model->tensor(70, 0, "blend_scale");
    blendScale = blend.byteLength >= 2
                     ? num::f16ToF32((uint16_t)(blend.bytes[0] | (blend.bytes[1] << 8)))
                     : 1.0f;

    VkDevice dev = context->device();
    VkSamplerCreateInfo samplerInfo{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    samplerInfo.magFilter = samplerInfo.minFilter = VK_FILTER_LINEAR;
    samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    samplerInfo.addressModeU = samplerInfo.addressModeV = samplerInfo.addressModeW =
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    samplerInfo.maxLod = 1.0f;
    VK_CHECK(vkCreateSampler(dev, &samplerInfo, nullptr, &linearSampler));
    samplerInfo.magFilter = samplerInfo.minFilter = VK_FILTER_NEAREST;
    VK_CHECK(vkCreateSampler(dev, &samplerInfo, nullptr, &nearestSampler));

    VkDescriptorSetLayoutBinding bindings[7] = {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {4, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {6, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layoutInfo.bindingCount = 7;
    layoutInfo.pBindings = bindings;
    VK_CHECK(vkCreateDescriptorSetLayout(dev, &layoutInfo, nullptr, &computeSetLayout));

    VkPipelineLayoutCreateInfo plInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plInfo.setLayoutCount = 1;
    plInfo.pSetLayouts = &computeSetLayout;
    VK_CHECK(vkCreatePipelineLayout(dev, &plInfo, nullptr, &computeLayout));

    preprocessPipeline = loadPipeline(viewerShaderDir + "/nr_preprocess.comp.spv");
    compositePipeline = loadPipeline(viewerShaderDir + "/nr_viewer_composite.comp.spv");

    VkDescriptorPoolSize poolSizes[4] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kMaxPasses * 12},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kMaxPasses * 4},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, kMaxPasses * 4},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, kMaxPasses * 8},
    };
    VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    poolInfo.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    poolInfo.maxSets = kMaxPasses * 4;
    poolInfo.poolSizeCount = 4;
    poolInfo.pPoolSizes = poolSizes;
    VK_CHECK(vkCreateDescriptorPool(dev, &poolInfo, nullptr, &descPool));

    for (auto& buf : paramBuffers) {
      buf = context->createBuffer(
          sizeof(ParamsBlock), true, "dlss5 params",
          VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    }
  }

  ~Engine() {
    if (context) {
      vkDeviceWaitIdle(context->device());
      destroySized();
      VkDevice dev = context->device();
      for (auto& buf : paramBuffers) context->destroyBuffer(buf);
      if (descPool) vkDestroyDescriptorPool(dev, descPool, nullptr);
      if (preprocessPipeline) vkDestroyPipeline(dev, preprocessPipeline, nullptr);
      if (compositePipeline) vkDestroyPipeline(dev, compositePipeline, nullptr);
      if (computeLayout) vkDestroyPipelineLayout(dev, computeLayout, nullptr);
      if (computeSetLayout) vkDestroyDescriptorSetLayout(dev, computeSetLayout, nullptr);
      if (linearSampler) vkDestroySampler(dev, linearSampler, nullptr);
      if (nearestSampler) vkDestroySampler(dev, nearestSampler, nullptr);
      kernels.reset();
      model.reset();
      context.reset();
    }
  }

  VkPipeline loadPipeline(const std::string& spvPath) {
    VkShaderModule module = context->loadShaderModule(spvPath);
    VkComputePipelineCreateInfo info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    info.stage.module = module;
    info.stage.pName = "main";
    info.layout = computeLayout;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VK_CHECK(vkCreateComputePipelines(context->device(), VK_NULL_HANDLE, 1, &info, nullptr, &pipeline));
    return pipeline;
  }

  GpuImage createImage(uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage) {
    VkDevice dev = context->device();
    GpuImage img{};
    img.format = fmt;
    VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    info.imageType = VK_IMAGE_TYPE_2D;
    info.format = fmt;
    info.extent = {w, h, 1};
    info.mipLevels = 1;
    info.arrayLayers = 1;
    info.samples = VK_SAMPLE_COUNT_1_BIT;
    info.tiling = VK_IMAGE_TILING_OPTIMAL;
    info.usage = usage;
    info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VK_CHECK(vkCreateImage(dev, &info, nullptr, &img.image));

    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(dev, img.image, &req);
    VkPhysicalDeviceMemoryProperties props{};
    vkGetPhysicalDeviceMemoryProperties(context->physical(), &props);
    uint32_t memType = UINT32_MAX;
    for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
      if ((req.memoryTypeBits & (1u << i)) &&
          (props.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
        memType = i;
        break;
      }
    }
    if (memType == UINT32_MAX) throw std::runtime_error("no device-local memory for DLSS 5 image");
    VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    alloc.allocationSize = req.size;
    alloc.memoryTypeIndex = memType;
    VK_CHECK(vkAllocateMemory(dev, &alloc, nullptr, &img.memory));
    VK_CHECK(vkBindImageMemory(dev, img.image, img.memory, 0));

    VkImageViewCreateInfo viewInfo{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    viewInfo.image = img.image;
    viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format = fmt;
    viewInfo.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VK_CHECK(vkCreateImageView(dev, &viewInfo, nullptr, &img.view));
    return img;
  }

  void destroyImage(GpuImage& img) {
    VkDevice dev = context->device();
    if (img.view) vkDestroyImageView(dev, img.view, nullptr);
    if (img.image) vkDestroyImage(dev, img.image, nullptr);
    if (img.memory) vkFreeMemory(dev, img.memory, nullptr);
    img = GpuImage{};
  }

  void destroySized() {
    if (!context) return;
    vkDeviceWaitIdle(context->device());
    graph.reset();
    features = nullptr;
    destroyImage(pingColor);
    destroyImage(pongColor);
    destroyImage(motionImg);
    for (auto& pair : history) {
      destroyImage(pair[0]);
      destroyImage(pair[1]);
    }
    context->destroyBuffer(colorStaging);
    context->destroyBuffer(motionStaging);
    width = 0;
    height = 0;
    framesSinceReset = 0;
  }

  void ensureSize(uint32_t w, uint32_t h) {
    if (w == width && h == height && graph) return;
    destroySized();
    if (w < 33 || h < 33) {
      throw std::runtime_error("DLSS 5 requires dimensions >= 33x33");
    }
    width = w;
    height = h;
    geometry = nr::Geometry::fromValid(w, h);
    nr::Graph::Options opts{};
    opts.fusedBlocks = true;
    graph = std::make_unique<nr::Graph>(*context, *model, *kernels, geometry, opts);
    features = graph->allocate("inputFeatures", geometry.fullWidth * geometry.fullHeight, 16, nr::Format::F32);

    const VkImageUsageFlags colorUsage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
                                         VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    pingColor = createImage(w, h, VK_FORMAT_R16G16B16A16_SFLOAT, colorUsage);
    pongColor = createImage(w, h, VK_FORMAT_R16G16B16A16_SFLOAT, colorUsage);
    motionImg = createImage(w, h, VK_FORMAT_R16G16B16A16_SFLOAT,
                            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    for (auto& pair : history) {
      pair[0] = createImage(w, h, VK_FORMAT_R16G16B16A16_SFLOAT,
                            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
      pair[1] = createImage(w, h, VK_FORMAT_R16G16B16A16_SFLOAT,
                            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    }
    VkDeviceSize imageBytes = (VkDeviceSize)w * h * 8;
    colorStaging = context->createBuffer(
        imageBytes, true, "dlss5 color staging",
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    motionStaging = context->createBuffer(
        imageBytes, true, "dlss5 motion staging",
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT);

    // Initialize history and motion images to known layouts/zeros.
    VkCommandBuffer cmd = context->beginCommands();
    VkClearColorValue zero{};
    VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    auto clearToReadOnly = [&](GpuImage& img) {
      transition(cmd, img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0,
                 VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
      vkCmdClearColorImage(cmd, img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1, &range);
      transition(cmd, img, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_TRANSFER_BIT,
                 VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
    };
    clearToReadOnly(motionImg);
    for (auto& pair : history) {
      clearToReadOnly(pair[0]);
      clearToReadOnly(pair[1]);
    }
    context->endAndSubmit(cmd, true);
    framesSinceReset = 0;
  }

  void transition(VkCommandBuffer cmd, GpuImage& img, VkImageLayout nextLayout,
                  VkPipelineStageFlags srcStage, VkAccessFlags srcAccess,
                  VkPipelineStageFlags dstStage, VkAccessFlags dstAccess) {
    if (img.layout == nextLayout) return;
    VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    barrier.srcAccessMask = srcAccess;
    barrier.dstAccessMask = dstAccess;
    barrier.oldLayout = img.layout;
    barrier.newLayout = nextLayout;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = img.image;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(cmd, srcStage, dstStage, 0, 0, nullptr, 0, nullptr, 1, &barrier);
    img.layout = nextLayout;
  }

  VkDescriptorSet bindPassSet(GpuImage& colorIn, GpuImage& histPrev, GpuImage& motion,
                              const vk::Buffer& storageBuf, const vk::Buffer& paramBuf,
                              GpuImage& colorOut, GpuImage& histNext) {
    VkDescriptorSetAllocateInfo allocInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    allocInfo.descriptorPool = descPool;
    allocInfo.descriptorSetCount = 1;
    allocInfo.pSetLayouts = &computeSetLayout;
    VkDescriptorSet set = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateDescriptorSets(context->device(), &allocInfo, &set));

    VkDescriptorImageInfo colorInfo{nearestSampler, colorIn.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo prevInfo{linearSampler, histPrev.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo motionInfo{nearestSampler, motion.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorBufferInfo bufInfo{storageBuf.buffer, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo uboInfo{paramBuf.buffer, 0, sizeof(ParamsBlock)};
    VkDescriptorImageInfo outInfo{VK_NULL_HANDLE, colorOut.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo nextInfo{VK_NULL_HANDLE, histNext.view, VK_IMAGE_LAYOUT_GENERAL};

    VkWriteDescriptorSet writes[7]{};
    for (uint32_t i = 0; i < 7; ++i) {
      writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      writes[i].dstSet = set;
      writes[i].dstBinding = i;
      writes[i].descriptorCount = 1;
    }
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; writes[0].pImageInfo = &colorInfo;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; writes[1].pImageInfo = &prevInfo;
    writes[2].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; writes[2].pImageInfo = &motionInfo;
    writes[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; writes[3].pBufferInfo = &bufInfo;
    writes[4].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER; writes[4].pBufferInfo = &uboInfo;
    writes[5].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE; writes[5].pImageInfo = &outInfo;
    writes[6].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE; writes[6].pImageInfo = &nextInfo;
    vkUpdateDescriptorSets(context->device(), 7, writes, 0, nullptr);
    return set;
  }
};

}  // namespace

extern "C" {

struct Dlss5RunParams {
  uint32_t width;
  uint32_t height;
  uint32_t passes;
  uint32_t style;            // 0 = off, 1 = natural, 2 = cinematic
  float intensity;
  float local_tone;
  float local_structure;
  float skin_structure;
  float paper_white;
  float color_strength;
  uint32_t auto_mask;
  uint32_t temporal;
  uint32_t reset_history;
  uint32_t has_motion;
};

DLSS5_API const char* dlss5_last_error() { return g_lastError.c_str(); }

DLSS5_API void* dlss5_create(const char* model_dir, const char* kernel_dir, const char* viewer_shader_dir) {
  try {
    return new Engine(model_dir, kernel_dir, viewer_shader_dir);
  } catch (const std::exception& e) {
    setError(e.what());
    return nullptr;
  }
}

DLSS5_API void dlss5_destroy(void* handle) {
  delete static_cast<Engine*>(handle);
}

DLSS5_API const char* dlss5_device_name(void* handle) {
  if (!handle) return "";
  return static_cast<Engine*>(handle)->context->deviceName().c_str();
}

DLSS5_API void dlss5_reset_history(void* handle) {
  if (!handle) return;
  static_cast<Engine*>(handle)->framesSinceReset = 0;
}

DLSS5_API double dlss5_last_ms(void* handle) {
  if (!handle) return 0.0;
  return static_cast<Engine*>(handle)->lastGpuMs;
}

// Runs `params->passes` (1..=8) sequential DLSS 5 Neural Rendering passes on
// `rgba16f_color` in-place (width * height * 8 bytes). Optional `rgba16f_motion`
// holds (prev_uv - curr_uv, valid_flag, 0) in RGBA16F.
DLSS5_API int32_t dlss5_run(void* handle, uint8_t* rgba16f_color, const uint8_t* rgba16f_motion,
                            const Dlss5RunParams* params) {
  if (!handle || !rgba16f_color || !params) {
    setError("null argument to dlss5_run");
    return -1;
  }
  Engine* eng = static_cast<Engine*>(handle);
  try {
    auto t0 = std::chrono::high_resolution_clock::now();
    eng->ensureSize(params->width, params->height);
    const uint32_t passes = std::clamp(params->passes, 1u, kMaxPasses);
    if (params->reset_history || passes != eng->lastPassCount) {
      eng->framesSinceReset = 0;
    }
    eng->lastPassCount = passes;

    const VkDeviceSize imageBytes = (VkDeviceSize)eng->width * eng->height * 8;
    std::memcpy(eng->colorStaging.mapped, rgba16f_color, imageBytes);
    if (params->has_motion && rgba16f_motion) {
      std::memcpy(eng->motionStaging.mapped, rgba16f_motion, imageBytes);
    }

    VK_CHECK(vkResetDescriptorPool(eng->context->device(), eng->descPool, 0));
    eng->context->resetDescriptorPool();

    const uint32_t parity = eng->frameIndex & 1u;
    const uint32_t prevParity = parity ^ 1u;
    const bool useHistory = params->temporal != 0 && params->has_motion != 0 && eng->framesSinceReset > 0;

    VkCommandBuffer cmd = eng->context->beginCommands();
    struct CmdGuard {
      VkCommandBuffer buf;
      bool active;
      ~CmdGuard() {
        if (active && buf != VK_NULL_HANDLE) {
          vkEndCommandBuffer(buf);
        }
      }
    } cmdGuard{cmd, true};

    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {eng->width, eng->height, 1};

    // Upload input color to pingColor.
    eng->transition(cmd, eng->pingColor, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0,
                    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    vkCmdCopyBufferToImage(cmd, eng->colorStaging.buffer, eng->pingColor.image,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    eng->transition(cmd, eng->pingColor, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);

    if (params->has_motion && rgba16f_motion) {
      eng->transition(cmd, eng->motionImg, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT,
                      VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
      vkCmdCopyBufferToImage(cmd, eng->motionStaging.buffer, eng->motionImg.image,
                             VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
      eng->transition(cmd, eng->motionImg, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                      VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
    }

    GpuImage* srcColor = &eng->pingColor;
    GpuImage* dstColor = &eng->pongColor;

    for (uint32_t p = 0; p < passes; ++p) {
      ParamsBlock block{};
      block.fullWidth = eng->geometry.fullWidth;
      block.fullHeight = eng->geometry.fullHeight;
      block.validWidth = eng->width;
      block.validHeight = eng->height;
      block.sourceWidth = eng->width;
      block.sourceHeight = eng->height;
      block.autoMask = params->auto_mask ? 1.0f : 0.0f;
      block.paperWhite = params->paper_white > 0.05f ? params->paper_white : 1.0f;
      block.colorStrength = std::clamp(params->color_strength, 0.0f, 1.0f);
      block.intensity = std::clamp(params->intensity, 0.0f, 1.0f);
      block.localTone = std::clamp(params->local_tone, 0.0f, 1.0f);
      block.localStructure = std::clamp(params->local_structure, 0.0f, 1.0f);
      block.skinStructure = params->skin_structure;
      block.style = static_cast<float>(params->style);
      block.historyValid = useHistory ? 1u : 0u;
      // Distinct deterministic seed per pass so multi-application injects fresh
      // stochastic detail at each chained pass.
      block.seed = (eng->frameIndex + 1u) ^ (p * 0x9e3779b9u);
      block.nrEnabled = 1u;
      block.blendScale = eng->blendScale;
      block.styleMode = 0u;
      std::memcpy(eng->paramBuffers[p].mapped, &block, sizeof(ParamsBlock));

      GpuImage& histPrev = eng->history[p][prevParity];
      GpuImage& histNext = eng->history[p][parity];

      eng->transition(cmd, *srcColor, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
      eng->transition(cmd, histPrev, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
      eng->transition(cmd, *dstColor, VK_IMAGE_LAYOUT_GENERAL,
                      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT,
                      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
      eng->transition(cmd, histNext, VK_IMAGE_LAYOUT_GENERAL,
                      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT,
                      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);

      // 1. Preprocess: scene HDR + history + motion -> inputFeatures[fullH*fullW][16]
      VkDescriptorSet preSet = eng->bindPassSet(*srcColor, histPrev, eng->motionImg,
                                                eng->features->buffer, eng->paramBuffers[p],
                                                *dstColor, histNext);
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, eng->preprocessPipeline);
      vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, eng->computeLayout, 0, 1, &preSet, 0, nullptr);
      vkCmdDispatch(cmd, (eng->geometry.fullWidth + 7) / 8, (eng->geometry.fullHeight + 7) / 8, 1);
      eng->context->computeBarrier(cmd);

      // 2. Neural network: 71-block FP8 Swin/ViT U-Net -> head[fullH*fullW][4]
      eng->graph->record(cmd, *eng->features);
      eng->context->computeBarrier(cmd);

      // 3. Composite: linear HDR upgrade + history update -> dstColor (RGBA16F)
      VkDescriptorSet compSet = eng->bindPassSet(*srcColor, histPrev, eng->motionImg,
                                                 eng->graph->head().buffer, eng->paramBuffers[p],
                                                 *dstColor, histNext);
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, eng->compositePipeline);
      vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, eng->computeLayout, 0, 1, &compSet, 0, nullptr);
      vkCmdDispatch(cmd, (eng->width + 7) / 8, (eng->height + 7) / 8, 1);
      eng->context->computeBarrier(cmd);

      std::swap(srcColor, dstColor);
    }

    // Final output is in `srcColor` after the last swap.
    eng->transition(cmd, *srcColor, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    vkCmdCopyImageToBuffer(cmd, srcColor->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           eng->colorStaging.buffer, 1, &region);
    cmdGuard.active = false;
    eng->context->endAndSubmit(cmd, true);

    std::memcpy(rgba16f_color, eng->colorStaging.mapped, imageBytes);
    ++eng->frameIndex;
    ++eng->framesSinceReset;

    if (eng->kernels->chainTimeouts().waits != 0) {
      nr::Kernels::setChainEnabled(false);
      eng->kernels->resetChainTimeouts();
      uint32_t w = eng->width, h = eng->height;
      eng->destroySized();
      eng->ensureSize(w, h);
    }

    eng->lastGpuMs =
        std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
    return 0;
  } catch (const std::exception& e) {
    setError(e.what());
    return -1;
  }
}

}  // extern "C"
