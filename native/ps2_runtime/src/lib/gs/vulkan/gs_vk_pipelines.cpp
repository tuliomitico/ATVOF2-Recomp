#include "gs_vk_pipelines.h"

#include <array>
#include <cstddef>

#include "gs_vk_context.h"
#include "gs_vk_types.h"

// Embedded SPIR-V shaders generated at CMake build time.
#include "gs_blit_l2l_comp.spv.h"
#include "gs_clear_comp.spv.h"
#include "gs_clut_load_comp.spv.h"
#include "gs_present_comp.spv.h"
#include "gs_raster_frag.spv.h"
#include "gs_raster_vert.spv.h"
#include "gs_readback_l2h_comp.spv.h"
#include "gs_upload_comp.spv.h"

namespace ps2_gs_vk {

namespace {
constexpr uint32_t kMaxPushConstantBytes = 128u;
constexpr uint32_t kStorageBindingCount = 8u;
}  // namespace

VkPipelines::~VkPipelines() {
  if (m_device != VK_NULL_HANDLE) {
    shutdown(m_device);
  }
}

VkShaderModule VkPipelines::createShaderModule(VkDevice device,
                                               const uint32_t* code,
                                               size_t wordCount) const {
  VkShaderModuleCreateInfo info{};
  info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
  info.codeSize = wordCount * sizeof(uint32_t);
  info.pCode = code;
  VkShaderModule mod = VK_NULL_HANDLE;
  if (vkCreateShaderModule(device, &info, nullptr, &mod) != VK_SUCCESS) {
    return VK_NULL_HANDLE;
  }
  return mod;
}

bool VkPipelines::createDescriptors(VkContext& ctx) {
  VkDevice device = ctx.device();
  std::array<VkDescriptorSetLayoutBinding, kStorageBindingCount> bindings{};
  for (uint32_t i = 0u; i < kStorageBindingCount; ++i) {
    bindings[i].binding = i;
    bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[i].descriptorCount = 1u;
    bindings[i].stageFlags =
        VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
  }

  VkDescriptorSetLayoutCreateInfo layoutInfo{};
  layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  layoutInfo.bindingCount = static_cast<uint32_t>(bindings.size());
  layoutInfo.pBindings = bindings.data();
  if (vkCreateDescriptorSetLayout(device, &layoutInfo, nullptr,
                                  &m_descLayout) != VK_SUCCESS) {
    return false;
  }

  VkPushConstantRange pushRange{};
  pushRange.stageFlags = VK_SHADER_STAGE_VERTEX_BIT |
                         VK_SHADER_STAGE_FRAGMENT_BIT |
                         VK_SHADER_STAGE_COMPUTE_BIT;
  pushRange.offset = 0u;
  pushRange.size = kMaxPushConstantBytes;

  VkPipelineLayoutCreateInfo plInfo{};
  plInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  plInfo.setLayoutCount = 1u;
  plInfo.pSetLayouts = &m_descLayout;
  plInfo.pushConstantRangeCount = 1u;
  plInfo.pPushConstantRanges = &pushRange;
  if (vkCreatePipelineLayout(device, &plInfo, nullptr, &m_pipelineLayout) !=
      VK_SUCCESS) {
    return false;
  }

  VkDescriptorPoolSize poolSize{};
  poolSize.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  poolSize.descriptorCount = kStorageBindingCount * kFramesInFlight;

  VkDescriptorPoolCreateInfo poolInfo{};
  poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  poolInfo.maxSets = kFramesInFlight;
  poolInfo.poolSizeCount = 1u;
  poolInfo.pPoolSizes = &poolSize;
  if (vkCreateDescriptorPool(device, &poolInfo, nullptr, &m_descPool) !=
      VK_SUCCESS) {
    return false;
  }

  std::array<VkDescriptorSetLayout, kFramesInFlight> layouts{};
  layouts.fill(m_descLayout);
  std::array<VkDescriptorSet, kFramesInFlight> sets{};
  VkDescriptorSetAllocateInfo allocInfo{};
  allocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  allocInfo.descriptorPool = m_descPool;
  allocInfo.descriptorSetCount = kFramesInFlight;
  allocInfo.pSetLayouts = layouts.data();
  if (vkAllocateDescriptorSets(device, &allocInfo, sets.data()) != VK_SUCCESS) {
    return false;
  }

  for (uint32_t s = 0u; s < kFramesInFlight; ++s) {
    FrameSlot& slot = ctx.slot(s);
    slot.descSet = sets[s];

    std::array<VkDescriptorBufferInfo, kStorageBindingCount> bufInfos{};
    bufInfos[0] = {ctx.vramBuf().buffer, 0u, ctx.vramBuf().size};
    bufInfos[1] = {ctx.l2lScratchBuf().buffer, 0u, ctx.l2lScratchBuf().size};
    bufInfos[2] = {ctx.hwClutBuf().buffer, 0u, ctx.hwClutBuf().size};
    bufInfos[3] = {ctx.clutSnapshotsBuf().buffer, 0u,
                   ctx.clutSnapshotsBuf().size};
    bufInfos[4] = {slot.drawStateBuf.buffer, 0u, slot.drawStateBuf.size};
    bufInfos[5] = {slot.uploadStagingBuf.buffer, 0u,
                   slot.uploadStagingBuf.size};
    bufInfos[6] = {slot.presentReadbackBuf.buffer, 0u,
                   slot.presentReadbackBuf.size};
    bufInfos[7] = {slot.clutOpsBuf.buffer, 0u, slot.clutOpsBuf.size};

    std::array<VkWriteDescriptorSet, kStorageBindingCount> writes{};
    for (uint32_t i = 0u; i < kStorageBindingCount; ++i) {
      writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      writes[i].dstSet = slot.descSet;
      writes[i].dstBinding = i;
      writes[i].descriptorCount = 1u;
      writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[i].pBufferInfo = &bufInfos[i];
    }
    vkUpdateDescriptorSets(device, static_cast<uint32_t>(writes.size()),
                           writes.data(), 0u, nullptr);
  }
  return true;
}

bool VkPipelines::createComputePipeline(VkDevice device, const uint32_t* code,
                                        size_t wordCount,
                                        VkPipeline& outPipeline) {
  VkShaderModule mod = createShaderModule(device, code, wordCount);
  if (mod == VK_NULL_HANDLE) return false;

  VkComputePipelineCreateInfo info{};
  info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  info.stage.module = mod;
  info.stage.pName = "main";
  info.layout = m_pipelineLayout;

  const VkResult res = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1u,
                                                &info, nullptr, &outPipeline);
  vkDestroyShaderModule(device, mod, nullptr);
  return res == VK_SUCCESS;
}

bool VkPipelines::createRasterPipelines(VkDevice device) {
  VkShaderModule vertMod = createShaderModule(
      device, spirv::kGsRasterVert, std::size(spirv::kGsRasterVert));
  VkShaderModule fragMod = createShaderModule(
      device, spirv::kGsRasterFrag, std::size(spirv::kGsRasterFrag));
  if (vertMod == VK_NULL_HANDLE || fragMod == VK_NULL_HANDLE) {
    if (vertMod != VK_NULL_HANDLE) vkDestroyShaderModule(device, vertMod, nullptr);
    if (fragMod != VK_NULL_HANDLE) vkDestroyShaderModule(device, fragMod, nullptr);
    return false;
  }

  VkPipelineShaderStageCreateInfo stages[2]{};
  stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
  stages[0].module = vertMod;
  stages[0].pName = "main";
  stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
  stages[1].module = fragMod;
  stages[1].pName = "main";

  VkVertexInputBindingDescription binding{};
  binding.binding = 0u;
  binding.stride = sizeof(GpuVertex);
  binding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

  std::array<VkVertexInputAttributeDescription, 6> attrs{};
  attrs[0] = {0u, 0u, VK_FORMAT_R32G32_SFLOAT, offsetof(GpuVertex, px)};
  attrs[1] = {1u, 0u, VK_FORMAT_R32G32B32_SFLOAT, offsetof(GpuVertex, s)};
  attrs[2] = {2u, 0u, VK_FORMAT_R32_SFLOAT, offsetof(GpuVertex, zDelta)};
  attrs[3] = {3u, 0u, VK_FORMAT_R32_UINT, offsetof(GpuVertex, zBase)};
  attrs[4] = {4u, 0u, VK_FORMAT_R32_UINT, offsetof(GpuVertex, rgba)};
  attrs[5] = {5u, 0u, VK_FORMAT_R32_UINT, offsetof(GpuVertex, drawIdFog)};

  VkPipelineVertexInputStateCreateInfo vertexInput{};
  vertexInput.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
  vertexInput.vertexBindingDescriptionCount = 1u;
  vertexInput.pVertexBindingDescriptions = &binding;
  vertexInput.vertexAttributeDescriptionCount =
      static_cast<uint32_t>(attrs.size());
  vertexInput.pVertexAttributeDescriptions = attrs.data();

  VkPipelineViewportStateCreateInfo viewport{};
  viewport.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
  viewport.viewportCount = 1u;
  viewport.scissorCount = 1u;

  VkPipelineRasterizationStateCreateInfo raster{};
  raster.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
  raster.polygonMode = VK_POLYGON_MODE_FILL;
  raster.cullMode = VK_CULL_MODE_NONE;
  raster.frontFace = VK_FRONT_FACE_CLOCKWISE;
  raster.lineWidth = 1.0f;

  VkPipelineMultisampleStateCreateInfo msaa{};
  msaa.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
  msaa.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

  VkPipelineColorBlendStateCreateInfo blend{};
  blend.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
  blend.attachmentCount = 0u;

  VkDynamicState dynStates[2] = {VK_DYNAMIC_STATE_VIEWPORT,
                                 VK_DYNAMIC_STATE_SCISSOR};
  VkPipelineDynamicStateCreateInfo dynamic{};
  dynamic.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
  dynamic.dynamicStateCount = 2u;
  dynamic.pDynamicStates = dynStates;

  // Attachmentless dynamic rendering (0 color, no depth/stencil attachments).
  VkPipelineRenderingCreateInfo rendering{};
  rendering.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
  rendering.colorAttachmentCount = 0u;

  auto buildTopology = [&](VkPrimitiveTopology topo,
                           VkPipeline& outPipe) -> bool {
    VkPipelineInputAssemblyStateCreateInfo ia{};
    ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ia.topology = topo;

    VkGraphicsPipelineCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    info.pNext = &rendering;
    info.stageCount = 2u;
    info.pStages = stages;
    info.pVertexInputState = &vertexInput;
    info.pInputAssemblyState = &ia;
    info.pViewportState = &viewport;
    info.pRasterizationState = &raster;
    info.pMultisampleState = &msaa;
    info.pColorBlendState = &blend;
    info.pDynamicState = &dynamic;
    info.layout = m_pipelineLayout;
    return vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1u, &info, nullptr,
                                     &outPipe) == VK_SUCCESS;
  };

  const bool okTri =
      buildTopology(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, m_rasterTriPipeline);
  const bool okLine =
      buildTopology(VK_PRIMITIVE_TOPOLOGY_LINE_LIST, m_rasterLinePipeline);

  vkDestroyShaderModule(device, vertMod, nullptr);
  vkDestroyShaderModule(device, fragMod, nullptr);
  return okTri && okLine;
}

bool VkPipelines::initialize(VkContext& ctx) {
  m_device = ctx.device();
  if (!createDescriptors(ctx)) return false;
  if (!createRasterPipelines(m_device)) return false;
  if (!createComputePipeline(m_device, spirv::kGsUploadComp,
                             std::size(spirv::kGsUploadComp),
                             m_uploadPipeline)) {
    return false;
  }
  if (!createComputePipeline(m_device, spirv::kGsClutLoadComp,
                             std::size(spirv::kGsClutLoadComp),
                             m_clutLoadPipeline)) {
    return false;
  }
  if (!createComputePipeline(m_device, spirv::kGsBlitL2LComp,
                             std::size(spirv::kGsBlitL2LComp),
                             m_blitL2LPipeline)) {
    return false;
  }
  if (!createComputePipeline(m_device, spirv::kGsClearComp,
                             std::size(spirv::kGsClearComp),
                             m_clearPipeline)) {
    return false;
  }
  if (!createComputePipeline(m_device, spirv::kGsPresentComp,
                             std::size(spirv::kGsPresentComp),
                             m_presentPipeline)) {
    return false;
  }
  if (!createComputePipeline(m_device, spirv::kGsReadbackL2HComp,
                             std::size(spirv::kGsReadbackL2HComp),
                             m_readbackL2HPipeline)) {
    return false;
  }
  return true;
}

void VkPipelines::shutdown(VkDevice device) {
  if (device == VK_NULL_HANDLE) return;
  auto destroyPipe = [&](VkPipeline& p) {
    if (p != VK_NULL_HANDLE) {
      vkDestroyPipeline(device, p, nullptr);
      p = VK_NULL_HANDLE;
    }
  };
  destroyPipe(m_readbackL2HPipeline);
  destroyPipe(m_presentPipeline);
  destroyPipe(m_clearPipeline);
  destroyPipe(m_blitL2LPipeline);
  destroyPipe(m_clutLoadPipeline);
  destroyPipe(m_uploadPipeline);
  destroyPipe(m_rasterLinePipeline);
  destroyPipe(m_rasterTriPipeline);

  if (m_pipelineLayout != VK_NULL_HANDLE) {
    vkDestroyPipelineLayout(device, m_pipelineLayout, nullptr);
    m_pipelineLayout = VK_NULL_HANDLE;
  }
  if (m_descPool != VK_NULL_HANDLE) {
    vkDestroyDescriptorPool(device, m_descPool, nullptr);
    m_descPool = VK_NULL_HANDLE;
  }
  if (m_descLayout != VK_NULL_HANDLE) {
    vkDestroyDescriptorSetLayout(device, m_descLayout, nullptr);
    m_descLayout = VK_NULL_HANDLE;
  }
  m_device = VK_NULL_HANDLE;
}

}  // namespace ps2_gs_vk
