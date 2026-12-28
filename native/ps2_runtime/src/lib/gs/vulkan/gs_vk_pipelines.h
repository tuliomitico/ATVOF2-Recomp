#pragma once

#include <vulkan/vulkan.h>

#include <cstddef>
#include <cstdint>

namespace ps2_gs_vk {

class VkContext;

class VkPipelines {
 public:
  VkPipelines() = default;
  ~VkPipelines();

  VkPipelines(const VkPipelines&) = delete;
  VkPipelines& operator=(const VkPipelines&) = delete;

  bool initialize(VkContext& ctx);
  void shutdown(VkDevice device);

  VkPipelineLayout layout() const { return m_pipelineLayout; }
  VkPipeline rasterTriPipeline() const { return m_rasterTriPipeline; }
  VkPipeline rasterLinePipeline() const { return m_rasterLinePipeline; }
  VkPipeline uploadPipeline() const { return m_uploadPipeline; }
  VkPipeline clutLoadPipeline() const { return m_clutLoadPipeline; }
  VkPipeline blitL2LPipeline() const { return m_blitL2LPipeline; }
  VkPipeline clearPipeline() const { return m_clearPipeline; }
  VkPipeline presentPipeline() const { return m_presentPipeline; }
  VkPipeline readbackL2HPipeline() const { return m_readbackL2HPipeline; }

 private:
  VkShaderModule createShaderModule(VkDevice device, const uint32_t* code,
                                    size_t wordCount) const;
  bool createComputePipeline(VkDevice device, const uint32_t* code,
                             size_t wordCount, VkPipeline& outPipeline);
  bool createRasterPipelines(VkDevice device);
  bool createDescriptors(VkContext& ctx);

  VkDevice m_device = VK_NULL_HANDLE;
  VkDescriptorSetLayout m_descLayout = VK_NULL_HANDLE;
  VkDescriptorPool m_descPool = VK_NULL_HANDLE;
  VkPipelineLayout m_pipelineLayout = VK_NULL_HANDLE;

  VkPipeline m_rasterTriPipeline = VK_NULL_HANDLE;
  VkPipeline m_rasterLinePipeline = VK_NULL_HANDLE;
  VkPipeline m_uploadPipeline = VK_NULL_HANDLE;
  VkPipeline m_clutLoadPipeline = VK_NULL_HANDLE;
  VkPipeline m_blitL2LPipeline = VK_NULL_HANDLE;
  VkPipeline m_clearPipeline = VK_NULL_HANDLE;
  VkPipeline m_presentPipeline = VK_NULL_HANDLE;
  VkPipeline m_readbackL2HPipeline = VK_NULL_HANDLE;
};

}  // namespace ps2_gs_vk
