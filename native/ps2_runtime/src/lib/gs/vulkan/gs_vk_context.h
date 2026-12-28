#pragma once

#include <vulkan/vulkan.h>

#include <array>
#include <cstdint>

#include "gs_vk_types.h"

namespace ps2_gs_vk {

struct BufferAllocation {
  VkBuffer buffer = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  void* mapped = nullptr;
  VkDeviceSize size = 0u;
  bool hostCoherent = false;
};

struct FrameSlot {
  VkCommandPool cmdPool = VK_NULL_HANDLE;
  VkCommandBuffer cmdBuf = VK_NULL_HANDLE;
  VkFence fence = VK_NULL_HANDLE;
  VkDescriptorSet descSet = VK_NULL_HANDLE;

  BufferAllocation vertexBuf{};
  BufferAllocation drawStateBuf{};
  BufferAllocation uploadStagingBuf{};
  BufferAllocation clutOpsBuf{};
  BufferAllocation presentReadbackBuf{};

  bool submitted = false;
  bool hasPresent = false;
  uint32_t presentWidth = 0u;
  uint32_t presentHeight = 0u;
  uint32_t presentDisplayFbp = 0u;
  uint32_t presentSourceFbp = 0u;
  bool presentUsedPreferred = false;
  uint64_t presentVsyncTick = 0u;
  uint64_t presentSeq = 0u;
};

class VkContext {
 public:
  VkContext() = default;
  ~VkContext();

  VkContext(const VkContext&) = delete;
  VkContext& operator=(const VkContext&) = delete;

  bool initialize();
  void shutdown();
  bool isReady() const { return m_device != VK_NULL_HANDLE; }

  VkDevice device() const { return m_device; }
  VkQueue queue() const { return m_queue; }
  uint32_t queueFamily() const { return m_queueFamily; }
  VkPhysicalDevice physicalDevice() const { return m_physDevice; }

  const BufferAllocation& vramBuf() const { return m_vramBuf; }
  const BufferAllocation& l2lScratchBuf() const { return m_l2lScratchBuf; }
  const BufferAllocation& hwClutBuf() const { return m_hwClutBuf; }
  const BufferAllocation& clutSnapshotsBuf() const {
    return m_clutSnapshotsBuf;
  }
  const BufferAllocation& vramTransferBuf() const { return m_vramTransferBuf; }

  FrameSlot& slot(uint32_t index) { return m_slots[index % kFramesInFlight]; }
  const FrameSlot& slot(uint32_t index) const {
    return m_slots[index % kFramesInFlight];
  }

  bool createBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
                    VkMemoryPropertyFlags preferredProps,
                    VkMemoryPropertyFlags requiredProps, bool mapMemory,
                    BufferAllocation& outBuf);
  void destroyBuffer(BufferAllocation& buf);
  void invalidateMappedRange(const BufferAllocation& buf, VkDeviceSize offset,
                             VkDeviceSize size) const;
  void flushMappedRange(const BufferAllocation& buf, VkDeviceSize offset,
                        VkDeviceSize size) const;

 private:
  bool pickPhysicalDevice();
  uint32_t findMemoryType(uint32_t typeBits, VkMemoryPropertyFlags props) const;
  bool createDeviceResources();

  VkInstance m_instance = VK_NULL_HANDLE;
  VkPhysicalDevice m_physDevice = VK_NULL_HANDLE;
  VkDevice m_device = VK_NULL_HANDLE;
  VkQueue m_queue = VK_NULL_HANDLE;
  uint32_t m_queueFamily = UINT32_MAX;
  VkPhysicalDeviceMemoryProperties m_memProps{};
  VkDeviceSize m_nonCoherentAtomSize = 1u;

  BufferAllocation m_vramBuf{};
  BufferAllocation m_l2lScratchBuf{};
  BufferAllocation m_hwClutBuf{};
  BufferAllocation m_clutSnapshotsBuf{};
  BufferAllocation m_vramTransferBuf{};
  std::array<FrameSlot, kFramesInFlight> m_slots{};
};

}  // namespace ps2_gs_vk
