#include "gs_vk_context.h"

#include <cstring>
#include <iostream>
#include <vector>

namespace ps2_gs_vk {

namespace {

bool hasDeviceExtension(VkPhysicalDevice dev, const char* extName) {
  uint32_t count = 0u;
  if (vkEnumerateDeviceExtensionProperties(dev, nullptr, &count, nullptr) !=
      VK_SUCCESS) {
    return false;
  }
  std::vector<VkExtensionProperties> props(count);
  if (vkEnumerateDeviceExtensionProperties(dev, nullptr, &count,
                                           props.data()) != VK_SUCCESS) {
    return false;
  }
  for (const auto& p : props) {
    if (std::strcmp(p.extensionName, extName) == 0) return true;
  }
  return false;
}

uint32_t findGraphicsComputeQueueFamily(VkPhysicalDevice dev) {
  uint32_t count = 0u;
  vkGetPhysicalDeviceQueueFamilyProperties(dev, &count, nullptr);
  std::vector<VkQueueFamilyProperties> fams(count);
  vkGetPhysicalDeviceQueueFamilyProperties(dev, &count, fams.data());
  const VkQueueFlags wanted = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
  for (uint32_t i = 0u; i < count; ++i) {
    if ((fams[i].queueFlags & wanted) == wanted) return i;
  }
  return UINT32_MAX;
}

bool deviceSupportsRequiredFeatures(VkPhysicalDevice dev) {
  VkPhysicalDeviceProperties props{};
  vkGetPhysicalDeviceProperties(dev, &props);
  if (props.apiVersion < VK_API_VERSION_1_3) return false;
  if (!hasDeviceExtension(dev, VK_EXT_FRAGMENT_SHADER_INTERLOCK_EXTENSION_NAME)) {
    return false;
  }
  if (findGraphicsComputeQueueFamily(dev) == UINT32_MAX) return false;

  VkPhysicalDeviceFragmentShaderInterlockFeaturesEXT interlock{};
  interlock.sType =
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_INTERLOCK_FEATURES_EXT;

  VkPhysicalDeviceVulkan13Features vk13{};
  vk13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
  vk13.pNext = &interlock;

  VkPhysicalDeviceFeatures2 features2{};
  features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
  features2.pNext = &vk13;
  vkGetPhysicalDeviceFeatures2(dev, &features2);

  return features2.features.fragmentStoresAndAtomics == VK_TRUE &&
         vk13.dynamicRendering == VK_TRUE &&
         vk13.synchronization2 == VK_TRUE &&
         interlock.fragmentShaderPixelInterlock == VK_TRUE;
}

}  // namespace

VkContext::~VkContext() { shutdown(); }

bool VkContext::initialize() {
  if (m_device != VK_NULL_HANDLE) return true;

  VkApplicationInfo appInfo{};
  appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
  appInfo.pApplicationName = "PS2RuntimeGS";
  appInfo.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
  appInfo.pEngineName = "PS2Recomp";
  appInfo.engineVersion = VK_MAKE_VERSION(1, 0, 0);
  appInfo.apiVersion = VK_API_VERSION_1_3;

  VkInstanceCreateInfo instInfo{};
  instInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  instInfo.pApplicationInfo = &appInfo;

  if (vkCreateInstance(&instInfo, nullptr, &m_instance) != VK_SUCCESS) {
    return false;
  }
  if (!pickPhysicalDevice()) {
    shutdown();
    return false;
  }

  VkPhysicalDeviceProperties props{};
  vkGetPhysicalDeviceProperties(m_physDevice, &props);
  m_nonCoherentAtomSize =
      std::max<VkDeviceSize>(props.limits.nonCoherentAtomSize, 1u);
  vkGetPhysicalDeviceMemoryProperties(m_physDevice, &m_memProps);

  const float priority = 1.0f;
  VkDeviceQueueCreateInfo queueInfo{};
  queueInfo.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
  queueInfo.queueFamilyIndex = m_queueFamily;
  queueInfo.queueCount = 1u;
  queueInfo.pQueuePriorities = &priority;

  VkPhysicalDeviceFragmentShaderInterlockFeaturesEXT interlock{};
  interlock.sType =
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_INTERLOCK_FEATURES_EXT;
  interlock.fragmentShaderPixelInterlock = VK_TRUE;

  VkPhysicalDeviceVulkan13Features vk13{};
  vk13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
  vk13.pNext = &interlock;
  vk13.dynamicRendering = VK_TRUE;
  vk13.synchronization2 = VK_TRUE;

  VkPhysicalDeviceFeatures enabledFeatures{};
  enabledFeatures.fragmentStoresAndAtomics = VK_TRUE;

  const char* exts[] = {VK_EXT_FRAGMENT_SHADER_INTERLOCK_EXTENSION_NAME};
  VkDeviceCreateInfo devInfo{};
  devInfo.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  devInfo.pNext = &vk13;
  devInfo.queueCreateInfoCount = 1u;
  devInfo.pQueueCreateInfos = &queueInfo;
  devInfo.enabledExtensionCount = 1u;
  devInfo.ppEnabledExtensionNames = exts;
  devInfo.pEnabledFeatures = &enabledFeatures;

  if (vkCreateDevice(m_physDevice, &devInfo, nullptr, &m_device) !=
      VK_SUCCESS) {
    shutdown();
    return false;
  }
  vkGetDeviceQueue(m_device, m_queueFamily, 0u, &m_queue);

  if (!createDeviceResources()) {
    shutdown();
    return false;
  }
  return true;
}

bool VkContext::pickPhysicalDevice() {
  uint32_t count = 0u;
  if (vkEnumeratePhysicalDevices(m_instance, &count, nullptr) != VK_SUCCESS ||
      count == 0u) {
    return false;
  }
  std::vector<VkPhysicalDevice> devices(count);
  if (vkEnumeratePhysicalDevices(m_instance, &count, devices.data()) !=
      VK_SUCCESS) {
    return false;
  }

  VkPhysicalDevice best = VK_NULL_HANDLE;
  int bestScore = -1;
  for (VkPhysicalDevice dev : devices) {
    if (!deviceSupportsRequiredFeatures(dev)) continue;
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(dev, &props);
    int score = 1;
    if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) score = 100;
    else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU)
      score = 50;
    if (score > bestScore) {
      bestScore = score;
      best = dev;
    }
  }
  if (best == VK_NULL_HANDLE) return false;
  m_physDevice = best;
  m_queueFamily = findGraphicsComputeQueueFamily(best);
  return m_queueFamily != UINT32_MAX;
}

uint32_t VkContext::findMemoryType(uint32_t typeBits,
                                   VkMemoryPropertyFlags props) const {
  for (uint32_t i = 0u; i < m_memProps.memoryTypeCount; ++i) {
    if ((typeBits & (1u << i)) != 0u &&
        (m_memProps.memoryTypes[i].propertyFlags & props) == props) {
      return i;
    }
  }
  return UINT32_MAX;
}

bool VkContext::createBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
                             VkMemoryPropertyFlags preferredProps,
                             VkMemoryPropertyFlags requiredProps,
                             bool mapMemory, BufferAllocation& outBuf) {
  VkBufferCreateInfo info{};
  info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  info.size = size;
  info.usage = usage;
  info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

  if (vkCreateBuffer(m_device, &info, nullptr, &outBuf.buffer) != VK_SUCCESS) {
    return false;
  }
  VkMemoryRequirements req{};
  vkGetBufferMemoryRequirements(m_device, outBuf.buffer, &req);

  uint32_t memIdx = findMemoryType(req.memoryTypeBits, preferredProps);
  if (memIdx == UINT32_MAX) {
    memIdx = findMemoryType(req.memoryTypeBits, requiredProps);
  }
  if (memIdx == UINT32_MAX) {
    destroyBuffer(outBuf);
    return false;
  }

  VkMemoryAllocateInfo alloc{};
  alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  alloc.allocationSize = req.size;
  alloc.memoryTypeIndex = memIdx;
  if (vkAllocateMemory(m_device, &alloc, nullptr, &outBuf.memory) !=
      VK_SUCCESS) {
    destroyBuffer(outBuf);
    return false;
  }
  if (vkBindBufferMemory(m_device, outBuf.buffer, outBuf.memory, 0u) !=
      VK_SUCCESS) {
    destroyBuffer(outBuf);
    return false;
  }

  outBuf.size = size;
  outBuf.hostCoherent = (m_memProps.memoryTypes[memIdx].propertyFlags &
                         VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0u;
  if (mapMemory) {
    if (vkMapMemory(m_device, outBuf.memory, 0u, size, 0u, &outBuf.mapped) !=
        VK_SUCCESS) {
      destroyBuffer(outBuf);
      return false;
    }
  }
  return true;
}

void VkContext::destroyBuffer(BufferAllocation& buf) {
  if (m_device == VK_NULL_HANDLE) return;
  if (buf.mapped) {
    vkUnmapMemory(m_device, buf.memory);
    buf.mapped = nullptr;
  }
  if (buf.buffer != VK_NULL_HANDLE) {
    vkDestroyBuffer(m_device, buf.buffer, nullptr);
    buf.buffer = VK_NULL_HANDLE;
  }
  if (buf.memory != VK_NULL_HANDLE) {
    vkFreeMemory(m_device, buf.memory, nullptr);
    buf.memory = VK_NULL_HANDLE;
  }
  buf.size = 0u;
  buf.hostCoherent = false;
}

void VkContext::invalidateMappedRange(const BufferAllocation& buf,
                                      VkDeviceSize offset,
                                      VkDeviceSize size) const {
  if (buf.hostCoherent || size == 0u || buf.memory == VK_NULL_HANDLE) return;
  const VkDeviceSize alignedOff =
      (offset / m_nonCoherentAtomSize) * m_nonCoherentAtomSize;
  const VkDeviceSize end = std::min(buf.size, offset + size);
  VkMappedMemoryRange range{};
  range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
  range.memory = buf.memory;
  range.offset = alignedOff;
  range.size = (end >= buf.size)
                   ? VK_WHOLE_SIZE
                   : (((end - alignedOff + m_nonCoherentAtomSize - 1u) /
                       m_nonCoherentAtomSize) *
                      m_nonCoherentAtomSize);
  vkInvalidateMappedMemoryRanges(m_device, 1u, &range);
}

void VkContext::flushMappedRange(const BufferAllocation& buf,
                                 VkDeviceSize offset, VkDeviceSize size) const {
  if (buf.hostCoherent || size == 0u || buf.memory == VK_NULL_HANDLE) return;
  const VkDeviceSize alignedOff =
      (offset / m_nonCoherentAtomSize) * m_nonCoherentAtomSize;
  const VkDeviceSize end = std::min(buf.size, offset + size);
  VkMappedMemoryRange range{};
  range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
  range.memory = buf.memory;
  range.offset = alignedOff;
  range.size = (end >= buf.size)
                   ? VK_WHOLE_SIZE
                   : (((end - alignedOff + m_nonCoherentAtomSize - 1u) /
                       m_nonCoherentAtomSize) *
                      m_nonCoherentAtomSize);
  vkFlushMappedMemoryRanges(m_device, 1u, &range);
}

bool VkContext::createDeviceResources() {
  const VkMemoryPropertyFlags devLocal = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
  // Prefer CPU-cached system RAM for streaming vertex/state/upload rings so
  // per-primitive CPU writes run at full L1/L2 cache speed instead of PCIe BAR
  // write-combining stalls.
  const VkMemoryPropertyFlags hostUploadPref =
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
      VK_MEMORY_PROPERTY_HOST_CACHED_BIT |
      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
  const VkMemoryPropertyFlags hostUploadReq =
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
  const VkMemoryPropertyFlags hostReadPref =
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
      VK_MEMORY_PROPERTY_HOST_CACHED_BIT |
      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
  const VkMemoryPropertyFlags hostReadReq =
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
      VK_MEMORY_PROPERTY_HOST_CACHED_BIT;

  if (!createBuffer(kVramBytes,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                        VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    devLocal, devLocal, false, m_vramBuf)) {
    return false;
  }
  if (!createBuffer(kVramBytes,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    devLocal, devLocal, false, m_l2lScratchBuf)) {
    return false;
  }
  if (!createBuffer(kHwClutWords * sizeof(uint32_t),
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    devLocal, devLocal, false, m_hwClutBuf)) {
    return false;
  }
  if (!createBuffer(static_cast<VkDeviceSize>(kMaxClutSnapshots) *
                        kHwClutWords * sizeof(uint32_t),
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    devLocal, devLocal, false, m_clutSnapshotsBuf)) {
    return false;
  }
  if (!createBuffer(kVramBytes,
                    VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    hostReadPref, hostUploadReq, true, m_vramTransferBuf)) {
    return false;
  }

  for (FrameSlot& s : m_slots) {
    VkCommandPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    poolInfo.queueFamilyIndex = m_queueFamily;
    if (vkCreateCommandPool(m_device, &poolInfo, nullptr, &s.cmdPool) !=
        VK_SUCCESS) {
      return false;
    }
    VkCommandBufferAllocateInfo cbInfo{};
    cbInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbInfo.commandPool = s.cmdPool;
    cbInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbInfo.commandBufferCount = 1u;
    if (vkAllocateCommandBuffers(m_device, &cbInfo, &s.cmdBuf) != VK_SUCCESS) {
      return false;
    }
    VkFenceCreateInfo fenceInfo{};
    fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    fenceInfo.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    if (vkCreateFence(m_device, &fenceInfo, nullptr, &s.fence) != VK_SUCCESS) {
      return false;
    }

    if (!createBuffer(static_cast<VkDeviceSize>(kMaxVerticesPerFrame) *
                          sizeof(GpuVertex),
                      VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, hostUploadPref,
                      hostUploadReq, true, s.vertexBuf)) {
      return false;
    }
    if (!createBuffer(static_cast<VkDeviceSize>(kMaxDrawStatesPerFrame) *
                          sizeof(GpuDrawState),
                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hostUploadPref,
                      hostUploadReq, true, s.drawStateBuf)) {
      return false;
    }
    if (!createBuffer(kUploadStagingBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                      hostUploadPref, hostUploadReq, true,
                      s.uploadStagingBuf)) {
      return false;
    }
    if (!createBuffer(static_cast<VkDeviceSize>(kClutsPerFrame) *
                          sizeof(ClutLoadOp),
                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hostUploadPref,
                      hostUploadReq, true, s.clutOpsBuf)) {
      return false;
    }
    if (!createBuffer(kPresentBufBytes,
                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                          VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                      hostReadPref, hostReadReq, true, s.presentReadbackBuf)) {
      return false;
    }
  }
  return true;
}

void VkContext::shutdown() {
  if (m_device != VK_NULL_HANDLE) {
    vkDeviceWaitIdle(m_device);
    for (FrameSlot& s : m_slots) {
      destroyBuffer(s.presentReadbackBuf);
      destroyBuffer(s.clutOpsBuf);
      destroyBuffer(s.uploadStagingBuf);
      destroyBuffer(s.drawStateBuf);
      destroyBuffer(s.vertexBuf);
      if (s.fence != VK_NULL_HANDLE) {
        vkDestroyFence(m_device, s.fence, nullptr);
        s.fence = VK_NULL_HANDLE;
      }
      if (s.cmdPool != VK_NULL_HANDLE) {
        vkDestroyCommandPool(m_device, s.cmdPool, nullptr);
        s.cmdPool = VK_NULL_HANDLE;
      }
      s.cmdBuf = VK_NULL_HANDLE;
      s.descSet = VK_NULL_HANDLE;
      s.submitted = false;
      s.hasPresent = false;
    }
    destroyBuffer(m_vramTransferBuf);
    destroyBuffer(m_clutSnapshotsBuf);
    destroyBuffer(m_hwClutBuf);
    destroyBuffer(m_l2lScratchBuf);
    destroyBuffer(m_vramBuf);
    vkDestroyDevice(m_device, nullptr);
    m_device = VK_NULL_HANDLE;
    m_queue = VK_NULL_HANDLE;
  }
  if (m_instance != VK_NULL_HANDLE) {
    vkDestroyInstance(m_instance, nullptr);
    m_instance = VK_NULL_HANDLE;
  }
  m_physDevice = VK_NULL_HANDLE;
  m_queueFamily = UINT32_MAX;
}

}  // namespace ps2_gs_vk
