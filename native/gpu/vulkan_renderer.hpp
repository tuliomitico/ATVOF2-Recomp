#ifndef ATV2_GPU_VULKAN_RENDERER_HPP
#define ATV2_GPU_VULKAN_RENDERER_HPP

#include "gs_gif_decoder.hpp"
#include "../runtime/enhancement_hooks.hpp"

#include <vulkan/vulkan.h>

#include <cstdint>
#include <string>
#include <vector>

namespace atv2::gpu {

struct GsPushConstants {
    float viewport_w = 640.0f;
    float viewport_h = 448.0f;
    float hor_plus_scale = 1.0f;
    uint32_t tfx = 0;
    uint32_t textured = 0;
    uint32_t alpha_test = 0;
    float alpha_ref = 0.0f;
    float interp_alpha = 1.0f;
};

class VulkanRenderer {
public:
    VulkanRenderer() = default;
    ~VulkanRenderer();

    bool initialize(const std::string& shader_dir, uint32_t width = 640, uint32_t height = 448);
    void shutdown();

    bool is_initialized() const { return initialized_; }
    bool has_device() const { return device_ != VK_NULL_HANDLE; }
    bool shaders_loaded() const { return vert_module_ != VK_NULL_HANDLE && frag_module_ != VK_NULL_HANDLE; }

    void render_batches(const GsGifDecoder& decoder, const atv2::runtime::EnhancementConfig& cfg, float subtick_alpha = 1.0f);
    GsPushConstants last_push_constants() const { return last_push_; }
    uint64_t submitted_draw_calls() const { return submitted_draws_; }

private:
    bool load_shader_module(const std::string& path, VkShaderModule& out_mod);

    bool initialized_ = false;
    uint32_t width_ = 640;
    uint32_t height_ = 448;
    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice phys_device_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    uint32_t queue_family_ = 0;
    VkShaderModule vert_module_ = VK_NULL_HANDLE;
    VkShaderModule frag_module_ = VK_NULL_HANDLE;
    VkPipelineLayout pipeline_layout_ = VK_NULL_HANDLE;
    VkRenderPass render_pass_ = VK_NULL_HANDLE;
    VkPipeline pipeline_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout desc_layout_ = VK_NULL_HANDLE;

    GsPushConstants last_push_{};
    uint64_t submitted_draws_ = 0;
};

}  // namespace atv2::gpu

#endif
