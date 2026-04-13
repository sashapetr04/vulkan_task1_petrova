#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <vector>

#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "3rd-party/nlohmann/json.hpp"
#include "3rd-party/stb/stb_image.h"
#include "3rd-party/stb/stb_image_write.h"

#include <vulkan/vulkan.hpp>

struct alignas(sizeof(double)) Color {
    double r, g, b, a;
};

static constexpr int N_WARMUP = 10;
static constexpr int N_ITERS  = 100;
static constexpr int N_SKIP   = 5;

std::vector<Color> LoadImage(const std::filesystem::path& path, size_t& width, size_t& height) {
    int iwidth{}, iheight{}, ichannels{};
    uint8_t* data = stbi_load(path.string().c_str(), &iwidth, &iheight, &ichannels, 4);
    if (!data) {
        std::ostringstream oss;
        oss << "Failed to load '" << path << "'";
        throw std::runtime_error(oss.str());
    }

    assert(iwidth > 0 && iheight > 0 && ichannels == 4);

    width = static_cast<size_t>(iwidth);
    height = static_cast<size_t>(iheight);

    std::vector<Color> image(width * height);
    for (size_t i = 0; i < image.size(); ++i) {
        image[i].r = data[i * 4 + 0] / 255.0;
        image[i].g = data[i * 4 + 1] / 255.0;
        image[i].b = data[i * 4 + 2] / 255.0;
        image[i].a = data[i * 4 + 3] / 255.0;
    }

    stbi_image_free(data);
    return image;
}

void SaveImage(const std::vector<Color>& image, size_t width, size_t height, const std::filesystem::path& path) {
    assert(image.size() == width * height);

    std::vector<uint8_t> buffer(image.size() * 4);
    for (size_t i = 0; i < image.size(); ++i) {
        buffer[i * 4 + 0] = static_cast<uint8_t>(std::clamp(image[i].r * 255.0, 0.0, 255.0));
        buffer[i * 4 + 1] = static_cast<uint8_t>(std::clamp(image[i].g * 255.0, 0.0, 255.0));
        buffer[i * 4 + 2] = static_cast<uint8_t>(std::clamp(image[i].b * 255.0, 0.0, 255.0));
        buffer[i * 4 + 3] = static_cast<uint8_t>(std::clamp(image[i].a * 255.0, 0.0, 255.0));
    }

    stbi_write_png(path.string().c_str(), static_cast<int>(width), static_cast<int>(height), 4, buffer.data(), static_cast<int>(width * 4));
}

void Saturation_CPU(std::vector<Color>& dst, const std::vector<Color>& src, double scale) {
    assert(dst.size() == src.size());
    const double rscale = 1.0 - scale;

    for (size_t i = 0; i < src.size(); ++i) {
        const double desaturated = (src[i].r * 0.2126 + src[i].g * 0.7152 + src[i].b * 0.0722) * rscale;
        dst[i].r = desaturated + src[i].r * scale;
        dst[i].g = desaturated + src[i].g * scale;
        dst[i].b = desaturated + src[i].b * scale;
        dst[i].a = src[i].a;
    }
}

void BrightnessContrast_CPU(std::vector<Color>& dst, const std::vector<Color>& src, int8_t brightness, int8_t contrast) {
    assert(dst.size() == src.size());

    const double brightness_shift = brightness / 127.0;
    const double contrast_factor = std::tan((contrast / 127.0 + 1.0) * (std::numbers::pi / 4.0));

    for (size_t i = 0; i < src.size(); ++i) {
        dst[i].r = (src[i].r - 0.5) * contrast_factor + brightness_shift + 0.5;
        dst[i].g = (src[i].g - 0.5) * contrast_factor + brightness_shift + 0.5;
        dst[i].b = (src[i].b - 0.5) * contrast_factor + brightness_shift + 0.5;
        dst[i].a = src[i].a;
    }
}

void Exposure_CPU(std::vector<Color>& dst, const std::vector<Color>& src, double black_level, double exposure) {
    assert(dst.size() == src.size());

    const double white = std::exp(-exposure);
    const double diff = std::max(white - black_level, 0.000001);
    const double gain = 1.0 / diff;

    for (size_t i = 0; i < src.size(); ++i) {
        dst[i].r = (src[i].r - black_level) * gain;
        dst[i].g = (src[i].g - black_level) * gain;
        dst[i].b = (src[i].b - black_level) * gain;
        dst[i].a = src[i].a;
    }
}

static std::vector<uint32_t> LoadSPV(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        std::ostringstream oss;
        oss << "Failed to open SPIR-V file '" << path << "'";
        throw std::runtime_error(oss.str());
    }

    const size_t size = static_cast<size_t>(file.tellg());
    if (size % 4 != 0) {
        throw std::runtime_error("SPIR-V file size is not multiple of 4");
    }

    std::vector<uint32_t> code(size / 4);
    file.seekg(0);
    file.read(reinterpret_cast<char*>(code.data()), static_cast<std::streamsize>(size));
    return code;
}

struct Stats {
    double avg = 0.0;
    double stddev = 0.0;
    int count = 0;
};

static Stats ComputeTrimmedStats(std::vector<double> values, int skip) {
    Stats s{};
    if (values.empty()) return s;

    std::sort(values.begin(), values.end());
    if (static_cast<int>(values.size()) > 2 * skip) {
        values.erase(values.begin(), values.begin() + skip);
        values.erase(values.end() - skip, values.end());
    }

    s.count = static_cast<int>(values.size());
    if (s.count == 0) return s;

    const double sum = std::accumulate(values.begin(), values.end(), 0.0);
    s.avg = sum / s.count;

    double sq = 0.0;
    for (double v : values) sq += (v - s.avg) * (v - s.avg);
    s.stddev = std::sqrt(sq / s.count);

    return s;
}

class VulkanProcessor {
public:
    struct PushConstants {
        uint32_t width;
        uint32_t height;
        float sat_scale;
        float brightness_shift;
        float contrast_factor;
        float black_level;
        float gain;
    };

    VulkanProcessor(size_t width, size_t height)
        : m_width(width),
          m_height(height),
          m_numPixels(width * height),
          m_bufferSize(m_numPixels * 4 * sizeof(float)) {
        createInstance();
        pickPhysicalDeviceAndQueueFamily();
        createDevice();
        createCommandPool();
        createFence();
        createQueryPool();
        createBuffers();
        createDescriptorSetLayout();
        createDescriptorPool();
        createDescriptorSet();
        createPipeline("filters_fused.spv");
        updateDescriptorSet();
        mapStagingBuffers();
    }

    ~VulkanProcessor() {
        if (!m_device) return;

        m_device.waitIdle();

        if (m_stagingSrcMapped) m_device.unmapMemory(m_stagingSrcMemory);
        if (m_stagingDstMapped) m_device.unmapMemory(m_stagingDstMemory);

        if (m_pipeline) m_device.destroyPipeline(m_pipeline);
        if (m_pipelineLayout) m_device.destroyPipelineLayout(m_pipelineLayout);
        if (m_shaderModule) m_device.destroyShaderModule(m_shaderModule);

        if (m_descriptorPool) m_device.destroyDescriptorPool(m_descriptorPool);
        if (m_descriptorSetLayout) m_device.destroyDescriptorSetLayout(m_descriptorSetLayout);

        if (m_queryPool) m_device.destroyQueryPool(m_queryPool);
        if (m_fence) m_device.destroyFence(m_fence);
        if (m_commandPool) m_device.destroyCommandPool(m_commandPool);

        destroyBuffer(m_stagingSrc, m_stagingSrcMemory);
        destroyBuffer(m_deviceSrc,  m_deviceSrcMemory);
        destroyBuffer(m_deviceDst,  m_deviceDstMemory);
        destroyBuffer(m_stagingDst, m_stagingDstMemory);

        m_device.destroy();
        m_instance.destroy();
    }

    void UploadInput(const std::vector<float>& srcData) {
        if (srcData.size() * sizeof(float) != m_bufferSize) {
            throw std::runtime_error("UploadInput: invalid input size");
        }
        std::memcpy(m_stagingSrcMapped, srcData.data(), m_bufferSize);
    }

    void DownloadOutput(std::vector<float>& dstData) const {
        dstData.resize(m_numPixels * 4);
        std::memcpy(dstData.data(), m_stagingDstMapped, m_bufferSize);
    }

    void RunOnceWithTransfers(const PushConstants& pc) {
        auto cmd = beginCommands();
        recordWithTransfers(cmd, pc);
        endSubmitWait(cmd);
    }

    void RunOnceComputeOnly(const PushConstants& pc) {
        auto cmd = beginCommands();
        recordComputeOnly(cmd, pc);
        endSubmitWait(cmd);
    }

    Stats BenchmarkWithTransfers(const PushConstants& pc, int warmup, int iters, int skip) {
        std::vector<double> times;
        times.reserve(iters);

        for (int i = 0; i < warmup; ++i) {
            auto t0 = std::chrono::high_resolution_clock::now();
            auto cmd = beginCommands();
            recordWithTransfers(cmd, pc);
            endSubmitWait(cmd);
            auto t1 = std::chrono::high_resolution_clock::now();
            (void)t0;
            (void)t1;
        }

        for (int i = 0; i < iters; ++i) {
            auto t0 = std::chrono::high_resolution_clock::now();
            auto cmd = beginCommands();
            recordWithTransfers(cmd, pc);
            endSubmitWait(cmd);
            auto t1 = std::chrono::high_resolution_clock::now();

            times.push_back(std::chrono::duration<double>(t1 - t0).count());
        }

        return ComputeTrimmedStats(std::move(times), skip);
    }

    Stats BenchmarkComputeOnly(const PushConstants& pc, int warmup, int iters, int skip) {
        std::vector<double> times;
        times.reserve(iters);

        // Один раз копируем вход в deviceSrc
        {
            auto cmd = beginCommands();
            cmd.copyBuffer(m_stagingSrc, m_deviceSrc, vk::BufferCopy(0, 0, m_bufferSize));

            vk::BufferMemoryBarrier copyToRead(
                vk::AccessFlagBits::eTransferWrite,
                vk::AccessFlagBits::eShaderRead,
                VK_QUEUE_FAMILY_IGNORED,
                VK_QUEUE_FAMILY_IGNORED,
                m_deviceSrc,
                0,
                VK_WHOLE_SIZE
            );
            cmd.pipelineBarrier(
                vk::PipelineStageFlagBits::eTransfer,
                vk::PipelineStageFlagBits::eComputeShader,
                {},
                nullptr,
                copyToRead,
                nullptr
            );

            endSubmitWait(cmd);
        }

        for (int i = 0; i < warmup; ++i) {
            auto cmd = beginCommands();
            recordComputeOnly(cmd, pc);
            endSubmitWait(cmd);
        }

        for (int i = 0; i < iters; ++i) {
            auto cmd = beginCommands();
            recordComputeOnly(cmd, pc);
            endSubmitWait(cmd);

            uint64_t timestamps[2] = {};
            m_device.getQueryPoolResults(
                m_queryPool,
                0,
                2,
                sizeof(timestamps),
                timestamps,
                sizeof(uint64_t),
                vk::QueryResultFlagBits::e64 | vk::QueryResultFlagBits::eWait
            );

            const double dt = static_cast<double>(timestamps[1] - timestamps[0]) * m_timestampPeriodNs * 1e-9;
            times.push_back(dt);
        }

        // Скачаем последний результат отдельно, вне замера
        {
            auto cmd = beginCommands();
            cmd.copyBuffer(m_deviceDst, m_stagingDst, vk::BufferCopy(0, 0, m_bufferSize));
            endSubmitWait(cmd);
        }

        return ComputeTrimmedStats(std::move(times), skip);
    }

private:
    size_t m_width = 0;
    size_t m_height = 0;
    size_t m_numPixels = 0;
    vk::DeviceSize m_bufferSize = 0;

    vk::Instance m_instance;
    vk::PhysicalDevice m_physicalDevice;
    vk::Device m_device;
    uint32_t m_queueFamilyIndex = 0;
    vk::Queue m_queue;

    vk::CommandPool m_commandPool;
    vk::Fence m_fence;
    vk::QueryPool m_queryPool;
    double m_timestampPeriodNs = 1.0;

    vk::Buffer m_stagingSrc;
    vk::DeviceMemory m_stagingSrcMemory;
    vk::Buffer m_deviceSrc;
    vk::DeviceMemory m_deviceSrcMemory;
    vk::Buffer m_deviceDst;
    vk::DeviceMemory m_deviceDstMemory;
    vk::Buffer m_stagingDst;
    vk::DeviceMemory m_stagingDstMemory;

    void* m_stagingSrcMapped = nullptr;
    void* m_stagingDstMapped = nullptr;

    vk::DescriptorSetLayout m_descriptorSetLayout;
    vk::DescriptorPool m_descriptorPool;
    vk::DescriptorSet m_descriptorSet;

    vk::ShaderModule m_shaderModule;
    vk::PipelineLayout m_pipelineLayout;
    vk::Pipeline m_pipeline;

private:
    void createInstance() {
        vk::ApplicationInfo appInfo(
            "Task1 Vulkan",
            1,
            "NoEngine",
            1,
            VK_API_VERSION_1_2
        );

        vk::InstanceCreateInfo ci({}, &appInfo);
        m_instance = vk::createInstance(ci);
    }

    void pickPhysicalDeviceAndQueueFamily() {
        const auto devices = m_instance.enumeratePhysicalDevices();
        if (devices.empty()) {
            throw std::runtime_error("No Vulkan physical devices found");
        }

        for (const auto& pd : devices) {
            const auto qprops = pd.getQueueFamilyProperties();
            for (uint32_t i = 0; i < qprops.size(); ++i) {
                if (qprops[i].queueFlags & vk::QueueFlagBits::eCompute) {
                    m_physicalDevice = pd;
                    m_queueFamilyIndex = i;
                    m_timestampPeriodNs = pd.getProperties().limits.timestampPeriod;
                    return;
                }
            }
        }

        throw std::runtime_error("No compute queue family found");
    }

    void createDevice() {
        const float priority = 1.0f;
        vk::DeviceQueueCreateInfo qci({}, m_queueFamilyIndex, 1, &priority);
        vk::DeviceCreateInfo dci({}, 1, &qci);
        m_device = m_physicalDevice.createDevice(dci);
        m_queue = m_device.getQueue(m_queueFamilyIndex, 0);
    }

    void createCommandPool() {
        vk::CommandPoolCreateInfo ci(vk::CommandPoolCreateFlagBits::eResetCommandBuffer, m_queueFamilyIndex);
        m_commandPool = m_device.createCommandPool(ci);
    }

    void createFence() {
        m_fence = m_device.createFence({});
    }

    void createQueryPool() {
        vk::QueryPoolCreateInfo ci({}, vk::QueryType::eTimestamp, 2);
        m_queryPool = m_device.createQueryPool(ci);
    }

    uint32_t findMemoryType(uint32_t typeBits, vk::MemoryPropertyFlags required) const {
        const auto mem = m_physicalDevice.getMemoryProperties();

        for (uint32_t i = 0; i < mem.memoryTypeCount; ++i) {
            const bool typeOk = (typeBits & (1u << i)) != 0;
            const bool propsOk = (mem.memoryTypes[i].propertyFlags & required) == required;
            if (typeOk && propsOk) return i;
        }

        throw std::runtime_error("Suitable Vulkan memory type not found");
    }

    void createBuffer(vk::DeviceSize size,
                      vk::BufferUsageFlags usage,
                      vk::MemoryPropertyFlags memProps,
                      vk::Buffer& buffer,
                      vk::DeviceMemory& memory) {
        vk::BufferCreateInfo bci({}, size, usage, vk::SharingMode::eExclusive);
        buffer = m_device.createBuffer(bci);

        const auto req = m_device.getBufferMemoryRequirements(buffer);
        vk::MemoryAllocateInfo mai(req.size, findMemoryType(req.memoryTypeBits, memProps));
        memory = m_device.allocateMemory(mai);
        m_device.bindBufferMemory(buffer, memory, 0);
    }

    void destroyBuffer(vk::Buffer& buffer, vk::DeviceMemory& memory) {
        if (buffer) m_device.destroyBuffer(buffer);
        if (memory) m_device.freeMemory(memory);
        buffer = nullptr;
        memory = nullptr;
    }

    void createBuffers() {
        createBuffer(
            m_bufferSize,
            vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eTransferDst,
            vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent,
            m_stagingSrc,
            m_stagingSrcMemory
        );

        createBuffer(
            m_bufferSize,
            vk::BufferUsageFlagBits::eTransferDst | vk::BufferUsageFlagBits::eStorageBuffer,
            vk::MemoryPropertyFlagBits::eDeviceLocal,
            m_deviceSrc,
            m_deviceSrcMemory
        );

        createBuffer(
            m_bufferSize,
            vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eStorageBuffer,
            vk::MemoryPropertyFlagBits::eDeviceLocal,
            m_deviceDst,
            m_deviceDstMemory
        );

        createBuffer(
            m_bufferSize,
            vk::BufferUsageFlagBits::eTransferDst | vk::BufferUsageFlagBits::eTransferSrc,
            vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent,
            m_stagingDst,
            m_stagingDstMemory
        );
    }

    void mapStagingBuffers() {
        m_stagingSrcMapped = m_device.mapMemory(m_stagingSrcMemory, 0, m_bufferSize);
        m_stagingDstMapped = m_device.mapMemory(m_stagingDstMemory, 0, m_bufferSize);
    }

    void createDescriptorSetLayout() {
        std::array<vk::DescriptorSetLayoutBinding, 2> bindings = {
            vk::DescriptorSetLayoutBinding(0, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute),
            vk::DescriptorSetLayoutBinding(1, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute)
        };

        vk::DescriptorSetLayoutCreateInfo ci({}, static_cast<uint32_t>(bindings.size()), bindings.data());
        m_descriptorSetLayout = m_device.createDescriptorSetLayout(ci);
    }

    void createDescriptorPool() {
        vk::DescriptorPoolSize poolSize(vk::DescriptorType::eStorageBuffer, 2);
        vk::DescriptorPoolCreateInfo ci({}, 1, 1, &poolSize);
        m_descriptorPool = m_device.createDescriptorPool(ci);
    }

    void createDescriptorSet() {
        vk::DescriptorSetAllocateInfo ai(m_descriptorPool, 1, &m_descriptorSetLayout);
        m_descriptorSet = m_device.allocateDescriptorSets(ai).front();
    }

    void updateDescriptorSet() {
        const vk::DescriptorBufferInfo inInfo(m_deviceSrc, 0, VK_WHOLE_SIZE);
        const vk::DescriptorBufferInfo outInfo(m_deviceDst, 0, VK_WHOLE_SIZE);

        std::array<vk::WriteDescriptorSet, 2> writes = {
            vk::WriteDescriptorSet(m_descriptorSet, 0, 0, 1, vk::DescriptorType::eStorageBuffer, nullptr, &inInfo),
            vk::WriteDescriptorSet(m_descriptorSet, 1, 0, 1, vk::DescriptorType::eStorageBuffer, nullptr, &outInfo)
        };

        m_device.updateDescriptorSets(writes, {});
    }

    void createPipeline(const std::filesystem::path& spvPath) {
        const auto code = LoadSPV(spvPath);
        vk::ShaderModuleCreateInfo smci({}, code.size() * sizeof(uint32_t), code.data());
        m_shaderModule = m_device.createShaderModule(smci);

        vk::PushConstantRange pushRange(vk::ShaderStageFlagBits::eCompute, 0, sizeof(PushConstants));
        vk::PipelineLayoutCreateInfo plci({}, 1, &m_descriptorSetLayout, 1, &pushRange);
        m_pipelineLayout = m_device.createPipelineLayout(plci);

        vk::PipelineShaderStageCreateInfo stage({}, vk::ShaderStageFlagBits::eCompute, m_shaderModule, "main");
        vk::ComputePipelineCreateInfo cpci({}, stage, m_pipelineLayout);
        m_pipeline = m_device.createComputePipeline(nullptr, cpci).value;
    }

    vk::CommandBuffer beginCommands() {
        vk::CommandBufferAllocateInfo ai(m_commandPool, vk::CommandBufferLevel::ePrimary, 1);
        auto cmd = m_device.allocateCommandBuffers(ai).front();
        cmd.begin(vk::CommandBufferBeginInfo(vk::CommandBufferUsageFlagBits::eOneTimeSubmit));
        return cmd;
    }

    void endSubmitWait(vk::CommandBuffer cmd) {
        cmd.end();

        m_device.resetFences(m_fence);
        vk::SubmitInfo submitInfo(0, nullptr, nullptr, 1, &cmd);
        m_queue.submit(submitInfo, m_fence);
        m_device.waitForFences(m_fence, VK_TRUE, UINT64_MAX);

        m_device.freeCommandBuffers(m_commandPool, cmd);
    }

    void recordDispatch(vk::CommandBuffer cmd, const PushConstants& pc) {
        cmd.bindPipeline(vk::PipelineBindPoint::eCompute, m_pipeline);
        cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, m_pipelineLayout, 0, m_descriptorSet, nullptr);
        cmd.pushConstants(m_pipelineLayout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(PushConstants), &pc);

        const uint32_t gx = static_cast<uint32_t>((m_width  + 15) / 16);
        const uint32_t gy = static_cast<uint32_t>((m_height + 15) / 16);
        cmd.dispatch(gx, gy, 1);
    }

    void recordWithTransfers(vk::CommandBuffer cmd, const PushConstants& pc) {
        cmd.copyBuffer(m_stagingSrc, m_deviceSrc, vk::BufferCopy(0, 0, m_bufferSize));

        vk::BufferMemoryBarrier copyToRead(
            vk::AccessFlagBits::eTransferWrite,
            vk::AccessFlagBits::eShaderRead,
            VK_QUEUE_FAMILY_IGNORED,
            VK_QUEUE_FAMILY_IGNORED,
            m_deviceSrc,
            0,
            VK_WHOLE_SIZE
        );

        cmd.pipelineBarrier(
            vk::PipelineStageFlagBits::eTransfer,
            vk::PipelineStageFlagBits::eComputeShader,
            {},
            nullptr,
            copyToRead,
            nullptr
        );

        recordDispatch(cmd, pc);

        vk::BufferMemoryBarrier writeToCopy(
            vk::AccessFlagBits::eShaderWrite,
            vk::AccessFlagBits::eTransferRead,
            VK_QUEUE_FAMILY_IGNORED,
            VK_QUEUE_FAMILY_IGNORED,
            m_deviceDst,
            0,
            VK_WHOLE_SIZE
        );

        cmd.pipelineBarrier(
            vk::PipelineStageFlagBits::eComputeShader,
            vk::PipelineStageFlagBits::eTransfer,
            {},
            nullptr,
            writeToCopy,
            nullptr
        );

        cmd.copyBuffer(m_deviceDst, m_stagingDst, vk::BufferCopy(0, 0, m_bufferSize));
    }

    void recordComputeOnly(vk::CommandBuffer cmd, const PushConstants& pc) {
        cmd.resetQueryPool(m_queryPool, 0, 2);
        cmd.writeTimestamp(vk::PipelineStageFlagBits::eTopOfPipe, m_queryPool, 0);

        recordDispatch(cmd, pc);

        cmd.writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, m_queryPool, 1);
    }
};

int main(int argc, const char** argv) {
    try {
        if (argc != 3 || !std::filesystem::exists(argv[1]) || !std::filesystem::exists(argv[2])) {
            throw std::runtime_error("Usage: task1_vulkan <input.png> <config.json>");
        }

        size_t width = 0, height = 0;
        std::vector<Color> imgCPU = LoadImage(argv[1], width, height);

        std::ifstream configFile(argv[2]);
        nlohmann::json json;
        configFile >> json;
        if (!configFile.good() && !configFile.eof()) {
            throw std::runtime_error("Failed to parse JSON configuration file");
        }

        const double satScale    = json["Saturation"]["scale"];
        const int8_t brightness  = json["BrightnessContrast"]["brightness"];
        const int8_t contrast    = json["BrightnessContrast"]["contrast"];
        const double blackLevel  = json["Exposure"]["black_level"];
        const double exposure    = json["Exposure"]["exposure"];

        // CPU gold
        std::vector<Color> buf1(imgCPU.size()), buf2(imgCPU.size()), gold(imgCPU.size());
        Saturation_CPU(buf1, imgCPU, satScale);
        BrightnessContrast_CPU(buf2, buf1, brightness, contrast);
        Exposure_CPU(gold, buf2, blackLevel, exposure);
        SaveImage(gold, width, height, "gold.png");

        // GPU input
        std::vector<float> srcData(imgCPU.size() * 4);
        for (size_t i = 0; i < imgCPU.size(); ++i) {
            srcData[i * 4 + 0] = static_cast<float>(imgCPU[i].r);
            srcData[i * 4 + 1] = static_cast<float>(imgCPU[i].g);
            srcData[i * 4 + 2] = static_cast<float>(imgCPU[i].b);
            srcData[i * 4 + 3] = static_cast<float>(imgCPU[i].a);
        }

        VulkanProcessor vkProc(width, height);
        vkProc.UploadInput(srcData);

        VulkanProcessor::PushConstants pc{};
        pc.width = static_cast<uint32_t>(width);
        pc.height = static_cast<uint32_t>(height);
        pc.sat_scale = static_cast<float>(satScale);
        pc.brightness_shift = brightness / 127.0f;
        pc.contrast_factor = static_cast<float>(std::tan((contrast / 127.0 + 1.0) * (std::numbers::pi / 4.0)));
        pc.black_level = static_cast<float>(blackLevel);
        pc.gain = static_cast<float>(1.0 / std::max(std::exp(-exposure) - blackLevel, 1e-6));

        // correctness run
        vkProc.RunOnceWithTransfers(pc);
        std::vector<float> gpuResult;
        vkProc.DownloadOutput(gpuResult);

        // benchmark with transfers
        const Stats stTransfer = vkProc.BenchmarkWithTransfers(pc, N_WARMUP, N_ITERS, N_SKIP);

        // benchmark compute only
        const Stats stCompute = vkProc.BenchmarkComputeOnly(pc, N_WARMUP, N_ITERS, N_SKIP);

        const double mpix = (static_cast<double>(width) * static_cast<double>(height)) / 1e6;

        std::cout << std::fixed << std::setprecision(2);
        if (stTransfer.avg > 0.0) {
            const double perf = mpix / stTransfer.avg;
            const double perfStd = perf * (stTransfer.stddev / stTransfer.avg);
            std::cout << "With transfers: " << perf << " ± " << perfStd
                      << " MPix/s (N=" << stTransfer.count << ")\n";
        } else {
            std::cout << "With transfers: n/a\n";
        }

        if (stCompute.avg > 0.0) {
            const double perf = mpix / stCompute.avg;
            const double perfStd = perf * (stCompute.stddev / stCompute.avg);
            std::cout << "Without transfers: " << perf << " ± " << perfStd
                      << " MPix/s (N=" << stCompute.count << ")\n";
        } else {
            std::cout << "Without transfers: n/a\n";
        }

        // compare
        std::vector<uint8_t> cpuBytes(gold.size() * 4);
        std::vector<uint8_t> gpuBytes(gold.size() * 4);

        for (size_t i = 0; i < gold.size(); ++i) {
            cpuBytes[i * 4 + 0] = static_cast<uint8_t>(std::clamp(gold[i].r * 255.0, 0.0, 255.0));
            cpuBytes[i * 4 + 1] = static_cast<uint8_t>(std::clamp(gold[i].g * 255.0, 0.0, 255.0));
            cpuBytes[i * 4 + 2] = static_cast<uint8_t>(std::clamp(gold[i].b * 255.0, 0.0, 255.0));
            cpuBytes[i * 4 + 3] = static_cast<uint8_t>(std::clamp(gold[i].a * 255.0, 0.0, 255.0));

            gpuBytes[i * 4 + 0] = static_cast<uint8_t>(std::clamp(gpuResult[i * 4 + 0] * 255.0f, 0.0f, 255.0f));
            gpuBytes[i * 4 + 1] = static_cast<uint8_t>(std::clamp(gpuResult[i * 4 + 1] * 255.0f, 0.0f, 255.0f));
            gpuBytes[i * 4 + 2] = static_cast<uint8_t>(std::clamp(gpuResult[i * 4 + 2] * 255.0f, 0.0f, 255.0f));
            gpuBytes[i * 4 + 3] = static_cast<uint8_t>(std::clamp(gpuResult[i * 4 + 3] * 255.0f, 0.0f, 255.0f));
        }

        size_t diffPixels = 0;
        int maxDiff = 0;

        for (size_t i = 0; i < gold.size(); ++i) {
            bool pixelDiff = false;
            for (int c = 0; c < 4; ++c) {
                const int diff = std::abs(static_cast<int>(cpuBytes[i * 4 + c]) - static_cast<int>(gpuBytes[i * 4 + c]));
                maxDiff = std::max(maxDiff, diff);
                if (diff != 0) pixelDiff = true;
            }
            if (pixelDiff) ++diffPixels;
        }

        const double diffFraction = 100.0 * static_cast<double>(diffPixels) / static_cast<double>(gold.size());
        std::cout << "Different pixels: " << diffPixels << " (" << diffFraction << "%)\n";
        std::cout << "Max channel difference: " << maxDiff << "\n";

        std::vector<Color> gpuImage(gold.size());
        for (size_t i = 0; i < gold.size(); ++i) {
            gpuImage[i].r = gpuResult[i * 4 + 0];
            gpuImage[i].g = gpuResult[i * 4 + 1];
            gpuImage[i].b = gpuResult[i * 4 + 2];
            gpuImage[i].a = gpuResult[i * 4 + 3];
        }
        SaveImage(gpuImage, width, height, "gpgpu.png");

        return 0;
    }
    catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << '\n';
        return 42;
    }
}