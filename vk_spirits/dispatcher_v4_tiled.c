#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

#define CHECK_VK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { \
    fprintf(stderr, "VK ERR %d at line %d\n", (int)r_, __LINE__); exit(1); } } while (0)

static double now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6;
}
static uint8_t *read_file(const char *path, size_t *out_sz) {
    FILE *f = fopen(path, "rb"); if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END); size_t sz = (size_t)ftell(f); fseek(f, 0, SEEK_SET);
    uint8_t *buf = (uint8_t *)malloc(sz);
    if (!buf || fread(buf, 1, sz, f) != sz) exit(1);
    fclose(f); *out_sz = sz; return buf;
}
static uint32_t find_mt(VkPhysicalDevice pd, uint32_t bits, VkMemoryPropertyFlags req) {
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if ((bits & (1u << i)) && ((mp.memoryTypes[i].propertyFlags & req) == req)) return i;
    return UINT32_MAX;
}
typedef struct { VkBuffer buf; VkDeviceMemory mem; void *mapped; VkDeviceSize size; } GpuBuf;
static GpuBuf mk_buf(VkDevice dev, VkPhysicalDevice pd, VkDeviceSize sz) {
    GpuBuf g = {0}; g.size = sz;
    VkBufferCreateInfo bi = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
    bi.size = sz; bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT; bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    CHECK_VK(vkCreateBuffer(dev, &bi, NULL, &g.buf));
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, g.buf, &mr);
    uint32_t mt = find_mt(pd, mr.memoryTypeBits,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (mt == UINT32_MAX) mt = find_mt(pd, mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    VkMemoryAllocateInfo ai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
    ai.allocationSize = mr.size; ai.memoryTypeIndex = mt;
    CHECK_VK(vkAllocateMemory(dev, &ai, NULL, &g.mem));
    CHECK_VK(vkBindBufferMemory(dev, g.buf, g.mem, 0));
    CHECK_VK(vkMapMemory(dev, g.mem, 0, sz, 0, &g.mapped));
    return g;
}
typedef struct { uint32_t start_m, count_m; } PC;

int main(int argc, char **argv) {
    const char *wk = argv[1];
    uint32_t K = (uint32_t)strtoul(argv[2], NULL, 10);
    uint32_t spirits = 4;

    char p_spv[512], p_b[512], p_f[512], p_w[512], p_t[512], p_q[512], p_c[512], p_o[512];
    snprintf(p_spv, sizeof(p_spv), "%s/qcfb_v4_tiled.spv", wk);
    snprintf(p_b, sizeof(p_b), "%s/B_fp16.bin", wk);
    snprintf(p_f, sizeof(p_f), "%s/F_fp16.bin", wk);
    snprintf(p_w, sizeof(p_w), "%s/Wg_f32.bin", wk);
    snprintf(p_t, sizeof(p_t), "%s/tmp_src_f32.bin", wk);
    snprintf(p_q, sizeof(p_q), "%s/q_v4.bin", wk);
    snprintf(p_c, sizeof(p_c), "%s/cand_idx.bin", wk);
    snprintf(p_o, sizeof(p_o), "%s/dg_gpu.bin", wk);

    VkApplicationInfo app = { VK_STRUCTURE_TYPE_APPLICATION_INFO };
    app.pApplicationName = "qcfb_v4_tiled"; app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO }; ici.pApplicationInfo = &app;
    VkInstance inst; CHECK_VK(vkCreateInstance(&ici, NULL, &inst));

    uint32_t ndev = 0; CHECK_VK(vkEnumeratePhysicalDevices(inst, &ndev, NULL));
    VkPhysicalDevice *devs = malloc(ndev * sizeof(VkPhysicalDevice));
    CHECK_VK(vkEnumeratePhysicalDevices(inst, &ndev, devs));
    VkPhysicalDevice pd = devs[0]; VkPhysicalDeviceProperties props;
    for (uint32_t i = 0; i < ndev; ++i) {
        vkGetPhysicalDeviceProperties(devs[i], &props);
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ||
            props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) { pd = devs[i]; break; }
    }
    vkGetPhysicalDeviceProperties(pd, &props);
    printf("[VK] device: %s\n", props.deviceName);

    uint32_t nqf = 0; vkGetPhysicalDeviceQueueFamilyProperties(pd, &nqf, NULL);
    VkQueueFamilyProperties *qfs = malloc(nqf * sizeof(VkQueueFamilyProperties));
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &nqf, qfs);
    uint32_t qf_idx = 0, q_count = 1;
    for (uint32_t i = 0; i < nqf; ++i) {
        if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && !(qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) {
            qf_idx = i; q_count = qfs[i].queueCount < spirits ? qfs[i].queueCount : spirits; break;
        }
    }
    float prios[4] = {1,1,1,1};
    VkDeviceQueueCreateInfo qci = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
    qci.queueFamilyIndex = qf_idx; qci.queueCount = q_count; qci.pQueuePriorities = prios;
    VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO }; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    VkDevice dev; CHECK_VK(vkCreateDevice(pd, &dci, NULL, &dev));
    VkQueue queues[4];
    for (uint32_t i = 0; i < q_count; ++i) vkGetDeviceQueue(dev, qf_idx, i, &queues[i]);

    const char *files[6] = {p_b, p_f, p_w, p_t, p_q, p_c};
    GpuBuf bufs[7];
    for (int i = 0; i < 6; ++i) {
        size_t sz; uint8_t *d = read_file(files[i], &sz);
        bufs[i] = mk_buf(dev, pd, sz); memcpy(bufs[i].mapped, d, sz); free(d);
    }
    bufs[6] = mk_buf(dev, pd, (size_t)K * sizeof(float));

    size_t spv_sz; uint8_t *spv = read_file(p_spv, &spv_sz);
    VkShaderModuleCreateInfo smi = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
    smi.codeSize = spv_sz; smi.pCode = (const uint32_t *)spv;
    VkShaderModule sm; CHECK_VK(vkCreateShaderModule(dev, &smi, NULL, &sm));

    VkDescriptorSetLayoutBinding bnds[7] = {0};
    for (uint32_t i = 0; i < 7; ++i) {
        bnds[i].binding = i; bnds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bnds[i].descriptorCount = 1; bnds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    dslci.bindingCount = 7; dslci.pBindings = bnds;
    VkDescriptorSetLayout dsl; CHECK_VK(vkCreateDescriptorSetLayout(dev, &dslci, NULL, &dsl));
    VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PC) };
    VkPipelineLayoutCreateInfo plci = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    plci.setLayoutCount = 1; plci.pSetLayouts = &dsl; plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &pcr;
    VkPipelineLayout pl; CHECK_VK(vkCreatePipelineLayout(dev, &plci, NULL, &pl));
    VkComputePipelineCreateInfo cpci = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; cpci.stage.module = sm; cpci.stage.pName = "main"; cpci.layout = pl;
    VkPipeline pipe; CHECK_VK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, NULL, &pipe));

    VkDescriptorPoolSize dps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 7 };
    VkDescriptorPoolCreateInfo dpci = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    dpci.maxSets = 1; dpci.poolSizeCount = 1; dpci.pPoolSizes = &dps;
    VkDescriptorPool dp; CHECK_VK(vkCreateDescriptorPool(dev, &dpci, NULL, &dp));
    VkDescriptorSetAllocateInfo dsai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    dsai.descriptorPool = dp; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &dsl;
    VkDescriptorSet ds; CHECK_VK(vkAllocateDescriptorSets(dev, &dsai, &ds));
    VkDescriptorBufferInfo dbis[7]; VkWriteDescriptorSet ws[7] = {0};
    for (uint32_t i = 0; i < 7; ++i) {
        dbis[i].buffer = bufs[i].buf; dbis[i].offset = 0; dbis[i].range = bufs[i].size;
        ws[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; ws[i].dstSet = ds; ws[i].dstBinding = i;
        ws[i].descriptorCount = 1; ws[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; ws[i].pBufferInfo = &dbis[i];
    }
    vkUpdateDescriptorSets(dev, 7, ws, 0, NULL);

    VkCommandPoolCreateInfo cpoolci = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO }; cpoolci.queueFamilyIndex = qf_idx;
    VkCommandPool cpool; CHECK_VK(vkCreateCommandPool(dev, &cpoolci, NULL, &cpool));
    VkCommandBuffer cbs[4];
    VkCommandBufferAllocateInfo cbai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
    cbai.commandPool = cpool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = spirits;
    CHECK_VK(vkAllocateCommandBuffers(dev, &cbai, cbs));

    uint32_t per_s = (K + spirits - 1u) / spirits;
    for (uint32_t s = 0; s < spirits; ++s) {
        uint32_t st = s * per_s;
        uint32_t cnt = (st < K) ? ((st + per_s <= K) ? per_s : (K - st)) : 0;
        VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        CHECK_VK(vkBeginCommandBuffer(cbs[s], &bi));
        vkCmdBindPipeline(cbs[s], VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(cbs[s], VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, NULL);
        PC pc = { st, cnt };
        vkCmdPushConstants(cbs[s], pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PC), &pc);
        if (cnt > 0) vkCmdDispatch(cbs[s], cnt, 1, 1);
        CHECK_VK(vkEndCommandBuffer(cbs[s]));
    }
    VkFence fences[4]; VkFenceCreateInfo fci = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    for (uint32_t s = 0; s < spirits; ++s) CHECK_VK(vkCreateFence(dev, &fci, NULL, &fences[s]));

    double t0 = now_ms();
    for (uint32_t s = 0; s < spirits; ++s) {
        VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO }; si.commandBufferCount = 1; si.pCommandBuffers = &cbs[s];
        CHECK_VK(vkQueueSubmit(queues[s % q_count], 1, &si, fences[s]));
    }
    CHECK_VK(vkWaitForFences(dev, spirits, fences, VK_TRUE, UINT64_MAX));
    double t1 = now_ms();
    printf("[STAGE 2 GPU] tiled 4-queue shader on K=%u: %.2f ms (%.2f k mol/s)\n",
           K, t1 - t0, (K / 1e3) / ((t1 - t0) / 1e3));

    FILE *of = fopen(p_o, "wb"); fwrite(bufs[6].mapped, 1, (size_t)K * sizeof(float), of); fclose(of);

    for (uint32_t s = 0; s < spirits; ++s) vkDestroyFence(dev, fences[s], NULL);
    vkDestroyCommandPool(dev, cpool, NULL); vkDestroyDescriptorPool(dev, dp, NULL);
    vkDestroyPipeline(dev, pipe, NULL); vkDestroyPipelineLayout(dev, pl, NULL);
    vkDestroyDescriptorSetLayout(dev, dsl, NULL); vkDestroyShaderModule(dev, sm, NULL);
    for (uint32_t i = 0; i < 7; ++i) { vkDestroyBuffer(dev, bufs[i].buf, NULL); vkFreeMemory(dev, bufs[i].mem, NULL); }
    vkDestroyDevice(dev, NULL); vkDestroyInstance(inst, NULL);
    free(spv); free(qfs); free(devs);
    return 0;
}
