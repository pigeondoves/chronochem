#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

#define CHECK_VK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { \
    fprintf(stderr, "VK ERR %d at line %d\n", (int)r_, __LINE__); exit(1); } } while (0)

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6;
}

static uint8_t *read_file(const char *path, size_t *out_sz) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END);
    size_t sz = (size_t)ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *buf = (uint8_t *)malloc(sz);
    if (!buf || fread(buf, 1, sz, f) != sz) { fprintf(stderr, "read failed: %s\n", path); exit(1); }
    fclose(f);
    *out_sz = sz;
    return buf;
}

static uint32_t find_mem_type(VkPhysicalDevice pd, uint32_t type_bits, VkMemoryPropertyFlags req) {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) && ((mp.memoryTypes[i].propertyFlags & req) == req)) return i;
    }
    return UINT32_MAX;
}

typedef struct { VkBuffer buf; VkDeviceMemory mem; void *mapped; VkDeviceSize size; } GpuBuf;

static GpuBuf create_buf(VkDevice dev, VkPhysicalDevice pd, VkDeviceSize sz, VkBufferUsageFlags usage) {
    GpuBuf g = {0}; g.size = sz;
    VkBufferCreateInfo bi = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
    bi.size = sz; bi.usage = usage; bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    CHECK_VK(vkCreateBuffer(dev, &bi, NULL, &g.buf));
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, g.buf, &mr);
    uint32_t mt = find_mem_type(pd, mr.memoryTypeBits,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (mt == UINT32_MAX)
        mt = find_mem_type(pd, mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    VkMemoryAllocateInfo ai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
    ai.allocationSize = mr.size; ai.memoryTypeIndex = mt;
    CHECK_VK(vkAllocateMemory(dev, &ai, NULL, &g.mem));
    CHECK_VK(vkBindBufferMemory(dev, g.buf, g.mem, 0));
    CHECK_VK(vkMapMemory(dev, g.mem, 0, sz, 0, &g.mapped));
    return g;
}

typedef struct { uint32_t start_idx, count, use_wg, pad; } PC;

int main(int argc, char **argv) {
    const char *wk = argv[1];
    uint32_t N = (uint32_t)strtoul(argv[2], NULL, 10);
    uint32_t n_run = (uint32_t)strtoul(argv[3], NULL, 10);
    uint32_t chunk = 8192;
    uint32_t spirits = 4;

    char p_spv[512], p_b[512], p_f[512], p_p[512], p_w[512], p_t[512], p_q[512], p_o[512];
    snprintf(p_spv, sizeof(p_spv), "%s/qcfb_v4_exact.spv", wk);
    snprintf(p_b, sizeof(p_b), "%s/B_fp16.bin", wk);
    snprintf(p_f, sizeof(p_f), "%s/F_fp16.bin", wk);
    snprintf(p_p, sizeof(p_p), "%s/Phi_fp16.bin", wk);
    snprintf(p_w, sizeof(p_w), "%s/Wg_f32.bin", wk);
    snprintf(p_t, sizeof(p_t), "%s/tmp_src_f32.bin", wk);
    snprintf(p_q, sizeof(p_q), "%s/q_v4.bin", wk);
    snprintf(p_o, sizeof(p_o), "%s/scores_v4.bin", wk);

    VkApplicationInfo app = { VK_STRUCTURE_TYPE_APPLICATION_INFO };
    app.pApplicationName = "qcfb_v4_exact"; app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
    ici.pApplicationInfo = &app;
    VkInstance inst; CHECK_VK(vkCreateInstance(&ici, NULL, &inst));

    uint32_t ndev = 0; CHECK_VK(vkEnumeratePhysicalDevices(inst, &ndev, NULL));
    VkPhysicalDevice *devs = malloc(ndev * sizeof(VkPhysicalDevice));
    CHECK_VK(vkEnumeratePhysicalDevices(inst, &ndev, devs));
    VkPhysicalDevice pd = devs[0];
    VkPhysicalDeviceProperties props;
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
    float prios[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    VkDeviceQueueCreateInfo qci = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
    qci.queueFamilyIndex = qf_idx; qci.queueCount = q_count; qci.pQueuePriorities = prios;
    VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
    dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    VkDevice dev; CHECK_VK(vkCreateDevice(pd, &dci, NULL, &dev));
    VkQueue queues[4];
    for (uint32_t i = 0; i < q_count; ++i) vkGetDeviceQueue(dev, qf_idx, i, &queues[i]);

    size_t spv_sz, b_sz, f_sz, p_sz, w_sz, t_sz, q_sz;
    uint8_t *spv = read_file(p_spv, &spv_sz);
    uint8_t *b_d = read_file(p_b, &b_sz);
    uint8_t *f_d = read_file(p_f, &f_sz);
    uint8_t *p_d = read_file(p_p, &p_sz);
    uint8_t *w_d = read_file(p_w, &w_sz);
    uint8_t *t_d = read_file(p_t, &t_sz);
    uint8_t *q_d = read_file(p_q, &q_sz);
    size_t p_pad = (p_sz + 3u) & ~3u;
    size_t o_sz = (size_t)N * sizeof(float);

    GpuBuf bufs[7] = {
        create_buf(dev, pd, b_sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT),
        create_buf(dev, pd, f_sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT),
        create_buf(dev, pd, p_pad, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT),
        create_buf(dev, pd, w_sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT),
        create_buf(dev, pd, t_sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT),
        create_buf(dev, pd, q_sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT),
        create_buf(dev, pd, o_sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT),
    };
    memcpy(bufs[0].mapped, b_d, b_sz);
    memcpy(bufs[1].mapped, f_d, f_sz);
    memset(bufs[2].mapped, 0, p_pad); memcpy(bufs[2].mapped, p_d, p_sz);
    memcpy(bufs[3].mapped, w_d, w_sz);
    memcpy(bufs[4].mapped, t_d, t_sz);
    memcpy(bufs[5].mapped, q_d, q_sz);
    free(b_d); free(f_d); free(p_d); free(w_d); free(t_d); free(q_d);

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
    plci.setLayoutCount = 1; plci.pSetLayouts = &dsl;
    plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &pcr;
    VkPipelineLayout pl; CHECK_VK(vkCreatePipelineLayout(dev, &plci, NULL, &pl));

    VkComputePipelineCreateInfo cpci = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = sm; cpci.stage.pName = "main"; cpci.layout = pl;
    VkPipeline pipe; CHECK_VK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, NULL, &pipe));

    VkDescriptorPoolSize dps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 7 };
    VkDescriptorPoolCreateInfo dpci = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    dpci.maxSets = 1; dpci.poolSizeCount = 1; dpci.pPoolSizes = &dps;
    VkDescriptorPool dp; CHECK_VK(vkCreateDescriptorPool(dev, &dpci, NULL, &dp));

    VkDescriptorSetAllocateInfo dsai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    dsai.descriptorPool = dp; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &dsl;
    VkDescriptorSet ds; CHECK_VK(vkAllocateDescriptorSets(dev, &dsai, &ds));

    VkDescriptorBufferInfo dbis[7];
    VkWriteDescriptorSet writes[7] = {0};
    for (uint32_t i = 0; i < 7; ++i) {
        dbis[i].buffer = bufs[i].buf; dbis[i].offset = 0; dbis[i].range = bufs[i].size;
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = ds; writes[i].dstBinding = i; writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; writes[i].pBufferInfo = &dbis[i];
    }
    vkUpdateDescriptorSets(dev, 7, writes, 0, NULL);

    VkCommandPoolCreateInfo cpoolci = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
    cpoolci.queueFamilyIndex = qf_idx;
    cpoolci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool cpool; CHECK_VK(vkCreateCommandPool(dev, &cpoolci, NULL, &cpool));

    VkCommandBuffer cbs[4];
    VkCommandBufferAllocateInfo cbai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
    cbai.commandPool = cpool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = spirits;
    CHECK_VK(vkAllocateCommandBuffers(dev, &cbai, cbs));

    VkFence fences[4];
    VkFenceCreateInfo fci = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    for (uint32_t s = 0; s < spirits; ++s) CHECK_VK(vkCreateFence(dev, &fci, NULL, &fences[s]));

    double t0 = now_ms();
    uint32_t slot = 0;
    for (uint32_t start = 0; start < n_run; start += chunk) {
        uint32_t cnt = (start + chunk <= n_run) ? chunk : (n_run - start);
        uint32_t s = slot % spirits;
        CHECK_VK(vkWaitForFences(dev, 1, &fences[s], VK_TRUE, UINT64_MAX));
        CHECK_VK(vkResetFences(dev, 1, &fences[s]));
        CHECK_VK(vkResetCommandBuffer(cbs[s], 0));
        VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        CHECK_VK(vkBeginCommandBuffer(cbs[s], &bi));
        vkCmdBindPipeline(cbs[s], VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(cbs[s], VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, NULL);
        PC pc = { start, cnt, 1u, 0u };
        vkCmdPushConstants(cbs[s], pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PC), &pc);
        vkCmdDispatch(cbs[s], (cnt + 63u) / 64u, 1, 1);
        CHECK_VK(vkEndCommandBuffer(cbs[s]));
        VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
        si.commandBufferCount = 1; si.pCommandBuffers = &cbs[s];
        CHECK_VK(vkQueueSubmit(queues[s % q_count], 1, &si, fences[s]));
        slot++;
    }
    CHECK_VK(vkWaitForFences(dev, spirits, fences, VK_TRUE, UINT64_MAX));
    double t1 = now_ms();
    printf("[BENCH EXACT v4] %u mols across %u async queues : %.2f ms (%.2f k mol/s)\n",
           n_run, q_count, t1 - t0, (n_run / 1e3) / ((t1 - t0) / 1e3));

    FILE *of = fopen(p_o, "wb");
    fwrite(bufs[6].mapped, 1, (size_t)n_run * sizeof(float), of);
    fclose(of);

    for (uint32_t s = 0; s < spirits; ++s) vkDestroyFence(dev, fences[s], NULL);
    vkDestroyCommandPool(dev, cpool, NULL);
    vkDestroyDescriptorPool(dev, dp, NULL);
    vkDestroyPipeline(dev, pipe, NULL);
    vkDestroyPipelineLayout(dev, pl, NULL);
    vkDestroyDescriptorSetLayout(dev, dsl, NULL);
    vkDestroyShaderModule(dev, sm, NULL);
    for (uint32_t i = 0; i < 7; ++i) { vkDestroyBuffer(dev, bufs[i].buf, NULL); vkFreeMemory(dev, bufs[i].mem, NULL); }
    vkDestroyDevice(dev, NULL);
    vkDestroyInstance(inst, NULL);
    free(spv); free(qfs); free(devs);
    return 0;
}
