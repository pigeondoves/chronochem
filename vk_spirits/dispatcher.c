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

typedef struct {
    VkBuffer buf;
    VkDeviceMemory mem;
    void *mapped;
    VkDeviceSize size;
} GpuBuf;

static GpuBuf create_buf(VkDevice dev, VkPhysicalDevice pd, VkDeviceSize sz, VkBufferUsageFlags usage) {
    GpuBuf g = {0};
    g.size = sz;
    VkBufferCreateInfo bi = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
    bi.size = sz; bi.usage = usage; bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    CHECK_VK(vkCreateBuffer(dev, &bi, NULL, &g.buf));
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(dev, g.buf, &mr);
    uint32_t mt = find_mem_type(pd, mr.memoryTypeBits,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (mt == UINT32_MAX) {
        mt = find_mem_type(pd, mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    }
    VkMemoryAllocateInfo ai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
    ai.allocationSize = mr.size; ai.memoryTypeIndex = mt;
    CHECK_VK(vkAllocateMemory(dev, &ai, NULL, &g.mem));
    CHECK_VK(vkBindBufferMemory(dev, g.buf, g.mem, 0));
    CHECK_VK(vkMapMemory(dev, g.mem, 0, sz, 0, &g.mapped));
    return g;
}

typedef struct { uint32_t N, d_pairs, spirit_id, q_stride; } PC;

int main(int argc, char **argv) {
    const char *spv_p = argv[1], *b_p = argv[2], *phi_p = argv[3], *q_p = argv[4], *out_p = argv[5];
    uint32_t N = (uint32_t)strtoul(argv[6], NULL, 10);
    uint32_t d_base = (uint32_t)strtoul(argv[7], NULL, 10);
    uint32_t spirits = 4;

    VkApplicationInfo app = { VK_STRUCTURE_TYPE_APPLICATION_INFO };
    app.pApplicationName = "qcfb_spirits"; app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
    ici.pApplicationInfo = &app;
    VkInstance inst;
    CHECK_VK(vkCreateInstance(&ici, NULL, &inst));

    uint32_t ndev = 0;
    CHECK_VK(vkEnumeratePhysicalDevices(inst, &ndev, NULL));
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

    uint32_t nqf = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &nqf, NULL);
    VkQueueFamilyProperties *qfs = malloc(nqf * sizeof(VkQueueFamilyProperties));
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &nqf, qfs);
    uint32_t qf_idx = 0, q_count = 1;
    for (uint32_t i = 0; i < nqf; ++i) {
        if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && !(qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) {
            qf_idx = i; q_count = qfs[i].queueCount < spirits ? qfs[i].queueCount : spirits; break;
        }
    }
    if (q_count == 1) {
        for (uint32_t i = 0; i < nqf; ++i) {
            if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qf_idx = i; q_count = 1; break; }
        }
    }
    printf("[VK] async compute qf=%u, queues=%u\n", qf_idx, q_count);

    float prios[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    VkDeviceQueueCreateInfo qci = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
    qci.queueFamilyIndex = qf_idx; qci.queueCount = q_count; qci.pQueuePriorities = prios;
    VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
    dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    VkDevice dev;
    CHECK_VK(vkCreateDevice(pd, &dci, NULL, &dev));
    VkQueue queues[4];
    for (uint32_t i = 0; i < q_count; ++i) vkGetDeviceQueue(dev, qf_idx, i, &queues[i]);

    size_t spv_sz, b_sz, p_sz, q_sz;
    uint8_t *spv = read_file(spv_p, &spv_sz);
    uint8_t *b_data = read_file(b_p, &b_sz);
    uint8_t *p_data = read_file(phi_p, &p_sz);
    uint8_t *q_data = read_file(q_p, &q_sz);
    size_t p_pad = (p_sz + 3u) & ~3u;
    size_t out_sz = (size_t)spirits * N * sizeof(float);

    GpuBuf bufB = create_buf(dev, pd, b_sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    GpuBuf bufP = create_buf(dev, pd, p_pad, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    GpuBuf bufQ = create_buf(dev, pd, q_sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    GpuBuf bufO = create_buf(dev, pd, out_sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    memcpy(bufB.mapped, b_data, b_sz);
    memset(bufP.mapped, 0, p_pad); memcpy(bufP.mapped, p_data, p_sz);
    memcpy(bufQ.mapped, q_data, q_sz);
    free(b_data); free(p_data); free(q_data);

    VkShaderModuleCreateInfo smi = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
    smi.codeSize = spv_sz; smi.pCode = (const uint32_t *)spv;
    VkShaderModule sm;
    CHECK_VK(vkCreateShaderModule(dev, &smi, NULL, &sm));

    VkDescriptorSetLayoutBinding bnds[4] = {0};
    for (uint32_t i = 0; i < 4; ++i) {
        bnds[i].binding = i; bnds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bnds[i].descriptorCount = 1; bnds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    dslci.bindingCount = 4; dslci.pBindings = bnds;
    VkDescriptorSetLayout dsl;
    CHECK_VK(vkCreateDescriptorSetLayout(dev, &dslci, NULL, &dsl));

    VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PC) };
    VkPipelineLayoutCreateInfo plci = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    plci.setLayoutCount = 1; plci.pSetLayouts = &dsl;
    plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &pcr;
    VkPipelineLayout pl;
    CHECK_VK(vkCreatePipelineLayout(dev, &plci, NULL, &pl));

    VkComputePipelineCreateInfo cpci = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = sm; cpci.stage.pName = "main"; cpci.layout = pl;
    VkPipeline pipe;
    CHECK_VK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, NULL, &pipe));

    VkDescriptorPoolSize dps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4 };
    VkDescriptorPoolCreateInfo dpci = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    dpci.maxSets = 1; dpci.poolSizeCount = 1; dpci.pPoolSizes = &dps;
    VkDescriptorPool dp;
    CHECK_VK(vkCreateDescriptorPool(dev, &dpci, NULL, &dp));

    VkDescriptorSetAllocateInfo dsai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    dsai.descriptorPool = dp; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &dsl;
    VkDescriptorSet ds;
    CHECK_VK(vkAllocateDescriptorSets(dev, &dsai, &ds));

    VkDescriptorBufferInfo dbis[4] = {
        {bufB.buf, 0, bufB.size}, {bufP.buf, 0, bufP.size},
        {bufQ.buf, 0, bufQ.size}, {bufO.buf, 0, bufO.size},
    };
    VkWriteDescriptorSet writes[4] = {0};
    for (uint32_t i = 0; i < 4; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = ds; writes[i].dstBinding = i; writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; writes[i].pBufferInfo = &dbis[i];
    }
    vkUpdateDescriptorSets(dev, 4, writes, 0, NULL);

    VkCommandPoolCreateInfo cpoolci = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
    cpoolci.queueFamilyIndex = qf_idx;
    VkCommandPool cpool;
    CHECK_VK(vkCreateCommandPool(dev, &cpoolci, NULL, &cpool));

    VkCommandBuffer cbs[4];
    VkCommandBufferAllocateInfo cbai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
    cbai.commandPool = cpool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = spirits;
    CHECK_VK(vkAllocateCommandBuffers(dev, &cbai, cbs));

    uint32_t groups = (N + 255u) / 256u;
    for (uint32_t s = 0; s < spirits; ++s) {
        VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        CHECK_VK(vkBeginCommandBuffer(cbs[s], &bi));
        vkCmdBindPipeline(cbs[s], VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(cbs[s], VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, NULL);
        PC pc = { N, d_base / 2u, s, 2u * d_base + 4u };
        vkCmdPushConstants(cbs[s], pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PC), &pc);
        vkCmdDispatch(cbs[s], groups, 1, 1);
        CHECK_VK(vkEndCommandBuffer(cbs[s]));
    }

    VkFence fences[4];
    VkFenceCreateInfo fci = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    for (uint32_t s = 0; s < spirits; ++s) CHECK_VK(vkCreateFence(dev, &fci, NULL, &fences[s]));

    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 1; si.pCommandBuffers = &cbs[0];
    CHECK_VK(vkQueueSubmit(queues[0], 1, &si, fences[0]));
    CHECK_VK(vkWaitForFences(dev, 1, &fences[0], VK_TRUE, UINT64_MAX));
    CHECK_VK(vkResetFences(dev, 1, &fences[0]));

    double t0 = now_ms();
    CHECK_VK(vkQueueSubmit(queues[0], 1, &si, fences[0]));
    CHECK_VK(vkWaitForFences(dev, 1, &fences[0], VK_TRUE, UINT64_MAX));
    double t1 = now_ms();
    CHECK_VK(vkResetFences(dev, 1, &fences[0]));
    printf("[BENCH] 1 spirit  (%u mols)   : %.2f ms (%.2f M mol/s)\n", N, t1 - t0, (N / 1e6) / ((t1 - t0) / 1e3));

    double t2 = now_ms();
    for (uint32_t s = 0; s < spirits; ++s) {
        VkSubmitInfo sis = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
        sis.commandBufferCount = 1; sis.pCommandBuffers = &cbs[s];
        CHECK_VK(vkQueueSubmit(queues[s % q_count], 1, &sis, fences[s]));
    }
    CHECK_VK(vkWaitForFences(dev, spirits, fences, VK_TRUE, UINT64_MAX));
    double t3 = now_ms();
    double tot = (double)spirits * N;
    printf("[BENCH] 4 spirits (%u evals)  : %.2f ms (%.2f M mol/s)\n", spirits * N, t3 - t2, (tot / 1e6) / ((t3 - t2) / 1e3));

    FILE *of = fopen(out_p, "wb");
    fwrite(bufO.mapped, 1, out_sz, of);
    fclose(of);

    for (uint32_t s = 0; s < spirits; ++s) vkDestroyFence(dev, fences[s], NULL);
    vkDestroyCommandPool(dev, cpool, NULL);
    vkDestroyDescriptorPool(dev, dp, NULL);
    vkDestroyPipeline(dev, pipe, NULL);
    vkDestroyPipelineLayout(dev, pl, NULL);
    vkDestroyDescriptorSetLayout(dev, dsl, NULL);
    vkDestroyShaderModule(dev, sm, NULL);
    vkDestroyBuffer(dev, bufB.buf, NULL); vkFreeMemory(dev, bufB.mem, NULL);
    vkDestroyBuffer(dev, bufP.buf, NULL); vkFreeMemory(dev, bufP.mem, NULL);
    vkDestroyBuffer(dev, bufQ.buf, NULL); vkFreeMemory(dev, bufQ.mem, NULL);
    vkDestroyBuffer(dev, bufO.buf, NULL); vkFreeMemory(dev, bufO.mem, NULL);
    vkDestroyDevice(dev, NULL);
    vkDestroyInstance(inst, NULL);
    free(spv); free(qfs); free(devs);
    return 0;
}
