#include "gpu_nearest.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>

namespace {
/** @brief 平衡 KD 树节点，保存点、原始索引与左右子节点。
 * @details 分割坐标由节点的 axis 指定；子节点索引为 -1 表示空。 */
struct Node {
    GpuPoint p; ///< 目标点坐标。
    int index; ///< 目标点的原始索引。
    int left; ///< 左子树索引。
    int right; ///< 右子树索引。
    int axis; ///< 分割维度 X=0、Y=1、Z=2。
};

/** @brief 保存一次查询的 4×4 列主序矩阵，作为 CUDA 核函数参数按值传递。 */
struct Transform {
    float v[16]; ///< 列主序模板到场景坐标变换。
};

/** @brief 读出指定空间维度的坐标。
 * @param p 三维点。
 * @param axis 维度索引，0 至 2。
 * @return 对应坐标值，毫米。 */
__host__ __device__ float coordinate(const GpuPoint& p, int axis) {
    return axis == 0 ? p.x : axis == 1 ? p.y : p.z;
}

/** @brief 检查 CUDA 运行时返回值并保留错误详情。
 * @param status CUDA 返回状态。
 * @param operation 操作名称，不能为空。
 * @throws std::runtime_error CUDA 状态非成功时抛出。 */
void checkCuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

/** @brief 按坐标中位数递归构建平衡 KD 树。
 * @param target 原始目标坐标。
 * @param ids 参与分割的原始索引数组，构建过程中调整顺序。
 * @param begin 子区间起始位置。
 * @param end 子区间终止位置，不含末尾。
 * @param depth 树深度，用于选取分割轴。
 * @param nodes 输出紧凑 KD 树节点数组。
 * @return 当前子树根节点索引；空区间返回 -1。 */
int buildTree(const std::vector<GpuPoint>& target, std::vector<int>& ids,
              size_t begin, size_t end, int depth, std::vector<Node>& nodes) {
    if (begin == end) return -1;
    const size_t mid = begin + (end - begin) / 2;
    const int axis = depth % 3;
    // 中位数分割保证树深度为对数级，设备查询仅需要固定长度的小栈。
    std::nth_element(ids.begin() + begin, ids.begin() + mid, ids.begin() + end,
        [&](int a, int b) { return coordinate(target[a], axis) < coordinate(target[b], axis); });
    const int index = static_cast<int>(nodes.size());
    nodes.push_back({target[ids[mid]], ids[mid], -1, -1, axis});
    const int left = buildTree(target, ids, begin, mid, depth + 1, nodes);
    const int right = buildTree(target, ids, mid + 1, end, depth + 1, nodes);
    nodes[index].left = left;
    nodes[index].right = right;
    return index;
}

/** @brief 每个 CUDA 线程独立变换一个模型点并遍历 KD 树，进行阈值内精确最近邻查找。
 * @param source 设备端模板坐标。
 * @param count 模板点数。
 * @param stride 模板采样间隔。
 * @param nodes 设备端平衡 KD 树，根索引为0。
 * @param transform 列主序刚体变换。
 * @param limit 对应距离平方，平方毫米。
 * @param output 设备端输出缓冲区，至少容纳 ceil(count/stride) 项。
 * @details 若分割平面距离大于当前最优距离则剪枝；相等时按原始索引打破平局。 */
__global__ void nearestKernel(const GpuPoint* source, size_t count, size_t stride,
    const Node* nodes, Transform transform, float limit, GpuNeighbor* output) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i * stride >= count) return;
    const auto p = source[i * stride];
    const float* t = transform.v;
    const GpuPoint q{
        t[0]*p.x + t[4]*p.y + t[8]*p.z + t[12],
        t[1]*p.x + t[5]*p.y + t[9]*p.z + t[13],
        t[2]*p.x + t[6]*p.y + t[10]*p.z + t[14]};
    GpuNeighbor best{-1,limit};
    int stack[32];
    float bounds[32];
    int size = 0;
    int index = 0;
    while (index >= 0 || size > 0) {
        if (index < 0) {
            --size;
            if (bounds[size] > best.squaredDistance) continue;
            index = stack[size];
        }
        const Node node = nodes[index];
        const float dx = q.x - node.p.x, dy = q.y - node.p.y, dz = q.z - node.p.z;
        const float d = dx*dx + dy*dy + dz*dz;
        if (d < best.squaredDistance || (d == best.squaredDistance && (best.index < 0 || node.index < best.index)))
            best = {node.index,d};
        const float diff = coordinate(q,node.axis) - coordinate(node.p,node.axis);
        const int nearIndex = diff < 0 ? node.left : node.right;
        const int farIndex = diff < 0 ? node.right : node.left;
        const float bound = diff * diff;
        if (farIndex >= 0 && bound <= best.squaredDistance) {
            stack[size] = farIndex;
            bounds[size] = bound;
            ++size;
        }
        index = nearIndex;
    }
    output[i] = best;
}
}

/** @brief GPU 查询实例实际持有的设备缓冲区。
 * @details 构造失败仍由析构释放已成功分配的资源；禁止共享缓冲区并发写入。 */
struct GpuNearest::Impl {
    GpuPoint* source = nullptr; ///< 源点云设备内存。
    Node* tree = nullptr; ///< 平衡 KD 树设备内存。
    GpuNeighbor* output = nullptr; ///< 查询输出设备缓冲区。
    size_t count = 0; ///< 源点数，即输出容量上限。
    /** @brief 释放全部已分配设备内存，支持部分初始化失败。 */
    ~Impl() {
        if (output) cudaFree(output);
        if (tree) cudaFree(tree);
        if (source) cudaFree(source);
    }
};

bool gpuRegistrationAvailable() noexcept {
    int count=0;
    return cudaGetDeviceCount(&count)==cudaSuccess && count>0;
}

GpuNearest::GpuNearest(const std::vector<GpuPoint>& source, const std::vector<GpuPoint>& target)
    : impl_(std::make_unique<Impl>()) {
    if (!gpuRegistrationAvailable() || source.empty() || target.empty() ||
        target.size() >= static_cast<size_t>(2147483647))
        throw std::runtime_error("CUDA 最近邻搜索初始化失败：设备不可用或点云无效");
    std::vector<int> ids(target.size());
    std::iota(ids.begin(),ids.end(),0);
    std::vector<Node> nodes;
    nodes.reserve(target.size());
    buildTree(target,ids,0,ids.size(),0,nodes);
    impl_->count=source.size();
    checkCuda(cudaMalloc(&impl_->source,source.size()*sizeof(GpuPoint)),"cudaMalloc source");
    checkCuda(cudaMalloc(&impl_->tree,nodes.size()*sizeof(Node)),"cudaMalloc tree");
    checkCuda(cudaMalloc(&impl_->output,source.size()*sizeof(GpuNeighbor)),"cudaMalloc output");
    checkCuda(cudaMemcpy(impl_->source,source.data(),source.size()*sizeof(GpuPoint),cudaMemcpyHostToDevice),"cudaMemcpy source");
    checkCuda(cudaMemcpy(impl_->tree,nodes.data(),nodes.size()*sizeof(Node),cudaMemcpyHostToDevice),"cudaMemcpy tree");
}

GpuNearest::~GpuNearest() = default;

std::vector<GpuNeighbor> GpuNearest::query(const float* matrix, size_t stride, float maxDistance) {
    if (!matrix || stride==0 || !(maxDistance>0)) throw std::runtime_error("CUDA 最近邻查询参数无效");
    Transform t;
    std::copy_n(matrix,16,t.v);
    const size_t count=(impl_->count+stride-1)/stride;
    constexpr int threads=128;
    nearestKernel<<<static_cast<unsigned>((count+threads-1)/threads),threads>>>(impl_->source,
        impl_->count,stride,impl_->tree,t,maxDistance*maxDistance,impl_->output);
    checkCuda(cudaGetLastError(),"CUDA nearestKernel");
    std::vector<GpuNeighbor> result(count);
    checkCuda(cudaMemcpy(result.data(),impl_->output,count*sizeof(GpuNeighbor),cudaMemcpyDeviceToHost),"CUDA nearest results");
    return result;
}
