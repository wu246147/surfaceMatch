#include "gpu_nearest.h"
#include <stdexcept>

/** @brief CPU-only 编译的占位资源类型，用于释放空指针。 */
struct GpuNearest::Impl {};
/** @brief CPU-only 构建未启用 CUDA 后端。@return 恒为 false。 */
bool gpuRegistrationAvailable() noexcept { return false; }
/** @brief CPU-only 构建无法建立 GPU 索引。
 * @param source 模板点云。
 * @param target 场景点云。
 * @throws std::runtime_error 未编译 CUDA 后端。 */
GpuNearest::GpuNearest(const std::vector<GpuPoint>& source, const std::vector<GpuPoint>& target) {
    (void)source; (void)target;
    throw std::runtime_error("当前程序未编译 CUDA 后端");
}
/** @brief 释放 CPU-only 构建的空设备资源。 */
GpuNearest::~GpuNearest() = default;
/** @brief CPU-only 构建不支持 GPU 查询。
 * @param matrix 变换矩阵。
 * @param stride 点采样间隔。
 * @param maxDistance 最大对应距离，毫米。
 * @throws std::runtime_error 未编译 CUDA 后端。 */
std::vector<GpuNeighbor> GpuNearest::query(const float* matrix, size_t stride, float maxDistance) {
    (void)matrix; (void)stride; (void)maxDistance;
    throw std::runtime_error("当前程序未编译 CUDA 后端");
}
