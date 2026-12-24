#pragma once
#include <cstddef>
#include <memory>
#include <vector>

/** @brief CUDA 最近邻搜索使用的紧凑三维坐标，单位毫米。
 * @details 与 PCL 点类型的内存布局无关，上传前由调用方复制坐标。 */
struct GpuPoint {
    float x; ///< X 坐标，毫米。
    float y; ///< Y 坐标，毫米。
    float z; ///< Z 坐标，毫米。
};

/** @brief GPU 最近邻查询结果。
 * @details index 对应构建索引时的原始目标点序号；无阈值内对应时 index 为 -1。 */
struct GpuNeighbor {
    int index; ///< 场景点索引，或 -1。
    float squaredDistance; ///< 最近邻平方距离，平方毫米。
};

/** @brief 检查 CUDA 后端是否能够访问至少一个支持的 GPU。
 * @return 可访问 CUDA 设备时返回 true；CPU-only 构建及运行库错误返回 false。 */
bool gpuRegistrationAvailable() noexcept;

/** @brief 在 GPU 上保存一次匹配所需的源点云及目标 KD 树。
 * @details 构造时上传模型与目标索引，后续查询仅传入刚体变换和采样步长。
 * 对象拥有 CUDA 内存，析构时释放；同一个对象只允许一个工作线程顺序调用。 */
class GpuNearest {
public:
    /** @brief 构建平衡 KD 树并上传源点云和目标树。
     * @param source 原始模板点坐标，不得为空。
     * @param target 场景点坐标，不得为空；向量可在构造完成后释放。
     * @throws std::runtime_error CUDA 不可用、输入无效或分配上传失败时抛出。 */
    GpuNearest(const std::vector<GpuPoint>& source, const std::vector<GpuPoint>& target);
    /** @brief 释放 GPU 设备内存及内部主机对象。 */
    ~GpuNearest();
    GpuNearest(const GpuNearest&) = delete;
    GpuNearest& operator=(const GpuNearest&) = delete;
    /** @brief 按顺序查询变换后源点在目标 KD 树的精确最近邻。
     * @param matrix 行列式存储方式为列主序的 4×4 float 刚体矩阵，平移单位毫米；
     * 该指针须指向至少16个有效数值，调用结束后不保留。
     * @param stride 源点采样间隔，必须大于零。
     * @param maxDistance 最大对应距离，毫米，必须为正。
     * @return 按源点采样顺序返回最近邻索引及平方距离，未找到的项索引为 -1。
     * @throws std::runtime_error CUDA 查询失败时抛出。 */
    std::vector<GpuNeighbor> query(const float* matrix, size_t stride, float maxDistance);
private:
    struct Impl; ///< 隐藏 CUDA 资源及设备缓冲区，避免主程序依赖 CUDA 头文件。
    std::unique_ptr<Impl> impl_; ///< 唯一拥有设备资源。
};
