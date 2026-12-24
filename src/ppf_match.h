#pragma once
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <Eigen/Core>
#include <vector>

/** @brief 独立的 PPF、GICP 与鲁棒点到面精配准参数。
 * @details 所有距离使用毫米；由调用方按值传递，工作线程独立使用。 */
struct PpfOptions {
    double distance = 35; ///< 精配准和结果评分的最大对应距离。
    double angle = 15; ///< 点对特征和旋转投票的角度量化步长，单位度。
    int modelSamples = 450; ///< 模板参与点对特征计算的最大点数。
    int sceneSamples = 2000; ///< 场景参加全局投票的最大点数。
    int candidates = 4; ///< 最多进入局部配准的候选位姿数，默认为4。
    double robustScale = 4; ///< 最终 Huber 鲁棒损失尺度，毫米。
    bool useGpu = false; ///< 选择 CUDA 批量最近邻搜索；设备不可用时报告错误。
};

/** @brief 根据有向点对不变量进行全局投票，筛选位姿，再用 GICP 和鲁棒点到面 ICP 优化。
 * @param model 毫米单位模板点云，调用期间只读，要求已过滤非有限点。
 * @param scene 毫米单位场景点云，调用期间只读，要求已过滤非有限点。
 * @param fineModel 精配准模板点云，采用更细体素采样，毫米单位。
 * @param fineScene 精配准场景点云，毫米单位。
 * @param voxel 输入点云体素边长，毫米，必须为正。
 * @param options PPF 投票和局部配准参数，所有数值必须为正。
 * @return 模板到场景的刚体变换；无有效候选时抛出运行时异常。
 * @note 无共享可变状态，可由独立工作线程调用。 */
Eigen::Matrix4f matchPpfGicpRicp(const pcl::PointCloud<pcl::PointXYZ>::ConstPtr& model,
    const pcl::PointCloud<pcl::PointXYZ>::ConstPtr& scene,
    const pcl::PointCloud<pcl::PointXYZ>::ConstPtr& fineModel,
    const pcl::PointCloud<pcl::PointXYZ>::ConstPtr& fineScene, double voxel, const PpfOptions& options);

