#pragma once
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <Eigen/Core>
#include <vector>
#include <memory>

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
#ifdef SURFACE_EXTRA_METHODS
    int method = 1; ///< 界面算法编号，1 为点对投票，2 为多视角，3 为平面基元。
#endif
};

/** @brief 持有按固定体素、模板采样数和角度量化生成的只读 PPF 模型。
 * @details 由 createPpfModel 构建，共享指针持有模板及其点对投票表，最后一个引用释放时销毁。 */
struct PpfModel;

/** @brief 离线计算模板法向、局部坐标系及有向点对索引。
 * @param model 有效粗采样模板点云，单位毫米，创建后不得修改。
 * @param fineModel 同一模板的精配准点云，单位毫米，至少包含100个有限点，建模后须保持只读。
 * @param voxel 粗体素边长，毫米，必须为正。
 * @param options 使用其中的模板采样上限和角度量化步长。
 * @return 不可变的模板特征索引，可跨场景复用。
 * @throws std::runtime_error 参数无效或法向点不足时抛出。 */
std::shared_ptr<const PpfModel> createPpfModel(
    const pcl::PointCloud<pcl::PointXYZ>::ConstPtr& model,
    const pcl::PointCloud<pcl::PointXYZ>::ConstPtr& fineModel, double voxel, const PpfOptions& options);

/** @brief 使用预建模板进行全局投票、GICP 和鲁棒点到面精配准。
 * @param prepared 创建阶段生成的模板特征，调用期间保持有效。
 * @param scene 粗场景点云，单位毫米，已过滤非有限点。
 * @param fineScene 细体素场景点云，单位毫米。
 * @param options 场景抽样与精配准参数，模板索引参数由创建阶段确定。
 * @return 模板到场景的刚体变换。
 * @throws std::runtime_error 参数无效、法向不足或全局投票未生成候选时抛出。
 * @note 每帧独立持有场景数据和优化器，不共享场景状态。 */
Eigen::Matrix4f findPpfModel(const PpfModel& prepared,
    const pcl::PointCloud<pcl::PointXYZ>::ConstPtr& scene,
    const pcl::PointCloud<pcl::PointXYZ>::ConstPtr& fineScene, const PpfOptions& options);

namespace surface_match {
using Cloud = pcl::PointCloud<pcl::PointXYZ>;
/** @brief 一个目标的最终配准结果，按值持有，不依赖场景或模型的生命周期。
 * @details 位姿和分数来自同一次精配准。分数只描述模板覆盖率，遮挡会降低分数。 */
struct Match {
    Eigen::Matrix4f pose; ///< 模板到场景的齐次变换，平移单位毫米。
    double score; ///< 精模板命中点数除以精模板总点数，范围为零到一。
    int inliers; ///< 距场景最近点不超过 distance 的模板点数。
    double rmse; ///< 命中点的三维距离均方根，单位毫米。
};

/** @brief 对单份模板点云进行粗细体素采样并缓存点对索引、法向和协方差。
 * @param cloud 毫米制模板，非空且坐标有限，调用期间只读，返回后可释放。
 * @param voxel 正的粗体素边长，单位毫米，精体素上限为两毫米。
 * @param options 使用模板采样数和角度步长，其他字段在查找时指定。
 * @return 可跨帧复用的只读模型，最后一个共享引用释放时销毁。
 * @throws std::runtime_error 参数无效、采样点数或几何特征不足。 */
std::shared_ptr<const PpfModel> create(const Cloud::ConstPtr& cloud, double voxel,
                                       const PpfOptions& options = {});

/** @brief 使用建模时的体素尺度处理单份场景点云，投票、精配准后按覆盖率排序并去重。
 * @param prepared 由 create 生成的只读模型，调用期间须有效。
 * @param cloud 毫米制场景，非空且坐标有限，调用期间只读，不保留引用。
 * @param options 查找参数，candidates 限制精配准数量，distance 为命中距离上限（毫米）。
 * @param minScore 最小覆盖率，闭区间零到一，默认 0.6。
 * @return 按得分降序排列的独立结果，无合格目标时为空。每次调用独立管理场景资源。
 * @throws std::runtime_error 参数无效、采样或法向不足、请求的 GPU 不可用。 */
std::vector<Match> find(const PpfModel& prepared, const Cloud::ConstPtr& cloud,
                        const PpfOptions& options = {}, double minScore = 0.6);

/** @brief 复用调用方的粗细场景采样，避免界面重复构建点云，评分规则与单点云入口一致。
 * @param prepared 有效只读模板索引。
 * @param scene 有限粗场景点，至少二十点，毫米，调用期间只读。
 * @param fineScene 同坐标系精场景，至少一百个有限点，毫米，调用期间只读。
 * @param options 场景投票、精配准及命中距离参数。
 * @param minScore 最小覆盖率，取零到一。
 * @return 去重后按得分降序的结果，无命中时为空。
 * @throws std::runtime_error 参数无效或有效法向不足。 */
std::vector<Match> find(const PpfModel& prepared, const Cloud::ConstPtr& scene,
                        const Cloud::ConstPtr& fineScene, const PpfOptions& options, double minScore);
}
