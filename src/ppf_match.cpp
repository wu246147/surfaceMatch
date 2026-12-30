#include <pcl/common/centroid.h>
#include <pcl/filters/voxel_grid.h>
#include "ppf_match.h"
#ifdef SURFACE_EXTRA_METHODS
#include "coarse_match.h"
#endif
#include "gpu_nearest.h"
#include <pcl/features/normal_3d_omp.h>
#include <pcl/filters/random_sample.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/registration/gicp.h>
#include <Eigen/Geometry>
#include <Eigen/Cholesky>
#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <stdexcept>
#include <atomic>
#include <future>
#include <thread>
#include "ppf_votes.h"
#include "match_workers.h"

namespace {
using surface_match::detail::PairEntry;
using surface_match::detail::accumulateVotes;
using Cloud = pcl::PointCloud<pcl::PointXYZ>;
using Normals = pcl::PointCloud<pcl::Normal>;
using Gicp = pcl::GeneralizedIterativeClosestPoint<pcl::PointXYZ, pcl::PointXYZ>;

/** @brief 使用 PCL 自带的协方差算法，对模板或场景预计算局部曲面矩阵。
 * @details 仅为访问 PCL 保护成员而派生，使用与在线 GICP 相同的默认邻域及正则化参数。
 * 临时搜索树仅在预计算时使用，矩阵由模板或当前帧持有，配准期间只读。 */
class TemplateGicp : public Gicp {
public:
    /** @brief 按输入点序计算模板或场景的几何协方差。
     * @param cloud 只读粗点云，单位毫米，点数至少为 GICP 邻域大小。
     * @return 与输入点逐一对应的共享协方差数组，供源或目标配准复用。
     * @throws std::runtime_error 输入点数不足时抛出。 */
    MatricesVectorPtr prepareCovariances(const Cloud::ConstPtr& cloud) {
        if (cloud->size() < static_cast<size_t>(k_correspondences_))
            throw std::runtime_error("点数不足，无法构建 GICP 协方差");
        pcl::search::KdTree<pcl::PointXYZ>::Ptr tree(new pcl::search::KdTree<pcl::PointXYZ>);
        tree->setInputCloud(cloud);
        MatricesVectorPtr matrices(new MatricesVector);
        computeCovariances<pcl::PointXYZ>(cloud, tree, *matrices);
        return matrices;
    }
};
constexpr float Pi = 3.14159265358979323846f;

/** @brief 保存参与 PPF 投票的参考点、单位法向和局部旋转坐标系。
 * @details 局部旋转将法向变到 X 轴，点对绕 X 轴的方位角用于一维位姿投票。 */
struct OrientedPoint {
    Eigen::Vector3f p; ///< 参考点，毫米。
    Eigen::Vector3f n; ///< 单位法向。
    Eigen::Matrix3f frame; ///< 从原坐标系到法向局部坐标系的旋转。
};

/** @brief 提取有限法向并建立参考点坐标系。
 * @param cloud 原始降采样点云。
 * @param voxel 体素边长，毫米。
 * @param maximum 最大抽样点数，必须为正。
 * @return 有效法向的参考点列表。 */
std::vector<OrientedPoint> oriented(const Cloud::ConstPtr& cloud, double voxel, int maximum) {
    pcl::NormalEstimationOMP<pcl::PointXYZ, pcl::Normal> estimator;
    estimator.setInputCloud(cloud);
    estimator.setRadiusSearch(std::max(3 * voxel, 8.0));
    Normals normals;
    estimator.compute(normals);
    std::vector<OrientedPoint> result;
    const size_t stride = std::max<size_t>(1, (cloud->size() + maximum - 1) / maximum);
    for (size_t i = 0; i < cloud->size(); i += stride) {
        Eigen::Vector3f n = normals[i].getNormalVector3fMap();
        if (!n.allFinite() || n.norm() < 0.5f) continue;
        n.normalize();
        result.push_back({(*cloud)[i].getVector3fMap(), n,
            Eigen::Quaternionf::FromTwoVectors(n, Eigen::Vector3f::UnitX()).toRotationMatrix()});
    }
    return result;
}

/** @brief 将标准四维 PPF（距离与三个夹角）量化为哈希索引。
 * @param a 参考点及法向。
 * @param b 配对点及法向。
 * @param angle 角度量化步长，弧度。
 * @param distance 距离量化步长，毫米。
 * @param key 输出离散特征。
 * @param azimuth 输出配对点在参考法向坐标系内的方位角，弧度。
 * @return 点对距离与切向分量有效时为 true，否则不参与投票。 */
bool pairFeature(const OrientedPoint& a, const OrientedPoint& b, float angle, float distance,
                 std::array<int, 4>& key, float& azimuth) {
    const Eigen::Vector3f delta = b.p - a.p;
    const float length = delta.norm();
    if (length < distance) return false;
    const Eigen::Vector3f unit = delta / length;
    const Eigen::Vector3f local = a.frame * unit;
    if (local.tail<2>().norm() < 0.1f) return false;
    key = {static_cast<int>(std::round(length / distance)),
           static_cast<int>(std::round(std::acos(std::clamp(a.n.dot(unit), -1.f, 1.f)) / angle)),
           static_cast<int>(std::round(std::acos(std::clamp(b.n.dot(unit), -1.f, 1.f)) / angle)),
           static_cast<int>(std::round(std::acos(std::clamp(a.n.dot(b.n), -1.f, 1.f)) / angle))};
    azimuth = std::atan2(local.z(), local.y());
    return true;
}

/** @brief 保存候选刚体位姿及几何支持评分。
 * @details 分数由截断最近邻距离得到，越大越好。 */
struct Candidate {
    Eigen::Matrix4f pose; ///< 模板到场景的刚体变换。
    double score; ///< 归一化几何支持评分。
};

/** @brief 将 PCL 点云转换为紧凑 CUDA 坐标数组并建立只读设备索引。
 * @param model 源点云，坐标有限，单位毫米。
 * @param scene 目标点云，坐标有限，单位毫米。
 * @return 独立拥有 GPU 数据的最近邻查询对象，调用方负责其生命周期。
 * @throws std::runtime_error CUDA 初始化或设备内存分配失败。 */
std::unique_ptr<GpuNearest> makeGpuSearch(const Cloud::ConstPtr& model, const Cloud::ConstPtr& scene) {
    std::vector<GpuPoint> source, target;
    source.reserve(model->size());
    target.reserve(scene->size());
    for (const auto& p : *model) source.push_back({p.x,p.y,p.z});
    for (const auto& p : *scene) target.push_back({p.x,p.y,p.z});
    return std::make_unique<GpuNearest>(source,target);
}

/** @brief 计算对离群点有界且同时考虑精度的几何支持评分。
 * @param model 待变换模板点云。
 * @param tree 已建立的场景最近邻索引。
 * @param pose 模板到场景变换。
 * @param distance 评分截断距离，毫米。
 * @param gpu 可为空的 CUDA 索引；非空时使用设备端批量搜索。
 * @return [0,1] 内的平均支持评分。 */
double support(const Cloud::ConstPtr& model, pcl::KdTreeFLANN<pcl::PointXYZ>& tree,
               const Eigen::Matrix4f& pose, double distance, GpuNearest* gpu) {
    std::vector<int> index(1);
    std::vector<float> squared(1);
    double sum = 0;
    const size_t stride = std::max<size_t>(1, model->size() / 1000);
    if (gpu) {
        const auto neighbors = gpu->query(pose.data(), stride, static_cast<float>(distance));
        for (const auto& neighbor : neighbors)
            if (neighbor.index >= 0)
                sum += std::max(0.0, 1.0 - neighbor.squaredDistance / (distance * distance));
        return neighbors.empty() ? 0 : sum / neighbors.size();
    }
    size_t count = 0;
    for (size_t i = 0; i < model->size(); i += stride) {
        const Eigen::Vector4f p = pose * (*model)[i].getVector4fMap();
        if (tree.nearestKSearch(pcl::PointXYZ(p.x(), p.y(), p.z()), 1, index, squared))
            sum += std::max(0.0, 1.0 - squared[0] / (distance * distance));
        ++count;
    }
    return count ? sum / count : 0;
}

/** @brief 每种分辨率的场景每帧只计算一次法向，供同帧所有精配准候选共享。
 * @param scene 当前场景点云，单位毫米，调用期间保持只读。
 * @param voxel 点云体素边长，毫米，须为正。
 * @return 与场景点序一致的法向数组，退化邻域中的无效值由鲁棒优化阶段跳过。 */
Normals sceneNormals(const Cloud::ConstPtr& scene, double voxel) {
    pcl::NormalEstimationOMP<pcl::PointXYZ, pcl::Normal> estimator;
    estimator.setInputCloud(scene);
    estimator.setRadiusSearch(std::max(3 * voxel, 8.0));
    Normals normals;
    estimator.compute(normals);
    return normals;
}

/** @brief 采用多尺度 Huber 加权点到面迭代，求解六自由度小增量。
 * @param model 模板点云。
 * @param scene 场景点云。
 * @param tree 场景最近邻索引。
 * @param normals 当前分辨率下的只读场景法向，与场景点序一一对应。
 * @param initial GICP 给出的初始位姿。
 * @param voxel 输入体素边长，毫米。
 * @param options 对应距离与最终 Huber 尺度配置。
 * @param gpu 可为空的 CUDA 最近邻索引，与输入点云一一对应。
 * @return 鲁棒迭代后的刚体位姿；退化或对应不足时保留最后有效位姿。 */
Eigen::Matrix4f robustRefine(const Cloud::ConstPtr& model, const Cloud::ConstPtr& scene,
    pcl::KdTreeFLANN<pcl::PointXYZ>& tree, const Normals& normals, const Eigen::Matrix4f& initial,
    double voxel, const PpfOptions& options, GpuNearest* gpu) {
    Eigen::Matrix4f pose = initial;
    std::vector<int> index(1);
    std::vector<float> squared(1);
    for (int level : {4, 2, 1}) {
        const double threshold = std::min(options.distance, std::max(2 * voxel * level, 2 * options.robustScale));
        const double sigma = options.robustScale * level;
        for (int iteration = 0; iteration < 20; ++iteration) {
            Eigen::Matrix<double, 6, 6> h = Eigen::Matrix<double, 6, 6>::Zero();
            Eigen::Matrix<double, 6, 1> g = Eigen::Matrix<double, 6, 1>::Zero();
            int count = 0;
            // 以相机坐标中的模板中心为旋转增量原点，降低大平移对数值条件的影响。
            const Eigen::Vector3d center = (pose * (*model)[model->size()/2].getVector4fMap()).head<3>().cast<double>();
            // GPU 返回最近邻索引，仍在 CPU 按原顺序双精度累加法方程。
            const auto gpuNeighbors = gpu ? gpu->query(pose.data(), level, static_cast<float>(threshold)) : std::vector<GpuNeighbor>{};
            for (size_t i = 0; i < model->size(); i += level) {
                const Eigen::Vector3d p = (pose * (*model)[i].getVector4fMap()).head<3>().cast<double>();
                if (gpu) {
                    index[0] = gpuNeighbors[i / level].index;
                    squared[0] = gpuNeighbors[i / level].squaredDistance;
                    if (index[0] < 0 || squared[0] > threshold * threshold) continue;
                } else if (!tree.nearestKSearch(pcl::PointXYZ(static_cast<float>(p.x()), static_cast<float>(p.y()), static_cast<float>(p.z())), 1, index, squared)
                    || squared[0] > threshold * threshold) continue;
                const Eigen::Vector3d n = normals[index[0]].getNormalVector3fMap().cast<double>();
                if (!n.allFinite()) continue;
                const Eigen::Vector3d q = (*scene)[index[0]].getVector3fMap().cast<double>();
                const double r = n.dot(p - q);
                const double w = std::min(1.0, sigma / std::max(std::abs(r), 1e-12));
                Eigen::Matrix<double, 6, 1> j;
                j << (p - center).cross(n), n;
                h.noalias() += w * j * j.transpose();
                g.noalias() += w * j * r;
                ++count;
            }
            if (count < 20) break;
            h.diagonal().array() += 1e-6;
            const Eigen::Matrix<double, 6, 1> x = h.ldlt().solve(-g);
            if (!x.allFinite() || x.head<3>().norm() > 0.2 || x.tail<3>().norm() > threshold) break;
            const double a = x.head<3>().norm();
            Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity();
            if (a > 1e-12) rotation = Eigen::AngleAxisd(a, x.head<3>() / a).toRotationMatrix();
            Eigen::Matrix4f delta = Eigen::Matrix4f::Identity();
            delta.block<3,3>(0,0) = rotation.cast<float>();
            delta.block<3,1>(0,3) = (center - rotation * center + x.tail<3>()).cast<float>();
            pose = delta * pose;
            if (a < 1e-5 && x.tail<3>().norm() < 0.01) break;
        }
    }
    return pose;
}
}

/** @brief 单个模板的几何特征与有向点对投票表。
 * @details 所有索引均引用同一份有序抽样点，构建完成后只读，生命周期由共享指针管理。 */
struct PpfModel {
    Cloud::ConstPtr model; ///< 生成索引的粗模板，持有点云所有权。
    Cloud::ConstPtr fineModel; ///< 同源精配准模板，由模型句柄持有，查找时只读。
    Gicp::MatricesVectorPtr covariances; ///< 预计算的 GICP 源协方差，与粗模板点序对应，查找时只读。
    double voxel; ///< 建模体素边长，毫米。
    int bins; ///< 一周的投票分箱数量。
    float angle; ///< 实际分箱角度，弧度。
    float distance; ///< 点对距离量化步长，毫米。
    std::vector<OrientedPoint> points; ///< 有效模板法向及局部旋转坐标系。
    std::map<std::array<int,4>, std::vector<PairEntry>> pairs; ///< 每种离散特征对应的模板点对。
};

/** @brief 准备共享协方差，仅在 PPF 模式预计算模板有向点对，供同一模型的后续多帧查找复用。
 * @param model 粗模板点云，毫米单位，至少包含20个有效点供 GICP 计算协方差。
 * @param fineModel 同一模板的精配准点云，单位毫米，至少包含100个有限点，建模后须保持只读。
 * @param voxel 粗体素边长，毫米，必须为正。
 * @param options 模板抽样数量和角度步长配置。
 * @return 创建成功后返回只读的完整特征表。
 * @throws std::runtime_error 输入参数或模板几何不足时抛出。 */
std::shared_ptr<const PpfModel> createPpfModel(const Cloud::ConstPtr& model, const Cloud::ConstPtr& fineModel,
                                              double voxel,
                                              const PpfOptions& options) {
    if (!model || model->size() < 20 || !fineModel || fineModel->size() < 100 || !(voxel > 0) || !std::isfinite(voxel) ||
        !(options.angle >= 0.1 && options.angle <= 360) || options.modelSamples < 10)
        throw std::runtime_error("PPF 模板参数无效或模板点数不足");
    auto prepared = std::make_shared<PpfModel>();
    prepared->model = model;
    prepared->fineModel = fineModel;
    prepared->covariances = TemplateGicp{}.prepareCovariances(model);
    prepared->voxel = voxel;
#ifdef SURFACE_EXTRA_METHODS
    // 投影及基元搜索直接使用模板点云，避免构建无关的二次规模点对表。
    if (options.method != 1) return prepared;
#endif
    prepared->points = oriented(model, voxel, options.modelSamples);
    const auto& m = prepared->points;
    if (m.size() < 10) throw std::runtime_error("PPF 模板有效法向点不足");
    prepared->bins = std::max(4, static_cast<int>(std::round(360 / options.angle)));
    prepared->angle = 2 * Pi / prepared->bins;
    prepared->distance = static_cast<float>(2 * voxel);
    std::array<int,4> key;
    float azimuth;
    // 保持模板点对插入顺序，确保相同投票结果具有一致的候选顺序。
    for (size_t i = 0; i < m.size(); ++i)
        for (const auto& other : m)
            if (pairFeature(m[i], other, prepared->angle, prepared->distance, key, azimuth))
                prepared->pairs[key].push_back({i, azimuth});
    if (prepared->pairs.empty()) throw std::runtime_error("模板没有有效点对，请调整体素尺寸");
    return prepared;
}

namespace {
/** @brief 按场景参考点并行计算 PPF 票峰，按原始参考点顺序保存最高两项。
 * @details 各工作线程重复使用私有计票表，原子计数器分配独立结果行，线程结束后才允许评分。
 * @param prepared 调用期间保持只读的模板索引和角度、距离量化参数。
 * @param scene 有效场景采样点，调用期间只读且非空。
 * @param step 参考点之间的正整数步长，沿用原串行采样规则。
 * @return 每行两个按票数降序排列的计票表下标，票数不足三时使用计票表长度作为哨兵。
 * @throws std::bad_alloc 工作区分配失败。后台异常由 future 在调用线程重新抛出。 */
std::vector<std::array<size_t,2>> votePeaks(const PpfModel& prepared,
        const std::vector<OrientedPoint>& scene, size_t step) {
    const size_t rows = (scene.size() + step - 1) / step;
    const size_t cells = prepared.points.size() * prepared.bins;
    std::vector<std::array<size_t,2>> peaks(rows, {cells, cells});
    // 高角度分辨率时限制并行计票表合计约 64 MiB，至少保留一份。
    const size_t budget = (64ull << 20) / (cells * sizeof(unsigned));
    const size_t workers = std::max<size_t>(1, std::min<size_t>(
        {rows, budget, surface_match::detail::workerCount(rows)}));
    std::atomic<size_t> next{0};
    /** @brief 在当前工作线程领取参考点，逐桶累加全部选票并写入该行最高两项。
     * @details 只读借用模板和场景，独占票表与已领取的结果行。票数相同取首项，保留原有顺序。
     * @throws std::bad_alloc 私有计票表分配失败，所有异步任务在函数退出前汇合。 */
    const auto run = [&]() {
        std::vector<unsigned> votes(cells);
        std::array<int,4> key;
        float azimuth;
        for (;;) {
            const size_t row = next.fetch_add(1, std::memory_order_relaxed);
            if (row >= rows) break;
            std::fill(votes.begin(), votes.end(), 0);
            for (const auto& other : scene) {
                if (!pairFeature(scene[row * step], other, prepared.angle, prepared.distance, key, azimuth)) continue;
                const auto found = prepared.pairs.find(key);
                if (found != prepared.pairs.end())
                    accumulateVotes(found->second, azimuth, prepared.angle, prepared.bins, votes);
            }
            for (auto& peak : peaks[row]) {
                const auto best = std::max_element(votes.begin(), votes.end());
                if (*best < 3) break;
                peak = static_cast<size_t>(best - votes.begin());
                *best = 0;
            }
        }
    };
    std::vector<std::future<void>> tasks;
    for (size_t i = 1; i < workers; ++i)
        tasks.push_back(std::async(std::launch::async | std::launch::deferred, run));
    run();
    for (auto& task : tasks) task.get();
    return peaks;
}
}

/** @brief 复用调用方的粗细场景采样，避免界面重复构建点云，评分规则与单点云入口一致。
 * @details 按所选算法生成候选，PPF 按参考点并行投票。按质心分组轮选候选，最终按场景支持点重叠去重，CPU 并行精修评分后顺序合并，GPU 串行执行，避免共享可变的 GPU 查询缓冲。每帧独立持有工作区。
 * @param prepared 有效只读模板索引。
 * @param scene 有限粗场景点，至少二十点，毫米，调用期间只读。
 * @param fineScene 同坐标系精场景，至少一百个有限点，毫米，调用期间只读。
 * @param options 场景投票、精配准及命中距离参数。
 * @param minScore 最小覆盖率，取零到一。
 * @return 去重后按得分降序的结果，无命中时为空。
 * @throws std::runtime_error 参数无效或有效法向不足。 */
std::vector<surface_match::Match> surface_match::find(const PpfModel& prepared,
    const Cloud::ConstPtr& scene, const Cloud::ConstPtr& fineScene, const PpfOptions& options, double minScore) {
    if (!scene || scene->size() < 20 || !fineScene || fineScene->size() < 100 ||
        !(minScore >= 0 && minScore <= 1) || !std::isfinite(options.distance) || !std::isfinite(options.robustScale))
        throw std::runtime_error("场景点数或评分参数无效");
    if (options.distance <= 0 || options.robustScale <= 0 || options.sceneSamples < 10 || options.candidates < 1)
        throw std::runtime_error("PPF 参数无效");
    const auto& model = prepared.model;
    const auto& fineModel = prepared.fineModel;
    std::vector<Candidate> proposals;
    pcl::KdTreeFLANN<pcl::PointXYZ> tree;
    tree.setInputCloud(scene);
    auto gpu = options.useGpu ? makeGpuSearch(model, scene) : nullptr;
    const double voxel = prepared.voxel;
#ifdef SURFACE_EXTRA_METHODS
    if (options.method != 1) {
        for (const auto& pose : coarsePoses(*model, *scene, voxel, options))
            proposals.push_back({pose, support(model, tree, pose, options.distance, gpu.get())});
    } else
#endif
    {
        const auto& m = prepared.points;
        const int bins = prepared.bins;
        const float angle = prepared.angle;
        const auto s = oriented(scene, voxel, options.sceneSamples);
        if (s.size() < 10) throw std::runtime_error("PPF 场景有效法向点不足");
        const size_t step = std::max<size_t>(1, s.size() / 120);
        const auto peaks = votePeaks(prepared, s, step);
        proposals.reserve(2 * peaks.size());
        for (size_t row = 0; row < peaks.size(); ++row) {
            const size_t i = row * step;
            for (const size_t index : peaks[row]) {
                if (index == m.size() * bins) break;
                const auto& reference = m[index / bins];
                const Eigen::Matrix3f rotation = s[i].frame.transpose() *
                    Eigen::AngleAxisf((index % bins) * angle, Eigen::Vector3f::UnitX()).toRotationMatrix() * reference.frame;
                Eigen::Matrix4f pose = Eigen::Matrix4f::Identity();
                pose.block<3,3>(0,0) = rotation;
                pose.block<3,1>(0,3) = s[i].p - rotation * reference.p;
                proposals.push_back({pose, support(model, tree, pose, options.distance, gpu.get())});
            }
        }
    }
    if (proposals.empty()) return {};
    std::sort(proposals.begin(), proposals.end(), [](const Candidate& a, const Candidate& b) { return a.score > b.score; });
    // 用实际质心划分空间区域，模板原点可能远离零件。半径只影响名额分配，不作为最终去重条件。
    Eigen::Vector4f center;
    pcl::compute3DCentroid(*fineModel, center);
    double radius = 0;
    for (const auto& point : *fineModel)
        radius = std::max(radius, double((point.getVector4fMap() - center).norm()));
    const double clusterDistance = std::max(2 * voxel, 0.5 * radius);
    const size_t budget = static_cast<size_t>(options.candidates);
    std::vector<std::vector<Candidate>> groups;
    for (const auto& item : proposals) {
        const Eigen::Vector4f position = item.pose * center;
        size_t g = 0;
        while (g < groups.size() &&
               (groups[g].front().pose * center - position).norm() >= clusterDistance) ++g;
        if (g == groups.size()) {
            // 排序后每组首项得分最高，限制区域数，给同一区域的不同姿态留出精配准名额。
            if (g >= (budget + 1) / 2) continue;
            groups.emplace_back();
        }
        auto& group = groups[g];
        if (group.size() >= budget) continue;
        bool duplicate = false;
        for (const auto& prior : group) {
            if ((prior.pose * center - position).norm() < voxel * 2 &&
                (prior.pose.block<3,3>(0,0) - item.pose.block<3,3>(0,0)).norm() < 0.3f) {
                duplicate = true;
                break;
            }
        }
        if (!duplicate) group.push_back(item);
    }
    // 每轮各区域最多提交一个候选，区域不足时继续用后续姿态补足预算。
    std::vector<Candidate> selected;
    for (size_t round = 0; selected.size() < budget; ++round) {
        const size_t before = selected.size();
        for (const auto& group : groups) {
            if (round < group.size()) selected.push_back(group[round]);
            if (selected.size() == budget) break;
        }
        if (selected.size() == before) break;
    }
    const auto coarseNormals = sceneNormals(scene, voxel);
    // 场景邻域与初始位姿无关，同一帧只计算一次，所有优化器只读访问。
    const auto targetCovariances = TemplateGicp{}.prepareCovariances(scene);
    std::vector<Eigen::Matrix4f> refined(selected.size(), Eigen::Matrix4f::Zero());
    /** @brief 每个工作线程复用私有优化器，保留单个候选的迭代和点序。
     * @param next 共享计数器，领取的下标仅由当前线程写入，越界即退出。 */
    detail::runWorkers(options.useGpu ? 1 : detail::workerCount(selected.size()), [&](std::atomic<size_t>& next) {
        Gicp gicp;
        gicp.setInputSource(model);
        gicp.setSourceCovariances(prepared.covariances);
        gicp.setInputTarget(scene);
        gicp.setTargetCovariances(targetCovariances);
        gicp.setMaxCorrespondenceDistance(options.distance);
        gicp.setMaximumIterations(35);
        gicp.setMaximumOptimizerIterations(12);
        for (;;) {
            const size_t i = next.fetch_add(1, std::memory_order_relaxed);
            if (i >= selected.size()) break;
            const auto& candidate = selected[i];
            Cloud aligned;
            gicp.align(aligned, candidate.pose);
            Eigen::Matrix4f pose = gicp.hasConverged() ? gicp.getFinalTransformation() : candidate.pose;
            if (pose.allFinite())
                refined[i] = robustRefine(model, scene, tree, coarseNormals, pose, voxel, options, gpu.get());
            else
                refined[i] = pose;
        }
    });
    std::vector<Eigen::Matrix4f> poses;
    for (const auto& pose : refined)
        if (pose.allFinite()) poses.push_back(pose);
    if (poses.empty()) return {};

    pcl::KdTreeFLANN<pcl::PointXYZ> fineTree;
    fineTree.setInputCloud(fineScene);
    auto fineGpu = options.useGpu ? makeGpuSearch(fineModel, fineScene) : nullptr;
    const auto fineNormals = sceneNormals(fineScene, std::min(voxel, 2.0));
    std::vector<Match> scored(poses.size());
    std::vector<std::vector<int>> points(poses.size());
    /** @brief 在只读场景索引上独立精修并评分，查询缓冲区由各线程独占。
     * @param next 共享的位姿索引计数器，超出位姿数量时停止领取。 */
    detail::runWorkers(options.useGpu ? 1 : detail::workerCount(poses.size()), [&](std::atomic<size_t>& next) {
        std::vector<int> index(1);
        std::vector<float> squared(1);
        for (;;) {
            const size_t i = next.fetch_add(1, std::memory_order_relaxed);
            if (i >= poses.size()) break;
            const auto pose = robustRefine(fineModel, fineScene, fineTree, fineNormals, poses[i],
                                           std::min(voxel, 2.0), options, fineGpu.get());
            if (!pose.allFinite()) continue;
            std::vector<int> supportPoints;
            int hits = 0;
            double sum = 0;
            for (const auto& point : *fineModel) {
                const Eigen::Vector4f p = pose * point.getVector4fMap();
                if (fineTree.nearestKSearch(pcl::PointXYZ(p.x(), p.y(), p.z()), 1, index, squared) == 1 &&
                    squared[0] <= options.distance * options.distance) {
                    supportPoints.push_back(index[0]);
                    ++hits;
                    sum += squared[0];
                }
            }
            const double score = double(hits) / fineModel->size();
            if (hits && score >= minScore) {
                scored[i] = {pose, score, hits, std::sqrt(sum / hits)};
                std::sort(supportPoints.begin(), supportPoints.end());
                supportPoints.erase(std::unique(supportPoints.begin(), supportPoints.end()), supportPoints.end());
                points[i] = std::move(supportPoints);
            }
        }
    });
    // 合格结果必有支持点。按输入顺序压缩，保证同分候选的去重优先级不受调度影响。
    std::vector<Match> ranked;
    std::vector<std::vector<int>> supports;
    for (size_t i = 0; i < points.size(); ++i) {
        if (points[i].empty()) continue;
        ranked.push_back(scored[i]);
        supports.push_back(std::move(points[i]));
    }
    std::vector<size_t> order;
    for (size_t i = 0; i < ranked.size(); ++i) order.push_back(i);
    std::stable_sort(order.begin(), order.end(), [&ranked](size_t i, size_t j) {
        const auto& a = ranked[i];
        const auto& b = ranked[j];
        return a.score == b.score ? a.rmse < b.rmse : a.score > b.score;
    });
    std::vector<Match> results;
    std::vector<size_t> kept;
    for (size_t i : order) {
        bool duplicate = false;
        for (size_t j : kept) {
            const auto& a = supports[i];
            const auto& b = supports[j];
            size_t x = 0, y = 0, common = 0;
            while (x < a.size() && y < b.size()) {
                if (a[x] < b[y]) ++x;
                else if (a[x] > b[y]) ++y;
                else { ++common; ++x; ++y; }
            }
            // 较小支持集过半被更优结果覆盖时视为重复，保留相邻但支持点独立的零件。
            if (common > std::min(a.size(), b.size()) / 2) {
                duplicate = true;
                break;
            }
        }
        if (!duplicate) {
            kept.push_back(i);
            results.push_back(ranked[i]);
        }
    }
    return results;
}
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
    const pcl::PointCloud<pcl::PointXYZ>::ConstPtr& fineScene, const PpfOptions& options) {
    const auto matches = surface_match::find(prepared, scene, fineScene, options, 0);
    if (matches.empty()) throw std::runtime_error("PPF 未找到有效目标");
    return matches.front().pose;
}

namespace {
/** @brief 用体素网格降低点云密度，再用固定种子的随机采样限制特征计算量。
 * @param input 待处理的点云，调用期间必须保持有效。
 * @param voxel 体素边长，单位毫米，必须大于零。
 * @param maximum 最大保留点数，必须大于零。
 * @param voxelizedCount 可为空；非空时写入体素降采样后、随机限点前的点数。
 * @return 新分配的降采样点云，调用方通过 shared_ptr 持有。 */
Cloud::Ptr downsample(const Cloud::ConstPtr& input, double voxel, unsigned int maximum,
                      std::size_t* voxelizedCount = nullptr) {
    if (!input || input->empty() || !std::isfinite(voxel) || voxel <= 0) throw std::runtime_error("点云或体素参数无效");
    for (const auto& p : *input)
        if (!p.getVector3fMap().allFinite()) throw std::runtime_error("点云含非有限坐标");
    pcl::VoxelGrid<pcl::PointXYZ> filter;
    filter.setInputCloud(input);
    filter.setLeafSize(static_cast<float>(voxel), static_cast<float>(voxel), static_cast<float>(voxel));
    Cloud::Ptr reduced(new Cloud);
    filter.filter(*reduced);
    if (voxelizedCount) *voxelizedCount = reduced->size();
    if (reduced->size() <= maximum) return reduced;
    pcl::RandomSample<pcl::PointXYZ> sampler;
    sampler.setInputCloud(reduced);
    sampler.setSample(maximum);
    sampler.setSeed(2026);
    Cloud::Ptr limited(new Cloud);
    sampler.filter(*limited);
    return limited;
}

}
/** @brief 对单份模板点云进行粗细体素采样并缓存点对索引、法向和协方差。
 * @param cloud 毫米制模板，非空且坐标有限，调用期间只读，返回后可释放。
 * @param voxel 正的粗体素边长，单位毫米，精体素上限为两毫米。
 * @param options 使用模板采样数和角度步长，其他字段在查找时指定。
 * @return 可跨帧复用的只读模型，最后一个共享引用释放时销毁。
 * @throws std::runtime_error 参数无效、采样点数或几何特征不足。 */
std::shared_ptr<const PpfModel> surface_match::create(const Cloud::ConstPtr& cloud, double voxel,
                                       const PpfOptions& options) {
    const auto coarse = downsample(cloud, voxel, 7000);
    const auto fine = downsample(cloud, std::min(voxel, 2.0), 30000);
    return createPpfModel(coarse, fine, voxel, options);
}

/** @brief 使用建模时的体素尺度处理单份场景点云，投票、精配准后按覆盖率排序并去重。
 * @param prepared 由 create 生成的只读模型，调用期间须有效。
 * @param cloud 毫米制场景，非空且坐标有限，调用期间只读，不保留引用。
 * @param options 查找参数，candidates 限制精配准数量，distance 为命中距离上限（毫米）。
 * @param minScore 最小覆盖率，闭区间零到一，默认 0.6。
 * @return 按得分降序排列的独立结果，无合格目标时为空。每次调用独立管理场景资源。
 * @throws std::runtime_error 参数无效、采样或法向不足、请求的 GPU 不可用。 */
std::vector<surface_match::Match> surface_match::find(const PpfModel& prepared, const Cloud::ConstPtr& cloud,
                        const PpfOptions& options, double minScore) {
    const auto coarse = downsample(cloud, prepared.voxel, 12000);
    const auto fine = downsample(cloud, std::min(prepared.voxel, 2.0), 60000);
    return find(prepared, coarse, fine, options, minScore);
}
