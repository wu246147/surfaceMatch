#include "ppf_match.h"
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

namespace {
using Cloud = pcl::PointCloud<pcl::PointXYZ>;
using Normals = pcl::PointCloud<pcl::Normal>;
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

/** @brief 保存模板参考点索引及点对方位角，用于全局投票。
 * @details index 指向本次匹配构建的模板参考点集合。 */
struct PairEntry {
    size_t index; ///< 模板参考点索引。
    float azimuth; ///< 模板点对方位角，弧度。
};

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

/** @brief 采用多尺度 Huber 加权点到面迭代，求解六自由度小增量。
 * @param model 模板点云。
 * @param scene 场景点云。
 * @param tree 场景最近邻索引。
 * @param initial GICP 给出的初始位姿。
 * @param voxel 输入体素边长，毫米。
 * @param options 对应距离与最终 Huber 尺度配置。
 * @param gpu 可为空的 CUDA 最近邻索引，与输入点云一一对应。
 * @return 鲁棒迭代后的刚体位姿；退化或对应不足时保留最后有效位姿。 */
Eigen::Matrix4f robustRefine(const Cloud::ConstPtr& model, const Cloud::ConstPtr& scene,
    pcl::KdTreeFLANN<pcl::PointXYZ>& tree, const Eigen::Matrix4f& initial,
    double voxel, const PpfOptions& options, GpuNearest* gpu) {
    pcl::NormalEstimationOMP<pcl::PointXYZ, pcl::Normal> estimator;
    estimator.setInputCloud(scene);
    estimator.setRadiusSearch(std::max(3 * voxel, 8.0));
    Normals normals;
    estimator.compute(normals);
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

/** @brief 执行 PPF 多候选全局搜索，并通过 GICP 和多尺度鲁棒点到面 ICP 精配准。
 * @param model 粗模板点云，毫米单位。
 * @param scene 粗场景点云，毫米单位。
 * @param fineModel 细体素模板点云，毫米单位。
 * @param fineScene 细体素场景点云，毫米单位。
 * @param voxel 粗配准体素边长，毫米。
 * @param options PPF 与精配准独立参数。
 * @return 模板到场景的刚体变换。
 * @throws std::runtime_error 参数错误、有效法向点不足或全局投票没有候选时抛出。 */
Eigen::Matrix4f matchPpfGicpRicp(const Cloud::ConstPtr& model, const Cloud::ConstPtr& scene,
                                const Cloud::ConstPtr& fineModel, const Cloud::ConstPtr& fineScene,
                                double voxel, const PpfOptions& options) {
    if (options.distance <= 0 || options.angle <= 0 || options.robustScale <= 0 ||
        options.modelSamples < 10 || options.sceneSamples < 10 || options.candidates < 1)
        throw std::runtime_error("PPF 参数无效");
    const auto m = oriented(model, voxel, options.modelSamples);
    const auto s = oriented(scene, voxel, options.sceneSamples);
    if (m.size() < 10 || s.size() < 10) throw std::runtime_error("PPF 有效法向点不足");
    const int bins = std::max(4, static_cast<int>(std::round(360 / options.angle)));
    const float angle = 2 * Pi / bins;
    const float distance = static_cast<float>(2 * voxel);
    std::map<std::array<int, 4>, std::vector<PairEntry>> pairs;
    std::array<int,4> key;
    float azimuth;
    // 模板特征只计算一次，所有场景参考点共享同一哈希索引。
    for (size_t i = 0; i < m.size(); ++i)
        for (const auto& other : m)
            if (pairFeature(m[i], other, angle, distance, key, azimuth))
                pairs[key].push_back({i, azimuth});
    std::vector<Candidate> proposals;
    pcl::KdTreeFLANN<pcl::PointXYZ> tree;
    tree.setInputCloud(scene);
    auto gpu = options.useGpu ? makeGpuSearch(model, scene) : nullptr;
    const size_t step = std::max<size_t>(1, s.size() / 120);
    std::vector<unsigned> votes(m.size() * bins);
    for (size_t i = 0; i < s.size(); i += step) {
        std::fill(votes.begin(), votes.end(), 0);
        for (const auto& other : s) {
            if (!pairFeature(s[i], other, angle, distance, key, azimuth)) continue;
            const auto found = pairs.find(key);
            if (found == pairs.end()) continue;
            for (const auto& pair : found->second) {
                const int bin = (static_cast<int>(std::round((azimuth - pair.azimuth)/angle)) % bins + bins) % bins;
                ++votes[pair.index * bins + bin];
            }
        }
        // 每个场景参考点保留两项最高票，避免单一局部重复几何垄断候选。
        for (int k = 0; k < 2; ++k) {
            const auto best = std::max_element(votes.begin(), votes.end());
            if (*best < 3) break;
            const size_t index = static_cast<size_t>(best - votes.begin());
            *best = 0;
            const auto& reference = m[index / bins];
            const Eigen::Matrix3f rotation = s[i].frame.transpose() *
                Eigen::AngleAxisf((index % bins) * angle, Eigen::Vector3f::UnitX()).toRotationMatrix() * reference.frame;
            Eigen::Matrix4f pose = Eigen::Matrix4f::Identity();
            pose.block<3,3>(0,0) = rotation;
            pose.block<3,1>(0,3) = s[i].p - rotation * reference.p;
            proposals.push_back({pose, support(model, tree, pose, options.distance, gpu.get())});
        }
    }
    if (proposals.empty()) throw std::runtime_error("PPF 全局匹配没有有效候选");
    std::sort(proposals.begin(), proposals.end(), [](const Candidate& a, const Candidate& b) { return a.score > b.score; });
    std::vector<Candidate> selected;
    for (const auto& item : proposals) {
        bool duplicate = false;
        for (const auto& prior : selected) {
            if ((prior.pose.block<3,1>(0,3) - item.pose.block<3,1>(0,3)).norm() < voxel * 2 &&
                (prior.pose.block<3,3>(0,0) - item.pose.block<3,3>(0,0)).norm() < 0.3f) duplicate = true;
        }
        if (!duplicate) selected.push_back(item);
        if (selected.size() >= static_cast<size_t>(options.candidates)) break;
    }
    pcl::GeneralizedIterativeClosestPoint<pcl::PointXYZ, pcl::PointXYZ> gicp;
    gicp.setInputSource(model);
    gicp.setInputTarget(scene);
    gicp.setMaxCorrespondenceDistance(options.distance);
    gicp.setMaximumIterations(35);
    gicp.setMaximumOptimizerIterations(12);
    Candidate best = {selected.front().pose, -1.0};
    for (const auto& candidate : selected) {
        Cloud aligned;
        gicp.align(aligned, candidate.pose);
        Eigen::Matrix4f pose = gicp.hasConverged() ? gicp.getFinalTransformation() : candidate.pose;
        if (!pose.allFinite()) continue;
        pose = robustRefine(model, scene, tree, pose, voxel, options, gpu.get());
        const double score = support(model, tree, pose, options.distance, gpu.get());
        if (score > best.score) best = {pose, score};
    }
    // 在高分辨率点云上重新计算法向并收敛最终位姿，粗配准采样不限制最终精度。
    pcl::KdTreeFLANN<pcl::PointXYZ> fineTree;
    fineTree.setInputCloud(fineScene);
    auto fineGpu = options.useGpu ? makeGpuSearch(fineModel, fineScene) : nullptr;
    return robustRefine(fineModel, fineScene, fineTree, best.pose,
                        std::min(voxel, 2.0), options, fineGpu.get());
}


