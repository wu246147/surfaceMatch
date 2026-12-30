#include <QtConcurrent/QtConcurrent>
#include <QApplication>
#include <QComboBox>
#include <QCheckBox>
#include "gpu_nearest.h"
#include <QStackedWidget>
#include <QSplitter>
#include <QFontDatabase>
#include <QScrollArea>
#include "ppf_match.h"
#include <QDoubleSpinBox>
#include <QDir>
#include <QElapsedTimer>
#include <QFile>
#include <QFileDialog>
#include <QFileInfo>
#include <QDateTime>
#include <memory>
#include <QFormLayout>
#include <QGraphicsPixmapItem>
#include <QGraphicsScene>
#include <QGraphicsView>
#include <QFutureWatcher>
#include <QGridLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QImageReader>
#include <QLabel>
#include <QLineEdit>
#include <QMessageBox>
#include <QMouseEvent>
#include <QPainter>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QRegularExpression>
#include <QSettings>
#include <QStringList>
#include <QSpinBox>
#include <QStandardPaths>
#include <QTabWidget>
#include <QTimer>
#include <QVBoxLayout>
#include <QVector3D>
#include <QVector>
#include <QWheelEvent>
#include <QWidget>
#include <QCloseEvent>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <pcl/common/transforms.h>
#include <pcl/features/fpfh_omp.h>
#include <pcl/features/normal_3d_omp.h>
#include <pcl/filters/random_sample.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/io/ply_io.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/registration/icp.h>
#include <pcl/registration/sample_consensus_prerejective.h>
#include <algorithm>
#include <cstddef>
#include <cmath>
#include <limits>
#include <iostream>
#include <vector>
#include <functional>
#include <stdexcept>

namespace {

/** @brief 描述与 RGB/深度图共用像素网格的针孔相机内参。
 * @details fx、fy 为水平和垂直焦距，cx、cy 为主点坐标，四者均以像素为单位。
 * 深度反投影使用这些值生成毫米坐标；焦距须为正，读取函数负责校验。 */
struct Camera {
    double fx = 0; ///< 水平方向焦距，单位像素。
    double fy = 0; ///< 垂直方向焦距，单位像素。
    double cx = 0; ///< 主点横坐标，单位像素。
    double cy = 0; ///< 主点纵坐标，单位像素。
};

/** @brief 每个窗口或批处理独立持有的模板准备结果，由单个后台任务串行更新。 */
struct ModelCache;

/** @brief 保存一次几何匹配的独立输入快照。
 * @details GUI 线程填写后按值传给工作线程，不共享控件状态。输入路径只读，输出路径可写；
 * 深度范围、体素大小及对应距离统一使用毫米，depthRatio 为每个原始深度值对应的毫米数。
 * pixelStep 和 iterations 必须为正，数值约束由 runMatch 复核。 */
struct MatchOptions {
    bool useCloud = false; ///< 直接读取毫米制场景点云，跳过相机和图像处理。
    bool filterCloudZ = false; ///< 仅对 PLY 可选，启用时按场景坐标系 Z 闭区间裁剪。
    QString scenePly; ///< 点云模式下必填的场景文件。
    QString intrinsics; ///< 相机内参文本路径。
    QString model; ///< 模板 PLY 点云路径，点坐标须为毫米。
    QString rgb; ///< 与深度图逐像素对齐的场景彩色图路径。
    QString depth; ///< 16 位单通道场景深度图路径。
    QString output; ///< 结果文件写入目录。
    double depthRatio = 0.1; ///< 原始深度值到毫米的换算系数。
    double zMin = 1900; ///< 保留场景点的最小 Z 深度，单位毫米。
    double zMax = 2700; ///< 保留场景点的最大 Z 深度，单位毫米，必须大于 zMin。
    double voxel = 6; ///< 点云体素降采样边长，单位毫米。
    double maxDistance = 35; ///< ICP 和内点评分允许的最近邻距离，单位毫米。
    int pixelStep = 4; ///< 深度图反投影时的像素采样间隔。
    int iterations = 2000; ///< 全局 RANSAC 的最大迭代次数。
    bool usePpf = false; ///< 为真时使用共享 GICP 和 RICP 的粗定位流程。
    PpfOptions ppf; ///< 新算法专用配置快照。
    bool createOnly = false; ///< 仅准备模板，不读取相机内参和场景。
    std::shared_ptr<ModelCache> cache; ///< 窗口或批次独有的缓存；调用方保证同一时刻只有一个任务使用。
};

using Cloud = pcl::PointCloud<pcl::PointXYZ>;
using Features = pcl::PointCloud<pcl::FPFHSignature33>;

/** @brief 保存工作线程返回的位姿、质量指标与只读点云。
 * @details pose 把毫米单位的模板点变换到场景相机坐标系。点云由共享指针持有，
 * 可在 GUI 线程绘制；工作线程完成后不再修改。qualityAccepted 仅是几何支持率筛选，
 * 不能代替对投影图和点云图的人工核验。点数分别记录输入、粗体素、精体素和限点阶段；
 * error 非空表示计算或写盘失败。 */
struct MatchResult {
    bool createdOnly = false; ///< 本次任务仅创建模板，未产生场景位姿。
    bool modelReused = false; ///< 本次查找复用了已完成的模板预计算。
    qint64 prepareMs = 0; ///< 获取模板的耗时，含文件状态检查及必要时的重建，毫秒。
    QString error; ///< 失败原因；空字符串表示流程完成。
    QString method; ///< 当前候选位姿采用的算法。
    QString overlay; ///< 结果叠加图路径。
    QString outputDirectory; ///< 当前任务实际使用的输出目录，避免运行中界面编辑改变保存位置。
    Eigen::Matrix4f pose = Eigen::Matrix4f::Identity(); ///< 模板到场景的 4×4 刚体变换，平移单位毫米。
    int modelPoints = 0; ///< 用于匹配的降采样模板点数。
    int scenePoints = 0; ///< 用于匹配的降采样场景点数。
    int sourceModelPoints = 0; ///< PLY 读入并移除非有限坐标后的模板点数。
    int sampledScenePoints = 0; ///< 按像素步长取样且通过深度范围筛选的场景点数。
    int coarseModelVoxelPoints = 0; ///< 粗体素降采样后、随机限点前的模板点数。
    int coarseSceneVoxelPoints = 0; ///< 粗体素降采样后、随机限点前的场景点数。
    int coarseModelPoints = 0; ///< 粗匹配模板点数，最多 7000。
    int coarseScenePoints = 0; ///< 粗匹配场景点数，最多 12000。
    int fineModelVoxelPoints = 0; ///< 精体素降采样后、随机限点前的模板点数；FPFH 模式等于粗体素点数。
    int fineSceneVoxelPoints = 0; ///< 精体素降采样后、随机限点前的场景点数；FPFH 模式等于粗体素点数。
    double coarseVoxelMm = 0; ///< 粗点云体素边长，单位毫米，对应用户输入。
    double fineVoxelMm = 0; ///< 精点云体素边长，单位毫米；GICP 流程最多为 2。
    int inliers = 0; ///< 位姿变换后落在距离阈值内的模板点数。
    std::vector<surface_match::Match> matches; ///< 按覆盖率降序保存的精配准候选，首项用于原有单目标显示。
    double inlierFraction = 0; ///< 内点数相对于模板点数的比例。
    double rmse = std::numeric_limits<double>::infinity(); ///< 内点最近邻距离的均方根，单位毫米。
    bool qualityAccepted = false; ///< 几何指标是否达到启发式筛选标准。
    qint64 processingMs = 0; ///< 从开始读取输入到算出候选位姿的耗时，单位毫秒。
    qint64 totalMs = 0; ///< 从开始读取输入到写完结果的总耗时，单位毫秒；失败时为失败前耗时。
    QVector<QPair<QString, qint64>> stageTimes; ///< 按执行顺序记录各阶段名称与耗时，单位毫秒。
    Cloud::ConstPtr sceneCloud; ///< 供绘图的场景点云共享只读指针。
    Cloud::ConstPtr alignedModel; ///< 供绘图的已变换模板点云共享只读指针。
};

/** @brief 从文本内参文件解析针孔模型。仅匹配 fx、fy、cx、cy 的赋值行，避免把其他文字当成数字。
 * @param path 内参文本文件路径，须存在且可读。
 * @return 焦距和主点均有效的内参。
 * @throws std::runtime_error 文件不可读、字段缺失或焦距非正时抛出。 */
Camera readCamera(const QString& path) {
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly | QIODevice::Text)) throw std::runtime_error("无法读取相机内参文件");
    const QString content = QString::fromUtf8(file.readAll());
    auto value = [&](const QString& key) {
        const QRegularExpression regex(QStringLiteral("\\b%1\\s*=\\s*([-+]?\\d+(?:\\.\\d+)?)").arg(key));
        const auto match = regex.match(content);
        if (!match.hasMatch()) throw std::runtime_error(("内参缺少 " + key).toStdString());
        return match.captured(1).toDouble();
    };
    Camera c{value("fx"), value("fy"), value("cx"), value("cy")};
    if (c.fx <= 0 || c.fy <= 0) throw std::runtime_error("相机焦距必须大于零");
    return c;
}

/** @brief 用 QFile 读取可能含中文路径的图像，再交给 OpenCV 解码。
 * @param path 图像文件路径。
 * @param flags OpenCV 的 imdecode 解码标志。
 * @return 解码后的图像；空矩阵表示读取或解码失败。 */
cv::Mat readImage(const QString& path, int flags) {
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly)) return {};
    const QByteArray bytes = file.readAll();
    return cv::imdecode(cv::Mat(1, bytes.size(), CV_8UC1, const_cast<char*>(bytes.constData())), flags);
}

/** @brief 将深度图转换为场景相机坐标系点云，并按深度范围排除背景。
 * @param depth 单通道 CV_16U 深度图，原始值按 ratio 换算为毫米。
 * @param camera 与深度图像素网格一致的相机内参。
 * @param options 像素步长、深度比例与有效深度范围；深度单位为毫米。
 * @return 新分配的点云，由 shared_ptr 自动管理；无效深度不进入点云。
 * @throws std::runtime_error 深度类型不符或筛选后点数过少时抛出。 */
Cloud::Ptr depthToCloud(const cv::Mat& depth, const Camera& camera, const MatchOptions& options) {
    if (depth.type() != CV_16UC1) throw std::runtime_error("深度图必须是单通道 16 位图像");
    Cloud::Ptr cloud(new Cloud);
    cloud->reserve(static_cast<std::size_t>(depth.total() / (options.pixelStep * options.pixelStep)));
    for (int y = 0; y < depth.rows; y += options.pixelStep) {
        const auto* row = depth.ptr<unsigned short>(y);
        for (int x = 0; x < depth.cols; x += options.pixelStep) {
            const double z = row[x] * options.depthRatio;
            if (!row[x] || z < options.zMin || z > options.zMax) continue;
            cloud->push_back(pcl::PointXYZ(static_cast<float>((x-camera.cx)*z/camera.fx),
                                           static_cast<float>((y-camera.cy)*z/camera.fy),
                                           static_cast<float>(z)));
        }
    }
    if (cloud->size() < 100) throw std::runtime_error("有效场景点不足；请检查深度比例和深度范围");
    return cloud;
}

/** @brief 用体素网格降低点云密度，再用固定种子的随机采样限制特征计算量。
 * @param input 待处理的点云，调用期间必须保持有效。
 * @param voxel 体素边长，单位毫米，必须大于零。
 * @param maximum 最大保留点数，必须大于零。
 * @param voxelizedCount 可为空；非空时写入体素降采样后、随机限点前的点数。
 * @return 新分配的降采样点云，调用方通过 shared_ptr 持有。 */
Cloud::Ptr downsample(const Cloud::ConstPtr& input, double voxel, unsigned int maximum,
                      std::size_t* voxelizedCount = nullptr) {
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

/** @brief 计算每个点的局部法向量与 FPFH 特征，用于无初始位姿时的全局匹配。
 * @param cloud 已降采样的点云，调用期间保持有效。
 * @param voxel 体素边长，毫米；法线和特征邻域分别按其倍数设置。
 * @return 与输入点云逐点对应的 FPFH 描述子点云。
 * @throws pcl 内部算法异常会传递给调用方。 */
Features::Ptr computeFeatures(const Cloud::ConstPtr& cloud, double voxel) {
    pcl::search::KdTree<pcl::PointXYZ>::Ptr tree(new pcl::search::KdTree<pcl::PointXYZ>);
    pcl::PointCloud<pcl::Normal>::Ptr normals(new pcl::PointCloud<pcl::Normal>);
    pcl::NormalEstimationOMP<pcl::PointXYZ, pcl::Normal> normalEstimator;
    normalEstimator.setInputCloud(cloud);
    normalEstimator.setSearchMethod(tree);
    normalEstimator.setRadiusSearch(std::max(voxel * 3, 12.0));
    normalEstimator.compute(*normals);
    pcl::FPFHEstimationOMP<pcl::PointXYZ, pcl::Normal, pcl::FPFHSignature33> estimator;
    estimator.setInputCloud(cloud);
    estimator.setInputNormals(normals);
    estimator.setSearchMethod(tree);
    estimator.setRadiusSearch(std::max(voxel * 6, 25.0));
    Features::Ptr features(new Features);
    estimator.compute(*features);
    return features;
}

/** @brief 保存最近一次成功创建的模板和用于判断复用条件的参数。
 * @details 由一个窗口或批处理独占，串行准备及查找。粗细点云和索引通过共享指针管理，
 * 新模型完整构建成功后才替换旧模型。场景、候选位姿与优化器均在查找时独立生成。 */
struct ModelCache {
    QString path; ///< 模板规范绝对路径。
    qint64 size = 0; ///< 模板文件字节数。
    qint64 modified = 0; ///< 模板修改时间，毫秒时间戳。
    double voxel = 0; ///< 粗体素边长，毫米。
    int samples = 0; ///< PPF 模板参考点数量上限。
    double angle = 0; ///< PPF 角度量化步长，度。
    int sourcePoints = 0; ///< 有限模板点数。
    size_t coarseCount = 0; ///< 粗体素限点前点数。
    size_t fineCount = 0; ///< 精体素限点前点数。
    Cloud::ConstPtr coarse; ///< 粗匹配模板，最多 7000 点。
    int method = 1; ///< 缓存的粗定位算法编号，切换算法时重新建模。
    Cloud::ConstPtr fine; ///< 精配准模板，FPFH 模式复用粗模板。
    std::shared_ptr<const PpfModel> ppf; ///< 共享精配准模板，仅 PPF 模式持有点对索引。
    Features::Ptr features; ///< FPFH 模式专用描述子，首次需要全局配准时建立。
};

/** @brief 准备模板点云和特征；命中缓存时仅校验文件元数据及建模参数。
 * @param options 模板文件及当前算法参数，体素单位毫米，PPF 角度单位度。
 * @param cache 当前窗口或批处理持有的独立模型，调用方须串行访问。
 * @return true 表示直接复用，false 表示成功创建新模板。
 * @throws std::runtime_error 文件不可用、点数不足、创建中源文件发生变化或特征构建失败。
 * @note 显式 Create 总是重新构建，可覆盖保留原文件时间和大小的原地修改。 */
bool prepareModel(const MatchOptions& options, ModelCache& cache) {
    const QFileInfo info(options.model);
    if (!info.isFile() || !info.isReadable()) throw std::runtime_error("模板文件不存在或不可读");
    const QString path = info.canonicalFilePath();
    const qint64 modified = info.lastModified().toMSecsSinceEpoch();
    const qint64 bytes = info.size();
    if (!options.createOnly && cache.coarse && cache.path == path && cache.size == bytes &&
        cache.modified == modified && cache.voxel == options.voxel &&
        options.usePpf == static_cast<bool>(cache.ppf) &&
        (!options.usePpf || (cache.method == options.ppf.method && cache.samples == options.ppf.modelSamples && cache.angle == options.ppf.angle)))
        return true;
    ModelCache next;
    next.path = path;
    next.size = bytes;
    next.modified = modified;
    next.voxel = options.voxel;
    next.method = options.ppf.method;
    next.samples = options.ppf.modelSamples;
    next.angle = options.ppf.angle;
    Cloud::Ptr raw(new Cloud);
    if (pcl::io::loadPLYFile<pcl::PointXYZ>(path.toLocal8Bit().constData(), *raw) < 0 || raw->empty())
        throw std::runtime_error("PLY 模型读取失败或为空");
    Cloud::Ptr finite(new Cloud);
    finite->reserve(raw->size());
    for (const auto& p : *raw)
        if (pcl::isFinite(p)) finite->push_back(p);
    next.sourcePoints = static_cast<int>(finite->size());
    if (finite->size() < 100) throw std::runtime_error("模板有效点数不足");
    next.coarse = downsample(finite, options.voxel, 7000, &next.coarseCount);
    next.fineCount = next.coarseCount;
    next.fine = options.usePpf
        ? downsample(finite, std::min(options.voxel, 2.0), 30000, &next.fineCount) : next.coarse;
    if (next.fine->size() < 100 || next.coarse->size() < 20)
        throw std::runtime_error("模板降采样后点数过少，请减小体素尺寸");
    if (options.usePpf)
        next.ppf = createPpfModel(next.coarse, next.fine, options.voxel, options.ppf);
    else if (options.createOnly)
        next.features = computeFeatures(next.coarse, options.voxel);
    const QFileInfo after(options.model);
    if (after.canonicalFilePath() != path || after.size() != bytes || after.lastModified().toMSecsSinceEpoch() != modified)
        throw std::runtime_error("创建期间模型文件已变化，请重新创建");
    cache = std::move(next);
    return false;
}
/** @brief 统计给定位姿下模型点到场景点的最近邻支持率和均方根距离。
 * @param model 已降采样的模型点云。
 * @param sceneKd 为场景点云建立的最近邻索引，调用期间保持有效。
 * @param pose 模型坐标到场景相机坐标的刚体变换，平移单位毫米。
 * @param maxDistance 最近邻允许的最大距离，毫米。
 * @param inliers 输出满足距离阈值的模型点数。
 * @param rmse 输出内点的均方根距离，毫米；无内点时为正无穷。
 * @return 内点数除以模型点数的比例，范围 [0,1]。 */
double scorePose(const Cloud::ConstPtr& model, pcl::KdTreeFLANN<pcl::PointXYZ>& sceneKd,
                 const Eigen::Matrix4f& pose, double maxDistance, int& inliers, double& rmse) {
    inliers = 0;
    double squaredSum = 0;
    std::vector<int> indices(1);
    std::vector<float> squared(1);
    for (const auto& point : *model) {
        const Eigen::Vector4f p = pose * point.getVector4fMap();
        const pcl::PointXYZ moved(p.x(), p.y(), p.z());
        if (sceneKd.nearestKSearch(moved, 1, indices, squared) == 1 &&
            squared[0] <= maxDistance * maxDistance) {
            ++inliers;
            squaredSum += squared[0];
        }
    }
    rmse = inliers ? std::sqrt(squaredSum / inliers) : std::numeric_limits<double>::infinity();
    return model->empty() ? 0 : static_cast<double>(inliers) / model->size();
}

/** @brief 以指定初始位姿执行 ICP，并返回最终模型到场景的变换。
 * @param model 模型点云。
 * @param scene 场景点云。
 * @param initial 初始刚体变换；平移单位毫米。
 * @param maxDistance ICP 对应点的最大距离，毫米。
 * @return ICP 收敛后的位姿；未收敛时保留 initial。 */
Eigen::Matrix4f refineIcp(const Cloud::ConstPtr& model, const Cloud::ConstPtr& scene,
                          const Eigen::Matrix4f& initial, double maxDistance) {
    pcl::IterativeClosestPoint<pcl::PointXYZ, pcl::PointXYZ> icp;
    icp.setInputSource(model);
    icp.setInputTarget(scene);
    icp.setMaxCorrespondenceDistance(maxDistance);
    icp.setMaximumIterations(60);
    icp.setTransformationEpsilon(1e-6);
    Cloud aligned;
    icp.align(aligned, initial);
    return icp.hasConverged() ? icp.getFinalTransformation() : initial;
}

/** @brief 用 PCL 的 FPFH 与预拒绝 RANSAC 搜索无初始位姿的模型到场景变换。
 * @param model 降采样模型点云。
 * @param scene 降采样场景点云。
 * @param voxel 体素边长，毫米，用于设置特征半径与对应点阈值。
 * @param modelFeatures 与模板点序一致的描述子，由当前模板缓存持有。
 * @param iterations RANSAC 最大迭代次数，必须为正。
 * @param pose 输出模型到场景变换，仅成功时写入。
 * @return 算法找到候选位姿且收敛时为 true。 */
bool globalAlign(const Cloud::ConstPtr& model, const Cloud::ConstPtr& scene,
                 double voxel, const Features::ConstPtr& modelFeatures, int iterations, Eigen::Matrix4f& pose) {

    const auto sceneFeatures = computeFeatures(scene, voxel);
    pcl::SampleConsensusPrerejective<pcl::PointXYZ, pcl::PointXYZ, pcl::FPFHSignature33> aligner;
    aligner.setInputSource(model);
    aligner.setSourceFeatures(modelFeatures);
    aligner.setInputTarget(scene);
    aligner.setTargetFeatures(sceneFeatures);
    aligner.setMaximumIterations(iterations);
    aligner.setNumberOfSamples(3);
    aligner.setCorrespondenceRandomness(5);
    aligner.setSimilarityThreshold(0.9f);
    aligner.setMaxCorrespondenceDistance(static_cast<float>(voxel * 2.5));
    aligner.setInlierFraction(0.08f);
    Cloud aligned;
    aligner.align(aligned);
    if (!aligner.hasConverged()) return false;
    pose = aligner.getFinalTransformation();
    return true;
}

/** @brief 将匹配结果写为 JSON，并保存场景点云、变换后的模型及图像模式下的 RGB 投影图。
 * @details JSON 记录位姿、几何质量、各阶段点数及写盘前的计算耗时；
 * 场景点云是精配准和显示使用的降采样点云。
 * @param options 包含输出目录及原始文件路径的输入快照。
 * @param camera 与场景图像匹配的内参，点云模式忽略。
 * @param rgb 场景彩色图，调用期间有效，点云模式允许为空。
 * @param model 模型降采样点云。
 * @param scene 场景降采样点云。
 * @param result 含位姿与质量指标的结果；仅图像模式填入投影图路径。
 * @throws std::runtime_error 输出目录或文件写入失败时抛出。 */
void saveOutputs(const MatchOptions& options, const Camera& camera, const cv::Mat& rgb,
                 const Cloud::ConstPtr& model, const Cloud::ConstPtr& scene, MatchResult& result) {
    QDir dir(options.output);
    if (!dir.exists() && !QDir().mkpath(options.output)) throw std::runtime_error("无法创建输出目录");
    const QString scenePath = dir.filePath("scene_cloud.ply");
    const QString alignedPath = dir.filePath("aligned_model.ply");
    if (pcl::io::savePLYFileBinary(scenePath.toLocal8Bit().constData(), *scene) < 0)
        throw std::runtime_error("场景点云写入失败");
    Cloud aligned;
    pcl::transformPointCloud(*model, aligned, result.pose);
    result.sceneCloud = scene;
    result.alignedModel.reset(new Cloud(aligned));
    if (pcl::io::savePLYFileBinary(alignedPath.toLocal8Bit().constData(), aligned) < 0)
        throw std::runtime_error("配准模型写入失败");
    if (!options.useCloud) {
        cv::Mat overlay = rgb.clone();
        for (const auto& point : aligned) {
            if (point.z <= 0) continue;
            const int u = cvRound(camera.fx * point.x / point.z + camera.cx);
            const int v = cvRound(camera.fy * point.y / point.z + camera.cy);
            if (u >= 0 && v >= 0 && u < overlay.cols && v < overlay.rows)
                cv::circle(overlay, cv::Point(u, v), 2, cv::Scalar(0, 255, 0), -1);
        }
        result.overlay = dir.filePath("overlay.png");
        if (!cv::imwrite(result.overlay.toLocal8Bit().constData(), overlay))
            throw std::runtime_error("投影图写入失败");
    }
    cv::FileStorage file(dir.filePath("pose.json").toLocal8Bit().constData(),
                         cv::FileStorage::WRITE | cv::FileStorage::FORMAT_JSON);
    if (!file.isOpened()) throw std::runtime_error("位姿文件写入失败");
    cv::Mat pose(4, 4, CV_32F);
    for (int row = 0; row < 4; ++row)
        for (int col = 0; col < 4; ++col) pose.at<float>(row, col) = result.pose(row, col);
    file << "T_scene_from_model" << pose;
    file << "translation_unit" << "mm";
    file << "method" << result.method.toStdString();
    file << "model_reused" << result.modelReused;
    file << "model_prepare_ms" << static_cast<double>(result.prepareMs);
    file << "inliers" << result.inliers;
    file << "inlier_fraction" << result.inlierFraction;
    file << "score" << result.inlierFraction;
    if (!result.matches.empty()) {
        file << "matches" << "[";
        for (const auto& item : result.matches) {
            for (int row = 0; row < 4; ++row)
                for (int col = 0; col < 4; ++col) pose.at<float>(row, col) = item.pose(row, col);
            file << "{" << "pose" << pose << "score" << item.score << "rmse_mm" << item.rmse << "}";
        }
        file << "]";
    }
    file << "rmse_mm" << result.rmse;
    file << "quality_accepted" << result.qualityAccepted;
    file << "source_model_points" << result.sourceModelPoints;
    file << "sampled_scene_points" << result.sampledScenePoints;
    file << "coarse_model_voxel_points" << result.coarseModelVoxelPoints;
    file << "coarse_scene_voxel_points" << result.coarseSceneVoxelPoints;
    file << "coarse_model_points" << result.coarseModelPoints;
    file << "coarse_scene_points" << result.coarseScenePoints;
    file << "fine_model_voxel_points" << result.fineModelVoxelPoints;
    file << "fine_scene_voxel_points" << result.fineSceneVoxelPoints;
    file << "fine_model_points" << result.modelPoints;
    file << "fine_scene_points" << result.scenePoints;
    file << "coarse_voxel_mm" << result.coarseVoxelMm;
    file << "fine_voxel_mm" << result.fineVoxelMm;
    file << "processing_time_ms" << static_cast<double>(result.processingMs);
    for (const auto& stage : result.stageTimes)
        if (stage.first == "点云匹配") file << "matching_time_ms" << static_cast<double>(stage.second);
    file.release();
}

/** @brief 在后台线程读取指定文件、生成场景点云并完成几何匹配。
 * @details 创建阶段只处理模板。查找阶段校验模板缓存，记录模板准备、读取数据、点云生成、点云匹配和保存耗时。
 * 场景来自深度反投影或毫米制 PLY，后者无需内参，在体素化前按需过滤 Z，避免背景占用有限的采样名额。记录有效输入、粗细体素和随机限点后的实际数量。FPFH 模式沿用原有 ICP 与
 * 全局候选逻辑；PPF 模式使用粗点云全局搜索，再使用细点云精修。
 * @param options 界面参数的值拷贝，工作期间不读取任何 GUI 控件。
 * @return 含输出路径与质量指标的结果；失败时 error 提供原因。
 * @note 同一缓存必须串行访问。仅查找成功时向 options.output 写入结果，创建模型期间无需场景输入。 */
MatchResult runMatch(const MatchOptions& options) {
    MatchResult result;
    result.outputDirectory = options.output;
    QElapsedTimer timer;
    timer.start();
    qint64 previousMs = 0;
    // 记录单调时钟中相邻阶段的差值；name 是用户可见的阶段名称，结果写入返回对象。
    auto recordStage = [&](const QString& name) {
        const qint64 currentMs = timer.elapsed();
        result.stageTimes.append(qMakePair(name, currentMs - previousMs));
        previousMs = currentMs;
    };
    try {
        if (!(options.voxel > 0) || !std::isfinite(options.voxel) || (!options.createOnly &&
            (((!options.useCloud || options.filterCloudZ) &&
              (!std::isfinite(options.zMin) || !std::isfinite(options.zMax) || options.zMin >= options.zMax)) ||
             (!options.useCloud && (options.depthRatio <= 0 || options.pixelStep < 1)) || options.maxDistance <= 0 || options.iterations < 1)))

            throw std::runtime_error("请检查深度比例、范围及匹配参数");
        ModelCache localCache;
        ModelCache& prepared = options.cache ? *options.cache : localCache;
        result.modelReused = prepareModel(options, prepared);
        result.prepareMs = timer.elapsed();
        recordStage(result.modelReused ? "复用模型" : "创建模型");
        result.sourceModelPoints = prepared.sourcePoints;
        result.coarseModelVoxelPoints = static_cast<int>(prepared.coarseCount);
        result.fineModelVoxelPoints = static_cast<int>(prepared.fineCount);
        const auto& coarseModel = prepared.coarse;
        const auto& model = prepared.fine;
        result.coarseModelPoints = static_cast<int>(coarseModel->size());
        result.modelPoints = static_cast<int>(model->size());
        if (options.createOnly) {
            result.createdOnly = true;
            result.processingMs = result.totalMs = timer.elapsed();
            return result;
        }
        Camera camera{};
        cv::Mat rgb, depth;
        Cloud::Ptr rawScene;
        if (options.useCloud) {
            rawScene.reset(new Cloud);
            if (options.scenePly.trimmed().isEmpty() ||
                pcl::io::loadPLYFile<pcl::PointXYZ>(options.scenePly.toLocal8Bit().constData(), *rawScene) < 0)
                throw std::runtime_error("请检查场景 PLY 路径和文件格式");
            // 原地压缩，避免为百万级场景额外复制整帧。先裁剪背景，再让粗配准和精配准共用同一范围。
            std::size_t count = 0;
            for (const auto& point : *rawScene)
                if (pcl::isFinite(point) && (!options.filterCloudZ ||
                    (point.z >= static_cast<float>(options.zMin) && point.z <= static_cast<float>(options.zMax))))
                    (*rawScene)[count++] = point;
            if (count < 100) throw std::runtime_error("场景 PLY 有效点数不足 100，请检查 Z 范围和点云单位（毫米）");
            rawScene->resize(count);
            rawScene->is_dense = true;
        } else {
            camera = readCamera(options.intrinsics);
            rgb = readImage(options.rgb, cv::IMREAD_COLOR);
            depth = readImage(options.depth, cv::IMREAD_UNCHANGED);
            if (rgb.empty() || depth.empty() || rgb.size() != depth.size())
                throw std::runtime_error("RGB 或深度图读取失败，或两张图尺寸不一致");
        }

        recordStage("读取数据");
        result.coarseVoxelMm = options.voxel;
        result.fineVoxelMm = options.usePpf ? std::min(options.voxel, 2.0) : options.voxel;
        if (!options.useCloud) rawScene = depthToCloud(depth, camera, options);
        result.sampledScenePoints = static_cast<int>(rawScene->size());
        std::size_t coarseSceneVoxelPoints = 0;
        const auto coarseScene = downsample(rawScene, options.voxel, 12000, &coarseSceneVoxelPoints);

        result.coarseSceneVoxelPoints = static_cast<int>(coarseSceneVoxelPoints);
        result.coarseScenePoints = static_cast<int>(coarseScene->size());
        // PPF 粗配准后使用更高密度的几何点云精修并输出。

        std::size_t fineSceneVoxelPoints = coarseSceneVoxelPoints;
        const auto scene = options.usePpf
            ? downsample(rawScene, std::min(options.voxel, 2.0), 60000, &fineSceneVoxelPoints)
            : coarseScene;

        result.fineSceneVoxelPoints = static_cast<int>(fineSceneVoxelPoints);
        if (model->size() < 100 || scene->size() < 100)
            throw std::runtime_error("降采样后点数过少，请减小体素尺寸");
        result.scenePoints = static_cast<int>(scene->size());
        recordStage("生成点云");
        pcl::KdTreeFLANN<pcl::PointXYZ> kd;
        kd.setInputCloud(scene);
        int inliers = 0;
        double rmse = 0;
        Eigen::Matrix4f best;
        double fraction = 0;
        const double scoreDistance = options.usePpf ? options.ppf.distance : options.maxDistance;
        if (options.usePpf) {
            result.matches = surface_match::find(*prepared.ppf, coarseScene, scene, options.ppf, 0);
            if (result.matches.empty()) throw std::runtime_error("粗定位未找到有效目标");
            const auto& first = result.matches.front();
            best = first.pose;
            fraction = first.score;
            inliers = first.inliers;
            rmse = first.rmse;
            result.method = QStringList{"FPFH", "PPF", "多视角模板", "几何基元"}.at(options.ppf.method)
                + " + GICP + RICP" + (options.ppf.useGpu ? " (CUDA)" : "");
        } else {
            best = refineIcp(model, scene, Eigen::Matrix4f::Identity(), options.maxDistance);
            fraction = scorePose(model, kd, best, options.maxDistance, inliers, rmse);
            result.method = "ICP 初始位姿";
            // 局部 ICP 可能贴合夹具或机械臂；覆盖不足时继续寻找全局候选。
            if (fraction < 0.6) {
                Eigen::Matrix4f global;
                // 首次确实需要全局搜索时才为自动加载的 FPFH 模板补算描述子。
                if (!prepared.features) prepared.features = computeFeatures(model, options.voxel);
                if (globalAlign(model, scene, options.voxel, prepared.features, options.iterations, global)) {
                    const auto refined = refineIcp(model, scene, global, options.maxDistance);
                    int globalInliers = 0;
                    double globalRmse = 0;
                    const double globalFraction = scorePose(model, kd, refined, options.maxDistance,
                                                            globalInliers, globalRmse);
                    if (globalFraction > fraction ||
                        (globalFraction == fraction && globalRmse < rmse)) {
                        best = refined;
                        fraction = globalFraction;
                        inliers = globalInliers;
                        rmse = globalRmse;
                        result.method = "FPFH + RANSAC + ICP";
                    }
                }
            }
        }
        result.pose = best;
        result.inliers = inliers;
        result.inlierFraction = fraction;
        result.rmse = std::isfinite(rmse) ? rmse : -1;
        // 仅把几何支持充分的候选标为通过初筛；即使通过仍须查看叠图是否贴合目标物体。
        result.qualityAccepted = fraction >= 0.6 && result.rmse >= 0 &&
                                 result.rmse <= scoreDistance * 0.5;
        recordStage("点云匹配");
        result.processingMs = timer.elapsed();
        saveOutputs(options, camera, rgb, model, scene, result);
        recordStage("保存结果");
    } catch (const std::exception& e) {
        // 工程按 UTF-8 编译，第三方库若返回本地编码则退回系统代码页。
        result.error = QString::fromUtf8(e.what());
        if (result.error.contains(QChar::ReplacementCharacter))
            result.error = QString::fromLocal8Bit(e.what());
    }
    result.totalMs = timer.elapsed();
    return result;
}

/** @brief 用可旋转的正交投影显示配准点云；红色为场景，绿色为模板。
 * @details 点云以共享只读指针持有，center_ 和 radius_ 从两组点计算，角度和倍率只改变视图。
 * 鼠标左键拖动旋转，滚轮缩放；绘制仅发生在 GUI 线程，不修改原始点云。 */
class PointCloudView : public QWidget {
public:
    /** @brief 在界面线程创建支持鼠标跟踪的点云视图，为底部日志保留可调空间。
     * @param parent Qt 父控件，可为空，加入布局后由所属页面管理生命周期。 */
    explicit PointCloudView(QWidget* parent = nullptr) : QWidget(parent) {
        setMinimumHeight(240);
        setMouseTracking(true);
    }

    /** @brief 更新两组点云并重置视角。
     * @param scene 场景点云，由调用方的共享指针共同持有，可为空。
     * @param model 已变换到场景坐标的模板点云，可为空。 */
    void setClouds(const Cloud::ConstPtr& scene, const Cloud::ConstPtr& model) {
        scene_ = scene;
        model_ = model;
        Eigen::Vector3f lower = Eigen::Vector3f::Constant(std::numeric_limits<float>::max());
        Eigen::Vector3f upper = Eigen::Vector3f::Constant(std::numeric_limits<float>::lowest());
        for (const auto& cloud : {scene_, model_}) {
            if (!cloud) continue;
            for (const auto& p : *cloud) {
                lower = lower.cwiseMin(Eigen::Vector3f(p.x, p.y, p.z));
                upper = upper.cwiseMax(Eigen::Vector3f(p.x, p.y, p.z));
            }
        }
        center_ = (lower + upper) * 0.5f;
        radius_ = (upper - lower).norm() * 0.5f;
        if (!std::isfinite(radius_) || radius_ < 1) radius_ = 1;
        yaw_ = -20; pitch_ = -25; zoom_ = 1;
        update();
    }

protected:
    /** @brief 绘制交互式点云正交投影和颜色图例。
     * @param event Qt 重绘事件，实际绘制区域由控件尺寸决定。 */
    void paintEvent(QPaintEvent* event) override {
        Q_UNUSED(event);
        QPainter painter(this);
        painter.fillRect(rect(), QColor(20, 25, 34));
        if (!scene_ && !model_) {
            painter.setPen(Qt::white);
            painter.drawText(rect(), Qt::AlignCenter, "匹配完成后显示点云");
            return;
        }
        const float yaw = yaw_ * 3.14159265f / 180.0f;
        const float pitch = pitch_ * 3.14159265f / 180.0f;
        const float scale = std::min(width(), height()) * 0.42f * zoom_ / radius_;
        auto draw = [&](const Cloud::ConstPtr& cloud, const QColor& color, int size) {
            if (!cloud) return;
            painter.setPen(QPen(color, size));
            for (const auto& p : *cloud) {
                const Eigen::Vector3f v(p.x-center_.x(), p.y-center_.y(), p.z-center_.z());
                const float x = std::cos(yaw)*v.x() + std::sin(yaw)*v.z();
                const float z = -std::sin(yaw)*v.x() + std::cos(yaw)*v.z();
                const float y = std::cos(pitch)*v.y() - std::sin(pitch)*z;
                painter.drawPoint(QPointF(width()*0.5 + scale*x, height()*0.5 - scale*y));
            }
        };
        draw(scene_, QColor(235, 72, 70), 2);
        draw(model_, QColor(70, 235, 105), 3);
        painter.setPen(Qt::white);
        painter.drawText(12, 24, "红：场景   绿：模板   左键拖动旋转 / 滚轮缩放");
    }

    /** @brief 记录拖动起点。
     * @param event 鼠标按下事件，仅左键用于旋转。 */
    void mousePressEvent(QMouseEvent* event) override {
        if (event->button() == Qt::LeftButton) lastMouse_ = event->pos();
        QWidget::mousePressEvent(event);
    }

    /** @brief 根据鼠标位移改变视角角度。
     * @param event 鼠标移动事件，按住左键时更新 yaw 和 pitch。 */
    void mouseMoveEvent(QMouseEvent* event) override {
        if (event->buttons() & Qt::LeftButton) {
            const QPoint delta = event->pos() - lastMouse_;
            yaw_ += delta.x() * 0.5f;
            pitch_ += delta.y() * 0.5f;
            lastMouse_ = event->pos();
            update();
        }
        QWidget::mouseMoveEvent(event);
    }

    /** @brief 按滚轮方向缩放点云视图并限制极端倍率。
     * @param event 滚轮事件，角度增量决定放大或缩小。 */
    void wheelEvent(QWheelEvent* event) override {
        zoom_ *= event->angleDelta().y() > 0 ? 1.2f : 1.0f/1.2f;
        zoom_ = std::max(0.05f, std::min(zoom_, 30.0f));
        update();
        event->accept();
    }

private:
    Cloud::ConstPtr scene_; ///< 场景点云共享只读指针；可能为空。
    Cloud::ConstPtr model_; ///< 已对齐模板点云共享只读指针；可能为空。
    Eigen::Vector3f center_ = Eigen::Vector3f::Zero(); ///< 两组点云包围盒中心，单位毫米。
    float radius_ = 1; ///< 包围盒半对角长度，至少为 1 毫米，避免投影除零。
    float yaw_ = -20; ///< 水平方向观察角，单位度。
    float pitch_ = -25; ///< 垂直方向观察角，单位度。
    float zoom_ = 1; ///< 用户缩放倍率，限制在 0.05 到 30 之间。
    QPoint lastMouse_; ///< 上一次鼠标位置，用于计算旋转增量。
};

/** @brief 显示全分辨率图像，支持滚轮缩放、左键拖动平移及点击像素回调。
 * @details 图形场景由视图对象拥有，场景和像素坐标保持一比一；回调由上层窗口设置，
 * 只在鼠标移动不超过四像素时触发。所有图形操作仅在 GUI 线程进行。 */
class ImageView : public QGraphicsView {
public:
    /** @brief 创建图像视图及其内部图形场景。
     * @param parent Qt 父控件，可为空。 */
    explicit ImageView(QWidget* parent = nullptr) : QGraphicsView(parent) {
        scene_ = new QGraphicsScene(this);
        setScene(scene_);
        setDragMode(QGraphicsView::ScrollHandDrag);
        setTransformationAnchor(QGraphicsView::AnchorUnderMouse);
        setBackgroundBrush(QColor(24, 28, 35));
    }

    /** @brief 替换显示图像，并在首次显示时适配窗口。
     * @param image 原始像素尺寸的图像；空图像清除视图。
     * @note QPixmap 由图形场景管理，函数会重置先前缩放状态。 */
    void setImage(const QImage& image) {
        scene_->clear();
        if (image.isNull()) return;
        scene_->addPixmap(QPixmap::fromImage(image));
        scene_->setSceneRect(QRectF(QPointF(0, 0), QSizeF(image.size())));
        resetTransform();
        fitInView(scene_->sceneRect(), Qt::KeepAspectRatio);
    }

    /** @brief 设置点击像素时的通知函数。
     * @param callback 接收原图整数像素坐标的回调；界面负责保持捕获对象有效。 */
    void setPixelCallback(std::function<void(int,int)> callback) { callback_ = std::move(callback); }

protected:
    /** @brief 缩放图像，倍率限制在合理范围内。
     * @param event 滚轮事件，正增量放大。 */
    void wheelEvent(QWheelEvent* event) override {
        const double next = transform().m11() * (event->angleDelta().y() > 0 ? 1.2 : 1.0/1.2);
        if (next >= 0.02 && next <= 50) scale(event->angleDelta().y() > 0 ? 1.2 : 1.0/1.2,
                                                event->angleDelta().y() > 0 ? 1.2 : 1.0/1.2);
        event->accept();
    }

    /** @brief 记录按下位置以区分点击与拖动。
     * @param event Qt 鼠标按下事件。 */
    void mousePressEvent(QMouseEvent* event) override {
        pressed_ = event->pos();
        QGraphicsView::mousePressEvent(event);
    }

    /** @brief 左键点击时报告原始图像像素；拖动时保持平移行为。
     * @param event Qt 鼠标释放事件。 */
    void mouseReleaseEvent(QMouseEvent* event) override {
        if (event->button() == Qt::LeftButton && (event->pos()-pressed_).manhattanLength() <= 4 && callback_) {
            const QPointF p = mapToScene(event->pos());
            if (scene_->sceneRect().contains(p)) callback_(static_cast<int>(p.x()), static_cast<int>(p.y()));
        }
        QGraphicsView::mouseReleaseEvent(event);
    }

private:
    QGraphicsScene* scene_ = nullptr; ///< 内部图形场景，所有权归 Qt 父子对象关系。
    QPoint pressed_; ///< 鼠标按下时的视口位置，用于区分点击和平移。
    std::function<void(int,int)> callback_; ///< 原图像素坐标回调，捕获的上层窗口须保持有效。
};

/** @brief 提供文件选择、参数分组、耗时统计、结果预览和持久化设置的 Qt 测试界面。
 * @details 所有控件及原始图像只在 GUI 线程访问；匹配工作使用参数快照交给 QtConcurrent。
 * QFutureWatcher 在任务完成后把只读点云交回 GUI 绘制。配置使用用户目录下的 INI 文件，
 * 定时写入并在窗口关闭时同步；任务运行中不允许关闭，以维持回调捕获对象的生命周期。 */
class MatchWindow : public QWidget {
public:
    /** @brief 创建控件、恢复上次参数并连接异步任务与保存信号。
     * @details 将点云生成和四种算法的匹配参数分组，算法下拉框切换参数页，
     * 左侧滚动区显示参数及最佳位姿，右侧在点云模式下仅启用三维页签，底部横跨两栏显示统计和日志。
     * 在界面线程建立嵌套分隔条，允许独立调整参数宽度和日志高度。
     * 后台任务只接收参数快照，避免工作线程访问 GUI 控件。
     * @param parent Qt 父控件，可为空；由 Qt 负责子控件生命周期。 */
    explicit MatchWindow(QWidget* parent = nullptr) : QWidget(parent) {
        setWindowTitle("RGB-D 点云匹配测试");
        resize(1280, 800);
        auto* layout = new QVBoxLayout(this);
        auto* vertical = new QSplitter(Qt::Vertical);
        layout->addWidget(vertical);
        vertical->setChildrenCollapsible(false);
        auto* workspace = new QSplitter(Qt::Horizontal);
        workspace->setChildrenCollapsible(false);
        vertical->addWidget(workspace);

        auto* scroll = new QScrollArea;
        scroll->setWidgetResizable(true);
        scroll->setFrameShape(QFrame::NoFrame);
        scroll->setMinimumWidth(320);
        auto* parameters = new QWidget;
        auto* root = new QVBoxLayout(parameters);
        root->setContentsMargins(0, 0, 6, 0);
        scroll->setWidget(parameters);
        workspace->addWidget(scroll);
        auto* form = new QGridLayout;
        root->addLayout(form);
        inputMode_ = new QComboBox;
        inputMode_->addItems({"RGB + 深度图", "直接读取 PLY 点云"});
        form->addWidget(new QLabel("场景来源"), 0, 0);
        form->addWidget(inputMode_, 0, 1, 1, 2);
        addPathRow(form, 5, "场景 PLY", scenePly_, "PLY (*.ply)");
        addPathRow(form, 1, "相机内参", intrinsics_, "Text (*.txt);;All files (*)");
        addPathRow(form, 2, "PLY 模型", model_, "PLY (*.ply);;All files (*)");
        addPathRow(form, 3, "场景 RGB", rgb_, "Images (*.bmp *.png *.jpg *.tif *.tiff)");
        addPathRow(form, 4, "场景深度", depth_, "Depth (*.tif *.tiff *.png)");
        addPathRow(form, 6, "输出目录", output_, "");
        auto* cloudParameters = new QGroupBox("点云生成参数（距离单位：毫米）");
        auto* cloudGrid = new QGridLayout(cloudParameters);
        depthRatio_ = addDouble(cloudGrid, 0, 0, "ratio_z（毫米/原始值）", 0.1, 0.0001, 1000, 4);
        zMin_ = addDouble(cloudGrid, 0, 2, "最小 Z (mm)", 1900, -100000, 100000, 1);
        zMax_ = addDouble(cloudGrid, 1, 0, "最大 Z (mm)", 2700, -100000, 100000, 1);
        pixelStep_ = addInteger(cloudGrid, 1, 2, "像素采样步长", 4, 1, 100);
        pixelStep_->setToolTip("深度图每隔多少个像素取一个三维点；不直接参与 FPFH 计算。");
        filterCloudZ_ = new QCheckBox("按 Z 范围过滤 PLY");
        cloudGrid->addWidget(filterCloudZ_, 0, 0, 1, 2);
        connect(filterCloudZ_, &QCheckBox::toggled, this, [this] { queueSettingsSave(); });
        voxel_ = addDouble(cloudGrid, 2, 0, "体素边长", 6, 0.1, 1000, 1);
        voxel_->setToolTip("用于点云降采样，并联动两种算法的法向和全局搜索尺度。");
        root->addWidget(cloudParameters);
        auto* algorithmRow = new QHBoxLayout;
        algorithmRow->addWidget(new QLabel("匹配算法"));
        algorithm_ = new QComboBox;
        algorithm_->setObjectName("algorithmSelector");
        algorithm_->addItems({"FPFH + ICP", "PPF + GICP + RICP", "多视角模板 + GICP + RICP", "几何基元 + GICP + RICP"});
        algorithmRow->addWidget(algorithm_, 1);
        root->addLayout(algorithmRow);
        auto* parameterStack = new QStackedWidget;
        parameterStack->setObjectName("algorithmParameters");
        auto* matchParameters = new QGroupBox("FPFH + ICP 参数（毫米）");
        auto* matchGrid = new QGridLayout(matchParameters);
        maxDistance_ = addDouble(matchGrid, 0, 0, "ICP 最大对应距离", 35, 0.1, 10000, 1);
        iterations_ = addInteger(matchGrid, 0, 2, "全局搜索迭代数", 2000, 1, 100000);
        fpfhInfo_ = new QLabel;
        matchGrid->addWidget(fpfhInfo_, 1, 0, 1, 4);
        parameterStack->addWidget(matchParameters);
        auto* ppfParameters = new QGroupBox("粗定位 + GICP + RICP 参数（毫米）");
        auto* ppfGrid = new QGridLayout(ppfParameters);
        ppfDistance_ = addDouble(ppfGrid, 0, 0, "精配准最大对应距离", 35, 0.1, 10000, 1);
        ppfAngle_ = addDouble(ppfGrid, 0, 2, "角度步长（度）", 15, 5, 45, 1);
        ppfAngle_->setObjectName("coarseAngle");
        ppfModelSamples_ = addInteger(ppfGrid, 1, 0, "模板采样上限", 450, 50, 3000);
        ppfSceneSamples_ = addInteger(ppfGrid, 1, 2, "场景采样上限", 2000, 100, 10000);
        ppfCandidates_ = addInteger(ppfGrid, 2, 0, "精配准候选数", PpfOptions{}.candidates, 1, 50);
        ppfRobustScale_ = addDouble(ppfGrid, 2, 2, "Huber 损失尺度", 4, 0.1, 1000, 1);
        ppfGpu_ = new QCheckBox("GPU 加速（CUDA）");
        ppfGpu_->setObjectName("ppfGpu");
        ppfGpu_->setEnabled(gpuRegistrationAvailable());
        ppfGpu_->setToolTip(ppfGpu_->isEnabled() ? "使用 CUDA 批量最近邻搜索，加速全局候选评分和 RICP。" :
                                               "当前程序没有可用的 CUDA 设备或后端。");
        ppfGrid->addWidget(ppfGpu_, 3, 0, 1, 4);
        connect(ppfGpu_, &QCheckBox::toggled, this, [this](bool checked) {
            if (ppfGpu_->isEnabled()) gpuPreference_ = checked;
            queueSettingsSave();
        });
        parameterStack->addWidget(ppfParameters);
        root->addWidget(parameterStack);
        maxDistance_->setObjectName("fpfhDistance");
        ppfDistance_->setObjectName("ppfDistance");
        connect(algorithm_, QOverload<int>::of(&QComboBox::currentIndexChanged), parameterStack,
                // 扩展算法共用精配准页，仅启用当前搜索实际使用的参数。
                [this, parameterStack](int index) {
                    parameterStack->setCurrentIndex(index == 0 ? 0 : 1);
                    ppfModelSamples_->setEnabled(index == 1);
                    ppfSceneSamples_->setEnabled(index == 1);
                    ppfAngle_->setEnabled(index != 3);
                });
        connect(algorithm_, QOverload<int>::of(&QComboBox::currentIndexChanged), this,
                [this] { queueSettingsSave(); });
        auto* actions = new QHBoxLayout;
        create_ = new QPushButton("创建模型（Create）");
        create_->setObjectName("createModel");
        create_->setToolTip("预计算模板点云和特征。强制重新读取当前模板，无需场景图像。");
        run_ = new QPushButton("查找模型（Find）");
        run_->setObjectName("findModel");
        run_->setToolTip("复用已创建的模型，首次查找或建模参数变化时自动创建。");
        actions->addWidget(create_);
        actions->addWidget(run_);
        root->addLayout(actions);
        auto* poseGroup = new QGroupBox("最高分位姿（模板 → 场景，平移单位 mm）");
        auto* poseLayout = new QVBoxLayout(poseGroup);
        poseStatus_ = new QLabel("暂无位姿");
        poseStatus_->setTextFormat(Qt::PlainText);
        poseStatus_->setFont(QFontDatabase::systemFont(QFontDatabase::FixedFont));
        poseStatus_->setTextInteractionFlags(Qt::TextSelectableByMouse | Qt::TextSelectableByKeyboard);
        poseLayout->addWidget(poseStatus_);
        root->addWidget(poseGroup);
        root->addStretch();

        auto* diagnostics = new QWidget;
        auto* bottom = new QVBoxLayout(diagnostics);
        bottom->setContentsMargins(0, 4, 0, 0);
        vertical->addWidget(diagnostics);
        timingStatus_ = new QLabel("耗时统计：尚未运行");
        timingStatus_->setWordWrap(true);
        timingStatus_->setTextInteractionFlags(Qt::TextSelectableByMouse);
        bottom->addWidget(timingStatus_);
        cloudCountStatus_ = new QLabel("点数统计：尚未运行");
        cloudCountStatus_->setWordWrap(true);
        cloudCountStatus_->setTextInteractionFlags(Qt::TextSelectableByMouse);
        bottom->addWidget(cloudCountStatus_);
        tabs_ = new QTabWidget;
        scoreStatus_ = new QLabel("最高匹配得分：--");
        scoreStatus_->setStyleSheet("font-size: 15px; font-weight: bold; padding: 0 8px;");
        scoreStatus_->setToolTip("当前最佳位姿命中的精采样模板点占比，是否通过初筛还需结合 RMSE。");
        tabs_->setCornerWidget(scoreStatus_, Qt::TopRightCorner);
        pointView_ = new PointCloudView;
        auto* cloudPage = new QWidget;
        auto* cloudLayout = new QVBoxLayout(cloudPage);
        cloudLayout->addWidget(pointView_, 1);
        auto* saveView = new QPushButton("保存当前点云视角到输出目录");
        cloudLayout->addWidget(saveView);
        connect(saveView, &QPushButton::clicked, this, [this] {
            const QString path = QDir(output_->text()).filePath("pointcloud_view.png");
            if (!pointView_->grab().save(path)) QMessageBox::warning(this, "保存失败", "点云视图无法写入：" + path);
            else log_->appendPlainText("点云视图已保存：" + path);
        });
        tabs_->addTab(cloudPage, "3D 点云");
        auto* rgbPage = new QWidget;
        auto* rgbLayout = new QVBoxLayout(rgbPage);
        rgbView_ = new ImageView;
        rgbStatus_ = new QLabel("点击图像查看 RGB 像素");
        rgbLayout->addWidget(rgbView_, 1);
        rgbLayout->addWidget(rgbStatus_);
        tabs_->addTab(rgbPage, "2D 图像");
        auto* depthPage = new QWidget;
        auto* depthLayout = new QVBoxLayout(depthPage);
        depthView_ = new ImageView;
        depthStatus_ = new QLabel("点击图像查看深度与三维坐标");
        depthLayout->addWidget(depthView_, 1);
        depthLayout->addWidget(depthStatus_);
        tabs_->addTab(depthPage, "深度图");
        tabs_->setMinimumWidth(400);
        workspace->addWidget(tabs_);
        log_ = new QPlainTextEdit;
        log_->setReadOnly(true);
        bottom->addWidget(log_, 1);
        // 窗口放大时优先扩展图像，保留用户拖动后的参数宽度和日志高度。
        workspace->setStretchFactor(1, 1);
        workspace->setSizes({500, 750});
        vertical->setStretchFactor(0, 1);
        vertical->setSizes({610, 160});
        saveTimer_.setSingleShot(true);
        connect(&saveTimer_, &QTimer::timeout, this, [this] { saveSettings(); });
        connect(create_, &QPushButton::clicked, this, [this] { startMatch(true); });
        connect(run_, &QPushButton::clicked, this, [this] { startMatch(false); });
        connect(&watcher_, &QFutureWatcher<MatchResult>::finished, this, [this] { finishMatch(); });
        rgbView_->setPixelCallback([this](int x, int y) {
            if (x >= 0 && y >= 0 && x < rgbImage_.width() && y < rgbImage_.height()) {
                const QColor color = rgbImage_.pixelColor(x, y);
                rgbStatus_->setText(QString("像素 (%1, %2)   R=%3  G=%4  B=%5")
                    .arg(x).arg(y).arg(color.red()).arg(color.green()).arg(color.blue()));
            }
        });
        depthView_->setPixelCallback([this](int x, int y) {
            if (depthImage_.type() != CV_16UC1 || x < 0 || y < 0 ||
                x >= depthImage_.cols || y >= depthImage_.rows) return;
            const unsigned short raw = depthImage_.at<unsigned short>(y, x);
            const double z = raw * depthRatio_->value();
            QString info = QString("像素 (%1, %2)   原始深度=%3   Z=%4 mm")
                .arg(x).arg(y).arg(raw).arg(z, 0, 'f', 2);
            if (raw > 0) {
                try {
                    const Camera c = readCamera(intrinsics_->text());
                    info += QString("   X=%1 mm   Y=%2 mm")
                        .arg((x-c.cx)*z/c.fx, 0, 'f', 2).arg((y-c.cy)*z/c.fy, 0, 'f', 2);
                } catch (const std::exception&) { info += "   内参不可用"; }
            }
            depthStatus_->setText(info);
        });
        connect(rgb_, &QLineEdit::editingFinished, this, [this] { showImage(rgb_->text()); });
        connect(depth_, &QLineEdit::editingFinished, this, [this] { showDepth(); });
        connect(depthRatio_, QOverload<double>::of(&QDoubleSpinBox::valueChanged),
                this, [this] { showDepth(); });
        connect(voxel_, QOverload<double>::of(&QDoubleSpinBox::valueChanged),
                this, [this] { updateFpfhInfo(); });
        connect(zMin_, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this, [this] { showDepth(); });
        connect(zMax_, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this, [this] { showDepth(); });
        // 只切换输入控件，两个来源共用模板、体素参数和配准算法。
        auto updateInput = [this, form, cloudGrid] {
            const bool cloud = inputMode_->currentIndex() == 1;
            for (int row : {1, 3, 4, 5})
                for (int col = 0; col < 3; ++col)
                    if (auto* item = form->itemAtPosition(row, col))
                        if (item->widget()) item->widget()->setVisible(cloud == (row == 5));
            for (int i = 0; i < cloudGrid->count(); ++i) {
                int row, col, height, width;
                cloudGrid->getItemPosition(i, &row, &col, &height, &width);
                if (auto* widget = cloudGrid->itemAt(i)->widget()) {
                    if (widget == filterCloudZ_) widget->setVisible(cloud);
                    else if ((row == 0 && col < 2) || (row == 1 && col >= 2))
                        widget->setVisible(!cloud);
                    else if (row < 2)
                        widget->setEnabled(!cloud || filterCloudZ_->isChecked());
                }
            }
            if (cloud) tabs_->setCurrentIndex(0);
            tabs_->setTabEnabled(1, !cloud);
            tabs_->setTabEnabled(2, !cloud);
            if (!cloud) { showImage(rgb_->text()); showDepth(); }
        };
        loadSettings();
        updateInput();
        connect(filterCloudZ_, &QCheckBox::toggled, this, updateInput);
        connect(inputMode_, QOverload<int>::of(&QComboBox::currentIndexChanged), this,
                [this, updateInput] { updateInput(); queueSettingsSave(); });
        updateFpfhInfo();

    }

protected:
    /** @brief 运行期间阻止关闭，空闲时同步设置并交由 Qt 关闭。
     * @param event Qt 提供的关闭事件；任务进行中会被忽略。 */
    void closeEvent(QCloseEvent* event) override {
        if (watcher_.isRunning()) {
            QMessageBox::information(this, "正在匹配", "请等待当前匹配任务完成后再关闭窗口。");
            event->ignore();
            return;
        }
        saveSettings();
        QWidget::closeEvent(event);
    }

private:
    // 控件由 Qt 父子对象关系释放；这些非拥有指针仅在窗口生命周期内使用。
    /** 内参、模板、场景彩色图、场景深度图和输出路径输入框，顺序与名称一致。 */
    QComboBox* inputMode_ = nullptr; ///< 选择图像反投影或直接读取场景点云。
    QLineEdit* scenePly_ = nullptr; ///< 独立保存场景路径，切换来源时保留原图像路径。
    QLineEdit *intrinsics_ = nullptr, *model_ = nullptr, *rgb_ = nullptr,
              *depth_ = nullptr, *output_ = nullptr;
    /** 毫米换算、深度上下限、体素边长及 ICP 距离阈值输入控件。 */
    QDoubleSpinBox *depthRatio_ = nullptr, *zMin_ = nullptr, *zMax_ = nullptr,
                   *voxel_ = nullptr, *maxDistance_ = nullptr;
    /** 像素采样间隔和全局搜索迭代上限输入控件。 */
    QSpinBox *pixelStep_ = nullptr, *iterations_ = nullptr;
    QComboBox* algorithm_ = nullptr; ///< 选择匹配模式，并同步切换专用参数框。
    QDoubleSpinBox *ppfDistance_ = nullptr, *ppfAngle_ = nullptr, *ppfRobustScale_ = nullptr; ///< PPF 角度及精配准距离和鲁棒尺度。
    QSpinBox *ppfModelSamples_ = nullptr, *ppfSceneSamples_ = nullptr, *ppfCandidates_ = nullptr; ///< PPF 采样量和精配准候选数量。
    QCheckBox* filterCloudZ_ = nullptr; ///< 勾选时与深度图共用毫米制 Z 范围，仅影响场景。
    QCheckBox* ppfGpu_ = nullptr; ///< PPF 专用 CUDA 搜索选项；由 Qt 父控件释放。
    std::shared_ptr<ModelCache> modelCache_ = std::make_shared<ModelCache>(); ///< 当前窗口的模板，任务按共享指针延长其生命周期，GUI 不直接访问内容。
    QPushButton* create_ = nullptr; ///< 创建模型按钮，任务进行期间禁用。
    QPushButton* run_ = nullptr; ///< 匹配按钮，后台任务运行时禁用。
    QTabWidget* tabs_ = nullptr; ///< 承载点云、RGB 和深度视图的页签控件。
    QLabel* scoreStatus_ = nullptr; ///< 页签右上角的最高匹配得分，仅由界面线程更新。
    QLabel* poseStatus_ = nullptr; ///< 与最高分对应的可复制齐次矩阵和初筛状态，由左侧分组管理。
    PointCloudView* pointView_ = nullptr; ///< 点云结果视图，不持有算法线程。
    ImageView *rgbView_ = nullptr, *depthView_ = nullptr; ///< 两个可缩放、可平移的原图视图。
    QLabel *rgbStatus_ = nullptr, *depthStatus_ = nullptr; ///< 分别显示点击位置的 RGB 与深度信息。
    QLabel* timingStatus_ = nullptr; ///< 显示总耗时和各处理阶段耗时，由 GUI 线程更新。
    QLabel* cloudCountStatus_ = nullptr; ///< 显示模板与场景在取样、粗体素和精体素处理后的点数。
    QLabel* fpfhInfo_ = nullptr; ///< 展示由体素边长派生的法线、特征及全局距离阈值。
    QImage rgbImage_; ///< 当前显示的原始 RGB 像素数据，只在 GUI 线程访问。
    cv::Mat depthImage_; ///< 当前显示的原始 16 位深度数据，只在 GUI 线程访问。
    QPlainTextEdit* log_ = nullptr; ///< 运行过程和质量提示日志。
    QTimer saveTimer_; ///< 参数修改后的延时配置保存定时器，仅在 GUI 线程运行。
    bool settingsDirty_ = false; ///< 仅在参数实际变化后写盘，避免第二个未编辑窗口覆盖配置。
    bool gpuPreference_ = false; ///< 用户保存的 GPU 选择；CPU 构建暂时禁用控件时仍保留该值。
    QFutureWatcher<MatchResult> watcher_; ///< 监控后台任务并在结束时将结果交给 GUI 线程。

    /** @brief 创建文件路径输入行，并在编辑或选择路径后安排保存。
     * @param grid 承载控件的布局，由窗口拥有。
     * @param row 布局行号，从零开始。
     * @param label 用户可见的字段名称。
     * @param field 输出新建的路径输入框，由窗口管理。
     * @param filter 非空时为文件对话框过滤器；空时选择目录。 */
    void addPathRow(QGridLayout* grid, int row, const QString& label,
                    QLineEdit*& field, const QString& filter) {
        grid->addWidget(new QLabel(label), row, 0);
        field = new QLineEdit;
        grid->addWidget(field, row, 1);
        auto* browse = new QPushButton("浏览…");
        grid->addWidget(browse, row, 2);
        connect(field, &QLineEdit::textChanged, this, [this] { queueSettingsSave(); });
        connect(browse, &QPushButton::clicked, this, [this, field, filter] {
            const QString chosen = filter.isEmpty()
                ? QFileDialog::getExistingDirectory(this, "选择输出目录", field->text())
                : QFileDialog::getOpenFileName(this, "选择文件", field->text(), filter);
            if (!chosen.isEmpty()) field->setText(chosen);
            if (field == rgb_) showImage(field->text());
            if (field == depth_) showDepth();
        });
    }

    /** @brief 创建可保存的浮点参数输入控件。
     * @param grid 参数布局。
     * @param row 起始行号。
     * @param column 起始列号。
     * @param label 参数名称。
     * @param initial 首次启动的默认值。
     * @param minimum 允许的最小值。
     * @param maximum 允许的最大值。
     * @param decimals 小数显示位数。
     * @return Qt 父子关系管理的输入控件指针。 */
    QDoubleSpinBox* addDouble(QGridLayout* grid, int row, int column, const QString& label,
                              double initial, double minimum, double maximum, int decimals) {
        grid->addWidget(new QLabel(label), row, column);
        auto* box = new QDoubleSpinBox;
        box->setRange(minimum, maximum);
        box->setDecimals(decimals);
        box->setValue(initial);
        grid->addWidget(box, row, column + 1);
        connect(box, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this,
                [this] { queueSettingsSave(); });
        return box;
    }

    /** @brief 创建可保存的整数参数输入控件。
     * @param grid 参数布局。
     * @param row 起始行号。
     * @param column 起始列号。
     * @param label 参数名称。
     * @param initial 首次启动的默认值。
     * @param minimum 最小允许值。
     * @param maximum 最大允许值。
     * @return Qt 父子关系管理的输入控件指针。 */
    QSpinBox* addInteger(QGridLayout* grid, int row, int column, const QString& label,
                          int initial, int minimum, int maximum) {
        grid->addWidget(new QLabel(label), row, column);
        auto* box = new QSpinBox;
        box->setRange(minimum, maximum);
        box->setValue(initial);
        grid->addWidget(box, row, column + 1);
        connect(box, QOverload<int>::of(&QSpinBox::valueChanged), this,
                [this] { queueSettingsSave(); });
        return box;
    }

    /** @brief 返回用户配置文件路径，并确保配置目录存在。
     * @return Qt 标准用户配置目录内的 settings.ini 路径。 */
    QString settingsPath() const {
        const QString directory = QStandardPaths::writableLocation(QStandardPaths::AppConfigLocation);
        QDir().mkpath(directory);
        return QDir(directory).filePath("settings.ini");
    }

    /** @brief 标记界面参数已变化，并在短暂空闲后写入配置。
     * @details 连续键入时重启单次定时器，避免每个字符都产生文件写入；
     * 正常关闭或开始匹配时仍会立即同步尚未写入的参数。只在 GUI 线程调用。 */
    void queueSettingsSave() {
        settingsDirty_ = true;
        saveTimer_.start(350);
    }

    /** @brief 恢复输入路径和数值参数；首次运行使用本次提供的数据路径。
     * @details 控件赋值期间可能启动保存定时器，恢复完成后停止该定时器，
     * 避免仅打开第二个窗口就把旧参数写回配置。GPU 后端不可用时仍保留用户原有选择。
     * 只在 GUI 线程调用。 */
    void loadSettings() {
        QSettings s(settingsPath(), QSettings::IniFormat);
        const QString base = "E:/data/S/S_3d/A_zhu";
        filterCloudZ_->setChecked(s.value("filterCloudZ", false).toBool());
        inputMode_->setCurrentIndex(s.value("useCloud", false).toBool() ? 1 : 0);
        scenePly_->setText(s.value("scenePly", "E:/data/S/S_3d/zhanting/0831/20260831_192931/3D.ply").toString());
        intrinsics_->setText(s.value("intrinsics", base + "/相机内参L.txt").toString());
        model_->setText(s.value("model", base + "/20261127/DataL/Data/1/model_0_0_0.ply").toString());
        const QString capture = base + "/20261127/Grab3D/20261108_120933/";
        rgb_->setText(s.value("rgb", capture + "2D.bmp").toString());
        depth_->setText(s.value("depth", capture + "Depth.tiff").toString());
        output_->setText(s.value("output", QDir::current().filePath("out")).toString());
        depthRatio_->setValue(s.value("depthRatio", 0.1).toDouble());
        zMin_->setValue(s.value("zMin", 1900).toDouble());
        zMax_->setValue(s.value("zMax", 2700).toDouble());
        voxel_->setValue(s.value("voxel", 6).toDouble());
        maxDistance_->setValue(s.value("maxDistance", 35).toDouble());
        pixelStep_->setValue(s.value("pixelStep", 4).toInt());
        iterations_->setValue(s.value("iterations", 2000).toInt());
        algorithm_->setCurrentIndex(qBound(0, s.value("algorithm", 0).toInt(), 3));
        ppfDistance_->setValue(s.value("ppfDistance", 35).toDouble());
        ppfAngle_->setValue(s.value("ppfAngle", 15).toDouble());
        ppfModelSamples_->setValue(s.value("ppfModelSamples", 450).toInt());
        ppfSceneSamples_->setValue(s.value("ppfSceneSamples", 2000).toInt());
        ppfCandidates_->setValue(s.value("ppfCandidates", PpfOptions{}.candidates).toInt());
        ppfRobustScale_->setValue(s.value("ppfRobustScale", 4).toDouble());
        gpuPreference_ = s.value("ppfGpu", false).toBool();
        ppfGpu_->setChecked(ppfGpu_->isEnabled() && gpuPreference_);
        saveTimer_.stop();
        settingsDirty_ = false;
    }

    /** @brief 将所有路径与匹配参数同步到用户配置文件，供下次启动恢复。
     * @details 只在确实编辑过参数时写盘，成功后清除待保存标记；写盘失败保留标记并记录错误。
     * @note 只在 GUI 线程调用；QSettings 在函数退出时释放文件资源。 */
    void saveSettings() {
        if (!settingsDirty_) return;
        QSettings s(settingsPath(), QSettings::IniFormat);
        s.setValue("filterCloudZ", filterCloudZ_->isChecked());
        s.setValue("useCloud", inputMode_->currentIndex() == 1); s.setValue("scenePly", scenePly_->text());
        s.setValue("intrinsics", intrinsics_->text()); s.setValue("model", model_->text());
        s.setValue("rgb", rgb_->text()); s.setValue("depth", depth_->text());
        s.setValue("output", output_->text()); s.setValue("depthRatio", depthRatio_->value());
        s.setValue("zMin", zMin_->value()); s.setValue("zMax", zMax_->value());
        s.setValue("voxel", voxel_->value()); s.setValue("maxDistance", maxDistance_->value());
        s.setValue("pixelStep", pixelStep_->value()); s.setValue("iterations", iterations_->value());
        s.setValue("algorithm", algorithm_->currentIndex());
        s.setValue("ppfDistance", ppfDistance_->value()); s.setValue("ppfAngle", ppfAngle_->value());
        s.setValue("ppfModelSamples", ppfModelSamples_->value()); s.setValue("ppfSceneSamples", ppfSceneSamples_->value());
        s.setValue("ppfCandidates", ppfCandidates_->value()); s.setValue("ppfRobustScale", ppfRobustScale_->value());
        s.setValue("ppfGpu", gpuPreference_);
        s.sync();
        if (s.status() == QSettings::NoError) settingsDirty_ = false;
        else if (log_) log_->appendPlainText("参数自动保存失败：" + settingsPath());
    }

    /** @brief 点云模式直接返回，否则加载原始分辨率 RGB 图，使点击位置对应原图像素。
     * @param path 待显示 RGB 图像路径；读取失败时清空视图。 */
    void showImage(const QString& path) {
        if (inputMode_->currentIndex() == 1) return;
        QImageReader reader(path);
        reader.setAutoTransform(true);
        rgbImage_ = reader.read();
        rgbView_->setImage(rgbImage_);
        if (rgbImage_.isNull()) rgbStatus_->setText("RGB 图像不可读取：" + path);
    }

    /** @brief 点云模式直接返回，否则按当前深度范围给 16 位深度图着色并保留原始值供点击查询。
     * @note 只在 GUI 线程调用；无效深度设为黑色，不改变磁盘源图。 */
    void showDepth() {
        if (inputMode_->currentIndex() == 1) return;
        depthImage_ = readImage(depth_->text(), cv::IMREAD_UNCHANGED);
        if (depthImage_.type() != CV_16UC1 || zMax_->value() <= zMin_->value()) {
            depthView_->setImage(QImage());
            depthStatus_->setText("深度图不可读取，或深度范围无效");
            return;
        }
        cv::Mat gray, bgr, rgb;
        const double span = zMax_->value() - zMin_->value();
        depthImage_.convertTo(gray, CV_8U, 255.0 * depthRatio_->value() / span,
                              -255.0 * zMin_->value() / span);
        cv::applyColorMap(gray, bgr, cv::COLORMAP_TURBO);
        bgr.setTo(cv::Scalar(0, 0, 0), depthImage_ == 0);
        cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
        const QImage image(rgb.data, rgb.cols, rgb.rows, static_cast<int>(rgb.step), QImage::Format_RGB888);
        depthView_->setImage(image.copy());
        depthStatus_->setText("点击像素查看原始深度、毫米值和三维坐标；滚轮缩放，拖动平移");
    }

    /** @brief 按当前体素边长展示 FPFH 和全局搜索使用的派生距离参数。
     * @details 与 computeFeatures、globalAlign 保持相同的下限及倍数关系；
     * 仅更新界面文字，不重新生成点云或启动匹配。必须在 GUI 线程调用。 */
    void updateFpfhInfo() {
        const double voxel = voxel_->value();
        fpfhInfo_->setText(QString("FPFH 派生参数：法线半径 %1 mm；特征半径 %2 mm；全局对应距离 %3 mm")
            .arg(std::max(voxel * 3, 12.0), 0, 'f', 1)
            .arg(std::max(voxel * 6, 25.0), 0, 'f', 1)
            .arg(voxel * 2.5, 0, 'f', 1));
    }

    /** @brief 复制当前参数并启动后台建模或查找，运行期间禁用重复提交。
     * @param createOnly 为真时仅创建模型，为假时复用模板查找当前场景。
     * @details 启动前保存配置并清除上次位姿、得分和耗时，避免建模或查找失败后仍显示旧结果。
     * 后台任务读取当前算法选择和独立参数值拷贝。
     * @note 文件读取和点云计算均不在 GUI 线程执行。 */
    void startMatch(bool createOnly) {
        if (watcher_.isRunning()) return;
        scoreStatus_->setText("最高匹配得分：--");
        poseStatus_->setText("暂无位姿");
        saveSettings();
        MatchOptions options;
        options.filterCloudZ = filterCloudZ_->isChecked();
        options.useCloud = inputMode_->currentIndex() == 1; options.scenePly = scenePly_->text();
        options.intrinsics = intrinsics_->text(); options.model = model_->text();
        options.rgb = rgb_->text(); options.depth = depth_->text(); options.output = output_->text();
        options.depthRatio = depthRatio_->value(); options.zMin = zMin_->value();
        options.zMax = zMax_->value(); options.voxel = voxel_->value();
        options.maxDistance = maxDistance_->value(); options.pixelStep = pixelStep_->value();
        options.iterations = iterations_->value();
        options.usePpf = algorithm_->currentIndex() != 0;
        options.ppf = {ppfDistance_->value(), ppfAngle_->value(), ppfModelSamples_->value(),
                       ppfSceneSamples_->value(), ppfCandidates_->value(), ppfRobustScale_->value(),
                       ppfGpu_->isChecked(), algorithm_->currentIndex()};
        options.cache = modelCache_;
        options.createOnly = createOnly;
        create_->setEnabled(false);
        run_->setEnabled(false);
        timingStatus_->setText(createOnly ? "正在创建模型…" : "正在查找模型…");
        cloudCountStatus_->setText(createOnly ? "正在准备模板点云…" : "点数统计：正在生成点云…");
        log_->appendPlainText(createOnly ? "开始创建模型…" : "开始查找模型…");
        watcher_.setFuture(QtConcurrent::run([options] { return runMatch(options); }));
    }

    /** @brief 在 GUI 线程读取后台结果，在点云页展示红色场景与绿色模板。
     * @details 纯建模任务只更新模板点数与耗时。查找任务显示总耗时、各阶段耗时以及粗细点云数量；失败时保留错误信息，
     * 成功时显示最佳位姿的模板覆盖率和模板到场景的齐次矩阵，保留未通过初筛的候选供排查。
     * @note 点云共享只读内存由结果和视图共同持有；图像页保留原图与深度。 */
    void finishMatch() {
        create_->setEnabled(true);
        run_->setEnabled(true);
        const MatchResult result = watcher_.result();
        QStringList stages;
        for (const auto& stage : result.stageTimes)
            stages << QString("%1 %2 ms").arg(stage.first).arg(stage.second);
        timingStatus_->setText(result.error.isEmpty()
            ? QString("总耗时 %1 ms；计算 %2 ms。%3")
                .arg(result.totalMs).arg(result.processingMs).arg(stages.join("；"))
            : QString("执行失败前耗时 %1 ms。已完成阶段：%2")
                .arg(result.totalMs).arg(stages.join("；")));
        log_->appendPlainText("耗时统计：" + timingStatus_->text());
        if (!result.error.isEmpty()) {
            log_->appendPlainText("失败：" + result.error);
            QMessageBox::warning(this, "匹配失败", result.error);
            return;
        }
        if (result.createdOnly) {
            cloudCountStatus_->setText(QString("模型已创建：有效点 %1，粗匹配 %2，精配准 %3")
                .arg(result.sourceModelPoints).arg(result.coarseModelPoints).arg(result.modelPoints));
            log_->appendPlainText(cloudCountStatus_->text());
            return;
        }
        // 共享精配准流程的候选已按得分降序排列，另一算法也将最佳位姿的覆盖率写入同一字段。
        scoreStatus_->setText(QString("最高匹配得分：%1%").arg(result.inlierFraction * 100.0, 0, 'f', 2));
        log_->appendPlainText(scoreStatus_->text());
        // 按 pose.json 的行列顺序显示，末列前三项为毫米平移量，末行为齐次坐标。
        QStringList rows;
        for (int row = 0; row < 4; ++row) {
            QStringList values;
            for (int col = 0; col < 4; ++col)
                values << QString::number(result.pose(row, col), 'f', 6).rightJustified(10);
            rows << values.join(" ");
        }
        rows << (result.qualityAccepted ? "几何初筛通过" : "未通过几何初筛，仅供检查");
        poseStatus_->setText(rows.join('\n'));
        cloudCountStatus_->setText(QString("点数（模板 / 场景）：输入 %1 / %2；粗体素 %11 mm 后 %3 / %4，限点后 %5 / %6；精体素 %12 mm 后 %7 / %8，限点后 %9 / %10")
            .arg(result.sourceModelPoints).arg(result.sampledScenePoints)
            .arg(result.coarseModelVoxelPoints).arg(result.coarseSceneVoxelPoints)
            .arg(result.coarseModelPoints).arg(result.coarseScenePoints)
            .arg(result.fineModelVoxelPoints).arg(result.fineSceneVoxelPoints)
            .arg(result.modelPoints).arg(result.scenePoints)
            .arg(result.coarseVoxelMm, 0, 'f', 1).arg(result.fineVoxelMm, 0, 'f', 1));
        log_->appendPlainText(cloudCountStatus_->text());
        log_->appendPlainText(QString("%1；模型点 %2，场景点 %3；内点 %4，比例 %5，RMSE %6 mm")
            .arg(result.method).arg(result.modelPoints).arg(result.scenePoints)
            .arg(result.inliers).arg(result.inlierFraction, 0, 'f', 3)
            .arg(result.rmse, 0, 'f', 2));
        log_->appendPlainText(result.qualityAccepted
            ? "几何指标通过初筛；仍需检查三维点云 是否贴合目标。"
            : "低置信候选，不能直接当作正确位姿；请检查深度范围、坐标系和叠图。");
        pointView_->setClouds(result.sceneCloud, result.alignedModel);
        tabs_->setCurrentIndex(0);
        const QString viewPath = QDir(result.outputDirectory).filePath("pointcloud_view.png");
        QTimer::singleShot(0, this, [this, viewPath] {
            if (!pointView_->grab().save(viewPath))
                log_->appendPlainText("点云视图保存失败：" + viewPath);
        });
    }
};

} // namespace

/** @brief 启动 Qt 测试界面，或批量验证匹配及生成三个页签的界面截图。
 * @details --frames 为同一进程内的多帧查找，先创建一次模板再依次读取子目录。--algorithm 可选 fpfh、ppf、multiview 或 primitive。截图模式会模拟点击两个图像页签的中心像素，检查信息栏是否更新；
 * --scene-ply 指定单帧路径，与 --frames 同用时固定读取各子目录的 3D.ply。显式传入 Z 边界时启用点云裁剪。批量模式使用与界面相同的几何算法并打印各阶段耗时与点数。
 * @param argc 传入 Qt 的命令行参数数量。
 * @param argv 传入 Qt 的命令行参数数组；--batch 后可提供输入和数值参数。
 * @return GUI 模式为事件循环退出码；批量模式初筛通过为 0，低置信候选为 3，失败为 2；截图检查失败为 4。 */
int main(int argc, char** argv) {
    QApplication app(argc, argv);
    QCoreApplication::setOrganizationName("SurfaceMatch");
    QCoreApplication::setApplicationName("RgbdMatchTester");
    if (argc > 1 && QString::fromLocal8Bit(argv[1]) == "--batch") {
        QString framesDirectory;
        MatchOptions options;
        const QString base = "E:/data/S/S_3d/A_zhu";
        options.intrinsics = base + "/相机内参L.txt";
        options.model = base + "/20261127/DataL/Data/1/model_0_0_0.ply";
        options.rgb = base + "/20261127/Grab3D/20261108_120933/2D.bmp";
        options.depth = base + "/20261127/Grab3D/20261108_120933/Depth.tiff";
        options.output = QDir::current().filePath("out/real_test");
        for (int i = 2; i + 1 < argc; i += 2) {
            const QString key = QString::fromLocal8Bit(argv[i]);
            const QString value = QString::fromLocal8Bit(argv[i + 1]);
            if (key == "--intrinsics") options.intrinsics = value;
            else if (key == "--model") options.model = value;
            else if (key == "--frames") framesDirectory = value;
            else if (key == "--scene-ply") { options.useCloud = true; options.scenePly = value; }
            else if (key == "--rgb") options.rgb = value;
            else if (key == "--depth") options.depth = value;
            else if (key == "--output") options.output = value;
            else if (key == "--ratio-z") options.depthRatio = value.toDouble();
            else if (key == "--z-min" || key == "--z-max") {
                bool ok = false;
                const double bound = value.toDouble(&ok);
                if (!ok || !std::isfinite(bound)) { std::cerr << "Z 范围必须为有限数值\n"; return 2; }
                if (key == "--z-min") options.zMin = bound;
                else options.zMax = bound;
                options.filterCloudZ = true;
            }
            else if (key == "--voxel") options.voxel = value.toDouble();
            else if (key == "--max-distance") options.maxDistance = value.toDouble();
            else if (key == "--pixel-step") options.pixelStep = value.toInt();
            else if (key == "--iterations") options.iterations = value.toInt();
            else if (key == "--algorithm") {
                options.ppf.method = QStringList{"fpfh", "ppf", "multiview", "primitive"}.indexOf(value);
                if (options.ppf.method < 0) { std::cerr << "未知粗定位算法\n"; return 2; }
                options.usePpf = options.ppf.method != 0;
            }
            else if (key == "--ppf-distance") options.ppf.distance = value.toDouble();
            else if (key == "--ppf-angle") options.ppf.angle = value.toDouble();
            else if (key == "--ppf-model-samples") options.ppf.modelSamples = value.toInt();
            else if (key == "--ppf-scene-samples") options.ppf.sceneSamples = value.toInt();
            else if (key == "--ppf-candidates") options.ppf.candidates = value.toInt();
            else if (key == "--ppf-robust-scale") options.ppf.robustScale = value.toDouble();
            else if (key == "--ppf-gpu" && (value == "0" || value == "1")) options.ppf.useGpu = value == "1";
            else { std::cerr << "未知批量参数: " << key.toUtf8().constData() << '\n'; return 2; }
        }
        if ((argc - 2) % 2 != 0) { std::cerr << "批量参数必须成对提供\n"; return 2; }
        if (!framesDirectory.isEmpty()) {
            // 每批只创建一次模型，每帧仍独立进行全局配准，输出子目录与采集目录同名。
            const QDir frames(framesDirectory);
            const auto folders = frames.entryInfoList(QDir::Dirs | QDir::NoDotAndDotDot, QDir::Name);
            if (folders.isEmpty()) { std::cerr << "未找到采集目录\n"; return 2; }
            options.cache = std::make_shared<ModelCache>();
            options.createOnly = true;
            const auto created = runMatch(options);
            if (!created.error.isEmpty()) { std::cerr << created.error.toUtf8().constData() << '\n'; return 2; }
            std::cout << "create_ms=" << created.totalMs << '\n';
            options.createOnly = false;
            const QDir outputs(options.output);
            int status = 0;
            for (const auto& frame : folders) {
                if (options.useCloud) options.scenePly = QDir(frame.absoluteFilePath()).filePath("3D.ply");
                options.rgb = QDir(frame.absoluteFilePath()).filePath("2D.bmp");
                options.depth = QDir(frame.absoluteFilePath()).filePath("Depth.tiff");
                options.output = outputs.filePath(frame.fileName());
                const auto found = runMatch(options);
                std::cout << frame.fileName().toUtf8().constData() << " reused=" << found.modelReused
                          << " processing_ms=" << found.processingMs << " total_ms=" << found.totalMs
                          << " accepted=" << found.qualityAccepted << " " << found.error.toUtf8().constData() << '\n';
                if (!found.error.isEmpty()) status = 2;
                else if (!found.qualityAccepted && !status) status = 3;
            }
            return status;
        }
        const MatchResult result = runMatch(options);
        if (!result.error.isEmpty()) {
            std::cerr << "匹配失败: " << result.error.toUtf8().constData() << '\n';
            return 2;
        }
        std::cout << "method=" << result.method.toUtf8().constData()
                  << " model=" << result.modelPoints << " scene=" << result.scenePoints
                  << " inliers=" << result.inliers << " fraction=" << result.inlierFraction
                  << " rmse_mm=" << result.rmse << '\n';
        std::cout << "quality_accepted=" << (result.qualityAccepted ? "true" : "false") << '\n';
        std::cout << "model_input=" << result.sourceModelPoints
                  << " scene_pixel_sampled=" << result.sampledScenePoints
                  << " coarse_voxel_model=" << result.coarseModelVoxelPoints
                  << " coarse_voxel_scene=" << result.coarseSceneVoxelPoints
                  << " coarse_limited_model=" << result.coarseModelPoints
                  << " coarse_limited_scene=" << result.coarseScenePoints
                  << " fine_voxel_model=" << result.fineModelVoxelPoints
                  << " fine_voxel_scene=" << result.fineSceneVoxelPoints
                  << " fine_limited_model=" << result.modelPoints
                  << " fine_limited_scene=" << result.scenePoints
                  << " coarse_voxel_mm=" << result.coarseVoxelMm
                  << " fine_voxel_mm=" << result.fineVoxelMm << '\n';
        std::cout << "total_ms=" << result.totalMs << " processing_ms=" << result.processingMs;
        for (const auto& stage : result.stageTimes)
            std::cout << " " << stage.first.toUtf8().constData() << "_ms=" << stage.second;
        std::cout << '\n';
        return result.qualityAccepted ? 0 : 3;
    }
    MatchWindow window;
    window.show();
    if (argc > 2 && QString::fromLocal8Bit(argv[1]) == "--algorithm-ui-check") {
        const QString directory = QString::fromLocal8Bit(argv[2]);
        QDir().mkpath(directory);
        // 通过真实控件切换索引，核对两组值相互独立并保存实际界面截图。
        auto* selector = window.findChild<QComboBox*>("algorithmSelector");
        auto* stack = window.findChild<QStackedWidget*>("algorithmParameters");
        auto* fpfh = window.findChild<QDoubleSpinBox*>("fpfhDistance");
        auto* ppf = window.findChild<QDoubleSpinBox*>("ppfDistance");
        auto* gpu = window.findChild<QCheckBox*>("ppfGpu");
        auto* create = window.findChild<QPushButton*>("createModel");
        auto* find = window.findChild<QPushButton*>("findModel");
        if (!selector || !stack || !fpfh || !ppf || !gpu || !create || !find ||
            !create->isVisible() || !find->isVisible() || !create->isEnabled() || !find->isEnabled()) return 4;
        const int originalIndex = selector->currentIndex();
        const bool originalGpu = gpu->isChecked();
        const double originalFpfh = fpfh->value(), originalPpf = ppf->value();
        selector->setCurrentIndex(0);
        fpfh->setValue(23);
        app.processEvents();
        const bool first = stack->currentIndex() == 0 && fpfh->isVisible() && !ppf->isVisible() && !gpu->isVisible();
        const bool firstSaved = window.grab().save(QDir(directory).filePath("fpfh.png"));
        selector->setCurrentIndex(1);
        ppf->setValue(41);
        gpu->setChecked(gpu->isEnabled());
        app.processEvents();
        const bool second = stack->currentIndex() == 1 && ppf->isVisible() &&
                            !fpfh->isVisible() && gpu->isVisible() &&
                            gpu->isEnabled() == gpuRegistrationAvailable();
        const bool secondSaved = window.grab().save(QDir(directory).filePath("ppf.png"));
        auto* angle = window.findChild<QDoubleSpinBox*>("coarseAngle");
        selector->setCurrentIndex(2);
        bool extended = angle && angle->isEnabled() && stack->currentIndex() == 1 &&
                        selector->currentText().contains("多视角") && ppf->isVisible();
        selector->setCurrentIndex(3);
        extended = extended && !angle->isEnabled() && stack->currentIndex() == 1 &&
                   selector->currentText().contains("几何基元") && ppf->isVisible();
        selector->setCurrentIndex(0);
        const bool retained = extended && fpfh->value() == 23 && ppf->value() == 41 && gpu->isChecked() == gpu->isEnabled();
        fpfh->setValue(originalFpfh); ppf->setValue(originalPpf);
        gpu->setChecked(originalGpu);
        selector->setCurrentIndex(originalIndex);
        std::cout << "algorithm_ui_check=" << (first && second && retained && firstSaved && secondSaved ? "pass" : "fail") << '\n';
        std::cout << "cuda_available=" << (gpuRegistrationAvailable() ? "true" : "false") << '\n';
        return first && second && retained && firstSaved && secondSaved ? 0 : 4;
    }
    if (argc > 2 && QString::fromLocal8Bit(argv[1]) == "--ui-snapshot") {
        const QString directory = QString::fromLocal8Bit(argv[2]);
        QDir().mkpath(directory);
        QTimer::singleShot(1000, &app, [&app, &window, directory] {
            auto* tabs = window.findChild<QTabWidget*>();
            if (tabs) {
                const QStringList names{"cloud", "rgb", "depth"};
                for (int index = 0; index < 3; ++index) {
                    tabs->setCurrentIndex(index);
                    app.processEvents();
                    if (index > 0) {
                        auto* view = tabs->widget(index)->findChild<QGraphicsView*>();
                        auto* status = tabs->widget(index)->findChild<QLabel*>();
                        if (!view || !status) { app.exit(4); return; }
                        const QPoint position = view->mapFromScene(QPointF(2000, 1500));
                        QMouseEvent press(QEvent::MouseButtonPress, position, Qt::LeftButton,
                                          Qt::LeftButton, Qt::NoModifier);
                        QMouseEvent release(QEvent::MouseButtonRelease, position, Qt::LeftButton,
                                            Qt::NoButton, Qt::NoModifier);
                        QApplication::sendEvent(view->viewport(), &press);
                        QApplication::sendEvent(view->viewport(), &release);
                        if (!status->text().contains("像素 (")) { app.exit(4); return; }
                    }
                    window.grab().save(QDir(directory).filePath(names[index] + ".png"));
                }
            }
            app.quit();
        });
    }
    return app.exec();
}
