#include "ppf_match.h"
#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace {
/** @brief 由托管安全句柄独占的原生模型，绑定算法和只读模板，防止查找时误用其他索引。
 * @details 创建后仅供只读查找，调用方须等待全部调用结束后通过 releaseModel 释放一次。 */
struct Model {
    std::shared_ptr<const PpfModel> prepared; ///< 共享持有粗细点云、协方差及可选点对表。
    int method; ///< 建模时选定的算法，1 为 PPF，2 为多视角模板，3 为几何基元。
};

/** @brief 将托管连续坐标复制到对齐的 PCL 存储，避免保留托管地址。
 * @param xyz 调用期间只读的毫米坐标，按 XYZ 交错，至少有 length 个元素。
 * @param length 浮点数总数，须为三的倍数且至少包含一百点。
 * @return 由共享指针管理的独立点云，非有限值由核心采样入口检查。
 * @throws std::invalid_argument 空指针、长度错误或点数不足。
 * @throws std::bad_alloc 点云分配失败。 */
surface_match::Cloud::Ptr copyCloud(const float* xyz, int length) {
    if (!xyz || length < 300 || length % 3)
        throw std::invalid_argument("需要至少100个完整的XYZ点");
    surface_match::Cloud::Ptr cloud(new surface_match::Cloud);
    cloud->resize(length / 3);
    for (int i = 0; i < length; i += 3)
        (*cloud)[i / 3] = pcl::PointXYZ(xyz[i], xyz[i + 1], xyz[i + 2]);
    return cloud;
}

/** @brief 以固定容量传回异常文本，避免异常越过托管边界或共用全局错误状态。
 * @param error 可为空，否则由调用方提供至少1024字节写入空间。
 * @param message 非空且以零结尾的错误说明，过长时截断。 */
void report(char* error, const char* message) noexcept {
    if (error) std::snprintf(error, 1024, "%s", message);
}
}

#define SM_API extern "C" __declspec(dllexport)

/** @brief 按选定算法生成可跨帧复用的配准数据和可选 PPF 索引，输入坐标仅在调用期间借用。
 * @param xyz 非空的模板 XYZ 交错数组，坐标有限，单位毫米。
 * @param length 数组元素数，三的倍数，粗细采样后至少分别保留20和100点。
 * @param voxel 正的粗体素边长，毫米，须可表示为有限正浮点数。
 * @param method 算法编号，1 为 PPF，2 为多视角模板，3 为几何基元。
 * @param modelSamples 参与 PPF 索引的模板点数上限，整数50至3000，不限制精配准点数。
 * @param error 可空的1024字节独占输出区，失败时接收以零结尾的 UTF-8 信息。
 * @return 成功返回由调用方用 releaseModel 释放一次的句柄，异常时返回空。 */
SM_API Model* __cdecl createModelForMethod(const float* xyz, int length, float voxel, int modelSamples, int method, char* error) noexcept {
    try {
        if (modelSamples < 50 || modelSamples > 3000)
            throw std::invalid_argument("模板采样上限须为50至3000的整数");
        PpfOptions options;
        if (method < 1 || method > 3) throw std::invalid_argument("无效的粗定位算法");
        options.method = method;
        options.modelSamples = modelSamples;
        return new Model{surface_match::create(copyCloud(xyz, length), voxel, options), method};
    } catch (const std::exception& e) { report(error, e.what()); }
      catch (...) { report(error, "建模发生未知异常"); }
    return nullptr;
}

/** @brief 保留原采样建模入口，固定使用 PPF 并沿用统一的异常转换。
 * @param xyz 调用期间只读的有限 XYZ 毫米数组。
 * @param length 元素数，至少三百且为三的倍数。
 * @param voxel 正有限粗体素边长，毫米。
 * @param modelSamples 模板采样上限，50 至 3000。
 * @param error 可空的独占输出区，非空时至少 1024 字节，失败时写入 UTF-8 信息。
 * @return 成功时由调用方通过 releaseModel 释放，失败时为空。 */
SM_API Model* __cdecl createModelWithSamples(const float* xyz, int length, float voxel, int modelSamples, char* error) noexcept {
    return createModelForMethod(xyz, length, voxel, modelSamples, 1, error);
}

/** @brief 兼容旧接口，按默认模板采样上限使用 PPF 生成可跨帧复用的配准数据和可选 PPF 索引，输入坐标仅在调用期间借用。
 * @param xyz 非空的模板 XYZ 交错数组，坐标有限，单位毫米。
 * @param length 数组元素数，三的倍数，粗细采样后至少分别保留20和100点。
 * @param voxel 正的粗体素边长，毫米，须可表示为有限正浮点数。
 * @param error 可空的1024字节独占输出区，失败时接收以零结尾的 UTF-8 信息。
 * @return 成功返回由调用方用 releaseModel 释放一次的句柄，异常时返回空。 */
SM_API Model* __cdecl createModel(const float* xyz, int length, float voxel, char* error) noexcept {
    return createModelWithSamples(xyz, length, voxel, PpfOptions{}.modelSamples, error);
}

/** @brief 在单帧场景按模型绑定的算法执行粗定位、GICP 和鲁棒点到面配准，按覆盖率降序写出结果。
 * @param model 有效建模句柄，调用结束前禁止释放。
 * @param xyz 场景连续 XYZ 数组，有限毫米坐标，仅调用期间借用。
 * @param length 数组元素数，三的倍数，采样后须满足核心点数要求。
 * @param minScore 最小模板覆盖率，闭区间零到一。
 * @param distance 正的有限对应距离上限，毫米，同时参与配准和评分。
 * @param sceneSamples 当前帧参与 PPF 投票的场景点数上限，整数100至10000。
 * @param output 调用方独占的可写数组，每项依次为行优先矩阵16项、覆盖率、内点数、RMSE毫米。
 * @param capacity 输出可容纳的目标数，至少一，每目标占19个 double，精配准预算随容量增加至最多30个。
 * @param error 可空的1024字节独占输出区，失败时接收以零结尾的 UTF-8 信息。
 * @return 写入目标数，零表示无合格结果，负一表示参数或算法异常。 */
SM_API int __cdecl findModelWithSamples(const Model* model, const float* xyz, int length,
    double minScore, double distance, int sceneSamples, double* output, int capacity, char* error) noexcept {
    try {
        if (!model || !output || capacity < 1 || !std::isfinite(distance) || distance <= 0 ||
            !(minScore >= 0 && minScore <= 1))
            throw std::invalid_argument("无效的模型、输出区、距离或覆盖率");
        if (sceneSamples < 100 || sceneSamples > 10000)
            throw std::invalid_argument("场景采样上限须为100至10000的整数");
        PpfOptions options;
        // 每个请求目标预留三个候选，至少四个；限制大缓冲区触发的精配准开销。
        options.candidates = capacity >= 10 ? 30 : (capacity == 1 ? 4 : capacity * 3);
        options.method = model->method;
        options.sceneSamples = sceneSamples;
        options.distance = distance;
        const auto matches = surface_match::find(*model->prepared, copyCloud(xyz, length), options, minScore);
        int count = 0;
        for (const auto& match : matches) {
            if (count == capacity) break;
            // 按逻辑行列导出，避免 Eigen 默认列主序令托管端读到转置矩阵。
            for (int i = 0; i < 16; ++i) output[i] = match.pose(i / 4, i % 4);
            output[16] = match.score;
            output[17] = match.inliers;
            output[18] = match.rmse;
            output += 19;
            ++count;
        }
        return count;
    } catch (const std::exception& e) { report(error, e.what()); }
      catch (...) { report(error, "匹配发生未知异常"); }
    return -1;
}

/** @brief 兼容旧接口，使用默认场景采样上限在单帧场景按模型绑定的算法执行粗定位、GICP 和鲁棒点到面配准，按覆盖率降序写出结果。
 * @param model 有效建模句柄，调用结束前禁止释放。
 * @param xyz 场景连续 XYZ 数组，有限毫米坐标，仅调用期间借用。
 * @param length 数组元素数，三的倍数，采样后须满足核心点数要求。
 * @param minScore 最小模板覆盖率，闭区间零到一。
 * @param distance 正的有限对应距离上限，毫米，同时参与配准和评分。
 * @param output 调用方独占的可写数组，每项依次为行优先矩阵16项、覆盖率、内点数、RMSE毫米。
 * @param capacity 输出可容纳的目标数，至少一，每目标占19个 double，精配准预算随容量增加至最多30个。
 * @param error 可空的1024字节独占输出区，失败时接收以零结尾的 UTF-8 信息。
 * @return 写入目标数，零表示无合格结果，负一表示参数或算法异常。 */
SM_API int __cdecl findModel(const Model* model, const float* xyz, int length,
    double minScore, double distance, double* output, int capacity, char* error) noexcept {
    return findModelWithSamples(model, xyz, length, minScore, distance, PpfOptions{}.sceneSamples,
                                output, capacity, error);
}

/** @brief 销毁句柄并递减模板引用计数，最后一个引用释放时回收索引和点云。
 * @param model 可为空，否则须由 createModel 返回且尚未释放，禁止与使用该句柄的操作并发。 */
SM_API void __cdecl releaseModel(Model* model) noexcept {
    delete model;
}
