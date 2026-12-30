#pragma once
#include "ppf_match.h"

/** @brief 以正交多视角模板或主平面几何基元生成刚体候选，交给公共三维评分流程。
 * @param model 粗模板点云，毫米，至少二十个有限点，调用期间只读。
 * @param scene 粗场景点云，毫米，至少二十个有限点，调用期间只读。
 * @param voxel 正的体素边长，毫米，用于平面容差及投影分辨率。
 * @param options 方法编号为 2 或 3，多视角角度步长单位为度。
 * @return 模板到场景的候选变换，未匹配时为空。场景投影只读共享，各工作线程独占模板投影，返回前完成汇合。
 * @throws std::runtime_error 主平面不足、投影退化或角度参数无效。 */
std::vector<Eigen::Matrix4f> coarsePoses(const surface_match::Cloud& model,
    const surface_match::Cloud& scene, double voxel, const PpfOptions& options);
