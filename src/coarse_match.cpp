#include "match_workers.h"
#include "coarse_match.h"
#include <opencv2/imgproc.hpp>
#include <Eigen/Geometry>
#include <Eigen/Eigenvalues>
#include <random>
#include <algorithm>
#include <stdexcept>

namespace {
using V = Eigen::Vector3f;
using R = Eigen::Matrix3f;
using M = Eigen::Matrix4f;
using surface_match::Cloud;

/** @brief 通过固定种子三点采样寻找主平面，再以平面内点协方差细化法向。
 * @param cloud 有限毫米点云，至少二十点，借用只读。
 * @param tol 平面内点距离上限，正毫米值。
 * @param strict 基元模式要求明显平面，多视角模式允许退回原始坐标轴。
 * @return 将主平面变换至局部 XY 平面的刚体矩阵，法向符号由后续双向搜索消歧。
 * @throws std::runtime_error 基元模式下内点不足或近似共线。 */
M planeFrame(const Cloud& cloud, float tol, bool strict) {
    std::mt19937 rng(37);
    std::uniform_int_distribution<size_t> pick(0, cloud.size()-1);
    V normal = V::UnitZ(), origin = V::Zero();
    size_t best = 0;
    for (int k=0; k<160; ++k) {
        V a = cloud[pick(rng)].getVector3fMap();
        V b = cloud[pick(rng)].getVector3fMap();
        V c = cloud[pick(rng)].getVector3fMap();
        V n = (b-a).cross(c-a);
        if (n.norm() < tol*tol) continue;
        n.normalize();
        size_t count = 0;
        for (const auto& p : cloud)
            count += std::abs(n.dot(p.getVector3fMap()-a)) <= tol;
        if (count > best) { normal=n; origin=a; best=count; }
    }
    M frame = M::Identity();
    if (best >= std::max<size_t>(15, cloud.size()/6)) {
        V mean = V::Zero();
        R scatter = R::Zero();
        int count = 0;
        for (const auto& p : cloud) {
            V d = p.getVector3fMap()-origin;
            if (std::abs(normal.dot(d)) > tol) continue;
            V delta = d-mean;
            mean += delta/float(++count);
            scatter += delta*(d-mean).transpose();
        }
        Eigen::SelfAdjointEigenSolver<R> eig(scatter);
        if (eig.info()==Eigen::Success && eig.eigenvalues()[1] > best*tol*tol) {
            frame.block<3,3>(0,0) = Eigen::Quaternionf::FromTwoVectors(eig.eigenvectors().col(0), V::UnitZ()).toRotationMatrix();
            frame.block<3,1>(0,3) = -frame.block<3,3>(0,0)*(origin+mean);
            return frame;
        }
    }
    if (strict) throw std::runtime_error("几何基元需要可稳定拟合的主平面，请检查裁剪和体素大小");
    return frame;
}

/** @brief 保存正交视图的占用图和深度图，像素坐标加偏移后乘栅格间距即局部毫米坐标。
 * @details 每次投影独立拥有图像，深度仅在原始采样像素有效，闭运算补齐的像素不参与高度估计。 */
struct View {
    cv::Mat mask; ///< 非零表示投影覆盖的像素。
    cv::Mat depth; ///< 局部最大 Z 值，毫米，空格为负无穷。
    cv::Point offset; ///< 图像左上角在局部网格中的整数坐标。
};

/** @brief 生成带边界留白的正交图，闭运算连接降采样后的小间隙。
 * @param cloud 非空毫米点云，调用期间只读。
 * @param frame 原始坐标到观察坐标的刚体变换。
 * @param pitch 正的毫米每像素，调用方按点云跨度限制图像尺寸。
 * @param band 正值时只保留主平面附近该毫米范围的点，零表示全部投影。
 * @return 独立视图，缺少可用点时抛出异常。
 * @throws std::runtime_error 投影为空或坐标超出栅格范围。 */
View projectCloud(const Cloud& cloud, const M& frame, float pitch, float band) {
    std::vector<cv::Point> pixels;
    std::vector<float> heights;
    for (const auto& p : cloud) {
        V q = (frame*p.getVector4fMap()).head<3>();
        if (band>0 && std::abs(q.z())>band) continue;
        if (!q.allFinite() || q.head<2>().cwiseAbs().maxCoeff()/pitch>1e8f)
            throw std::runtime_error("投影坐标超出范围");
        pixels.emplace_back(cvRound(q.x()/pitch), cvRound(q.y()/pitch));
        heights.push_back(q.z());
    }
    if (pixels.empty()) throw std::runtime_error("没有可投影的点");
    auto box = cv::boundingRect(pixels);
    View view;
    view.offset = box.tl()-cv::Point(3,3);
    view.mask = cv::Mat::zeros(box.height+6, box.width+6, CV_8U);
    view.depth = cv::Mat(view.mask.size(), CV_32F, cv::Scalar(-INFINITY));
    for (size_t i=0; i<pixels.size(); ++i) {
        auto x = pixels[i]-view.offset;
        view.mask.at<uchar>(x)=255;
        float& z=view.depth.at<float>(x);
        z=std::max(z,heights[i]);
    }
    cv::morphologyEx(view.mask,view.mask,cv::MORPH_CLOSE,cv::Mat());
    return view;
}

/** @brief 提取近圆孔中心、等效半径及外轮廓最小矩形，过滤细小采样空隙。
 * @param view 主平面投影，只读，坐标按像素计。
 * @param boxes 输出外轮廓矩形，追加到调用方持有的容器。
 * @return 按面积降序保留最多二十四个孔，三个分量为局部栅格中心和半径。 */
std::vector<V> features(const View& view, std::vector<cv::RotatedRect>& boxes) {
    std::vector<std::vector<cv::Point>> contours;
    std::vector<cv::Vec4i> hierarchy;
    cv::findContours(view.mask,contours,hierarchy,cv::RETR_CCOMP,cv::CHAIN_APPROX_SIMPLE);
    std::vector<V> holes;
    for (size_t i=0;i<contours.size();++i) {
        auto& c=contours[i];
        double area=cv::contourArea(c);
        if (area<12) continue;
        if (hierarchy[i][3]<0) {
            if (area>=40) boxes.push_back(cv::minAreaRect(c));
            continue;
        }
        double length=cv::arcLength(c,true);
        if (4*CV_PI*area < 0.63*length*length) continue;
        auto m=cv::moments(c);
        holes.emplace_back(float(m.m10/m.m00)+view.offset.x,float(m.m01/m.m00)+view.offset.y,float(std::sqrt(area/CV_PI)));
    }
    std::sort(holes.begin(),holes.end(),[](const V& a,const V& b){return a.z()>b.z();});
    if (holes.size()>24) holes.resize(24);
    return holes;
}

/** @brief 将平面内旋转和平移转换回三维相机坐标，两侧观察系均为右手系。
 * @param from 模板到当前视图的矩阵。
 * @param to 场景到参考视图的矩阵。
 * @param angle 面内旋转弧度。
 * @param a 模板参考点，局部毫米坐标。
 * @param b 场景对应点，局部毫米坐标。
 * @return 模板到场景的刚体矩阵。 */
M compose(const M& from,const M& to,float angle,const V& a,const V& b) {
    M local=M::Identity();
    local.block<3,3>(0,0)=Eigen::AngleAxisf(angle,V::UnitZ()).toRotationMatrix();
    local.block<3,1>(0,3)=b-local.block<3,3>(0,0)*a;
    return to.inverse()*local*from;
}

/** @brief 以孔径和孔距筛选有向孔对，同时由矩形长短边生成无孔工件的方向假设。
 * @param model 模板主平面视图。
 * @param scene 场景主平面视图。
 * @param from 模板观察变换。
 * @param to 场景观察变换。
 * @param pitch 公共栅格间距，毫米。
 * @param poses 追加候选，限制重复孔结构导致的组合数量。 */
void primitives(const View& model,const View& scene,const M& from,const M& to,float pitch,std::vector<M>& poses) {
    std::vector<cv::RotatedRect> mb,sb;
    auto m=features(model,mb), s=features(scene,sb);
    size_t limit=poses.size()+128;
    for (const V& a:m) for (const V& b:m) {
        V d=b-a; d.z()=0;
        if (d.norm()<5) continue;
        for (const V& x:s) for (const V& y:s) {
            V e=y-x; e.z()=0;
            if (std::abs(a.z()-x.z())>2 || std::abs(b.z()-y.z())>2 ||
                std::abs(d.norm()-e.norm())>3 || e.norm()<5) continue;
            float angle=std::atan2(e.y(),e.x())-std::atan2(d.y(),d.x());
            poses.push_back(compose(from,to,angle,pitch*V(a.x(),a.y(),0),pitch*V(x.x(),x.y(),0)));
            if (poses.size()>=limit) return;
        }
    }
    for (auto a:mb) for (auto b:sb) for (int k=0;k<4;++k) {
        float w=k%2?a.size.height:a.size.width, h=k%2?a.size.width:a.size.height;
        if (std::abs(w-b.size.width)>3+0.1*w || std::abs(h-b.size.height)>3+0.1*h) continue;
        cv::Point2f p=a.center+cv::Point2f(model.offset), q=b.center+cv::Point2f(scene.offset);
        poses.push_back(compose(from,to,float((b.angle-a.angle+90*k)*CV_PI/180),
                                pitch*V(p.x,p.y,0),pitch*V(q.x,q.y,0)));
        if (poses.size()>=limit) return;
    }
}

/** @brief 按两云包围盒对角线限制栅格边长，避免远距离分离区域引起巨幅图像。
 * @param cloud 非空有限点云，毫米，调用期间只读。
 * @return 三维包围盒对角线长度，毫米。 */
float span(const Cloud& cloud) {
    V lo=cloud.front().getVector3fMap(),hi=lo;
    for (const auto& p:cloud) {
        lo=lo.cwiseMin(p.getVector3fMap());
        hi=hi.cwiseMax(p.getVector3fMap());
    }
    return (hi-lo).norm();
}
}

// 参数、异常与返回值约定见头文件。
/** @brief 基元模式匹配平面内孔和外框，多视角模式用正交投影相关峰及深度差中位数恢复位姿。
 * @param model 非空粗模板点云，单位毫米，调用期间只读。
 * @param scene 非空粗场景点云，单位毫米，调用期间只读。
 * @param voxel 正的体素边长，毫米。
 * @param options 方法编号和多视角面内角度步长，单位度。
 * @return 每帧独立生成的模板到场景变换，无候选时为空。
 * @throws std::runtime_error 搜索参数无效或主平面、投影不满足要求。 */
std::vector<M> coarsePoses(const Cloud& model,const Cloud& scene,double voxel,const PpfOptions& options) {
    bool geom=options.method==3;
    if (!geom && !(options.angle>=1 && options.angle<=90))
        throw std::runtime_error("多视角角度步长应在 1 至 90 度之间");
    float tol=float(voxel)*0.8f;
    float pitch=std::max(float(voxel)*1.35f,std::max(span(model),span(scene))/640.f);
    M base=planeFrame(model,tol,geom), target=planeFrame(scene,tol,geom);
    View s=projectCloud(scene,target,pitch,geom?tol:0);
    std::vector<M> poses;
    std::vector<std::pair<double,M>> ranked;
    int steps=geom?1:int(std::ceil(360/options.angle));
    // 主平面正反面和四个侧视方向。平面法向符号不固定，反面也必须用旋转而非镜像。
    const size_t count = geom ? 2 : 6 * steps;
    std::vector<std::vector<M>> perFace(2);
    std::vector<decltype(ranked)> perView(count);
    /** @brief 各视角独占投影、相关图和输出，场景投影在所有线程完成前保持只读。
     * @param next 共享任务计数器，按面编号和角度展开，达到任务总数时退出。 */
    surface_match::detail::runWorkers(surface_match::detail::workerCount(count), [&](std::atomic<size_t>& next) {
        for (;;) {
            const size_t job = next.fetch_add(1, std::memory_order_relaxed);
            if (job >= count) break;
            const int face = static_cast<int>(job) / steps, i = static_cast<int>(job) % steps;
            V axis=face<4?V::UnitX().eval():V::UnitY().eval();
            float tilt=float(CV_PI)*(face==0?0.f:face==1?1.f:face%2?-.5f:.5f);
            M rot=M::Identity();
            rot.block<3,3>(0,0)=(Eigen::AngleAxisf(float(2*CV_PI*i/steps),V::UnitZ())*
                                  Eigen::AngleAxisf(tilt,axis)).toRotationMatrix();
            M from=rot*base;
            View m=projectCloud(model,from,pitch,geom?tol:0);
            if (geom) { primitives(m,s,from,target,pitch,perFace[face]); continue; }
            if (cv::countNonZero(m.mask)<12) continue;
            // 留出半个模板，允许边缘截断，归一化相关避免只偏向大面积前景。
            cv::Mat padded,scores;
            int dx=m.mask.cols/2, dy=m.mask.rows/2;
            cv::copyMakeBorder(s.mask,padded,dy,dy,dx,dx,cv::BORDER_CONSTANT);
            if (padded.cols<m.mask.cols || padded.rows<m.mask.rows) continue;
            cv::matchTemplate(padded,m.mask,scores,cv::TM_CCORR_NORMED);
            for (int peak=0;peak<std::min(12,options.candidates);++peak) {
                cv::Point loc;
                double score;
                cv::minMaxLoc(scores,nullptr,&score,nullptr,&loc);
                if (score<0.25) break;
                cv::circle(scores,loc,std::max(2,std::min(dx,dy)/2),0,-1);
                cv::Point shift=loc-cv::Point(dx,dy);
                std::vector<float> dz;
                for (int y=0;y<m.depth.rows;++y) for (int x=0;x<m.depth.cols;++x) {
                    auto q=shift+cv::Point(x,y);
                    if (unsigned(q.x)>=unsigned(s.depth.cols) || unsigned(q.y)>=unsigned(s.depth.rows)) continue;
                    float z=s.depth.at<float>(q)-m.depth.at<float>(y,x);
                    if (std::isfinite(z)) dz.push_back(z);
                }
                if (dz.size()<10) continue;
                auto mid=dz.begin()+dz.size()/2;
                std::nth_element(dz.begin(),mid,dz.end());
                auto t=shift+s.offset-m.offset;
                perView[job].emplace_back(score,compose(from,target,0,V::Zero(),V(t.x*pitch,t.y*pitch,*mid)));
            }
        }
    });
    // 按原遍历顺序合并，避免同分峰值因线程完成顺序变化而被截断。
    for (const auto& group : perFace) poses.insert(poses.end(), group.begin(), group.end());
    for (const auto& group : perView) ranked.insert(ranked.end(), group.begin(), group.end());
    std::sort(ranked.begin(),ranked.end(),[](const auto& a,const auto& b){return a.first>b.first;});
    for (const auto& item:ranked) {
        if (poses.size()>=128) break;
        poses.push_back(item.second);
    }
    if (geom && poses.empty()) throw std::runtime_error("未找到匹配的孔对或主平面外框");
    return poses;
}

