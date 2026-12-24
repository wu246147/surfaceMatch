#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Camera {
    double fx = 0, fy = 0, cx = 0, cy = 0;
};

struct Frame {
    cv::Mat rgb;       // BGR, CV_8UC3
    cv::Mat gray;      // CV_8UC1
    cv::Mat depth;     // metres, CV_32FC1; zero means invalid
    cv::Mat mask;      // CV_8UC1
};

struct Quality {
    int compared = 0;
    int occluded = 0;
    int inliers = 0;
    double inlier_ratio = 0;
    double coverage = 0;
    double depth_rmse_m = std::numeric_limits<double>::infinity();
};

struct Options {
    std::map<std::string, std::string> values;

    explicit Options(int argc, char** argv) {
        for (int i = 1; i < argc; ++i) {
            const std::string key(argv[i]);
            if (key == "--help" || key == "-h") {
                values["--help"] = "1";
                continue;
            }
            if (key.rfind("--", 0) != 0 || i + 1 >= argc) {
                throw std::runtime_error("Expected --option value; got: " + key);
            }
            values[key] = argv[++i];
        }
    }

    bool has(const std::string& key) const { return values.count(key) != 0; }

    std::string get(const std::string& key, const std::string& fallback = "") const {
        const auto it = values.find(key);
        return it == values.end() ? fallback : it->second;
    }

    std::string required(const std::string& key) const {
        if (!has(key)) throw std::runtime_error("Missing required option: " + key);
        return get(key);
    }

    double number(const std::string& key, double fallback) const {
        if (!has(key)) return fallback;
        const auto value = get(key);
        std::size_t used = 0;
        const double result = std::stod(value, &used);
        if (used != value.size() || !std::isfinite(result))
            throw std::runtime_error("Invalid number for " + key + ": " + value);
        return result;
    }

    int integer(const std::string& key, int fallback) const {
        if (!has(key)) return fallback;
        const auto value = get(key);
        std::size_t used = 0;
        const int result = std::stoi(value, &used);
        if (used != value.size())
            throw std::runtime_error("Invalid integer for " + key + ": " + value);
        return result;
    }
};

void usage() {
    std::cout <<
        "RGB-D single-object pose matching (template camera -> scene camera)\n\n"
        "Required:\n"
        "  --model-rgb FILE       --model-depth FILE\n"
        "  --scene-rgb FILE       --scene-depth FILE\n"
        "  --fx N --fy N --cx N --cy N   intrinsics of the aligned image grid\n\n"
        "Optional:\n"
        "  --model-mask FILE     object mask; strongly recommended\n"
        "  --scene-mask FILE     search region mask\n"
        "  --scene-fx/fy/cx/cy N scene intrinsics if different\n"
        "  --depth-scale N       metres per stored depth unit (default 0.001)\n"
        "  --model-depth-scale N --scene-depth-scale N  overrides\n"
        "  --max-depth N         discard farther points in metres (default 5)\n"
        "  --depth-tolerance N   match tolerance in metres (default 0.02)\n"
        "  --icp-distance N      maximum ICP correspondence gap (default 0.05)\n"
        "  --cloud-step N        template pixel sampling interval (default 3)\n"
        "  --output FILE         pose JSON (default pose.json)\n"
        "  --preview FILE        optional scene overlay PNG\n";
}

Camera cameraFrom(const Options& opt, bool scene) {
    Camera c;
    c.fx = opt.number(scene ? "--scene-fx" : "--fx", opt.number("--fx", 0));
    c.fy = opt.number(scene ? "--scene-fy" : "--fy", opt.number("--fy", 0));
    c.cx = opt.number(scene ? "--scene-cx" : "--cx", opt.number("--cx", 0));
    c.cy = opt.number(scene ? "--scene-cy" : "--cy", opt.number("--cy", 0));
    if (c.fx <= 0 || c.fy <= 0) throw std::runtime_error("fx and fy must be positive");
    return c;
}

Frame loadFrame(const std::string& rgb_path, const std::string& depth_path,
                const std::string& mask_path, double depth_scale, double max_depth) {
    Frame f;
    f.rgb = cv::imread(rgb_path, cv::IMREAD_COLOR);
    const cv::Mat raw_depth = cv::imread(depth_path, cv::IMREAD_UNCHANGED);
    if (f.rgb.empty()) throw std::runtime_error("Cannot read RGB image: " + rgb_path);
    if (raw_depth.empty()) throw std::runtime_error("Cannot read depth image: " + depth_path);
    if (raw_depth.size() != f.rgb.size() || raw_depth.channels() != 1)
        throw std::runtime_error("RGB and depth must have the same width and height; depth must be single-channel");
    if (raw_depth.depth() != CV_16U && raw_depth.depth() != CV_32F)
        throw std::runtime_error("Depth image must be 16-bit unsigned or 32-bit float");
    if (!(depth_scale > 0) || !(max_depth > 0))
        throw std::runtime_error("Depth scale and maximum depth must be positive");

    raw_depth.convertTo(f.depth, CV_32F, depth_scale);
    for (int y = 0; y < f.depth.rows; ++y) {
        float* row = f.depth.ptr<float>(y);
        for (int x = 0; x < f.depth.cols; ++x) {
            if (!std::isfinite(row[x]) || row[x] <= 0 || row[x] > max_depth) row[x] = 0;
        }
    }

    if (mask_path.empty()) {
        f.mask = cv::Mat(f.rgb.size(), CV_8U, cv::Scalar(255));
    } else {
        f.mask = cv::imread(mask_path, cv::IMREAD_GRAYSCALE);
        if (f.mask.empty() || f.mask.size() != f.rgb.size())
            throw std::runtime_error("Cannot read mask or mask size differs from RGB: " + mask_path);
        cv::threshold(f.mask, f.mask, 0, 255, cv::THRESH_BINARY);
    }
    cv::cvtColor(f.rgb, f.gray, cv::COLOR_BGR2GRAY);
    return f;
}

bool backproject(const Frame& f, const Camera& c, const cv::Point2f& pixel,
                 cv::Point3f& point, bool check_depth_edge) {
    const int u = cvRound(pixel.x), v = cvRound(pixel.y);
    if (u < 0 || v < 0 || u >= f.depth.cols || v >= f.depth.rows || !f.mask.at<uchar>(v, u))
        return false;
    const float z = f.depth.at<float>(v, u);
    if (z <= 0) return false;

    if (check_depth_edge) {
        std::vector<float> neighbours;
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                const int yy = v + dy, xx = u + dx;
                if (yy < 0 || xx < 0 || yy >= f.depth.rows || xx >= f.depth.cols) continue;
                if (!f.mask.at<uchar>(yy, xx)) continue;
                const float zn = f.depth.at<float>(yy, xx);
                if (zn > 0) neighbours.push_back(zn);
            }
        }
        if (neighbours.size() < 3) return false;
        std::nth_element(neighbours.begin(), neighbours.begin() + neighbours.size() / 2,
                         neighbours.end());
        if (std::abs(z - neighbours[neighbours.size() / 2]) > 0.02f) return false;
    }
    point = cv::Point3f(static_cast<float>((pixel.x - c.cx) * z / c.fx),
                        static_cast<float>((pixel.y - c.cy) * z / c.fy), z);
    return true;
}

cv::Matx33d matrix33(const cv::Mat& m) {
    cv::Matx33d result;
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) result(r, c) = m.at<double>(r, c);
    return result;
}

cv::Matx44d poseMatrix(const cv::Matx33d& rotation, const cv::Vec3d& translation) {
    cv::Matx44d t = cv::Matx44d::eye();
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) t(r, c) = rotation(r, c);
        t(r, 3) = translation[r];
    }
    return t;
}

cv::Vec3d transform(const cv::Matx33d& rotation, const cv::Vec3d& translation,
                    const cv::Point3f& point) {
    return rotation * cv::Vec3d(point.x, point.y, point.z) + translation;
}

std::vector<cv::Point3f> sampleModel(const Frame& f, const Camera& c, int step) {
    std::vector<cv::Point3f> points;
    for (int y = 0; y < f.depth.rows; y += step) {
        for (int x = 0; x < f.depth.cols; x += step) {
            cv::Point3f point;
            if (backproject(f, c, cv::Point2f(static_cast<float>(x), static_cast<float>(y)),
                            point, false)) points.push_back(point);
        }
    }
    return points;
}

cv::Mat sceneNormals(const Frame& f, const Camera& c, double max_depth_gap) {
    cv::Mat normals(f.depth.size(), CV_32FC3, cv::Scalar(0, 0, 0));
    for (int y = 1; y < f.depth.rows - 1; ++y) {
        for (int x = 1; x < f.depth.cols - 1; ++x) {
            if (!f.mask.at<uchar>(y, x)) continue;
            const float z = f.depth.at<float>(y, x);
            const float zl = f.depth.at<float>(y, x - 1);
            const float zr = f.depth.at<float>(y, x + 1);
            const float zu = f.depth.at<float>(y - 1, x);
            const float zd = f.depth.at<float>(y + 1, x);
            if (z <= 0 || zl <= 0 || zr <= 0 || zu <= 0 || zd <= 0) continue;
            if (std::max({std::abs(z-zl), std::abs(z-zr), std::abs(z-zu), std::abs(z-zd)})
                > max_depth_gap) continue;
            cv::Point3f pl, pr, pu, pd;
            if (!backproject(f, c, cv::Point2f(static_cast<float>(x-1), static_cast<float>(y)), pl, false) ||
                !backproject(f, c, cv::Point2f(static_cast<float>(x+1), static_cast<float>(y)), pr, false) ||
                !backproject(f, c, cv::Point2f(static_cast<float>(x), static_cast<float>(y-1)), pu, false) ||
                !backproject(f, c, cv::Point2f(static_cast<float>(x), static_cast<float>(y+1)), pd, false)) continue;
            cv::Vec3f dx(pr.x-pl.x, pr.y-pl.y, pr.z-pl.z);
            cv::Vec3f dy(pd.x-pu.x, pd.y-pu.y, pd.z-pu.z);
            cv::Vec3f n = dx.cross(dy);
            const double length = cv::norm(n);
            if (length < 1e-8) continue;
            n /= static_cast<float>(length);
            // Orient visible-surface normals towards the camera.
            if (n.dot(cv::Vec3f(static_cast<float>((x-c.cx)*z/c.fx),
                                static_cast<float>((y-c.cy)*z/c.fy), z)) > 0) n = -n;
            normals.at<cv::Vec3f>(y, x) = n;
        }
    }
    return normals;
}

bool project(const cv::Vec3d& point, const Camera& c, const cv::Size& size,
             int& u, int& v) {
    if (point[2] <= 0 || !std::isfinite(point[2])) return false;
    u = cvRound(c.fx * point[0] / point[2] + c.cx);
    v = cvRound(c.fy * point[1] / point[2] + c.cy);
    return u >= 0 && v >= 0 && u < size.width && v < size.height;
}

int refineProjectiveICP(const std::vector<cv::Point3f>& model_points,
                        const Frame& scene, const Camera& scene_camera,
                        const cv::Mat& scene_normals, double max_distance,
                        cv::Matx33d& rotation, cv::Vec3d& translation) {
    int last_correspondences = 0;
    for (int iteration = 0; iteration < 20; ++iteration) {
        std::vector<cv::Vec<double, 6>> jacobians;
        std::vector<double> residuals;
        jacobians.reserve(model_points.size());
        residuals.reserve(model_points.size());

        for (const auto& model_point : model_points) {
            const cv::Vec3d p = transform(rotation, translation, model_point);
            int u, v;
            if (!project(p, scene_camera, scene.depth.size(), u, v) ||
                !scene.mask.at<uchar>(v, u)) continue;
            const float z = scene.depth.at<float>(v, u);
            const cv::Vec3f nf = scene_normals.at<cv::Vec3f>(v, u);
            if (z <= 0 || cv::norm(nf) < 0.5 || std::abs(p[2] - z) > max_distance) continue;
            const cv::Vec3d q((u - scene_camera.cx) * z / scene_camera.fx,
                              (v - scene_camera.cy) * z / scene_camera.fy, z);
            const cv::Vec3d n(nf[0], nf[1], nf[2]);
            const double residual = n.dot(q - p);
            const double huber = std::min(1.0, 0.01 / std::max(std::abs(residual), 1e-12));
            const double weight = std::sqrt(huber);
            const cv::Vec3d rotational = p.cross(n);
            jacobians.emplace_back(rotational[0] * weight, rotational[1] * weight,
                                   rotational[2] * weight, n[0] * weight,
                                   n[1] * weight, n[2] * weight);
            residuals.push_back(residual * weight);
        }
        last_correspondences = static_cast<int>(jacobians.size());
        if (last_correspondences < 30) break;
        cv::Mat a(last_correspondences, 6, CV_64F);
        cv::Mat b(last_correspondences, 1, CV_64F);
        for (int i = 0; i < last_correspondences; ++i) {
            for (int j = 0; j < 6; ++j) a.at<double>(i, j) = jacobians[i][j];
            b.at<double>(i) = residuals[i];
        }
        cv::Mat singular_values;
        cv::SVD::compute(a, singular_values);
        if (singular_values.at<double>(5) < singular_values.at<double>(0) * 1e-5) break;
        cv::Mat delta;
        if (!cv::solve(a, b, delta, cv::DECOMP_SVD)) break;
        const cv::Vec3d dr(delta.at<double>(0), delta.at<double>(1), delta.at<double>(2));
        const cv::Vec3d dt(delta.at<double>(3), delta.at<double>(4), delta.at<double>(5));
        if (cv::norm(dr) > 0.15 || cv::norm(dt) > max_distance) break;
        cv::Mat delta_rotation_mat;
        cv::Rodrigues(dr, delta_rotation_mat);
        const cv::Matx33d delta_rotation = matrix33(delta_rotation_mat);
        rotation = delta_rotation * rotation;
        translation = delta_rotation * translation + dt;
        if (cv::norm(dr) < 1e-5 && cv::norm(dt) < 1e-5) break;
    }
    return last_correspondences;
}

Quality evaluate(const std::vector<cv::Point3f>& model_points, const Frame& scene,
                 const Camera& scene_camera, const cv::Matx33d& rotation,
                 const cv::Vec3d& translation, double tolerance) {
    Quality quality;
    double sum_squared_error = 0;
    for (const auto& model_point : model_points) {
        const cv::Vec3d p = transform(rotation, translation, model_point);
        int u, v;
        if (!project(p, scene_camera, scene.depth.size(), u, v) ||
            !scene.mask.at<uchar>(v, u)) continue;
        const float z = scene.depth.at<float>(v, u);
        if (z <= 0) continue;
        ++quality.compared;
        const double error = p[2] - z;
        if (error > tolerance) {
            ++quality.occluded;
        } else if (std::abs(error) <= tolerance) {
            ++quality.inliers;
            sum_squared_error += error * error;
        }
    }
    const int visible = quality.compared - quality.occluded;
    quality.inlier_ratio = visible > 0 ? static_cast<double>(quality.inliers) / visible : 0;
    quality.coverage = model_points.empty() ? 0 :
        static_cast<double>(quality.inliers) / model_points.size();
    if (quality.inliers > 0)
        quality.depth_rmse_m = std::sqrt(sum_squared_error / quality.inliers);
    return quality;
}

void savePreview(const std::string& path, const Frame& scene, const Camera& scene_camera,
                 const std::vector<cv::Point3f>& model_points,
                 const cv::Matx33d& rotation, const cv::Vec3d& translation,
                 double tolerance, const Quality& quality) {
    cv::Mat overlay = scene.rgb.clone();
    for (const auto& model_point : model_points) {
        const cv::Vec3d p = transform(rotation, translation, model_point);
        int u, v;
        if (!project(p, scene_camera, scene.depth.size(), u, v)) continue;
        const float z = scene.depth.at<float>(v, u);
        const bool agrees = z > 0 && std::abs(p[2] - z) <= tolerance;
        cv::circle(overlay, cv::Point(u, v), 1,
                   agrees ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 0, 255), -1);
    }
    cv::putText(overlay, "depth inliers " + std::to_string(quality.inliers) +
                " / " + std::to_string(quality.compared), cv::Point(15, 30),
                cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 255, 255), 2);
    if (!cv::imwrite(path, overlay)) throw std::runtime_error("Cannot write preview: " + path);
}

void ensureParent(const std::string& path) {
    const std::filesystem::path parent = std::filesystem::path(path).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent);
}

} // namespace

int main(int argc, char** argv) {
    try {
        Options opt(argc, argv);
        if (argc == 1 || opt.has("--help")) { usage(); return 0; }

        for (const auto& key : {"--fx", "--fy", "--cx", "--cy"})
            opt.required(key);

        const Camera model_camera = cameraFrom(opt, false);
        const Camera scene_camera = cameraFrom(opt, true);
        const double common_scale = opt.number("--depth-scale", 0.001);
        const double max_depth = opt.number("--max-depth", 5.0);
        const double depth_tolerance = opt.number("--depth-tolerance", 0.02);
        const double icp_distance = opt.number("--icp-distance", 0.05);
        const int cloud_step = opt.integer("--cloud-step", 3);
        if (depth_tolerance <= 0 || icp_distance <= 0 || cloud_step < 1)
            throw std::runtime_error("Depth tolerance, ICP distance and cloud step must be positive");

        const Frame model = loadFrame(opt.required("--model-rgb"),
                                      opt.required("--model-depth"), opt.get("--model-mask"),
                                      opt.number("--model-depth-scale", common_scale), max_depth);
        const Frame scene = loadFrame(opt.required("--scene-rgb"),
                                      opt.required("--scene-depth"), opt.get("--scene-mask"),
                                      opt.number("--scene-depth-scale", common_scale), max_depth);
        if (!opt.has("--model-mask"))
            std::cerr << "Warning: no model mask supplied; background may be matched as part of the object.\n";

        auto sift = cv::SIFT::create(4000);
        std::vector<cv::KeyPoint> model_keypoints, scene_keypoints;
        cv::Mat model_descriptors, scene_descriptors;
        sift->detectAndCompute(model.gray, model.mask, model_keypoints, model_descriptors);
        sift->detectAndCompute(scene.gray, scene.mask, scene_keypoints, scene_descriptors);
        if (model_descriptors.empty() || scene_descriptors.empty())
            throw std::runtime_error("No SIFT features found; textureless objects need a geometric matcher");

        cv::BFMatcher matcher(cv::NORM_L2);
        std::vector<std::vector<cv::DMatch>> forward, reverse;
        matcher.knnMatch(model_descriptors, scene_descriptors, forward, 2);
        matcher.knnMatch(scene_descriptors, model_descriptors, reverse, 2);
        std::vector<int> reverse_best(scene_keypoints.size(), -1);
        for (std::size_t i = 0; i < reverse.size(); ++i) {
            if (reverse[i].size() == 2 && reverse[i][0].distance < 0.8f * reverse[i][1].distance)
                reverse_best[i] = reverse[i][0].trainIdx;
        }

        std::vector<cv::Point3f> model_correspondences;
        std::vector<cv::Point2f> scene_correspondences;
        for (std::size_t i = 0; i < forward.size(); ++i) {
            if (forward[i].size() != 2 ||
                forward[i][0].distance >= 0.8f * forward[i][1].distance) continue;
            const int scene_index = forward[i][0].trainIdx;
            if (reverse_best[scene_index] != forward[i][0].queryIdx) continue;
            cv::Point3f model_point;
            if (!backproject(model, model_camera,
                             model_keypoints[forward[i][0].queryIdx].pt,
                             model_point, true)) continue;
            model_correspondences.push_back(model_point);
            scene_correspondences.push_back(scene_keypoints[scene_index].pt);
        }
        std::cout << "SIFT features: model=" << model_keypoints.size()
                  << " scene=" << scene_keypoints.size()
                  << " RGB-D correspondences=" << model_correspondences.size() << '\n';
        if (model_correspondences.size() < 6)
            throw std::runtime_error("Fewer than 6 usable correspondences; try an object mask or more texture");

        const cv::Mat scene_k = (cv::Mat_<double>(3, 3) <<
            scene_camera.fx, 0, scene_camera.cx,
            0, scene_camera.fy, scene_camera.cy,
            0, 0, 1);
        cv::Mat rvec, tvec, inlier_indices;
        const bool pnp_ok = cv::solvePnPRansac(model_correspondences,
                                                scene_correspondences, scene_k,
                                                cv::noArray(), rvec, tvec, false,
                                                2000, 3.0, 0.995, inlier_indices,
                                                cv::SOLVEPNP_EPNP);
        if (!pnp_ok || inlier_indices.total() < 6)
            throw std::runtime_error("RANSAC could not find a supported rigid pose");

        std::vector<cv::Point3f> inlier_model;
        std::vector<cv::Point2f> inlier_scene;
        for (int i = 0; i < static_cast<int>(inlier_indices.total()); ++i) {
            const int index = inlier_indices.at<int>(i);
            inlier_model.push_back(model_correspondences[index]);
            inlier_scene.push_back(scene_correspondences[index]);
        }
        cv::solvePnPRefineLM(inlier_model, inlier_scene, scene_k, cv::noArray(), rvec, tvec);
        cv::Mat rotation_mat;
        cv::Rodrigues(rvec, rotation_mat);
        cv::Matx33d rotation = matrix33(rotation_mat);
        cv::Vec3d translation(tvec.at<double>(0), tvec.at<double>(1), tvec.at<double>(2));

        const auto model_points = sampleModel(model, model_camera, cloud_step);
        if (model_points.size() < 50)
            throw std::runtime_error("Template contains fewer than 50 valid depth points");
        const auto normals = sceneNormals(scene, scene_camera, icp_distance);
        const Quality before = evaluate(model_points, scene, scene_camera,
                                        rotation, translation, depth_tolerance);
        const int icp_correspondences = refineProjectiveICP(model_points, scene,
            scene_camera, normals, icp_distance, rotation, translation);
        const Quality after = evaluate(model_points, scene, scene_camera,
                                       rotation, translation, depth_tolerance);
        // ICP can drift on a weakly constrained planar patch; retain the PnP pose then.
        if (after.inliers < before.inliers ||
            (after.inliers == before.inliers && after.depth_rmse_m > before.depth_rmse_m)) {
            cv::Rodrigues(rvec, rotation_mat);
            rotation = matrix33(rotation_mat);
            translation = cv::Vec3d(tvec.at<double>(0), tvec.at<double>(1), tvec.at<double>(2));
        }
        const Quality quality = evaluate(model_points, scene, scene_camera,
                                         rotation, translation, depth_tolerance);
        const cv::Matx44d pose = poseMatrix(rotation, translation);

        const std::string output = opt.get("--output", "pose.json");
        ensureParent(output);
        cv::FileStorage file(output, cv::FileStorage::WRITE | cv::FileStorage::FORMAT_JSON);
        if (!file.isOpened()) throw std::runtime_error("Cannot write result: " + output);
        file << "frame_convention" << "T_scene_camera_from_model_camera";
        file << "translation_unit" << "metre";
        file << "T_scene_from_model" << cv::Mat(pose);
        file << "sift_correspondences" << static_cast<int>(model_correspondences.size());
        file << "pnp_inliers" << static_cast<int>(inlier_indices.total());
        file << "icp_correspondences" << icp_correspondences;
        file << "depth_compared" << quality.compared;
        file << "depth_occluded" << quality.occluded;
        file << "depth_inliers" << quality.inliers;
        file << "depth_inlier_ratio" << quality.inlier_ratio;
        file << "model_coverage" << quality.coverage;
        file << "depth_rmse_m" << (std::isfinite(quality.depth_rmse_m) ? quality.depth_rmse_m : -1.0);
        file.release();

        if (opt.has("--preview")) {
            ensureParent(opt.get("--preview"));
            savePreview(opt.get("--preview"), scene, scene_camera, model_points,
                        rotation, translation, depth_tolerance, quality);
        }
        std::cout << std::fixed << std::setprecision(4)
                  << "PnP inliers: " << inlier_indices.total()
                  << "; depth inliers: " << quality.inliers
                  << "; visible inlier ratio: " << quality.inlier_ratio
                  << "; model coverage: " << quality.coverage
                  << "; depth RMSE (m): " << quality.depth_rmse_m << '\n'
                  << "Result: " << output << '\n';

        if (quality.inliers < 40 || quality.inlier_ratio < 0.3 || quality.coverage < 0.05) {
            std::cerr << "Pose has weak depth support. Inspect preview and masks.\n";
            return 3;
        }
        return 0;
    } catch (const cv::Exception& error) {
        std::cerr << "OpenCV error: " << error.what() << '\n';
        return 2;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        usage();
        return 2;
    }
}
