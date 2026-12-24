#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "Usage: rgbd_synthetic_fixture OUTPUT_DIRECTORY\n";
        return 2;
    }
    const std::filesystem::path output(argv[1]);
    std::filesystem::create_directories(output);
    const cv::Size size(640, 480);
    cv::Mat model_rgb(size, CV_8UC3, cv::Scalar(0, 0, 0));
    cv::Mat model_depth(size, CV_16UC1, cv::Scalar(0));
    cv::Mat model_mask(size, CV_8UC1, cv::Scalar(0));
    cv::RNG rng(20261003);
    struct Patch { cv::Rect rect; unsigned short z_mm; int dx, dy; };
    const std::vector<Patch> patches = {
        {{70, 70, 170, 145}, 1000, 30, 15},
        {{285, 80, 180, 150}, 1250, 24, 12},
        {{145, 275, 265, 125}, 1500, 20, 10},
    };
    for (const auto& patch : patches) {
        for (int y = patch.rect.y; y < patch.rect.y + patch.rect.height; ++y) {
            for (int x = patch.rect.x; x < patch.rect.x + patch.rect.width; ++x) {
                const uchar value = static_cast<uchar>(rng.uniform(25, 230));
                model_rgb.at<cv::Vec3b>(y, x) = cv::Vec3b(value, value, value);
                model_depth.at<unsigned short>(y, x) = patch.z_mm;
                model_mask.at<uchar>(y, x) = 255;
            }
        }
    }
    cv::GaussianBlur(model_rgb, model_rgb, cv::Size(3, 3), 0.7);
    cv::Mat scene_rgb(size, CV_8UC3, cv::Scalar(0, 0, 0));
    cv::Mat scene_depth(size, CV_16UC1, cv::Scalar(0));
    cv::Mat scene_mask(size, CV_8UC1, cv::Scalar(0));
    for (const auto& patch : patches) {
        for (int y = patch.rect.y; y < patch.rect.y + patch.rect.height; ++y) {
            for (int x = patch.rect.x; x < patch.rect.x + patch.rect.width; ++x) {
                const int sx = x + patch.dx, sy = y + patch.dy;
                scene_rgb.at<cv::Vec3b>(sy, sx) = model_rgb.at<cv::Vec3b>(y, x);
                scene_depth.at<unsigned short>(sy, sx) = patch.z_mm;
                scene_mask.at<uchar>(sy, sx) = 255;
            }
        }
    }
    const std::vector<std::pair<std::string, cv::Mat>> images = {
        {"model_rgb.png", model_rgb}, {"model_depth.png", model_depth},
        {"model_mask.png", model_mask}, {"scene_rgb.png", scene_rgb},
        {"scene_depth.png", scene_depth}, {"scene_mask.png", scene_mask}
    };
    for (const auto& [name, image] : images) {
        if (!cv::imwrite((output / name).string(), image))
            throw std::runtime_error("Could not write " + name);
    }
    std::cout << "Expected T_scene_from_model translation: [0.05, 0.025, 0] metres\n";
    return 0;
}
