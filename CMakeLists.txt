cmake_minimum_required(VERSION 3.16)
project(rgbd_surface_match LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 本机的 OpenCV 预编译包没有写入系统包注册表；外部指定的 OpenCV_DIR 仍优先。
set(_opencv_local_hint "D:/opencv4.10.0/opencv/build")
if(NOT EXISTS "${_opencv_local_hint}/OpenCVConfig.cmake")
  set(_opencv_local_hint "")
endif()
find_package(OpenCV 4.4 CONFIG REQUIRED
  COMPONENTS core imgcodecs imgproc features2d calib3d
  HINTS ${_opencv_local_hint})

# Qt 测试界面使用 PCL 完成点云配准；当前配置要求同时安装 Qt 与 PCL。
find_package(Qt5 5.15 CONFIG REQUIRED COMPONENTS Widgets Concurrent
  HINTS "D:/Qt/5.15.2/msvc2019_64/lib/cmake")
find_package(PCL 1.12 CONFIG REQUIRED COMPONENTS common io filters features registration
  HINTS "D:/Program Files/PCL 1.12.1/cmake")

add_executable(rgbd_surface_match src/main.cpp)
target_link_libraries(rgbd_surface_match PRIVATE ${OpenCV_LIBS})
target_include_directories(rgbd_surface_match PRIVATE ${OpenCV_INCLUDE_DIRS})

add_executable(rgbd_synthetic_fixture tests/synthetic_fixture.cpp)
target_link_libraries(rgbd_synthetic_fixture PRIVATE ${OpenCV_LIBS})
target_include_directories(rgbd_synthetic_fixture PRIVATE ${OpenCV_INCLUDE_DIRS})

option(SURFACE_MATCH_CUDA "构建 CUDA 最近邻搜索后端" ON)
if(SURFACE_MATCH_CUDA)
  include(CheckLanguage)
  check_language(CUDA)
endif()
add_executable(rgbd_match_gui src/qt_match.cpp src/ppf_match.cpp src/coarse_match.cpp)
target_compile_definitions(rgbd_match_gui PRIVATE SURFACE_EXTRA_METHODS)
if(SURFACE_MATCH_CUDA AND CMAKE_CUDA_COMPILER)
  enable_language(CUDA)
  add_library(surface_match_cuda STATIC src/gpu_nearest.cu)
  set_target_properties(surface_match_cuda PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
  # 禁用乘加融合，尽量保持与 CPU 距离计算的舍入方式一致。
  target_compile_options(surface_match_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
  if(MSVC)
    target_compile_options(surface_match_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>)
  endif()
  target_link_libraries(rgbd_match_gui PRIVATE surface_match_cuda)
else()
  target_sources(rgbd_match_gui PRIVATE src/gpu_nearest_stub.cpp)
endif()
target_include_directories(rgbd_match_gui PRIVATE ${OpenCV_INCLUDE_DIRS} ${PCL_INCLUDE_DIRS})
target_link_directories(rgbd_match_gui PRIVATE ${PCL_LIBRARY_DIRS})
target_compile_definitions(rgbd_match_gui PRIVATE ${PCL_DEFINITIONS})
target_link_libraries(rgbd_match_gui PRIVATE ${OpenCV_LIBS} ${PCL_LIBRARIES}
  Qt5::Widgets Qt5::Concurrent)

if(MSVC)
  target_compile_options(rgbd_surface_match PRIVATE /W4 /EHsc)
  target_compile_options(rgbd_synthetic_fixture PRIVATE /W4 /EHsc)
  target_compile_options(rgbd_match_gui PRIVATE /W4 /EHsc /utf-8)
else()
  target_compile_options(rgbd_surface_match PRIVATE -Wall -Wextra -Wpedantic)
  target_compile_options(rgbd_synthetic_fixture PRIVATE -Wall -Wextra -Wpedantic)
  target_compile_options(rgbd_match_gui PRIVATE -Wall -Wextra -Wpedantic)
endif()


# C# 使用独立的原生库，默认走 CPU，不依赖界面或 CUDA 运行时。
if(WIN32)
  add_library(SurfaceMatchNative SHARED src/ppf_match.cpp src/gpu_nearest_stub.cpp src/surface_api.cpp src/coarse_match.cpp)
  target_include_directories(SurfaceMatchNative PRIVATE ${OpenCV_INCLUDE_DIRS} ${PCL_INCLUDE_DIRS})
  target_link_directories(SurfaceMatchNative PRIVATE ${PCL_LIBRARY_DIRS})
  target_compile_definitions(SurfaceMatchNative PRIVATE SURFACE_EXTRA_METHODS ${PCL_DEFINITIONS})
  target_link_libraries(SurfaceMatchNative PRIVATE opencv_core opencv_imgproc ${PCL_LIBRARIES})
  set(_surface_cv_targets opencv_core opencv_imgproc)
  if(TARGET opencv_world)
    set(_surface_cv_targets opencv_world)
  endif()
  foreach(cv_target IN LISTS _surface_cv_targets)
    add_custom_command(TARGET SurfaceMatchNative POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different
      "$<TARGET_FILE:${cv_target}>" "$<TARGET_FILE_DIR:SurfaceMatchNative>" VERBATIM)
  endforeach()
  if(MSVC)
    target_compile_options(SurfaceMatchNative PRIVATE /EHsc /utf-8 /bigobj)
  endif()
endif()

# 显式构建此目标可对照原标量公式检查投票结果，无需点云数据。
add_executable(ppf_votes_test EXCLUDE_FROM_ALL tests/ppf_votes_test.cpp)
if(MSVC)
  target_compile_options(ppf_votes_test PRIVATE /utf-8)
endif()
