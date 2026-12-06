cmake_minimum_required(VERSION 3.16)
project(rm_vision_aim LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if (NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenCV 4 REQUIRED COMPONENTS core imgproc calib3d imgcodecs highgui videoio)
find_package(Threads REQUIRED)

set(MVS_ROOT "/opt/MVS" CACHE PATH "Hikvision MVS SDK root")
find_path(MVS_INCLUDE_DIR MvCameraControl.h HINTS ${MVS_ROOT}/include REQUIRED)
find_library(MVS_LIBRARY MvCameraControl HINTS ${MVS_ROOT}/lib/64 ${MVS_ROOT}/lib REQUIRED)

add_library(autoaim_core STATIC
    src/config.cpp
    src/detector.cpp
    src/pose.cpp
    src/tracker.cpp
    src/mvs_camera.cpp
)
target_include_directories(autoaim_core PUBLIC include ${OpenCV_INCLUDE_DIRS} PRIVATE ${MVS_INCLUDE_DIR})
target_link_libraries(autoaim_core PUBLIC opencv_core opencv_imgproc opencv_calib3d PRIVATE ${MVS_LIBRARY})
target_compile_definitions(autoaim_core PUBLIC AUTOAIM_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(autoaim_core PRIVATE -Wall -Wextra $<$<CONFIG:Release>:-O3;-march=native>)

add_executable(plate_test src/main.cpp src/dashboard.cpp)
target_link_libraries(plate_test PRIVATE autoaim_core opencv_imgcodecs opencv_videoio opencv_highgui Threads::Threads)
target_compile_options(plate_test PRIVATE -Wall -Wextra $<$<CONFIG:Release>:-O3;-march=native>)
target_link_options(plate_test PRIVATE -Wl,--as-needed)
set_target_properties(plate_test PROPERTIES
    BUILD_RPATH "/opt/MVS/lib/64"
    INSTALL_RPATH "/opt/MVS/lib/64"
)

add_executable(plate_headless src/headless_main.cpp)
target_link_libraries(plate_headless PRIVATE autoaim_core Threads::Threads)
target_compile_options(plate_headless PRIVATE -Wall -Wextra $<$<CONFIG:Release>:-O3;-march=native>)
target_link_options(plate_headless PRIVATE -Wl,--as-needed)
set_target_properties(plate_headless PROPERTIES
    BUILD_RPATH "/opt/MVS/lib/64"
    INSTALL_RPATH "/opt/MVS/lib/64"
)
