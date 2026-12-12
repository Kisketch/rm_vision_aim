cmake_minimum_required(VERSION 3.16)
project(rm_vision_aim LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if (NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release)
endif()

option(AUTOAIM_WITH_MVS "Build Hikrobot MVS live-camera support (needs the SDK)" ON)
option(AUTOAIM_BUILD_TESTS "Build unit tests and register ctest targets" ON)
option(AUTOAIM_NATIVE_ARCH "Optimise for the build machine's CPU (-march=native); turn OFF when the binary runs on another CPU" ON)
option(AUTOAIM_DISABLE_SIMD "Use the scalar fallbacks even where SIMD is available (to check them on x86)" OFF)

find_package(OpenCV 4 REQUIRED COMPONENTS core imgproc calib3d imgcodecs highgui videoio)
find_package(Threads REQUIRED)

# The MVS SDK is only needed for the live camera. Without it every offline mode
# (video regression, image, benchmark, self-test) still builds and runs.
set(MVS_ROOT "/opt/MVS" CACHE PATH "Hikrobot MVS SDK root")
set(AUTOAIM_HAS_MVS OFF)
if (AUTOAIM_WITH_MVS)
    find_path(MVS_INCLUDE_DIR MvCameraControl.h HINTS ${MVS_ROOT}/include)
    find_library(MVS_LIBRARY MvCameraControl HINTS ${MVS_ROOT}/lib/64 ${MVS_ROOT}/lib)
    if (MVS_INCLUDE_DIR AND MVS_LIBRARY)
        set(AUTOAIM_HAS_MVS ON)
        get_filename_component(MVS_LIBRARY_DIR ${MVS_LIBRARY} DIRECTORY)
    else()
        message(WARNING "Hikrobot MVS SDK not found under ${MVS_ROOT}: building without live "
                        "camera support (set -DMVS_ROOT=<sdk> to enable it)")
    endif()
endif()
message(STATUS "rm_vision_aim: live MVS camera support = ${AUTOAIM_HAS_MVS}")

set(AUTOAIM_CORE_SOURCES
    src/area_resize.cpp
    src/config.cpp
    src/detector.cpp
    src/pose.cpp
    src/tracker.cpp
    src/pipeline.cpp
    src/realtime.cpp
)
if (AUTOAIM_HAS_MVS)
    list(APPEND AUTOAIM_CORE_SOURCES src/mvs_camera.cpp)
else()
    list(APPEND AUTOAIM_CORE_SOURCES src/mvs_camera_stub.cpp)
endif()

set(AUTOAIM_WARNINGS -Wall -Wextra)
if (AUTOAIM_NATIVE_ARCH)
    set(AUTOAIM_OPT $<$<CONFIG:Release>:-O3;-march=native>)
else()
    set(AUTOAIM_OPT $<$<CONFIG:Release>:-O3>)
endif()

add_library(autoaim_core STATIC ${AUTOAIM_CORE_SOURCES})
target_include_directories(autoaim_core PUBLIC include ${OpenCV_INCLUDE_DIRS})
target_link_libraries(autoaim_core PUBLIC opencv_core opencv_imgproc opencv_calib3d)
if (AUTOAIM_HAS_MVS)
    target_include_directories(autoaim_core PRIVATE ${MVS_INCLUDE_DIR})
    target_link_libraries(autoaim_core PRIVATE ${MVS_LIBRARY})
endif()
target_compile_definitions(autoaim_core PUBLIC AUTOAIM_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
if (AUTOAIM_DISABLE_SIMD)
    target_compile_definitions(autoaim_core PRIVATE AUTOAIM_NO_SIMD)
endif()
target_compile_options(autoaim_core PRIVATE ${AUTOAIM_WARNINGS} ${AUTOAIM_OPT})
# Bit-exact with OpenCV only if multiply and add are rounded separately (no FMA contraction).
set_source_files_properties(src/area_resize.cpp PROPERTIES COMPILE_OPTIONS -ffp-contract=off)

function(autoaim_executable name)
    target_link_libraries(${name} PRIVATE autoaim_core Threads::Threads)
    target_compile_options(${name} PRIVATE ${AUTOAIM_WARNINGS} ${AUTOAIM_OPT})
    target_link_options(${name} PRIVATE -Wl,--as-needed)
    if (AUTOAIM_HAS_MVS)
        set_target_properties(${name} PROPERTIES
            BUILD_RPATH "${MVS_LIBRARY_DIR}"
            INSTALL_RPATH "${MVS_LIBRARY_DIR}")
    endif()
endfunction()

# Raw camera recording (Motion-JPEG AVI + capture stamps) and frame-rate emulation for replays.
# Kept out of autoaim_core so plate_headless does not load the image codecs.
add_library(autoaim_recording STATIC src/recording.cpp)
target_include_directories(autoaim_recording PUBLIC include ${OpenCV_INCLUDE_DIRS})
target_link_libraries(autoaim_recording PUBLIC opencv_core opencv_imgcodecs Threads::Threads)
target_compile_options(autoaim_recording PRIVATE ${AUTOAIM_WARNINGS} ${AUTOAIM_OPT})

add_executable(plate_test src/main.cpp src/dashboard.cpp)
autoaim_executable(plate_test)
target_link_libraries(plate_test PRIVATE autoaim_recording opencv_imgcodecs opencv_videoio opencv_highgui)

add_executable(plate_headless src/headless_main.cpp)
autoaim_executable(plate_headless)

# Offline helper: contact sheet of chosen video frames (attributing missed detections).
add_executable(frame_sheet tools/video/frame_sheet.cpp)
target_link_libraries(frame_sheet PRIVATE opencv_core opencv_imgproc opencv_imgcodecs opencv_videoio)

# Live-camera timestamp probe: re-measures camera.transfer_latency_us (docs/TESTING.md, 5.4).
if (AUTOAIM_HAS_MVS)
    add_executable(camera_ts_probe tools/camera/camera_ts_probe.cpp)
    autoaim_executable(camera_ts_probe)
    target_include_directories(camera_ts_probe PRIVATE ${MVS_INCLUDE_DIR})
    target_link_libraries(camera_ts_probe PRIVATE ${MVS_LIBRARY})
endif()

if (AUTOAIM_BUILD_TESTS)
    enable_testing()
    add_executable(autoaim_tests tests/autoaim_tests.cpp)
    autoaim_executable(autoaim_tests)
    target_link_libraries(autoaim_tests PRIVATE autoaim_recording opencv_imgcodecs opencv_videoio)

    add_test(NAME unit COMMAND autoaim_tests)
    # Device-clock -> steady_clock mapping used by the camera stamps (simulated camera, no SDK).
    add_executable(device_clock_tests tests/device_clock_tests.cpp)
    autoaim_executable(device_clock_tests)
    add_test(NAME device_clock COMMAND device_clock_tests)
    add_test(NAME headless_self_test
             COMMAND plate_headless --config ${CMAKE_CURRENT_SOURCE_DIR}/config/blue_plate4.yaml --self-test)
    # Full recorded-video regression against scripts/regression_golden.csv. Needs the videos
    # (scripts/download_dataset.sh --videos, or VIDEO_DIR=...); skipped when they are absent.
    add_test(NAME video_regression
             COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_video_regression.sh $<TARGET_FILE:plate_test>)
    set_tests_properties(video_regression PROPERTIES LABELS video SKIP_RETURN_CODE 77 TIMEOUT 3600)
endif()
