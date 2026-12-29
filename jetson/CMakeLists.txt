cmake_minimum_required(VERSION 3.20)
# 注意：**不要**把 CUDA 声明成 CMake 语言。
# 这块 Jetson 上只装了 CUDA 运行时 + 头文件，没有 nvcc（nvcc --version 是空的），
# 声明 LANGUAGES CUDA 会在 project() 就配置失败。
# 我们也不需要写 .cu：kernel 全在 TensorRT 的 engine 里，C++ 侧只用 cudart 的拷贝 API。
project(rm_infer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O3")

# JetPack 上 CUDA 在 /usr/local/cuda，TensorRT 头文件在 multiarch 目录里
set(CUDA_HOME /usr/local/cuda)
set(TRT_INC /usr/include/aarch64-linux-gnu)
find_package(OpenCV REQUIRED)
find_package(Threads REQUIRED)      # UMT 的消息总线用 std::thread + condition_variable

# ---------------------------------------------------------------------------
# 海康 MVS SDK：头文件和库可能**不在同一棵树里**（这块板实测就是分开的）：
#   头文件：/opt/MVS/include                    （deb 解出来的包体）
#   运行库：$HOME/Hikrobot/MVS/lib/aarch64      （实际安装的树，含 .cti 插件）
# ---------------------------------------------------------------------------
set(MVS_INCLUDE_DIR "" CACHE PATH "MVS 头文件目录（含 MvCameraControl.h）")
set(MVS_LIB_DIR "" CACHE PATH "MVS 库目录（含 libMvCameraControl.so）")

if(NOT MVS_INCLUDE_DIR)
  foreach(cand /opt/MVS/include "$ENV{HOME}/Hikrobot/MVS/include")
    if(EXISTS "${cand}/MvCameraControl.h")
      set(MVS_INCLUDE_DIR "${cand}")
      break()
    endif()
  endforeach()
endif()

if(NOT MVS_LIB_DIR)
  foreach(cand /opt/MVS/lib/aarch64 "$ENV{HOME}/Hikrobot/MVS/lib/aarch64" /opt/MVS/lib)
    if(EXISTS "${cand}/libMvCameraControl.so")
      set(MVS_LIB_DIR "${cand}")
      break()
    endif()
  endforeach()
endif()

# 默认检测器：OWL-ViT TensorRT 提案 + OpenCV 装甲板精修（owl_detector.cpp）。
# 旧的 YOLO26-pose TensorRT 实现 trt_module.cpp 保留供显式对照（rm_infer 默认也走工厂）。
set(SRC_DETECTION src/algorithms/detection/owl_detector.cpp
                  src/algorithms/detection/trt_module.cpp)
set(SRC_PNP src/algorithms/pnp/aimer.cpp)
set(SRC_PREDICTION src/algorithms/prediction/predictor.cpp)
set(SRC_BALLISTICS src/algorithms/ballistics/ballistics.cpp
                   src/algorithms/ballistics/angle_solver.cpp)
set(SRC_CONTROL src/algorithms/control/mpc.cpp)
set(SRC_ASSIST src/algorithms/assist/assist.cpp)
set(SRC_CAPTURE src/capture/camera.cpp src/capture/file_camera.cpp)
set(SRC_COMM src/comm/transport.cpp src/comm/messages.cpp)
set(SRC_SYSTEM src/system/config.cpp src/system/runtime.cpp)
set(COMMON_SOURCES ${SRC_DETECTION} ${SRC_CAPTURE} ${SRC_SYSTEM})

set(TARGETS rm_infer rm_pipeline rm_owl_detector_test rm_predictor_test rm_selector_test rm_ballistics_test rm_mpc_test rm_assist_test rm_transport_test rm_config_check rm_armor_filter_test)

if(MVS_INCLUDE_DIR AND MVS_LIB_DIR)
  message(STATUS "找到 MVS SDK：include=${MVS_INCLUDE_DIR}  lib=${MVS_LIB_DIR} → 打开相机支持")
  list(APPEND COMMON_SOURCES src/capture/mvs_camera.cpp)
  add_compile_definitions(RM_HAS_MVS)
else()
  message(WARNING "没找到 MVS SDK（include=${MVS_INCLUDE_DIR} lib=${MVS_LIB_DIR}）→ "
                  "只能跑 --source 离线输入；要用相机请装 MVS Linux aarch64 版")
endif()

# rm_infer    : 单线程最小工具（读图/相机 → 推理 → 打印）
# rm_pipeline : UMT 多线程管线（sensors / detection / predict / io / overlay）
# rm_predictor_test : P5 验收——离线合成目标序列下 EKF 收敛性
add_executable(rm_infer src/app/main.cpp ${COMMON_SOURCES})
add_executable(rm_pipeline src/app/pipeline_main.cpp
                          ${SRC_PNP} ${SRC_PREDICTION} ${SRC_BALLISTICS}
                          ${SRC_CONTROL} ${SRC_ASSIST} ${SRC_COMM}
                          ${COMMON_SOURCES})
# OWL+OpenCV 检测器单图 / 帧率验证（默认工厂加载 OWL engine + 文本 embedding）
add_executable(rm_owl_detector_test src/tests/owl_detector_test.cpp ${COMMON_SOURCES})
add_executable(rm_predictor_test src/tests/predictor_test.cpp ${SRC_PREDICTION})
add_executable(rm_selector_test src/tests/selector_test.cpp ${SRC_PNP} ${SRC_PREDICTION}
                               src/system/config.cpp)
# P6 验收：弹道逆解 + 延迟补偿
add_executable(rm_ballistics_test src/tests/ballistics_test.cpp ${SRC_BALLISTICS}
                                 src/system/config.cpp)
# P7 验收：MPC 输出平滑性
add_executable(rm_mpc_test src/tests/mpc_test.cpp ${SRC_CONTROL} src/system/config.cpp)
# P8 验收：辅助瞄准标记
add_executable(rm_assist_test src/tests/assist_test.cpp ${SRC_ASSIST}
                             src/algorithms/ballistics/ballistics.cpp)
# P9 验收：配置解析 + 传输层（CRC、组帧拆帧、重同步）
add_executable(rm_transport_test src/tests/transport_test.cpp ${SRC_COMM} src/system/config.cpp)
# 配置体检：缺键 / 多余键 / 逐键对账（不依赖 OpenCV、TensorRT，板子上也能单跑）
add_executable(rm_config_check src/tools/config_check.cpp src/system/config.cpp)
# 尺寸过滤器自测（**不依赖 OpenCV/TensorRT** → PC 上也能编能跑：
#   g++ -std=c++17 -O2 -I jetson/include jetson/src/tests/armor_filter_test.cpp -o pc/out/bin/armor_filter_test）
add_executable(rm_armor_filter_test src/tests/armor_filter_test.cpp)

foreach(tgt ${TARGETS})
  target_include_directories(${tgt} PRIVATE include ${CUDA_HOME}/include ${TRT_INC})
  target_link_directories(${tgt} PRIVATE ${CUDA_HOME}/lib64 /usr/lib/aarch64-linux-gnu)
  target_link_libraries(${tgt} PRIVATE nvinfer cudart ${OpenCV_LIBS} Threads::Threads)
  # UMT 头文件默认带 Python 绑定（要 pybind11），这里不需要 → 关掉
  target_compile_definitions(${tgt} PRIVATE UMT_USE_PYTHON_DISABLED)
  if(MVS_INCLUDE_DIR AND MVS_LIB_DIR)
    target_include_directories(${tgt} PRIVATE ${MVS_INCLUDE_DIR})
    target_link_directories(${tgt} PRIVATE ${MVS_LIB_DIR})
    target_link_libraries(${tgt} PRIVATE MvCameraControl)
    target_link_options(${tgt} PRIVATE "-Wl,-rpath,${MVS_LIB_DIR}")
  endif()
endforeach()
