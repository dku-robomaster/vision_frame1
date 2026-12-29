// trt_module.cpp —— 旧版参考检测器实现：TensorRT 10 推理 + YOLO26-pose 解码
// 主循环默认检测器已改为 owl_detector.cpp（OWL-ViT 提案 + OpenCV 装甲板精修），
// 默认工厂 make_default_detector() 也移到那里；本文件保留 TrtModule 供对照/显式回退。
#include "trt_module.h"

#include <NvInfer.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <numeric>

namespace rm {
namespace {

class Logger : public nvinfer1::ILogger {
 public:
  void log(Severity sev, const char* msg) noexcept override {
    if (sev == Severity::kERROR || sev == Severity::kWARNING) {
      std::cerr << "[TRT] " << msg << std::endl;
    }
  }
};
Logger g_logger;

inline float now_ms() {
  using namespace std::chrono;
  return duration<float, std::milli>(steady_clock::now().time_since_epoch()).count();
}

float iou(const float* a, const float* b) {
  const float x1 = std::max(a[0], b[0]), y1 = std::max(a[1], b[1]);
  const float x2 = std::min(a[2], b[2]), y2 = std::min(a[3], b[3]);
  const float w = std::max(0.f, x2 - x1), h = std::max(0.f, y2 - y1);
  const float inter = w * h;
  const float ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
  return ua > 0.f ? inter / ua : 0.f;
}

}  // namespace

TrtModule::~TrtModule() {
  if (stream_) cudaStreamDestroy(static_cast<cudaStream_t>(stream_));
  if (dev_in_) cudaFree(dev_in_);
  if (dev_out_) cudaFree(dev_out_);
  if (host_in_) cudaFreeHost(host_in_);
  if (host_out_) cudaFreeHost(host_out_);
  // TensorRT 10 取消了 destroy()，对象一律用 delete
  delete static_cast<nvinfer1::IExecutionContext*>(context_);
  delete static_cast<nvinfer1::ICudaEngine*>(engine_);
  delete static_cast<nvinfer1::IRuntime*>(runtime_);
}

bool TrtModule::load(const std::string& engine_path) {
  std::FILE* f = std::fopen(engine_path.c_str(), "rb");
  if (!f) {
    std::cerr << "[error] 打不开 engine：" << engine_path << std::endl;
    return false;
  }
  std::fseek(f, 0, SEEK_END);
  const long size = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  std::vector<char> blob(static_cast<size_t>(size));
  const size_t rd = std::fread(blob.data(), 1, blob.size(), f);
  std::fclose(f);
  if (rd != blob.size()) {
    std::cerr << "[error] engine 读取不完整" << std::endl;
    return false;
  }

  auto* runtime = nvinfer1::createInferRuntime(g_logger);
  runtime_ = runtime;
  auto* engine = runtime->deserializeCudaEngine(blob.data(), blob.size());
  engine_ = engine;
  if (!engine) {
    std::cerr << "[error] deserializeCudaEngine 失败（engine 与 TensorRT 版本/芯片是否匹配？）"
              << std::endl;
    return false;
  }
  context_ = engine->createExecutionContext();
  if (!context_) {
    std::cerr << "[error] createExecutionContext 失败" << std::endl;
    return false;
  }
  cudaStreamCreate(reinterpret_cast<cudaStream_t*>(&stream_));

  // 查 I/O 张量：TRT10 用 getIOTensorName(i)
  const int n_io = engine->getNbIOTensors();
  for (int i = 0; i < n_io; ++i) {
    const char* name = engine->getIOTensorName(i);
    const auto mode = engine->getTensorIOMode(name);
    const auto dims = engine->getTensorShape(name);
    std::cout << "  [" << (mode == nvinfer1::TensorIOMode::kINPUT ? "in " : "out")
              << "] " << name << "  dims=[";
    for (int d = 0; d < dims.nbDims; ++d) std::cout << (d ? "," : "") << dims.d[d];
    std::cout << "]" << std::endl;
    if (mode == nvinfer1::TensorIOMode::kINPUT) {
      input_name_ = name;
    } else {
      output_name_ = name;
      out_channels_ = dims.nbDims >= 2 ? dims.d[1] : 30;
      out_anchors_ = dims.nbDims >= 3 ? dims.d[2] : 8400;
      out_elems_ = out_channels_ * out_anchors_;
    }
  }
  if (input_name_.empty() || output_name_.empty()) {
    std::cerr << "[error] 没找到输入/输出张量" << std::endl;
    return false;
  }

  const size_t in_bytes = static_cast<size_t>(3) * 640 * 640 * sizeof(float);
  const size_t out_bytes = static_cast<size_t>(out_elems_) * sizeof(float);
  cudaMalloc(reinterpret_cast<void**>(&dev_in_), in_bytes);
  cudaMalloc(reinterpret_cast<void**>(&dev_out_), out_bytes);
  cudaHostAlloc(reinterpret_cast<void**>(&host_in_), in_bytes, cudaHostAllocDefault);
  cudaHostAlloc(reinterpret_cast<void**>(&host_out_), out_bytes, cudaHostAllocDefault);

  std::cout << "  engine 就绪：输入 " << input_name_ << "，输出 " << output_name_
            << " [" << out_channels_ << "," << out_anchors_ << "]" << std::endl;
  return true;
}

bool TrtModule::preprocess(const unsigned char* bgr, int w, int h, int step,
                           float* dst, LetterboxInfo* lb) {
  const int in_w = 640, in_h = 640;
  const float scale = std::min(static_cast<float>(in_w) / w, static_cast<float>(in_h) / h);
  const int nw = static_cast<int>(std::lround(w * scale));
  const int nh = static_cast<int>(std::lround(h * scale));
  const int pad_x = (in_w - nw) / 2;
  const int pad_y = (in_h - nh) / 2;
  lb->scale = scale;
  lb->pad_x = pad_x;
  lb->pad_y = pad_y;

  // 先填成 114（ultralytics 的灰边），再把缩放后的图贴到中间
  const int plane = in_w * in_h;
  std::fill(dst, dst + 3 * plane, 114.f / 255.f);
  for (int y = 0; y < nh; ++y) {
    const int sy = std::min(h - 1, static_cast<int>(y / scale));
    const unsigned char* row = bgr + static_cast<size_t>(sy) * step;
    for (int x = 0; x < nw; ++x) {
      const int sx = std::min(w - 1, static_cast<int>(x / scale));
      const unsigned char* px = row + sx * 3;          // BGR
      const int idx = (pad_y + y) * in_w + (pad_x + x);
      dst[0 * plane + idx] = px[2] / 255.f;            // R
      dst[1 * plane + idx] = px[1] / 255.f;            // G
      dst[2 * plane + idx] = px[0] / 255.f;            // B
    }
  }
  return true;
}

std::vector<Detection> TrtModule::postprocess(const float* out, int num_anchors,
                                              const LetterboxInfo& lb, int img_w, int img_h,
                                              const DetectOptions& opt) {
  const int nc = opt.num_classes;
  const int kpt_dim = 4 * 3;                   // 4 个点 × (x,y,conf)
  const int row_box = 0, row_cls = 4, row_kpt = 4 + nc;

  struct Cand {
    float box[4];
    float conf;
    int cls;
    float kp[12];
  };
  std::vector<Cand> cands;
  cands.reserve(64);

  for (int a = 0; a < num_anchors; ++a) {
    // 取最大类别分数
    int best = -1;
    float best_s = 0.f;
    for (int c = 0; c < nc; ++c) {
      const float s = out[(row_cls + c) * num_anchors + a];
      if (s > best_s) { best_s = s; best = c; }
    }
    if (best < 0 || best_s < opt.conf_thres) continue;

    const float cx = out[(row_box + 0) * num_anchors + a];
    const float cy = out[(row_box + 1) * num_anchors + a];
    const float bw = out[(row_box + 2) * num_anchors + a];
    const float bh = out[(row_box + 3) * num_anchors + a];

    Cand cd{};
    cd.box[0] = cx - bw * 0.5f;
    cd.box[1] = cy - bh * 0.5f;
    cd.box[2] = cx + bw * 0.5f;
    cd.box[3] = cy + bh * 0.5f;
    cd.conf = best_s;
    cd.cls = best;
    for (int k = 0; k < kpt_dim; ++k) cd.kp[k] = out[(row_kpt + k) * num_anchors + a];
    cands.push_back(cd);
  }
  if (cands.empty()) return {};

  std::sort(cands.begin(), cands.end(),
            [](const Cand& x, const Cand& y) { return x.conf > y.conf; });

  // 类别感知 NMS（与 ultralytics 默认一致）
  std::vector<Cand> keep;
  std::vector<char> dead(cands.size(), 0);
  for (size_t i = 0; i < cands.size(); ++i) {
    if (dead[i]) continue;
    keep.push_back(cands[i]);
    for (size_t j = i + 1; j < cands.size(); ++j) {
      if (dead[j] || cands[j].cls != cands[i].cls) continue;
      if (iou(cands[i].box, cands[j].box) > opt.iou_thres) dead[j] = 1;
    }
  }

  // 还原到原图坐标
  std::vector<Detection> dets;
  dets.reserve(keep.size());
  for (const auto& c : keep) {
    Detection d;
    d.class_id = c.cls;
    d.conf = c.conf;
    auto unpad = [&](float v, int pad, int lim) {
      return std::min(static_cast<float>(lim - 1), std::max(0.f, (v - pad) / lb.scale));
    };
    d.bbox[0] = unpad(c.box[0], lb.pad_x, img_w);
    d.bbox[2] = unpad(c.box[2], lb.pad_x, img_w);
    d.bbox[1] = unpad(c.box[1], lb.pad_y, img_h);
    d.bbox[3] = unpad(c.box[3], lb.pad_y, img_h);
    for (int k = 0; k < 4; ++k) {
      d.pts[k].x = unpad(c.kp[k * 3 + 0], lb.pad_x, img_w);
      d.pts[k].y = unpad(c.kp[k * 3 + 1], lb.pad_y, img_h);
    }
    dets.push_back(d);
  }
  return dets;
}

std::vector<Detection> TrtModule::detect(const unsigned char* bgr, int width, int height,
                                        int step, const DetectOptions& opt,
                                        DetectTiming* timing) {
  if (!ok()) return {};
  const float t0 = now_ms();
  LetterboxInfo lb;
  preprocess(bgr, width, height, step, host_in_, &lb);
  const float t1 = now_ms();

  const size_t in_bytes = static_cast<size_t>(3) * 640 * 640 * sizeof(float);
  const size_t out_bytes = static_cast<size_t>(out_elems_) * sizeof(float);
  auto* ctx = static_cast<nvinfer1::IExecutionContext*>(context_);
  auto* stream = static_cast<cudaStream_t>(stream_);

  cudaMemcpyAsync(dev_in_, host_in_, in_bytes, cudaMemcpyHostToDevice, stream);
  ctx->setTensorAddress(input_name_.c_str(), dev_in_);
  ctx->setTensorAddress(output_name_.c_str(), dev_out_);
  ctx->enqueueV3(stream);
  cudaMemcpyAsync(host_out_, dev_out_, out_bytes, cudaMemcpyDeviceToHost, stream);
  cudaStreamSynchronize(stream);
  const float t2 = now_ms();

  auto dets = postprocess(host_out_, out_anchors_, lb, width, height, opt);
  const float t3 = now_ms();

  if (timing) {
    timing->pre_ms = t1 - t0;
    timing->infer_ms = t2 - t1;
    timing->post_ms = t3 - t2;
  }
  return dets;
}

}  // namespace rm
