// owl_detector.cpp —— OWL-ViT TensorRT 提案 + OpenCV 框内精修（主循环默认检测器）
//
// Python 参考实现在 owl/（Jetson ~/owlvit/）：owl_rt.py（预处理/TRT/解码）、
// target_refiner.py（框内精修路径）、owl_targets.py（proposal 过滤/NMS）。
// 本文件逐项移植这些逻辑，输出 rm::Detection（pts TL→BL→BR→TR）：
//   · armor      ：OWL-ViT 提案 + 框内灯条配对 / B−R 颜色分类 → 6=BS（蓝）/ 13=RS（红），未知丢弃；
//   · dot_matrix ：颜色候选 → 4×ROI → OWL 评分框选 → refine_led_square_in_box 亮环外沿精修
//                  （严格轮廓路径为凸包边线 TLS 亚像素拟合 + 小目标凸包顶点拟合后备，断环兜底保留；
//                  不调用 outer_quad_fit 外扩到灰壳）；按实测 LED 颜色输出蓝屏 6=BS / 红屏 13=RS；
//                  每帧 OWL 实测再送入 plate_tracker.hpp 的 PlateTracker（每色多板假设/四槽环/
//                  遮挡 ROI 局部搜索恢复，恢复 conf≤0.48、纯预测不输出；RM_DOT_TRACK=0 回退旧单帧 OWL）；
//   · green_tape ：HSV 几何候选（green_tape_detector.hpp：HSV mask → 连通域 → 四边形门槛 → 胶带卷
//                  剥离 → 凸包边线 TLS 亚像素拟合 → 四角复验 → quad 内颜色/材质门（严格绿占比
//                  ≥0.62 且 G−R 均值≥25.0，失焦彩边/反光渐变候选直接丢弃））→ 以候选 bbox 中心裁 3.5× 正方形 ROI
//                  （≥64、≤min(W,H)、越界平移回图内）→ resize 512 送 OWL → 用当前 green_tape
//                  prompt（row 0 "a green tape board"）在 256 proposal 上的最大 sigmoid 分数门控
//                  （实际阈值 = max(thresholds.green_tape, conf_thres)，YAML 0.020/0.020）→
//                  通过才输出该几何候选（class=6 BS，conf=几何质量分，不做颜色分类），分数不足返回空；
//   conf=clamp(refine/几何 score)。
// 文本 embedding/元数据按目标取 models/owl_text_<target>.json/.bin；每帧只把当前生效的一行送 OWL。
// 组大小：armor / green_tape 恰好 1 条；dot_matrix 恰好 2 条（0=Blue 我方红时用，1=Red 我方蓝时用）。
// rm_pipeline 自动模式下由 detection 线程在提交新帧前同步切行；显式 --prompt-index 固定不切。
//
// 不依赖 contrib 模块，只用 OpenCV core/imgproc/imgcodecs/calib3d 的标准 API。
#include "owl_detector.hpp"

#include <NvInfer.h>
#include <cuda_runtime_api.h>
#include <opencv2/opencv.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

#include "config.hpp"
#include "green_tape_detector.hpp"
#include "plate_tracker.hpp"
#include "subpixel_quad_fit.hpp"

namespace rm {
namespace {

// ------------------------------------------------------------------ 常量（与 Python 参考一致）
// CLIP mean/std 乘 255。⚠ 为与 Python 参考 owl_rt.preprocess_bgr 的数值完全一致，这里必须
// 复刻它调用 blobFromImage(mean=mean_bgr=(B,G,R), swapRB=True) 时的实际通道顺序：
// OpenCV 在 swapRB 后按输出通道（RGB）依次减 mean[0],mean[1],mean[2]，所以 R 通道减的是
// mean_bgr[0]=MEAN_RGB[2]*255=104.09374，B 通道减的是 mean_bgr[2]=MEAN_RGB[0]*255=122.77094；
// 标准差仍按 RGB：R/68.50053, G/66.63216, B/70.32316。所有提示词阈值/分数都以这套预处理实测标定。
constexpr float kMeanRgb[3] = {104.09374f, 116.74601f, 122.77094f};
constexpr float kInvStdRgb[3] = {1.0f / 68.50053f, 1.0f / 66.63216f, 1.0f / 70.32316f};

constexpr int kClassBlueSmall = 6;   // BS（types.h：0..6 蓝方 B1..B5, BO, BS）
constexpr int kClassRedSmall = 13;   // RS（7..13 红方 R1..R5, RO, RS）

// 默认值；NMS/面积/框数等若 owl_text_<target>.json 里写了同名键则以 json 为准；
// 生效阈值来自 rm_config.yaml 的 model.thresholds.<target>（缺省用 kDefaultThreshold），不是 json thresholds。
constexpr float kDefaultThreshold = 0.085f;
constexpr float kDefaultNmsIou = 0.55f;
constexpr float kDefaultMaxAreaFrac = 0.62f;
constexpr int kDefaultMinBoxPx = 16;
constexpr int kDefaultMaxProps = 4;
constexpr int kDefaultMaxTargets = 6;

inline double now_ms() {
  using namespace std::chrono;
  return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

// Python round(): 银行家舍入（ties-to-even），和 std::lround 不同。
inline int round_even(double v) { return static_cast<int>(std::nearbyint(v)); }

inline float sigmoid_clip(float x) {
  const float v = std::max(-30.f, std::min(30.f, x));
  return 1.f / (1.f + std::exp(-v));
}

// ------------------------------------------------------------------ 极简 JSON 读取（只读扁平元数据）
void skip_ws(const std::string& s, size_t* p) {
  while (*p < s.size() && std::isspace(static_cast<unsigned char>(s[*p]))) ++*p;
}

bool find_json_key(const std::string& js, const std::string& key, size_t* vpos) {
  const std::string pat = "\"" + key + "\"";
  size_t p = js.find(pat);
  while (p != std::string::npos) {
    size_t q = p + pat.size();
    skip_ws(js, &q);
    if (q < js.size() && js[q] == ':') {
      ++q;
      skip_ws(js, &q);
      *vpos = q;
      return true;
    }
    p = js.find(pat, p + 1);
  }
  return false;
}

bool parse_json_string_at(const std::string& js, size_t* p, std::string* out) {
  skip_ws(js, p);
  if (*p >= js.size() || js[*p] != '"') return false;
  ++*p;
  out->clear();
  while (*p < js.size()) {
    char c = js[(*p)++];
    if (c == '"') return true;
    if (c == '\\') {
      if (*p >= js.size()) return false;
      char e = js[(*p)++];
      switch (e) {
        case '"': out->push_back('"'); break;
        case '\\': out->push_back('\\'); break;
        case '/': out->push_back('/'); break;
        case 'n': out->push_back('\n'); break;
        case 'r': out->push_back('\r'); break;
        case 't': out->push_back('\t'); break;
        case 'b': out->push_back('\b'); break;
        case 'f': out->push_back('\f'); break;
        case 'u': {
          // 只按 ASCII 处理 \uXXXX（提示词都是英文）；非 ASCII 原样丢弃。
          if (*p + 4 > js.size()) return false;
          unsigned code = 0;
          for (int i = 0; i < 4; ++i) {
            char h = js[*p + i];
            code <<= 4;
            if (h >= '0' && h <= '9') code |= static_cast<unsigned>(h - '0');
            else if (h >= 'a' && h <= 'f') code |= static_cast<unsigned>(h - 'a' + 10);
            else if (h >= 'A' && h <= 'F') code |= static_cast<unsigned>(h - 'A' + 10);
            else return false;
          }
          *p += 4;
          if (code < 128) out->push_back(static_cast<char>(code));
          else out->push_back('?');
          break;
        }
        default: return false;
      }
    } else {
      out->push_back(c);
    }
  }
  return false;
}

bool json_get_string(const std::string& js, const std::string& key, std::string* out) {
  size_t p = 0;
  if (!find_json_key(js, key, &p)) return false;
  return parse_json_string_at(js, &p, out);
}

bool json_get_number(const std::string& js, const std::string& key, double* out) {
  size_t p = 0;
  if (!find_json_key(js, key, &p)) return false;
  const char* start = js.c_str() + p;
  char* end = nullptr;
  const double v = std::strtod(start, &end);
  if (end == start) return false;
  *out = v;
  return true;
}

bool json_get_bool(const std::string& js, const std::string& key, bool* out) {
  size_t p = 0;
  if (!find_json_key(js, key, &p)) return false;
  if (js.compare(p, 4, "true") == 0) { *out = true; return true; }
  if (js.compare(p, 5, "false") == 0) { *out = false; return true; }
  return false;
}

bool json_get_string_array(const std::string& js, const std::string& key,
                           std::vector<std::string>* out) {
  size_t p = 0;
  if (!find_json_key(js, key, &p)) return false;
  if (p >= js.size() || js[p] != '[') return false;
  ++p;
  out->clear();
  while (true) {
    skip_ws(js, &p);
    if (p >= js.size()) return false;
    if (js[p] == ']') { ++p; return true; }
    std::string v;
    if (!parse_json_string_at(js, &p, &v)) return false;
    out->push_back(v);
    skip_ws(js, &p);
    if (p < js.size() && js[p] == ',') { ++p; continue; }
    if (p < js.size() && js[p] == ']') { ++p; return true; }
    return false;
  }
}

bool json_get_number_array(const std::string& js, const std::string& key,
                           std::vector<double>* out) {
  size_t p = 0;
  if (!find_json_key(js, key, &p)) return false;
  if (p >= js.size() || js[p] != '[') return false;
  ++p;
  out->clear();
  while (true) {
    skip_ws(js, &p);
    if (p >= js.size()) return false;
    if (js[p] == ']') { ++p; return true; }
    const char* start = js.c_str() + p;
    char* end = nullptr;
    const double v = std::strtod(start, &end);
    if (end == start) return false;
    out->push_back(v);
    p += static_cast<size_t>(end - start);
    skip_ws(js, &p);
    if (p < js.size() && js[p] == ',') { ++p; continue; }
    if (p < js.size() && js[p] == ']') { ++p; return true; }
    return false;
  }
}

bool read_text_file(const std::string& path, std::string* out) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  std::ostringstream ss;
  ss << f.rdbuf();
  *out = ss.str();
  return true;
}

// ------------------------------------------------------------------ 几何 / 精修辅助（移植 target_refiner.py）
bool is_convex(const std::array<cv::Point2f, 4>& c) {
  int sign = 0;
  for (int i = 0; i < 4; ++i) {
    const cv::Point2f& a = c[i];
    const cv::Point2f& b = c[(i + 1) % 4];
    const cv::Point2f& d = c[(i + 2) % 4];
    const float cr = (b.x - a.x) * (d.y - b.y) - (b.y - a.y) * (d.x - b.x);
    if (std::fabs(cr) < 1e-6f) continue;
    const int s = cr > 0.f ? 1 : -1;
    if (sign == 0) sign = s;
    else if (s != sign) return false;
  }
  return sign != 0;
}

double quad_area(const std::array<cv::Point2f, 4>& c) {
  double s = 0.0;
  for (int i = 0; i < 4; ++i) {
    const cv::Point2f& a = c[i];
    const cv::Point2f& b = c[(i + 1) % 4];
    s += static_cast<double>(a.x) * b.y - static_cast<double>(a.y) * b.x;
  }
  return 0.5 * std::fabs(s);
}

std::array<float, 4> box_of_quad(const std::array<cv::Point2f, 4>& c, float pad = 0.f) {
  float x0 = c[0].x, x1 = c[0].x, y0 = c[0].y, y1 = c[0].y;
  for (int i = 1; i < 4; ++i) {
    x0 = std::min(x0, c[i].x); x1 = std::max(x1, c[i].x);
    y0 = std::min(y0, c[i].y); y1 = std::max(y1, c[i].y);
  }
  return {x0 - pad, y0 - pad, x1 + pad, y1 + pad};
}

float iou_bbox(const float* a, const float* b) {
  const float x1 = std::max(a[0], b[0]), y1 = std::max(a[1], b[1]);
  const float x2 = std::min(a[2], b[2]), y2 = std::min(a[3], b[3]);
  const float inter = std::max(0.f, x2 - x1) * std::max(0.f, y2 - y1);
  const float ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
  return ua > 0.f ? inter / ua : 0.f;
}

float containment_bbox(const float* a, const float* b) {
  const float inter = std::max(0.f, std::min(a[2], b[2]) - std::max(a[0], b[0])) *
                      std::max(0.f, std::min(a[3], b[3]) - std::max(a[1], b[1]));
  const float aa = (a[2] - a[0]) * (a[3] - a[1]);
  const float bb = (b[2] - b[0]) * (b[3] - b[1]);
  return inter / std::max(1e-6f, std::min(aa, bb));
}

// 任意顺序 4 点 → [TL, TR, BR, BL]（目标精修内部约定，y 向下）。
std::array<cv::Point2f, 4> order_quad_tl_tr_br_bl(std::vector<cv::Point2f> p) {
  std::array<int, 4> idx = {0, 1, 2, 3};
  std::stable_sort(idx.begin(), idx.end(),
                   [&](int a, int b) { return p[a].y < p[b].y; });
  cv::Point2f top[2] = {p[idx[0]], p[idx[1]]};
  cv::Point2f bot[2] = {p[idx[2]], p[idx[3]]};
  if (top[0].x > top[1].x) std::swap(top[0], top[1]);
  if (bot[0].x > bot[1].x) std::swap(bot[0], bot[1]);
  return {top[0], top[1], bot[1], bot[0]};   // TL, TR, BR, BL
}

struct Bar {
  std::array<cv::Point2f, 4> corners;   // TL, TR, BR, BL（缩略 ROI 坐标）
  float w = 0.f, h = 0.f;
  float cx = 0.f, cy = 0.f;
  float tilt = 0.f;
  float score = 0.f;
  char src = 'V';
};

struct PairCand {
  std::array<cv::Point2f, 4> quad;   // TL, BL, BR, TR（缩略 ROI 坐标）
  float score = 0.f;
  int ia = 0, ib = 0;
  Bar a, b;
};

struct RefinedArmor {
  std::array<cv::Point2f, 4> quad;      // TL, BL, BR, TR（原图像素）
  std::array<cv::Point2f, 4> bar_left;  // TL, TR, BR, BL
  std::array<cv::Point2f, 4> bar_right; // TL, TR, BR, BL
  float score = 0.f;
  std::string method;
};

// ---- 灯条检测（缩略 ROI 上）
void find_bars_scaled(const cv::Mat& roi_bgr, std::vector<Bar>* bars_out, cv::Mat* V_out) {
  bars_out->clear();
  cv::Mat bgr[3];
  cv::split(roi_bgr, bgr);
  cv::Mat V = cv::max(cv::max(bgr[0], bgr[1]), bgr[2]);
  cv::Mat W = cv::min(cv::min(bgr[0], bgr[1]), bgr[2]);
  *V_out = V;
  const int roi_h = V.rows;
  const int kh = std::max(3, round_even(roi_h * 0.035));
  std::vector<Bar> bars;

  for (int ci = 0; ci < 2; ++ci) {
    const cv::Mat& C = (ci == 0) ? V : W;
    const char tag = (ci == 0) ? 'V' : 'W';
    double cmax = 0.0;
    cv::minMaxLoc(C, nullptr, &cmax);
    if (static_cast<int>(cmax) < 70) continue;
    if (kh > roi_h - 2) continue;

    cv::Mat opened;
    const cv::Mat kernel = cv::Mat::ones(kh, 1, CV_8U);
    cv::morphologyEx(C, opened, cv::MORPH_OPEN, kernel);
    double vmax_d = 0.0;
    cv::minMaxLoc(opened, nullptr, &vmax_d);
    const int vmax = static_cast<int>(vmax_d);
    if (vmax < 70) continue;
    const int thr = std::max(90, static_cast<int>(vmax * 0.84));

    cv::Mat mask;
    cv::compare(opened, thr, mask, cv::CMP_GE);
    cv::Mat labels, stats, centroids;
    const int n = cv::connectedComponentsWithStats(mask, labels, stats, centroids, 8, CV_32S);
    if (n <= 1) continue;
    const double hmin = std::max(4.0, 0.022 * roi_h);

    for (int i = 1; i < n; ++i) {
      const int x = stats.at<int>(i, cv::CC_STAT_LEFT);
      const int y = stats.at<int>(i, cv::CC_STAT_TOP);
      const int w = stats.at<int>(i, cv::CC_STAT_WIDTH);
      const int h = stats.at<int>(i, cv::CC_STAT_HEIGHT);
      const int area = stats.at<int>(i, cv::CC_STAT_AREA);
      const bool cond = area >= 8 && w > 0 && h >= hmin && h <= 0.93 * roi_h &&
                        h >= 1.8 * w && w >= std::max(1.5, 0.06 * h) &&
                        area >= 0.45 * w * h;
      if (!cond) continue;
      const float fill = static_cast<float>(area) / static_cast<float>(w * h);
      std::vector<cv::Point2f> pts;
      pts.reserve(static_cast<size_t>(area));
      for (int yy = y; yy < y + h; ++yy) {
        const int* lrow = labels.ptr<int>(yy);
        for (int xx = x; xx < x + w; ++xx) {
          if (lrow[xx] == i) pts.emplace_back(static_cast<float>(xx), static_cast<float>(yy));
        }
      }
      if (pts.size() < 3) continue;
      const cv::RotatedRect rect = cv::minAreaRect(pts);
      const float rw = rect.size.width, rh = rect.size.height;
      const float bw = std::min(rw, rh), bh = std::max(rw, rh);
      if (bh < 5.f || bw <= 0.f || bh / bw < 1.75f || bw > 0.52f * bh) continue;
      if (bw < std::max(1.5f, 0.05f * bh)) continue;
      // C++ 的 boxPoints 需要 Mat 输出（Python cv2.boxPoints 直接返回 4x2 数组）
      cv::Mat bp_mat;
      cv::boxPoints(rect, bp_mat);
      if (bp_mat.rows != 4 || bp_mat.cols != 2) continue;
      std::vector<cv::Point2f> bp;
      bp.reserve(4);
      for (int k = 0; k < 4; ++k) {
        bp.emplace_back(bp_mat.at<float>(k, 0), bp_mat.at<float>(k, 1));
      }
      const auto box = order_quad_tl_tr_br_bl(bp);
      const cv::Point2f tc = 0.5f * (box[0] + box[1]);
      const cv::Point2f bc = 0.5f * (box[2] + box[3]);
      const float tilt = std::atan2(bc.x - tc.x, std::max(1e-6f, bc.y - tc.y));
      Bar bar;
      bar.corners = box;
      bar.w = bw;
      bar.h = bh;
      bar.cx = rect.center.x;
      bar.cy = rect.center.y;
      bar.tilt = tilt;
      bar.score = fill;
      bar.src = tag;
      bars.push_back(bar);
    }
  }

  std::stable_sort(bars.begin(), bars.end(),
                   [](const Bar& x, const Bar& y) { return x.w * x.h > y.w * y.h; });
  std::vector<Bar> kept;
  kept.reserve(16);
  for (const Bar& b : bars) {
    bool dup = false;
    for (const Bar& k : kept) {
      if (std::fabs(b.cx - k.cx) < 0.55f * std::max(b.w, k.w) + 1.5f &&
          std::fabs(b.cy - k.cy) < 0.28f * std::max(b.h, k.h)) {
        dup = true;
        break;
      }
    }
    if (!dup) kept.push_back(b);
    if (kept.size() >= 16) break;
  }
  *bars_out = std::move(kept);
}

// ---- 灯条配对（缩略 ROI 坐标）
std::vector<PairCand> pair_scaled(const std::vector<Bar>& bars, const cv::Mat& V_small) {
  std::vector<PairCand> out;
  const int n = static_cast<int>(bars.size());
  double vmax_d = 0.0;
  cv::minMaxLoc(V_small, nullptr, &vmax_d);
  const int vmax = static_cast<int>(vmax_d);
  const int vw = V_small.cols, vh = V_small.rows;

  for (int i = 0; i < n; ++i) {
    const Bar& a = bars[i];
    for (int j = 0; j < n; ++j) {
      if (i == j) continue;
      const Bar& b = bars[j];
      if (a.cx >= b.cx) continue;
      const float hmean = 0.5f * (a.h + b.h);
      if (hmean < 5.f) continue;
      const float hdiff = std::fabs(a.h - b.h) / std::max(a.h, b.h);
      if (hdiff > 0.42f) continue;
      const float td = std::fabs(a.tilt - b.tilt);
      if (td > 0.45f) continue;
      if (std::fabs(a.cy - b.cy) > 0.35f * hmean) continue;
      const cv::Point2f at = 0.5f * (a.corners[0] + a.corners[1]);
      const cv::Point2f ab = 0.5f * (a.corners[3] + a.corners[2]);
      const cv::Point2f bt = 0.5f * (b.corners[0] + b.corners[1]);
      const cv::Point2f bb = 0.5f * (b.corners[3] + b.corners[2]);
      if (std::fabs(at.y - bt.y) > 0.42f * hmean) continue;
      if (std::fabs(ab.y - bb.y) > 0.42f * hmean) continue;
      const float sep = b.cx - a.cx;
      if (sep < 0.55f * hmean || sep > 7.0f * hmean) continue;
      const float wdiff = std::fabs(a.w - b.w) / std::max(a.w, b.w);
      if (wdiff > 0.62f) continue;
      const float ar = 0.5f * (a.w / a.h + b.w / b.h);
      if (ar < 0.065f || ar > 0.55f) continue;
      const std::array<cv::Point2f, 4> quad = {a.corners[0], a.corners[3],
                                               b.corners[2], b.corners[1]};  // TL,BL,BR,TR
      if (!is_convex(quad) || quad_area(quad) < 30.0) continue;
      const float ratio = sep / hmean;
      float score = 1.0f - (0.9f * hdiff + 0.5f * td + 0.6f * std::fabs(a.cy - b.cy) / hmean +
                            0.35f * wdiff + 0.25f * std::min(1.2f, std::fabs(ratio - 2.44f) / 2.44f)) +
                    0.08f * std::min(1.0f, hmean / 18.f);

      // 数字硬条件：两灯条之间亮像素占比 frac >= 0.012
      std::array<float, 4> xs = {quad[0].x, quad[1].x, quad[2].x, quad[3].x};
      std::sort(xs.begin(), xs.end());
      const int xa = static_cast<int>(std::max(0.0, xs[1] + 0.10 * (xs[2] - xs[1])));
      const int xb = std::min(vw, static_cast<int>(xs[2] - 0.10 * (xs[2] - xs[1])));
      float ymin = quad[0].y, ymax = quad[0].y;
      for (int k = 1; k < 4; ++k) {
        ymin = std::min(ymin, quad[k].y);
        ymax = std::max(ymax, quad[k].y);
      }
      const int ya = static_cast<int>(std::max(0.0, ymin + 0.12 * (ymax - ymin)));
      const int yb = std::min(vh, static_cast<int>(ymax - 0.12 * (ymax - ymin)));
      float frac = 0.f;
      if (xb - xa >= 3 && yb - ya >= 3 && vmax > 0) {
        const int pix_thr = std::max(160, static_cast<int>(0.80 * vmax));
        int cnt = 0, total = 0;
        for (int yy = ya; yy < yb; ++yy) {
          const uchar* row = V_small.ptr<uchar>(yy);
          for (int xx = xa; xx < xb; ++xx) {
            if (row[xx] >= pix_thr) ++cnt;
            ++total;
          }
        }
        frac = total > 0 ? static_cast<float>(cnt) / static_cast<float>(total) : 0.f;
      }
      if (frac < 0.012f) continue;
      score += 0.18f;
      PairCand pc;
      pc.quad = quad;
      pc.score = score;
      pc.ia = i;
      pc.ib = j;
      pc.a = a;
      pc.b = b;
      out.push_back(pc);
    }
  }
  return out;
}

// ---- 梯度亚像素（可选，默认关；对应 refine_quad_subpixel / _refine_bar_full）
bool fit_line_robust(const std::vector<cv::Point2d>& pts, double line[3]) {
  if (pts.size() < 2) return false;
  double cx = 0.0, cy = 0.0;
  for (const auto& p : pts) { cx += p.x; cy += p.y; }
  cx /= static_cast<double>(pts.size());
  cy /= static_cast<double>(pts.size());
  double sxx = 0.0, syy = 0.0, sxy = 0.0;
  for (const auto& p : pts) {
    const double dx = p.x - cx, dy = p.y - cy;
    sxx += dx * dx; syy += dy * dy; sxy += dx * dy;
  }
  const double theta = 0.5 * std::atan2(2.0 * sxy, sxx - syy);
  const double nx = -std::sin(theta), ny = std::cos(theta);
  line[0] = nx; line[1] = ny; line[2] = -(nx * cx + ny * cy);
  return true;
}

double bilinear_sample(const cv::Mat& arr, double xs, double ys) {
  const int w = arr.cols, h = arr.rows;
  xs = std::max(0.0, std::min(static_cast<double>(w) - 1.001, xs));
  ys = std::max(0.0, std::min(static_cast<double>(h) - 1.001, ys));
  const int x0 = static_cast<int>(xs), y0 = static_cast<int>(ys);
  const double fx = xs - x0, fy = ys - y0;
  const float* r0 = arr.ptr<float>(y0);
  const float* r1 = arr.ptr<float>(y0 + 1);
  return r0[x0] * (1.0 - fx) * (1.0 - fy) + r0[x0 + 1] * fx * (1.0 - fy) +
         r1[x0] * (1.0 - fx) * fy + r1[x0 + 1] * fx * fy;
}

std::array<cv::Point2f, 4> refine_quad_subpixel(const cv::Mat& gray,
                                                const std::array<cv::Point2f, 4>& quad_local,
                                                double radius, int n_samples, int iters) {
  cv::Mat gray_f;
  if (gray.depth() == CV_32F) gray_f = gray;
  else gray.convertTo(gray_f, CV_32F);
  cv::Mat gx, gy, gx_pad, gy_pad;
  cv::Sobel(gray_f, gx, CV_32F, 1, 0, 3);
  cv::Sobel(gray_f, gy, CV_32F, 0, 1, 3);
  cv::copyMakeBorder(gx, gx_pad, 1, 1, 1, 1, cv::BORDER_REPLICATE);
  cv::copyMakeBorder(gy, gy_pad, 1, 1, 1, 1, cv::BORDER_REPLICATE);

  std::array<cv::Point2d, 4> q;
  for (int i = 0; i < 4; ++i) q[i] = cv::Point2d(quad_local[i].x, quad_local[i].y);

  for (int it = 0; it < iters; ++it) {
    const double R = radius * (it == 0 ? 1.0 : 0.65);
    const int m = round_even(2.0 * R * 2.0) + 1;
    if (m < 3) break;
    std::vector<double> ss(m);
    for (int i = 0; i < m; ++i) ss[i] = -R + (2.0 * R) * i / (m - 1);
    const double step = ss[1] - ss[0];

    struct LineOpt { bool ok = false; double c[3] = {0, 0, 0}; };
    LineOpt lines[4];
    for (int i = 0; i < 4; ++i) {
      const cv::Point2d p0 = q[i], p1 = q[(i + 1) % 4];
      const cv::Point2d e = p1 - p0;
      const double L = std::sqrt(e.x * e.x + e.y * e.y);
      if (L < 5.0) { lines[i].ok = false; continue; }
      const cv::Point2d d(e.x / L, e.y / L);
      const cv::Point2d n(-d.y, d.x);
      cv::Mat gn = gx_pad * n.x + gy_pad * n.y;
      std::vector<cv::Point2d> pts;
      pts.reserve(n_samples);
      for (int k = 0; k < n_samples; ++k) {
        const double t = 0.08 + (0.92 - 0.08) * k / std::max(1, n_samples - 1);
        const cv::Point2d base = p0 + e * t;
        double best_g = -1.0;
        int best_j = 0;
        std::vector<double> g(m);
        for (int j = 0; j < m; ++j) {
          const cv::Point2d P = base + n * ss[j];
          g[j] = std::fabs(bilinear_sample(gn, P.x + 1.0, P.y + 1.0));
          if (g[j] > best_g) { best_g = g[j]; best_j = j; }
        }
        if (best_j <= 0 || best_j >= m - 1 || best_g <= 6.0) continue;
        const double left = g[best_j - 1], right = g[best_j + 1];
        double den = left - 2.0 * best_g + right;
        if (std::fabs(den) < 1e-6) den = 1.0;
        const double off = std::max(-0.5, std::min(0.5, 0.5 * (left - right) / den));
        const double sref = ss[best_j] + off * step;
        pts.push_back(base + n * sref);
      }
      if (pts.size() < 4) { lines[i].ok = false; continue; }
      double ln[3] = {0, 0, 0};
      bool have = false;
      if (pts.size() >= 5) have = fit_line_robust(pts, ln);
      if (have) {
        std::vector<cv::Point2d> inl;
        inl.reserve(pts.size());
        for (const auto& p : pts) {
          if (std::fabs(p.x * ln[0] + p.y * ln[1] + ln[2]) <= 1.0) inl.push_back(p);
        }
        if (inl.size() >= 5 && inl.size() != pts.size()) fit_line_robust(inl, ln);
      }
      lines[i].ok = have;
      if (have) { lines[i].c[0] = ln[0]; lines[i].c[1] = ln[1]; lines[i].c[2] = ln[2]; }
    }

    auto newq = q;
    for (int i = 0; i < 4; ++i) {
      const LineOpt& lp = lines[(i + 3) % 4];
      const LineOpt& lc = lines[i];
      if (!lp.ok || !lc.ok) continue;
      const double det = lp.c[0] * lc.c[1] - lc.c[0] * lp.c[1];
      if (std::fabs(det) < 1e-9) continue;
      const cv::Point2d ip((lp.c[1] * lc.c[2] - lc.c[1] * lp.c[2]) / det,
                           (lp.c[2] * lc.c[0] - lc.c[2] * lp.c[0]) / det);
      const cv::Point2d diff = ip - q[i];
      if (std::sqrt(diff.x * diff.x + diff.y * diff.y) <= 3.0 * R) newq[i] = ip;
    }
    q = newq;
  }
  std::array<cv::Point2f, 4> out;
  for (int i = 0; i < 4; ++i) out[i] = cv::Point2f(static_cast<float>(q[i].x), static_cast<float>(q[i].y));
  return out;
}

std::array<cv::Point2f, 4> refine_bar_full(const cv::Mat& frame_bgr,
                                           const std::array<cv::Point2f, 4>& bar_full,
                                           float radius) {
  const int H = frame_bgr.rows, W = frame_bgr.cols;
  const auto bx = box_of_quad(bar_full);
  const int px1 = static_cast<int>(std::max(0.0, std::floor(static_cast<double>(bx[0]) - 8.0)));
  const int py1 = static_cast<int>(std::max(0.0, std::floor(static_cast<double>(bx[1]) - 8.0)));
  const int px2 = static_cast<int>(std::min(static_cast<double>(W), std::ceil(static_cast<double>(bx[2]) + 8.0)));
  const int py2 = static_cast<int>(std::min(static_cast<double>(H), std::ceil(static_cast<double>(bx[3]) + 8.0)));
  if (px2 - px1 < 8 || py2 - py1 < 8) return bar_full;
  const cv::Mat patch = frame_bgr(cv::Rect(px1, py1, px2 - px1, py2 - py1));
  cv::Mat gray;
  cv::cvtColor(patch, gray, cv::COLOR_BGR2GRAY);
  std::array<cv::Point2f, 4> ql;
  for (int i = 0; i < 4; ++i) ql[i] = cv::Point2f(bar_full[i].x - px1, bar_full[i].y - py1);
  auto ref = refine_quad_subpixel(gray, ql, radius, 10, 2);
  if (!is_convex(ref) || quad_area(ref) < 0.6 * quad_area(ql)) return bar_full;
  for (int i = 0; i < 4; ++i) { ref[i].x += static_cast<float>(px1); ref[i].y += static_cast<float>(py1); }
  return ref;
}

// ---- refine_in_box 的 armor 路径
std::vector<RefinedArmor> refine_in_box_armor(const cv::Mat& frame_bgr,
                                              const float bbox[4],
                                              bool subpixel, int max_out = 3) {
  std::vector<RefinedArmor> out;
  const int H = frame_bgr.rows, W = frame_bgr.cols;
  const float x1 = bbox[0], y1 = bbox[1], x2 = bbox[2], y2 = bbox[3];
  const float bw = x2 - x1, bh = y2 - y1;
  if (bw < 3.f || bh < 3.f) return out;
  const float mx = std::max(8.f, 0.15f * bw);
  const float my = std::max(8.f, 0.15f * bh);
  const int ox = static_cast<int>(std::max(0.0, std::floor(static_cast<double>(x1 - mx))));
  const int oy = static_cast<int>(std::max(0.0, std::floor(static_cast<double>(y1 - my))));
  const int ex = static_cast<int>(std::min(static_cast<double>(W), std::ceil(static_cast<double>(x2 + mx))));
  const int ey = static_cast<int>(std::min(static_cast<double>(H), std::ceil(static_cast<double>(y2 + my))));
  const int rw = ex - ox, rh = ey - oy;
  if (rw < 14 || rh < 14) return out;
  const cv::Mat roi = frame_bgr(cv::Rect(ox, oy, rw, rh));
  const double s = std::min(1.0, 256.0 / static_cast<double>(std::max(rw, rh)));
  const int sw = std::max(16, round_even(rw * s));
  const int sh = std::max(16, round_even(rh * s));
  cv::Mat roi_s;
  if (sw != rw || sh != rh) cv::resize(roi, roi_s, cv::Size(sw, sh), 0, 0, cv::INTER_LINEAR);
  else roi_s = roi;
  const float sx = static_cast<float>(sw) / static_cast<float>(rw);
  const float sy = static_cast<float>(sh) / static_cast<float>(rh);

  auto to_orig = [&](const std::array<cv::Point2f, 4>& pts) {
    std::array<cv::Point2f, 4> r;
    for (int i = 0; i < 4; ++i) {
      r[i] = cv::Point2f(pts[i].x / sx + static_cast<float>(ox),
                         pts[i].y / sy + static_cast<float>(oy));
    }
    return r;
  };

  std::vector<Bar> bars_s;
  cv::Mat V_s;
  find_bars_scaled(roi_s, &bars_s, &V_s);
  std::vector<PairCand> pairs = pair_scaled(bars_s, V_s);
  std::stable_sort(pairs.begin(), pairs.end(),
                   [](const PairCand& a, const PairCand& b) { return a.score > b.score; });

  std::vector<PairCand> sel;
  for (const auto& p : pairs) {
    if (p.score < 0.40f) continue;
    const auto qb = box_of_quad(p.quad);
    bool dup = false;
    for (const auto& k : sel) {
      const auto kb = box_of_quad(k.quad);
      if (iou_bbox(qb.data(), kb.data()) > 0.30f) { dup = true; break; }
    }
    if (dup) continue;
    sel.push_back(p);
    if (sel.size() >= 2) break;
  }
  if (sel.empty()) return out;

  const float min_s = std::max(1e-3f, std::min(sx, sy));
  const float bar_radius = std::min(10.0f, std::max(3.5f, 0.9f / min_s));
  std::map<int, std::array<cv::Point2f, 4>> bar_cache;
  auto refined_bar = [&](int idx) -> const std::array<cv::Point2f, 4>& {
    auto it = bar_cache.find(idx);
    if (it != bar_cache.end()) return it->second;
    auto bf = to_orig(bars_s[idx].corners);
    if (subpixel) bf = refine_bar_full(frame_bgr, bf, bar_radius);
    return bar_cache.emplace(idx, bf).first->second;
  };

  for (const auto& c : sel) {
    const auto& a_ref = refined_bar(c.ia);   // TL, TR, BR, BL
    const auto& b_ref = refined_bar(c.ib);
    const std::array<cv::Point2f, 4> quad = {a_ref[0], a_ref[3], b_ref[2], b_ref[1]};  // TL,BL,BR,TR
    if (!is_convex(quad) || quad_area(quad) < 100.0) continue;
    RefinedArmor ra;
    ra.quad = quad;
    ra.bar_left = a_ref;
    ra.bar_right = b_ref;
    ra.score = c.score;
    ra.method = std::string("bars:") + c.a.src + "+" + c.b.src + "(x" +
                std::to_string(bars_s.size()) + ")" + (subpixel ? "+subpixel" : "+coarse");
    out.push_back(std::move(ra));
  }

  // refine_in_box 末尾：按 (type, -score) 排序；同类型按 IoU>0.28 或包含>0.70 去重
  std::stable_sort(out.begin(), out.end(),
                   [](const RefinedArmor& a, const RefinedArmor& b) { return a.score > b.score; });
  std::vector<RefinedArmor> kept;
  for (auto& c : out) {
    if (c.score < 0.15f) continue;
    const auto cb = box_of_quad(c.quad);
    bool dup = false;
    for (const auto& k : kept) {
      const auto kb = box_of_quad(k.quad);
      if (iou_bbox(cb.data(), kb.data()) > 0.28f ||
          containment_bbox(cb.data(), kb.data()) > 0.70f) {
        dup = true;
        break;
      }
    }
    if (!dup) kept.push_back(c);
    if (static_cast<int>(kept.size()) >= max_out) break;
  }
  return kept;
}

// ------------------------------------------------------------------ dot_matrix 精修
// 逐项移植 target_refiner.py 的快速路径（subpixel=false，默认与 Python fast 对齐）：
//   · dot_matrix：先走 _find_panel_scaled 彩色高饱和面板路径（不带颜色信息，输出时回退
//                 当前提示词行）；返回空时走 LED 方框路径（refine_led_square_in_box，含断环兜底，
//                 带方框内实测主导色 led_color：蓝屏 BS(6)/红屏 RS(13)）；
//   · green_tape：不走框内精修；postprocess 用 submit/detect 阶段缓存的 green_tape::detect 候选，
//                 以 ROI OWL 当前 prompt 最大 sigmoid 分数门控后输出（见 postprocess 顶部）。
// RM_OWL_SUBPIXEL=1 时同样可走可选亚像素精修（对应 Python subpixel=True 分支）。
struct RefinedTarget {
  std::string type;                     // "dot_matrix"
  std::array<cv::Point2f, 4> quad;      // TL, BL, BR, TR（原图像素）
  float score = 0.f;
  std::string method;
  float contrast = 0.f;
  float area_px = 0.f;
  int led_color = 0;                    // LED 方框路径实测主导色：1=蓝 2=红；0=旧面板路径未带颜色
};

// 任意顺序 4 点 → [TL, BL, BR, TR]（对应 target_refiner.order_quad_rm）。
std::array<cv::Point2f, 4> order_quad_rm(const std::array<cv::Point2f, 4>& pts) {
  cv::Point2f cen(0.f, 0.f);
  for (int i = 0; i < 4; ++i) cen += pts[i];
  cen *= 0.25f;
  std::array<double, 4> ang = {};
  std::array<int, 4> idx = {0, 1, 2, 3};
  for (int i = 0; i < 4; ++i) {
    ang[i] = std::atan2(static_cast<double>(pts[i].y - cen.y),
                        static_cast<double>(pts[i].x - cen.x));
  }
  std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return ang[a] < ang[b]; });
  std::array<cv::Point2f, 4> cyc;
  for (int i = 0; i < 4; ++i) cyc[i] = pts[idx[i]];
  int start = 0;
  for (int i = 1; i < 4; ++i) {
    if (cyc[i].x + cyc[i].y < cyc[start].x + cyc[start].y) start = i;
  }
  std::array<cv::Point2f, 4> rot;
  for (int i = 0; i < 4; ++i) rot[i] = cyc[(start + i) % 4];
  const cv::Point2f nxt = rot[1] - rot[0];
  const cv::Point2f prv = rot[3] - rot[0];
  const float an = std::fabs(nxt.y), ap = std::fabs(prv.y);
  if (an < ap || (an == ap && nxt.y < prv.y)) {
    const std::array<cv::Point2f, 4> flip = {rot[0], rot[3], rot[2], rot[1]};
    return flip;
  }
  return rot;
}

// np.percentile(V, p)（线性插值）：用 256 桶直方图，结果与排序取分位一致。
double percentile_u8(const cv::Mat& v, double p) {
  long long hist[256] = {0};
  for (int y = 0; y < v.rows; ++y) {
    const uchar* row = v.ptr<uchar>(y);
    for (int x = 0; x < v.cols; ++x) ++hist[row[x]];
  }
  const long long n = static_cast<long long>(v.rows) * v.cols;
  if (n <= 0) return 0.0;
  const double rank = p / 100.0 * static_cast<double>(n - 1);
  const long long lo = static_cast<long long>(std::floor(rank));
  const long long hi = static_cast<long long>(std::ceil(rank));
  auto at = [&](long long k) {
    long long acc = 0;
    for (int i = 0; i < 256; ++i) {
      acc += hist[i];
      if (acc > k) return i;
    }
    return 255;
  };
  const double vlo = static_cast<double>(at(lo));
  const double vhi = static_cast<double>(at(hi));
  return vlo + (vhi - vlo) * (rank - static_cast<double>(lo));
}

struct PanelCand {
  double area = 0.0;
  std::array<cv::Point2f, 4> quad{};
  double aspect = 0.0, fill = 0.0, sat_frac = 0.0;
};

// 缩略 ROI 上找整块高饱和/高亮彩色 LED 面板（_find_panel_scaled）。
std::vector<PanelCand> find_panel_scaled(const cv::Mat& roi_bgr, int max_cands = 2) {
  std::vector<PanelCand> out;
  const int h = roi_bgr.rows, w = roi_bgr.cols;
  const double roi_area = static_cast<double>(h) * w;
  cv::Mat bgr[3];
  cv::split(roi_bgr, bgr);
  cv::Mat V = cv::max(cv::max(bgr[0], bgr[1]), bgr[2]);
  cv::Mat mn = cv::min(cv::min(bgr[0], bgr[1]), bgr[2]);
  cv::Mat C;
  cv::subtract(V, mn, C);
  cv::Mat Vf, Cf;
  V.convertTo(Vf, CV_32F);
  C.convertTo(Cf, CV_32F);
  cv::Mat Vsafe(Vf.size(), CV_32F);
  for (int y = 0; y < h; ++y) {
    const float* src = Vf.ptr<float>(y);
    float* dst = Vsafe.ptr<float>(y);
    for (int x = 0; x < w; ++x) dst[x] = std::max(src[x], 1.0f);
  }
  cv::Mat S;
  cv::divide(Cf, Vsafe, S);   // S = C / max(V,1)，CV_32F
  const double v_hi = percentile_u8(V, 99.0);
  const double vmin = std::max(80.0, 0.42 * v_hi);
  const float smin = 0.75f;
  cv::Mat raw(h, w, CV_8U);
  for (int y = 0; y < h; ++y) {
    const uchar* vr = V.ptr<uchar>(y);
    const float* sr = S.ptr<float>(y);
    uchar* dst = raw.ptr<uchar>(y);
    for (int x = 0; x < w; ++x) {
      dst[x] = (static_cast<double>(vr[x]) >= vmin && sr[x] >= smin) ? 255 : 0;
    }
  }
  const int k = (std::min(h, w) >= 160) ? 5 : 3;
  cv::Mat mask;
  cv::morphologyEx(raw, mask, cv::MORPH_CLOSE, cv::Mat::ones(k, k, CV_8U));
  cv::morphologyEx(mask, mask, cv::MORPH_OPEN, cv::Mat::ones(2, 2, CV_8U));
  std::vector<std::vector<cv::Point>> cnts;
  cv::findContours(mask, cnts, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
  std::vector<std::pair<double, size_t>> order;
  order.reserve(cnts.size());
  for (size_t i = 0; i < cnts.size(); ++i) order.emplace_back(cv::contourArea(cnts[i]), i);
  std::stable_sort(order.begin(), order.end(),
                   [](const std::pair<double, size_t>& a, const std::pair<double, size_t>& b) {
                     return a.first > b.first;
                   });
  static const double kEps[] = {0.008, 0.012, 0.016, 0.02, 0.03, 0.045, 0.06, 0.08, 0.10};
  for (const auto& oi : order) {
    const std::vector<cv::Point>& c = cnts[oi.second];
    const double a = oi.first;
    if (a < std::max(30.0, 0.04 * roi_area)) break;
    std::vector<cv::Point> hull;
    cv::convexHull(c, hull);
    const double peri = cv::arcLength(hull, true);
    bool got = false;
    std::array<cv::Point2f, 4> quad{};
    for (double eps : kEps) {
      std::vector<cv::Point> ap;
      cv::approxPolyDP(hull, ap, eps * peri, true);
      if (ap.size() == 4) {
        for (int i = 0; i < 4; ++i) {
          quad[i] = cv::Point2f(static_cast<float>(ap[i].x), static_cast<float>(ap[i].y));
        }
        got = true;
        break;
      }
    }
    if (!got || !is_convex(quad)) continue;
    quad = order_quad_rm(quad);
    float min_side = 1e30f, max_side = 0.f;
    for (int i = 0; i < 4; ++i) {
      const cv::Point2f d = quad[(i + 1) % 4] - quad[i];
      const float len = std::sqrt(d.x * d.x + d.y * d.y);
      min_side = std::min(min_side, len);
      max_side = std::max(max_side, len);
    }
    const double aspect = static_cast<double>(max_side) / std::max(1e-6, static_cast<double>(min_side));
    const double fill = a / std::max(1.0, quad_area(quad));
    cv::Mat qm = cv::Mat::zeros(h, w, CV_8U);
    std::vector<cv::Point> qpts;
    qpts.reserve(4);
    for (int i = 0; i < 4; ++i) {
      qpts.emplace_back(round_even(quad[i].x), round_even(quad[i].y));
    }
    const std::vector<std::vector<cv::Point>> qpolys = {qpts};
    cv::fillPoly(qm, qpolys, cv::Scalar(1));
    long long inside_n = 0, sat_n = 0;
    for (int y = 0; y < h; ++y) {
      const uchar* mrow = qm.ptr<uchar>(y);
      const float* sr = S.ptr<float>(y);
      for (int x = 0; x < w; ++x) {
        if (!mrow[x]) continue;
        ++inside_n;
        if (sr[x] >= smin) ++sat_n;
      }
    }
    const double sat_frac = static_cast<double>(sat_n) / static_cast<double>(std::max(1LL, inside_n));
    if (aspect > 4.5 || fill < 0.72 || fill > 1.25 || sat_frac < 0.60) continue;
    PanelCand pc;
    pc.area = a;
    pc.quad = quad;
    pc.aspect = aspect;
    pc.fill = fill;
    pc.sat_frac = sat_frac;
    out.push_back(pc);
    if (static_cast<int>(out.size()) >= max_cands) break;
  }
  return out;
}

// ------------------------------------------------------------------ 2027 新方形 LED 点阵屏（装甲板 / 点阵屏）
// 5m@15mm 官方素材：2027 新装甲板是方形黑色 LED 点阵模块（外围一圈 LED 点阵边框 +
// 中间点阵数字 1/3/4/7，蓝/红单色），不是旧的双灯条 + 白色数字板。
// 5m 时目标在 1440×810 上只有 ~35px 宽，整图送 512×512 OWL 只剩 ~13px，文本分数
// 0.02~0.03（低于阈值）；把候选周围裁一小块（4×bbox，最小 112px）放大到 512 后，
// 同一提示词分数 0.15~0.35、框正好落在屏上。因此流程是：
//   高亮蓝/红 LED 方形候选（颜色+结构初筛，排除蓝箱/红桶等实心塑料）
//   → 聚焦 ROI（只裁候选附近一小块）→ OWL 语义确认 → LED 方框精修
//   → armor 颜色分类（BS/RS）/ dot_matrix 按 LED 颜色分类（蓝屏 BS / 红屏 RS）→ PnP → target_filter。
struct LedSquareCand {
  float box[4] = {0.f, 0.f, 0.f, 0.f};   // 原图 bbox
  float area = 0.f;                      // 颜色连通域面积
  float rank = 0.f;                      // 排序分：严格路径=area；兜底路径=area×亮度标准差
  int color = 0;                         // 1=蓝 2=红
};

struct FocusRoi {
  bool active = false;
  int x = 0, y = 0, w = 0, h = 0;
};

// relaxed=false：原严格路径（与本函数历史实现逐参数一致；原算法有候选时只走这里）。
// relaxed=true ：仅当严格路径返回空时才跑的兜底：放宽颜色/尺寸/结构初筛，找偏暗/过曝/偏色的
//   LED 面板。官方 216 帧里严格路径为空的是 7 帧：blue3m/f_005,f_017（外圈过曝，严格蓝像素只有
//   22~28 个 <30）、blue5/f_004,f_009,f_019（暗蓝屏，半分辨率最近邻后 B 峰值 ~150，B>194 不成立）、
//   red5/f_006（红屏过曝断环，严格连通域只有 3×3 碎点）。兜底的颜色像素仍要求 LED 特征：
//   过曝点占比≥1%，或“偏暗(mean<120)+高亮度方差(vstd≥52)+内圈低饱和(sat_inner<0.30)”——
//   实心蓝箱/红桶（mean~150、vstd<50）和背景亮色杂物被挡掉。
//   兜底候选排序用 area×vstd（同为候选的暗屏面板，略小但更清晰的那个排前面，blue5/f_019）。
std::vector<LedSquareCand> find_led_square_candidates_impl(const cv::Mat& frame_bgr, bool relaxed) {
  std::vector<LedSquareCand> out;
  const int W = frame_bgr.cols, H = frame_bgr.rows;
  if (W < 32 || H < 32) return out;
  // 0.5× 最近邻缩略图上做颜色/形态学/连通域：LED 点阵在 2×2 最近邻下仍保留约 1/4 亮点
  // （离线 101 帧实测召回 100/101、每帧平均 1.01 个候选），全图像素运算量降为 1/4。
  // 候选框还原到原图后再做结构初筛（原图精度）。
  cv::Mat small;
  cv::resize(frame_bgr, small, cv::Size(std::max(16, W / 2), std::max(16, H / 2)), 0, 0,
             cv::INTER_NEAREST);
  const int SW = small.cols, SH = small.rows;
  const float sx = static_cast<float>(W) / static_cast<float>(SW);
  const float sy = static_cast<float>(H) / static_cast<float>(SH);
  // 向量化（OpenCV 算术/位运算走 NEON）：通道拆开 → 16S 差值阈值 → bitwise_and。
  // 等价于 blue: B>=195 && B-G>=65 && B-R>=105；red: R>=195 && R-G>=65 && R-B>=90。
  cv::Mat chb[3];
  cv::split(small, chb);
  cv::Mat b16, g16, r16, bg, br, rg, rb, tmp16, mb16, mr16;
  chb[0].convertTo(b16, CV_16S);
  chb[1].convertTo(g16, CV_16S);
  chb[2].convertTo(r16, CV_16S);
  cv::subtract(b16, g16, bg);
  cv::subtract(b16, r16, br);
  cv::subtract(r16, g16, rg);
  cv::subtract(r16, b16, rb);
  // 严格：blue B-G>64 && B-R>104 && B>194；red R-G>64 && R-B>89 && R>194。
  // 兜底：blue B-G>24 && B-R>24 && B>60；red R-G>24 && R-B>24 && R>60。
  const double bg_t = relaxed ? 24.0 : 64.0;
  const double br_t = relaxed ? 24.0 : 104.0;
  const double b_t = relaxed ? 60.0 : 194.0;
  const double rg_t = relaxed ? 24.0 : 64.0;
  const double rb_t = relaxed ? 24.0 : 89.0;
  const double r_t = relaxed ? 60.0 : 194.0;
  cv::threshold(bg, mb16, bg_t, 255.0, cv::THRESH_BINARY);
  cv::threshold(br, tmp16, br_t, 255.0, cv::THRESH_BINARY);
  cv::bitwise_and(mb16, tmp16, mb16);
  cv::threshold(b16, tmp16, b_t, 255.0, cv::THRESH_BINARY);
  cv::bitwise_and(mb16, tmp16, mb16);
  cv::threshold(rg, mr16, rg_t, 255.0, cv::THRESH_BINARY);
  cv::threshold(rb, tmp16, rb_t, 255.0, cv::THRESH_BINARY);
  cv::bitwise_and(mr16, tmp16, mr16);
  cv::threshold(r16, tmp16, r_t, 255.0, cv::THRESH_BINARY);
  cv::bitwise_and(mr16, tmp16, mr16);
  cv::Mat bm, rm;
  mb16.convertTo(bm, CV_8U);
  mr16.convertTo(rm, CV_8U);
  const int min_raw = relaxed ? 20 : 30;
  const int min_wh = relaxed ? 5 : 6;
  const int max_wh = 350;
  const int min_area = relaxed ? 20 : 30;
  const float ar_lo = relaxed ? 0.50f : 0.55f;
  const float ar_hi = relaxed ? 2.00f : 1.85f;
  const cv::Mat kernel3 = cv::Mat::ones(3, 3, CV_8U);
  for (int ci = 0; ci < 2; ++ci) {
    cv::Mat m = (ci == 0) ? bm : rm;
    if (cv::countNonZero(m) < min_raw) continue;
    cv::morphologyEx(m, m, cv::MORPH_CLOSE, kernel3);
    cv::dilate(m, m, kernel3);
    cv::Mat labels, stats, cent;
    const int n = cv::connectedComponentsWithStats(m, labels, stats, cent, 8, CV_32S);
    for (int k = 1; k < n; ++k) {
      const int x = stats.at<int>(k, cv::CC_STAT_LEFT);
      const int y = stats.at<int>(k, cv::CC_STAT_TOP);
      const int w = stats.at<int>(k, cv::CC_STAT_WIDTH);
      const int h = stats.at<int>(k, cv::CC_STAT_HEIGHT);
      const int area = stats.at<int>(k, cv::CC_STAT_AREA);
      if (w < min_wh || h < min_wh || w > max_wh || h > max_wh || area < min_area) continue;
      const float ar = static_cast<float>(w) / static_cast<float>(h);
      if (ar < ar_lo || ar > ar_hi) continue;
      const int bx0 = std::max(0, std::min(W - 1, static_cast<int>(std::floor(x * sx))));
      const int by0 = std::max(0, std::min(H - 1, static_cast<int>(std::floor(y * sy))));
      const int bx1 = std::max(bx0 + 1, std::min(W, static_cast<int>(std::ceil((x + w) * sx))));
      const int by1 = std::max(by0 + 1, std::min(H, static_cast<int>(std::ceil((y + h) * sy))));
      // 结构初筛（原图上）：LED 屏内部有暗底 + 数字、有过曝 LED 点、亮度方差大；
      // 蓝箱子 / 红桶这类实心高饱和塑料内部几乎全饱和、没有过曝点、亮度方差很小。
      const int ix0 = bx0 + (bx1 - bx0) * 3 / 10, ix1 = bx0 + (bx1 - bx0) * 7 / 10;
      const int iy0 = by0 + (by1 - by0) * 3 / 10, iy1 = by0 + (by1 - by0) * 7 / 10;
      long long inner_n = 0, inner_sat = 0, n255 = 0, ntot = 0;
      double sv = 0.0, sv2 = 0.0;
      for (int yy = by0; yy < by1; ++yy) {
        const cv::Vec3b* src = frame_bgr.ptr<cv::Vec3b>(yy);
        for (int xx = bx0; xx < bx1; ++xx) {
          const int b = src[xx][0], g = src[xx][1], r = src[xx][2];
          const int v = std::max(b, std::max(g, r));
          const int mnv = std::min(b, std::min(g, r));
          if (v >= 253) ++n255;
          sv += v;
          sv2 += static_cast<double>(v) * v;
          ++ntot;
          if (xx >= ix0 && xx < ix1 && yy >= iy0 && yy < iy1) {
            ++inner_n;
            const float sat = static_cast<float>(v - mnv) / static_cast<float>(std::max(1, v));
            if (v >= 180 && sat >= 0.60f) ++inner_sat;
          }
        }
      }
      if (ntot <= 0) continue;
      const double sat_inner = inner_n > 0 ? static_cast<double>(inner_sat) / inner_n : 0.0;
      const double frac255 = static_cast<double>(n255) / ntot;
      const double mean = sv / ntot;
      const double vstd = std::sqrt(std::max(0.0, sv2 / ntot - mean * mean));
      if (relaxed) {
        // 兜底结构门：真过曝 LED 点（≥1%），或“偏暗+高对比+内圈低饱和”的暗屏面板
        const bool has_led_dots = frac255 >= 0.010;
        const bool dim_led = (mean < 120.0) && (vstd >= 52.0) && (sat_inner < 0.30);
        if (!(has_led_dots || dim_led)) continue;
      } else {
        if (frac255 < 0.010 && vstd < 45.0) continue;          // 无过曝 LED 点的实心红/蓝塑料
        if (sat_inner > 0.75 && frac255 < 0.010 && vstd < 52.0) continue;  // 蓝箱内部几乎全饱和
      }
      LedSquareCand c;
      c.box[0] = static_cast<float>(bx0); c.box[1] = static_cast<float>(by0);
      c.box[2] = static_cast<float>(bx1); c.box[3] = static_cast<float>(by1);
      c.area = static_cast<float>(area) * sx * sy;
      c.rank = relaxed ? c.area * static_cast<float>(vstd) : c.area;
      c.color = ci == 0 ? 1 : 2;
      out.push_back(c);
    }
  }
  std::stable_sort(out.begin(), out.end(),
                   [](const LedSquareCand& a, const LedSquareCand& b) { return a.rank > b.rank; });
  if (out.size() > 4) out.resize(4);
  return out;
}

std::vector<LedSquareCand> find_led_square_candidates(const cv::Mat& frame_bgr) {
  std::vector<LedSquareCand> out = find_led_square_candidates_impl(frame_bgr, false);
  if (!out.empty()) return out;   // 原算法有候选：结果与历史完全一致，不进入兜底
  return find_led_square_candidates_impl(frame_bgr, true);
}

// 选面积最大的 LED 候选作为聚焦中心：ROI 边长 = 4×候选长边（下限 112px，封顶整帧），
// 让 5m 的小屏在 512×512 OWL 输入里占 ~100~130px（与离线 160px 裁剪实测一致）。
FocusRoi choose_led_focus(const cv::Mat& frame_bgr, const std::vector<LedSquareCand>& cands) {
  FocusRoi f;
  if (cands.empty()) return f;
  const LedSquareCand& c = cands[0];
  const float bw = c.box[2] - c.box[0], bh = c.box[3] - c.box[1];
  const float side = std::max(112.0f, 4.0f * std::max(bw, bh));
  const int max_side = std::min(frame_bgr.cols, frame_bgr.rows);
  int sw = static_cast<int>(std::lround(static_cast<double>(side)));
  if (sw > max_side) sw = max_side;
  if (sw < 32) return f;
  sw &= ~1;
  const int cx = static_cast<int>(std::lround(static_cast<double>((c.box[0] + c.box[2]) * 0.5f)));
  const int cy = static_cast<int>(std::lround(static_cast<double>((c.box[1] + c.box[3]) * 0.5f)));
  f.active = true;
  f.w = sw; f.h = sw;
  f.x = std::max(0, std::min(frame_bgr.cols - sw, cx - sw / 2));
  f.y = std::max(0, std::min(frame_bgr.rows - sw, cy - sw / 2));
  return f;
}

// green_tape 的 OWL 确认 ROI（greentape_eval 口径）：以 HSV 几何候选 quad 的 bbox 中心裁正方形，
// side = max(bbox_w, bbox_h) × 3.5，夹到 [64, min(W,H)]，越界平移回图内；正方形 ROI 送 OWL
// 时直接缩放 512×512（preprocess 的 letterbox 对正方形不产生填充）。OWL 只用当前 green_tape
// prompt（row 0 "a green tape board"）的最大 sigmoid 分数做门控；候选由 green_tape_detector 给出。
FocusRoi choose_green_focus(const cv::Mat& frame_bgr, const green_tape::Candidate& c) {
  FocusRoi f;
  const int W = frame_bgr.cols, H = frame_bgr.rows;
  if (W < 8 || H < 8) return f;
  float x0 = c.quad[0].x, x1 = c.quad[0].x, y0 = c.quad[0].y, y1 = c.quad[0].y;
  for (int i = 1; i < 4; ++i) {
    x0 = std::min(x0, c.quad[i].x); x1 = std::max(x1, c.quad[i].x);
    y0 = std::min(y0, c.quad[i].y); y1 = std::max(y1, c.quad[i].y);
  }
  const float bw = x1 - x0, bh = y1 - y0;
  int side = static_cast<int>(std::lround(static_cast<double>(std::max(bw, bh)) * 3.5));
  const int max_side = std::min(W, H);
  side = std::min(std::max(side, 64), max_side);
  side &= ~1;   // 偶数：preprocess round_even 不引入填充
  if (side < 32) return f;
  const int cx = static_cast<int>(std::lround(0.5 * static_cast<double>(x0 + x1)));
  const int cy = static_cast<int>(std::lround(0.5 * static_cast<double>(y0 + y1)));
  f.active = true;
  f.w = side; f.h = side;
  f.x = std::max(0, std::min(W - side, cx - side / 2));
  f.y = std::max(0, std::min(H - side, cy - side / 2));
  return f;
}

// 在给定 bbox 内精修暗底 LED 方形屏（2027 新装甲板 / 点阵屏），输出 TL,BL,BR,TR 四角。
// 与 find_panel_scaled（要求面板 ≥60% 面积高饱和，只适合全亮旧屏）互补：
// 本函数找“亮 LED 边框 + 中央数字”的方形外轮廓（minAreaRect），并计算主导色。
bool refine_led_square_in_box(const cv::Mat& frame_bgr, const float bbox[4],
                              std::array<cv::Point2f, 4>* quad_out, float* score_out,
                              float* sat_frac_out, int* color_out) {
  const int W = frame_bgr.cols, H = frame_bgr.rows;
  const float x1 = bbox[0], y1 = bbox[1], x2 = bbox[2], y2 = bbox[3];
  const float bw = x2 - x1, bh = y2 - y1;
  if (bw < 3.f || bh < 3.f) return false;
  const float mx = std::max(8.f, 0.25f * bw);
  const float my = std::max(8.f, 0.25f * bh);
  const int ox = static_cast<int>(std::max(0.0, std::floor(static_cast<double>(x1 - mx))));
  const int oy = static_cast<int>(std::max(0.0, std::floor(static_cast<double>(y1 - my))));
  const int ex = static_cast<int>(std::min(static_cast<double>(W), std::ceil(static_cast<double>(x2 + mx))));
  const int ey = static_cast<int>(std::min(static_cast<double>(H), std::ceil(static_cast<double>(y2 + my))));
  const int rw = ex - ox, rh = ey - oy;
  if (rw < 12 || rh < 12) return false;
  const cv::Mat patch = frame_bgr(cv::Rect(ox, oy, rw, rh));
  cv::Mat bgr[3];
  cv::split(patch, bgr);
  cv::Mat V8 = cv::max(cv::max(bgr[0], bgr[1]), bgr[2]);
  cv::Mat mn8 = cv::min(cv::min(bgr[0], bgr[1]), bgr[2]);
  const double v99 = percentile_u8(V8, 99.0);
  const double vmin = std::max(60.0, 0.30 * v99);
  // 主导色：亮且饱和像素的 B/R 均值（蓝屏 B 占优，红屏 R 占优）
  double sb = 0.0, sr = 0.0;
  int ncol = 0;
  for (int y = 0; y < rh; ++y) {
    const uchar* bp = bgr[0].ptr<uchar>(y);
    const uchar* rp = bgr[2].ptr<uchar>(y);
    const uchar* vp = V8.ptr<uchar>(y);
    const uchar* mp = mn8.ptr<uchar>(y);
    for (int x = 0; x < rw; ++x) {
      const float v = static_cast<float>(vp[x]);
      const float sat = static_cast<float>(vp[x] - mp[x]) /
                        static_cast<float>(std::max(1, static_cast<int>(vp[x])));
      if (v >= vmin && sat >= 0.60f) { sb += bp[x]; sr += rp[x]; ++ncol; }
    }
  }
  if (ncol < 10) return false;
  const bool blue = sb > sr;
  cv::Mat raw(rh, rw, CV_8U);
  for (int y = 0; y < rh; ++y) {
    const uchar* bp = bgr[0].ptr<uchar>(y);
    const uchar* gp = bgr[1].ptr<uchar>(y);
    const uchar* rp = bgr[2].ptr<uchar>(y);
    const uchar* vp = V8.ptr<uchar>(y);
    const uchar* mp = mn8.ptr<uchar>(y);
    uchar* dst = raw.ptr<uchar>(y);
    for (int x = 0; x < rw; ++x) {
      const float v = static_cast<float>(vp[x]);
      const float mnv = static_cast<float>(mp[x]);
      const float sat = (v - mnv) / std::max(1.0f, v);
      bool ok = (v >= vmin && sat >= 0.60f);
      if (ok) ok = blue ? (bp[x] >= gp[x] && bp[x] >= rp[x]) : (rp[x] >= gp[x] && rp[x] >= bp[x]);
      dst[x] = ok ? 255 : 0;
    }
  }
  const int k = (std::min(rh, rw) < 60) ? 3 : ((std::min(rh, rw) < 160) ? 5 : 7);
  cv::Mat mask;
  cv::morphologyEx(raw, mask, cv::MORPH_CLOSE, cv::Mat::ones(k, k, CV_8U));
  cv::morphologyEx(mask, mask, cv::MORPH_OPEN, cv::Mat::ones(2, 2, CV_8U));
  std::vector<std::vector<cv::Point>> cnts;
  cv::findContours(mask, cnts, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
  std::vector<std::pair<double, size_t>> order;
  order.reserve(cnts.size());
  for (size_t i = 0; i < cnts.size(); ++i) order.emplace_back(cv::contourArea(cnts[i]), i);
  std::stable_sort(order.begin(), order.end(),
                   [](const std::pair<double, size_t>& a, const std::pair<double, size_t>& b) {
                     return a.first > b.first;
                   });
  const double roi_area = static_cast<double>(rw) * rh;
  // 检测框（patch 坐标）与中心：断环兜底只在 quad 中心落在框附近时触发
  const int bx0p = static_cast<int>(std::floor(static_cast<double>(std::max(0.f, x1)))) - ox;
  const int by0p = static_cast<int>(std::floor(static_cast<double>(std::max(0.f, y1)))) - oy;
  const int bx1p = static_cast<int>(std::ceil(static_cast<double>(std::min(static_cast<float>(W), x2)))) - ox;
  const int by1p = static_cast<int>(std::ceil(static_cast<double>(std::min(static_cast<float>(H), y2)))) - oy;
  const float bb_cx = 0.5f * (x1 + x2) - static_cast<float>(ox);
  const float bb_cy = 0.5f * (y1 + y2) - static_cast<float>(oy);
  // 严格轮廓路径不变：fill∈[0.55,1.35] 直接返回（评分公式也不变）。
  // fill∈[0.22,0.55) 记为“断环”候选：外圈亮芯过曝把环打断后，外轮廓面积只剩亮带的一部分
  // （官方 blue3m f_000/f_001/f_002/f_006/f_008/f_011/f_021 实测 fill 0.27~0.53）。
  const double kBrokenFillMin = 0.22;
  bool have_broken = false;
  double broken_fill = 0.0;
  for (const auto& oi : order) {
    const double a = oi.first;
    if (a < std::max(24.0, 0.03 * roi_area)) break;
    const std::vector<cv::Point>& c = cnts[oi.second];
    const cv::RotatedRect rr = cv::minAreaRect(c);
    cv::Point2f pts[4];
    rr.points(pts);
    std::array<cv::Point2f, 4> quad = {pts[0], pts[1], pts[2], pts[3]};
    quad = order_quad_rm(quad);
    if (!is_convex(quad)) continue;
    const float qw = 0.5f * (std::hypot(quad[0].x - quad[3].x, quad[0].y - quad[3].y) +
                             std::hypot(quad[1].x - quad[2].x, quad[1].y - quad[2].y));
    const float qh = 0.5f * (std::hypot(quad[0].x - quad[1].x, quad[0].y - quad[1].y) +
                             std::hypot(quad[3].x - quad[2].x, quad[3].y - quad[2].y));
    if (qw < 1.f || qh < 1.f) continue;
    const float asp = qw / qh;
    if (asp < 0.50f || asp > 2.0f) continue;
    const double qa = quad_area(quad);
    if (qa <= 1.0) continue;
    const double fill = a / qa;
    if (fill < kBrokenFillMin || fill > 1.35) continue;
    cv::Mat qm = cv::Mat::zeros(rh, rw, CV_8U);
    std::vector<cv::Point> qpts;
    qpts.reserve(4);
    for (int i = 0; i < 4; ++i) qpts.emplace_back(round_even(quad[i].x), round_even(quad[i].y));
    const std::vector<std::vector<cv::Point>> qpolys = {qpts};
    cv::fillPoly(qm, qpolys, cv::Scalar(1));
    long long inside_n = 0, bright_n = 0;
    for (int y = 0; y < rh; ++y) {
      const uchar* qr = qm.ptr<uchar>(y);
      const uchar* rr2 = raw.ptr<uchar>(y);
      for (int x = 0; x < rw; ++x) {
        if (!qr[x]) continue;
        ++inside_n;
        if (rr2[x]) ++bright_n;
      }
    }
    const double sat_frac = static_cast<double>(bright_n) / static_cast<double>(std::max(1LL, inside_n));
    if (sat_frac < 0.06) continue;
    if (fill >= 0.55) {
      // ---- 严格轮廓路径：评分公式与阈值不变；四角由 minAreaRect 升级为亮环 mask 边线
      // TLS 亚像素拟合（口径仍是亮环外沿，不调用 outer_quad_fit 外扩到屏模块/灰壳）。
      // 拟合失败或面积越界时回退旧 minAreaRect 四角。RM_OWL_QUAD_FIT=0 可旁路对照。 ----
      static const bool use_quad_fit = [] {
        const char* e = std::getenv("RM_OWL_QUAD_FIT");
        return !(e != nullptr && std::strcmp(e, "0") == 0);
      }();
      std::array<cv::Point2f, 4> fitq = quad;
      if (use_quad_fit) {
        std::vector<cv::Point> nz;
        cv::Mat filled = cv::Mat::zeros(rh, rw, CV_8U);
        const std::vector<std::vector<cv::Point>> polys = {c};
        cv::drawContours(filled, polys, 0, cv::Scalar(255), cv::FILLED);
        cv::findNonZero(filled, nz);
        if (nz.size() >= 8) {
          std::vector<cv::Point> hull;
          cv::convexHull(nz, hull);
          cv::Mat hm = cv::Mat::zeros(rh, rw, CV_8U);
          cv::fillConvexPoly(hm, hull, cv::Scalar(255));
          const double qa0 = rm::quadfit::quad_area(quad);
          auto hull_iou = [&](const std::array<cv::Point2f, 4>& q) -> float {
            cv::Mat qm = cv::Mat::zeros(rh, rw, CV_8U);
            std::vector<cv::Point> qp;
            qp.reserve(4);
            for (int i = 0; i < 4; ++i) qp.emplace_back(round_even(q[i].x), round_even(q[i].y));
            cv::fillConvexPoly(qm, qp, cv::Scalar(255));
            const int inter = cv::countNonZero(qm & hm);
            const int uni = cv::countNonZero(qm | hm);
            return uni > 0 ? static_cast<float>(inter) / static_cast<float>(uni) : 0.f;
          };
          float best_iou = hull_iou(quad);   // 旧 minAreaRect 基线：拟合必须严格更贴亮环 mask 才采用
          auto consider = [&](std::array<cv::Point2f, 4> rq) {
            if (!rm::quadfit::is_convex_quad(rq)) return;
            // 边线取最外侧 mask 像素中心，实测略外扩 ~0.15~0.35px；向中心收缩 1% 校正。
            cv::Point2f cen(0.f, 0.f);
            for (int i = 0; i < 4; ++i) cen += rq[i];
            cen *= 0.25f;
            for (int i = 0; i < 4; ++i) rq[i] = cen + 0.99f * (rq[i] - cen);
            const double qa1 = rm::quadfit::quad_area(rq);
            if (!(qa1 > 1.0 && qa1 >= 0.55 * qa0 && qa1 <= 1.60 * qa0)) return;
            const float iou = hull_iou(rq);
            if (iou > best_iou + 1e-4f) {
              best_iou = iou;
              fitq = rq;
            }
          };
          // 候选 1：法向扫描 + TLS（大中目标）；候选 2：凸包顶点分组 + TLS（24~60px 小目标/圆角）。
          consider(rm::quadfit::fit_quad_to_mask(quad, hm, 0.16, 1.0, 64, 0.10, 0.90, 0.60, 1.50));
          consider(rm::quadfit::fit_quad_to_convex_hull(hm, quad, 2));
        }
      }
      const float score = static_cast<float>(0.55 + 0.25 * std::min(1.0, sat_frac * 2.5) +
                                             0.10 * std::min(1.0, fill));
      for (int i = 0; i < 4; ++i) {
        quad[i].x = fitq[i].x + static_cast<float>(ox);
        quad[i].y = fitq[i].y + static_cast<float>(oy);
      }
      if (quad_out) *quad_out = quad;
      if (score_out) *score_out = score;
      if (sat_frac_out) *sat_frac_out = static_cast<float>(sat_frac);
      if (color_out) *color_out = blue ? 1 : 2;
      return true;
    }
    // 断环候选：凸 quad 合格、面积达标、中心在检测框附近（0.60×框尺寸内）
    float qcx = 0.f, qcy = 0.f;
    for (int i = 0; i < 4; ++i) { qcx += quad[i].x; qcy += quad[i].y; }
    qcx *= 0.25f; qcy *= 0.25f;
    if (std::fabs(qcx - bb_cx) > 0.60f * static_cast<float>(std::max(1, bx1p - bx0p)) ||
        std::fabs(qcy - bb_cy) > 0.60f * static_cast<float>(std::max(1, by1p - by0p))) {
      continue;
    }
    if (!have_broken) { have_broken = true; broken_fill = fill; }
  }
  // ---- 兜底：严格轮廓路径无结果时，用“检测框内颜色像素外接方形”生成 LED 方框 ----
  // 覆盖两类失败：(a) 断环 fill 0.22~0.55（have_broken）；(b) 过曝把环打碎成多个小连通域、
  // 单个轮廓面积低于面积门槛（blue3m/f_005：碎块 207~258px < 3% patch 面积）。颜色像素取
  // 饱和度放宽到 0.45 的晕边/暗屏像素，主色通道占优；要求框内颜色像素数 ≥ max(30, 4%×框面积)，
  // 且在其外接框内占比 ≥ 15%（排除散点反光），外接框取方形并加 2px 余量对齐外圈。
  const int fbx0 = std::max(0, std::min(rw - 1, bx0p));
  const int fby0 = std::max(0, std::min(rh - 1, by0p));
  const int fbx1 = std::max(fbx0 + 1, std::min(rw, bx1p));
  const int fby1 = std::max(fby0 + 1, std::min(rh, by1p));
  const double fbox_area = static_cast<double>(fbx1 - fbx0) * (fby1 - fby0);
  int n_col = 0, cx0 = rw, cx1 = -1, cy0 = rh, cy1 = -1;
  for (int y = fby0; y < fby1; ++y) {
    const uchar* bp = bgr[0].ptr<uchar>(y);
    const uchar* gp = bgr[1].ptr<uchar>(y);
    const uchar* rp = bgr[2].ptr<uchar>(y);
    const uchar* vp = V8.ptr<uchar>(y);
    const uchar* mp = mn8.ptr<uchar>(y);
    for (int x = fbx0; x < fbx1; ++x) {
      const float v = static_cast<float>(vp[x]);
      const float satp = (v - static_cast<float>(mp[x])) / std::max(1.0f, v);
      if (v < vmin || satp < 0.45f) continue;
      const bool dom = blue ? (bp[x] >= gp[x] && bp[x] >= rp[x]) : (rp[x] >= gp[x] && rp[x] >= bp[x]);
      if (!dom) continue;
      ++n_col;
      if (x < cx0) cx0 = x;
      if (x > cx1) cx1 = x;
      if (y < cy0) cy0 = y;
      if (y > cy1) cy1 = y;
    }
  }
  if (n_col >= std::max(30.0, 0.04 * fbox_area) && cx1 >= cx0 && cy1 >= cy0) {
    const int cw = cx1 - cx0 + 1, ch = cy1 - cy0 + 1;
    if (static_cast<double>(n_col) >= 0.15 * static_cast<double>(cw) * ch) {
      const float side = static_cast<float>(std::max(cw, ch)) + 2.0f;
      const float ccx = 0.5f * static_cast<float>(cx0 + cx1 + 1);
      const float ccy = 0.5f * static_cast<float>(cy0 + cy1 + 1);
      float qx0 = ccx - side * 0.5f, qy0 = ccy - side * 0.5f;
      float qx1 = ccx + side * 0.5f, qy1 = ccy + side * 0.5f;
      const float qx0c = std::max(0.f, qx0), qy0c = std::max(0.f, qy0);
      const float qx1c = std::min(static_cast<float>(rw), qx1);
      const float qy1c = std::min(static_cast<float>(rh), qy1);
      const float side_eff = std::min(qx1c - qx0c, qy1c - qy0c);
      if (side_eff >= 8.0f) {
        const float ccx2 = 0.5f * (qx0c + qx1c), ccy2 = 0.5f * (qy0c + qy1c);
        qx0 = std::max(0.f, ccx2 - side_eff * 0.5f);
        qy0 = std::max(0.f, ccy2 - side_eff * 0.5f);
        qx1 = std::min(static_cast<float>(rw), ccx2 + side_eff * 0.5f);
        qy1 = std::min(static_cast<float>(rh), ccy2 + side_eff * 0.5f);
        // TL, BL, BR, TR（与 order_quad_rm 输出顺序一致）
        std::array<cv::Point2f, 4> quad = {cv::Point2f(qx0, qy0), cv::Point2f(qx0, qy1),
                                           cv::Point2f(qx1, qy1), cv::Point2f(qx1, qy0)};
        const int ix0 = std::max(0, static_cast<int>(std::lround(static_cast<double>(qx0))));
        const int iy0 = std::max(0, static_cast<int>(std::lround(static_cast<double>(qy0))));
        const int ix1 = std::min(rw, static_cast<int>(std::lround(static_cast<double>(qx1))));
        const int iy1 = std::min(rh, static_cast<int>(std::lround(static_cast<double>(qy1))));
        long long inside_n = 0, bright_n = 0;
        for (int y = iy0; y < iy1; ++y) {
          const uchar* rr2 = raw.ptr<uchar>(y);
          for (int x = ix0; x < ix1; ++x) {
            ++inside_n;
            if (rr2[x]) ++bright_n;
          }
        }
        const double sat_frac = static_cast<double>(bright_n) / static_cast<double>(std::max(1LL, inside_n));
        const double fill_b = have_broken ? broken_fill : 0.30;
        const float score = static_cast<float>(0.55 + 0.25 * std::min(1.0, sat_frac * 2.5) +
                                               0.10 * std::min(1.0, fill_b + 0.25));
        for (int i = 0; i < 4; ++i) {
          quad[i].x += static_cast<float>(ox);
          quad[i].y += static_cast<float>(oy);
        }
        if (quad_out) *quad_out = quad;
        if (score_out) *score_out = score;
        if (sat_frac_out) *sat_frac_out = static_cast<float>(sat_frac);
        if (color_out) *color_out = blue ? 1 : 2;
        return true;
      }
    }
  }
  return false;
}

// refine_in_box 的 dot_matrix（彩色面板）路径（hint 专用）。
std::vector<RefinedTarget> refine_in_box_target(const cv::Mat& frame_bgr, const float bbox[4],
                                                const std::string& target, bool subpixel,
                                                int max_out = 3) {
  std::vector<RefinedTarget> out;
  const int H = frame_bgr.rows, W = frame_bgr.cols;
  const float x1 = bbox[0], y1 = bbox[1], x2 = bbox[2], y2 = bbox[3];
  const float bw = x2 - x1, bh = y2 - y1;
  if (bw < 3.f || bh < 3.f) return out;
  // ROI 外扩 15%（至少 8px）→ 原图坐标，与 armor 路径一致
  const float mx = std::max(8.f, 0.15f * bw);
  const float my = std::max(8.f, 0.15f * bh);
  const int ox = static_cast<int>(std::max(0.0, std::floor(static_cast<double>(x1 - mx))));
  const int oy = static_cast<int>(std::max(0.0, std::floor(static_cast<double>(y1 - my))));
  const int ex = static_cast<int>(std::min(static_cast<double>(W), std::ceil(static_cast<double>(x2 + mx))));
  const int ey = static_cast<int>(std::min(static_cast<double>(H), std::ceil(static_cast<double>(y2 + my))));
  const int rw = ex - ox, rh = ey - oy;
  if (rw < 14 || rh < 14) return out;
  const cv::Mat roi = frame_bgr(cv::Rect(ox, oy, rw, rh));
  const double s = std::min(1.0, 256.0 / static_cast<double>(std::max(rw, rh)));
  const int sw = std::max(16, round_even(rw * s));
  const int sh = std::max(16, round_even(rh * s));
  cv::Mat roi_s;
  if (sw != rw || sh != rh) cv::resize(roi, roi_s, cv::Size(sw, sh), 0, 0, cv::INTER_LINEAR);
  else roi_s = roi;
  const float sx = static_cast<float>(sw) / static_cast<float>(rw);
  const float sy = static_cast<float>(sh) / static_cast<float>(rh);
  auto to_orig = [&](const std::array<cv::Point2f, 4>& pts) {
    std::array<cv::Point2f, 4> r;
    for (int i = 0; i < 4; ++i) {
      r[i] = cv::Point2f(pts[i].x / sx + static_cast<float>(ox),
                         pts[i].y / sy + static_cast<float>(oy));
    }
    return r;
  };
  const float min_s = std::max(1e-3f, std::min(sx, sy));

  if (target == "dot_matrix") {
    for (const auto& pc : find_panel_scaled(roi_s, 2)) {
      const std::array<cv::Point2f, 4> quad_full = to_orig(pc.quad);
      const auto bx = box_of_quad(quad_full);
      const float qpad = std::max(12.f, 0.04f * std::max(bx[2] - bx[0], bx[3] - bx[1]));
      const int px1 = static_cast<int>(std::max(0.0, std::floor(static_cast<double>(bx[0] - qpad))));
      const int py1 = static_cast<int>(std::max(0.0, std::floor(static_cast<double>(bx[1] - qpad))));
      const int px2 = static_cast<int>(std::min(static_cast<double>(W), std::ceil(static_cast<double>(bx[2] + qpad))));
      const int py2 = static_cast<int>(std::min(static_cast<double>(H), std::ceil(static_cast<double>(bx[3] + qpad))));
      if (px2 - px1 < 12 || py2 - py1 < 12) continue;
      const cv::Mat patch = frame_bgr(cv::Rect(px1, py1, px2 - px1, py2 - py1));
      cv::Mat pb[3];
      cv::split(patch, pb);
      cv::Mat pV = cv::max(cv::max(pb[0], pb[1]), pb[2]);
      cv::Mat pmn = cv::min(cv::min(pb[0], pb[1]), pb[2]);
      cv::Mat pC;
      cv::subtract(pV, pmn, pC);
      std::array<cv::Point2f, 4> ql;
      for (int i = 0; i < 4; ++i) {
        ql[i] = cv::Point2f(quad_full[i].x - static_cast<float>(px1),
                            quad_full[i].y - static_cast<float>(py1));
      }
      std::array<cv::Point2f, 4> ref = ql;
      if (subpixel) {
        const float panel_radius = std::min(14.0f, std::max(3.5f, 1.6f / min_s));
        cv::Mat Cp_f;
        pC.convertTo(Cp_f, CV_32F);
        ref = refine_quad_subpixel(Cp_f, ql, panel_radius, 14, 2);
      }
      const double ql_area = quad_area(ql), ref_area = quad_area(ref);
      if (!is_convex(ref) || !(0.55 * ql_area <= ref_area && ref_area <= 1.6 * ql_area)) ref = ql;
      std::array<cv::Point2f, 4> quad_ref = ref;
      for (int i = 0; i < 4; ++i) {
        quad_ref[i].x += static_cast<float>(px1);
        quad_ref[i].y += static_cast<float>(py1);
      }
      const double area_full = quad_area(quad_ref);
      if (area_full < 0.04 * static_cast<double>(rw) * rh) continue;
      RefinedTarget rt;
      rt.type = "dot_matrix";
      rt.quad = quad_ref;
      rt.score = static_cast<float>(0.55 + 0.25 * std::min(1.0, pc.sat_frac) +
                                    0.10 * std::max(0.0, std::min(1.0, pc.fill)));
      rt.method = subpixel ? "color_panel+subpixel" : "color_panel+contour";
      rt.area_px = static_cast<float>(area_full);
      out.push_back(rt);
    }
    if (out.empty()) {
      // 2027 新暗底 LED 方屏：旧的彩色高饱和面板路径不适用（只有边框+数字亮），
      // 改走 LED 方形精修（minAreaRect 四角）。
      std::array<cv::Point2f, 4> q;
      float sc = 0.f, sf = 0.f;
      int lc = 0;
      if (refine_led_square_in_box(frame_bgr, bbox, &q, &sc, &sf, &lc)) {
        RefinedTarget rt;
        rt.type = "dot_matrix";
        rt.quad = q;
        rt.score = sc;
        rt.method = "led_square+contour";
        rt.area_px = static_cast<float>(quad_area(q));
        rt.led_color = lc;
        out.push_back(rt);
      }
    }
    if (!out.empty()) {
      std::stable_sort(out.begin(), out.end(),
                       [](const RefinedTarget& a, const RefinedTarget& b) { return a.score > b.score; });
      if (static_cast<int>(out.size()) > max_out) out.resize(static_cast<size_t>(max_out));
    }
    return out;
  }

  return out;
}

// ------------------------------------------------------------------ 灯条颜色分类
enum class LightColor { kUnknown = 0, kBlue = 1, kRed = 2 };

// 只采灯条内部（向中心收缩 18% 避开边缘混色与背景；不采光晕/内板，避免场馆红蓝灯光干扰）。
// 只看彩度 chroma=max-min >= 24 的像素（过曝白芯 chroma 小，不参与），按 chroma 加权累计
// B-R 均值与 B>R 权重占比；信号足够强才判定，否则返回 unknown 并丢弃该检测。
LightColor classify_armor_color(const cv::Mat& frame_bgr,
                                const std::array<cv::Point2f, 4>& bar_left,
                                const std::array<cv::Point2f, 4>& bar_right,
                                float* signal_out, float* frac_pos_out, int* ncol_out,
                                int* ntot_out) {
  const int W = frame_bgr.cols, H = frame_bgr.rows;
  double sum_w = 0.0, sum_bw = 0.0, sum_rw = 0.0, sum_posw = 0.0;
  int ncol = 0, ntot = 0;

  auto add_bar = [&](const std::array<cv::Point2f, 4>& c) {
    cv::Point2f cen(0.f, 0.f);
    for (int k = 0; k < 4; ++k) cen += c[k];
    cen *= 0.25f;
    std::array<cv::Point2f, 4> ic;
    for (int k = 0; k < 4; ++k) ic[k] = cen + (c[k] - cen) * 0.82f;
    float xmin = ic[0].x, xmax = ic[0].x, ymin = ic[0].y, ymax = ic[0].y;
    for (int k = 1; k < 4; ++k) {
      xmin = std::min(xmin, ic[k].x); xmax = std::max(xmax, ic[k].x);
      ymin = std::min(ymin, ic[k].y); ymax = std::max(ymax, ic[k].y);
    }
    const int x0 = std::max(0, std::min(W - 1, static_cast<int>(std::floor(xmin))));
    const int y0 = std::max(0, std::min(H - 1, static_cast<int>(std::floor(ymin))));
    const int x1 = std::max(0, std::min(W - 1, static_cast<int>(std::ceil(xmax))));
    const int y1 = std::max(0, std::min(H - 1, static_cast<int>(std::ceil(ymax))));
    const int bw = x1 - x0 + 1, bh = y1 - y0 + 1;
    if (bw < 2 || bh < 2) return;
    cv::Mat mask = cv::Mat::zeros(bh, bw, CV_8U);
    std::vector<cv::Point> poly;
    poly.reserve(4);
    for (int k = 0; k < 4; ++k) {
      poly.emplace_back(static_cast<int>(std::lround(ic[k].x - x0)),
                        static_cast<int>(std::lround(ic[k].y - y0)));
    }
    const std::vector<std::vector<cv::Point>> polys = {poly};
    cv::fillPoly(mask, polys, cv::Scalar(1));
    for (int y = 0; y < bh; ++y) {
      const uchar* mrow = mask.ptr<uchar>(y);
      const cv::Vec3b* prow = frame_bgr.ptr<cv::Vec3b>(y0 + y);
      for (int x = 0; x < bw; ++x) {
        if (!mrow[x]) continue;
        ++ntot;
        const cv::Vec3b& p = prow[x0 + x];
        const int b = p[0], g = p[1], r = p[2];
        const int mx = std::max(b, std::max(g, r));
        const int mn = std::min(b, std::min(g, r));
        const int chroma = mx - mn;
        if (chroma < 24) continue;
        const double wgt = static_cast<double>(chroma);
        sum_w += wgt;
        sum_bw += static_cast<double>(b) * wgt;
        sum_rw += static_cast<double>(r) * wgt;
        if (b > r) sum_posw += wgt;
        ++ncol;
      }
    }
  };

  add_bar(bar_left);
  add_bar(bar_right);
  if (signal_out) *signal_out = 0.f;
  if (frac_pos_out) *frac_pos_out = 0.f;
  if (ncol_out) *ncol_out = ncol;
  if (ntot_out) *ntot_out = ntot;
  if (ncol < 8 || sum_w <= 0.0) return LightColor::kUnknown;
  const double signal = (sum_bw - sum_rw) / sum_w;
  const double frac_pos = sum_posw / sum_w;
  if (signal_out) *signal_out = static_cast<float>(signal);
  if (frac_pos_out) *frac_pos_out = static_cast<float>(frac_pos);
  if (signal > 12.0 && frac_pos > 0.62) return LightColor::kBlue;
  if (signal < -12.0 && frac_pos < 0.38) return LightColor::kRed;
  return LightColor::kUnknown;
}

// ------------------------------------------------------------------ TensorRT logger
// ------------------------------------------------------------------ MD5（校验文本 embedding，防 Q 相同的替换短窗口读串）
class Md5 {
 public:
  void update(const void* data, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    total_ += len;
    while (len > 0) {
      const size_t take = std::min<size_t>(64 - buflen_, len);
      std::memcpy(buf_ + buflen_, p, take);
      buflen_ += take;
      p += take;
      len -= take;
      if (buflen_ == 64) {
        transform(buf_);
        buflen_ = 0;
      }
    }
  }
  std::string final_hex() {
    const uint64_t bits = total_ * 8;
    const uint8_t pad = 0x80;
    update(&pad, 1);
    const uint8_t zero = 0;
    while (buflen_ != 56) update(&zero, 1);
    uint8_t len_bytes[8];
    for (int i = 0; i < 8; ++i) len_bytes[i] = static_cast<uint8_t>((bits >> (8 * i)) & 0xff);
    update(len_bytes, 8);
    static const char kHex[] = "0123456789abcdef";
    std::string out(32, '0');
    for (int i = 0; i < 4; ++i) {
      for (int b = 0; b < 4; ++b) {
        const uint8_t byte = static_cast<uint8_t>((state_[i] >> (8 * b)) & 0xff);
        out[static_cast<size_t>((i * 4 + b) * 2)] = kHex[byte >> 4];
        out[static_cast<size_t>((i * 4 + b) * 2 + 1)] = kHex[byte & 0x0f];
      }
    }
    return out;
  }

 private:
  static uint32_t rotl(uint32_t x, uint32_t c) { return (x << c) | (x >> (32 - c)); }
  void transform(const uint8_t block[64]) {
    static const uint32_t kS[64] = {
        7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22,
        5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20,
        4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
        6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21};
    static const uint32_t kK[64] = {
        0xd76aa478u, 0xe8c7b756u, 0x242070dbu, 0xc1bdceeeu,
        0xf57c0fafu, 0x4787c62au, 0xa8304613u, 0xfd469501u,
        0x698098d8u, 0x8b44f7afu, 0xffff5bb1u, 0x895cd7beu,
        0x6b901122u, 0xfd987193u, 0xa679438eu, 0x49b40821u,
        0xf61e2562u, 0xc040b340u, 0x265e5a51u, 0xe9b6c7aau,
        0xd62f105du, 0x02441453u, 0xd8a1e681u, 0xe7d3fbc8u,
        0x21e1cde6u, 0xc33707d6u, 0xf4d50d87u, 0x455a14edu,
        0xa9e3e905u, 0xfcefa3f8u, 0x676f02d9u, 0x8d2a4c8au,
        0xfffa3942u, 0x8771f681u, 0x6d9d6122u, 0xfde5380cu,
        0xa4beea44u, 0x4bdecfa9u, 0xf6bb4b60u, 0xbebfbc70u,
        0x289b7ec6u, 0xeaa127fau, 0xd4ef3085u, 0x04881d05u,
        0xd9d4d039u, 0xe6db99e5u, 0x1fa27cf8u, 0xc4ac5665u,
        0xf4292244u, 0x432aff97u, 0xab9423a7u, 0xfc93a039u,
        0x655b59c3u, 0x8f0ccc92u, 0xffeff47du, 0x85845dd1u,
        0x6fa87e4fu, 0xfe2ce6e0u, 0xa3014314u, 0x4e0811a1u,
        0xf7537e82u, 0xbd3af235u, 0x2ad7d2bbu, 0xeb86d391u};
    uint32_t M[16];
    for (int i = 0; i < 16; ++i) {
      M[i] = static_cast<uint32_t>(block[i * 4]) |
             (static_cast<uint32_t>(block[i * 4 + 1]) << 8) |
             (static_cast<uint32_t>(block[i * 4 + 2]) << 16) |
             (static_cast<uint32_t>(block[i * 4 + 3]) << 24);
    }
    uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
    for (int i = 0; i < 64; ++i) {
      uint32_t f = 0, g = 0;
      if (i < 16) { f = (b & c) | (~b & d); g = static_cast<uint32_t>(i); }
      else if (i < 32) { f = (d & b) | (~d & c); g = static_cast<uint32_t>((5 * i + 1) & 15); }
      else if (i < 48) { f = b ^ c ^ d; g = static_cast<uint32_t>((3 * i + 5) & 15); }
      else { f = c ^ (b | ~d); g = static_cast<uint32_t>((7 * i) & 15); }
      const uint32_t tmp = d;
      d = c;
      c = b;
      b = b + rotl(a + f + kK[i] + M[g], kS[i]);
      a = tmp;
    }
    state_[0] += a; state_[1] += b; state_[2] += c; state_[3] += d;
  }
  uint32_t state_[4] = {0x67452301u, 0xefcdab89u, 0x98badcfeu, 0x10325476u};
  uint64_t total_ = 0;
  uint8_t buf_[64] = {0};
  size_t buflen_ = 0;
};

std::string md5_hex(const void* data, size_t len) {
  Md5 m;
  m.update(data, len);
  return m.final_hex();
}

// ------------------------------------------------------------------ TensorRT logger
class TrtLogger : public nvinfer1::ILogger {
 public:
  void log(Severity sev, const char* msg) noexcept override {
    if (sev == Severity::kERROR || sev == Severity::kWARNING) {
      std::cerr << "[OWL-TRT] " << msg << std::endl;
    }
  }
};
TrtLogger g_owl_logger;

}  // namespace

// ------------------------------------------------------------------ Impl
struct OwlDetector::Impl {
  struct TensorBuf {
    std::string name;
    std::vector<int64_t> dims;
    size_t bytes = 0;
    void* dev = nullptr;
    float* host = nullptr;
    float* host2 = nullptr;   // 异步流水第 2 槽的 pinned 输出
  };

  std::string engine_path;
  std::string meta_path;
  std::string embed_path;
  std::string yaml_path;
  std::string prompt_mode;
  int active_prompt = -1;
  int prompt_total = 0;
  float yaml_threshold = kDefaultThreshold;

  nvinfer1::IRuntime* runtime = nullptr;
  nvinfer1::ICudaEngine* engine = nullptr;
  nvinfer1::IExecutionContext* context = nullptr;
  cudaStream_t stream = nullptr;

  std::string input_name;
  int in_c = 3, in_h = 0, in_w = 0;
  size_t in_elems = 0, in_bytes = 0;
  float* dev_in = nullptr;
  float* host_in = nullptr;
  float* host_in2 = nullptr;   // 异步流水第 2 槽的 pinned 输入
  std::vector<TensorBuf> outputs;

  // 异步流水（CPU 预处理/后处理 与 GPU 推理重叠）：
  //   submit_async 用空闲槽的 host_in 做预处理并入队 H2D→K→D2H，立即返回；
  //   collect_async 按提交顺序等最早一帧完成（事件），做后处理返回结果。
  //   device 侧（dev_in / outputs[].dev）只有一份：入队和 D2H 都在同一个 CUDA stream
  //   上顺序执行，前一帧的 kernel/D2H 完成后下一帧的 H2D 才会覆盖 device 缓冲；
  //   host 侧必须双槽（GPU 还在读第 1 槽的 host_in 时，CPU 已经可以准备第 2 槽）。
  static constexpr int kPipeSlots = 2;
  cudaEvent_t ev_start[kPipeSlots] = {nullptr, nullptr};
  cudaEvent_t ev_done[kPipeSlots] = {nullptr, nullptr};
  struct PipeSlot {
    bool failed = false;
    bool dump_outputs = false;
    const unsigned char* bgr = nullptr;
    int width = 0, height = 0, step = 0;
    int nw = 0, nh = 0, left = 0, top = 0;
    FocusRoi focus;          // 本帧送给 OWL 的聚焦 ROI（空 = 整图）
    bool has_green = false;  // green_tape：submit 阶段缓存的 HSV 几何候选（postprocess 直接使用，
    green_tape::Candidate green_cand;   // 不再重复跑一遍全图 green_tape::detect）
    float conf_floor = 0.f;
    float pre_ms = 0.f;
    double t_enq_ms = 0.0;
  };
  PipeSlot pipe[kPipeSlots];
  int pipe_head = 0;
  int pipe_tail = 0;
  int pipe_count = 0;
  unsigned long long submitted_frames = 0;

  const float* ce_host = nullptr;
  const float* shift_host = nullptr;
  const float* scale_host = nullptr;
  const float* boxes_host = nullptr;
  int num_boxes = 0;
  int embed_dim = 0;

  std::vector<std::string> prompts;
  std::vector<float> thresholds;
  std::vector<float> text_embeds;   // 仅生效行 [D] raw
  std::vector<float> te_norm;       // 仅生效行 [D] L2 归一化
  std::vector<std::string> all_prompts;   // 完整组（与 bin 行一一对应）
  std::vector<float> all_embeds;          // 完整 [Q,D] raw（运行时切行用）
  float nms_iou = kDefaultNmsIou;
  float max_area_frac = kDefaultMaxAreaFrac;
  int min_box_px = kDefaultMinBoxPx;
  int max_props = kDefaultMaxProps;
  int max_targets = kDefaultMaxTargets;
  bool subpixel = false;
  bool led_square = true;   // 2027 方形 LED 屏快速通道（YAML target_filter.targets.<target>.led_square）
  bool ok = false;
  unsigned long long frames = 0;

  // 启动时一次性校验并换入的生效配置（不再热重载）
  struct TextState {
    std::vector<std::string> prompts;
    std::vector<float> thresholds;
    std::vector<float> text_embeds;
    std::vector<float> te_norm;
    std::vector<std::string> all_prompts;
    std::vector<float> all_embeds;
    std::string prompt_mode;
    int active_prompt = -1;
    int prompt_total = 0;
    float prompt_threshold = kDefaultThreshold;
    float nms_iou = kDefaultNmsIou;
    float max_area_frac = kDefaultMaxAreaFrac;
    int min_box_px = kDefaultMinBoxPx;
    int max_props = kDefaultMaxProps;
    int max_targets = kDefaultMaxTargets;
    bool subpixel = false;
    std::string embed_md5;
  };
  mutable std::mutex state_mu;
  std::string active_md5;

  ~Impl() { release(); }

  void release() {
    for (int i = 0; i < kPipeSlots; ++i) {
      if (ev_start[i]) { cudaEventDestroy(ev_start[i]); ev_start[i] = nullptr; }
      if (ev_done[i]) { cudaEventDestroy(ev_done[i]); ev_done[i] = nullptr; }
    }
    if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
    if (dev_in) { cudaFree(dev_in); dev_in = nullptr; }
    if (host_in) { cudaFreeHost(host_in); host_in = nullptr; }
    if (host_in2) { cudaFreeHost(host_in2); host_in2 = nullptr; }
    for (auto& t : outputs) {
      if (t.dev) { cudaFree(t.dev); t.dev = nullptr; }
      if (t.host) { cudaFreeHost(t.host); t.host = nullptr; }
      if (t.host2) { cudaFreeHost(t.host2); t.host2 = nullptr; }
    }
    outputs.clear();
    pipe_head = pipe_tail = pipe_count = 0;
    submitted_frames = 0;
    for (auto& s : pipe) s = PipeSlot();
    delete context; context = nullptr;
    delete engine; engine = nullptr;
    delete runtime; runtime = nullptr;
    ce_host = shift_host = scale_host = boxes_host = nullptr;
    ok = false;
  }

  bool fail(const std::string& msg) {
    std::cerr << "[owl][error] " << msg << std::endl;
    return false;
  }

  void apply_state(TextState&& st) {
    std::lock_guard<std::mutex> lk(state_mu);
    prompts = std::move(st.prompts);
    thresholds = std::move(st.thresholds);
    text_embeds = std::move(st.text_embeds);
    te_norm = std::move(st.te_norm);
    all_prompts = std::move(st.all_prompts);
    all_embeds = std::move(st.all_embeds);
    prompt_mode = std::move(st.prompt_mode);
    active_prompt = st.active_prompt;
    prompt_total = st.prompt_total;
    yaml_threshold = st.prompt_threshold;
    nms_iou = st.nms_iou;
    max_area_frac = st.max_area_frac;
    min_box_px = st.min_box_px;
    max_props = st.max_props;
    max_targets = st.max_targets;
    subpixel = st.subpixel;
    active_md5 = std::move(st.embed_md5);
  }

  // 运行时切行：只改生效行（prompts/thresholds 各 1 条、text_embeds/te_norm 512 float）。
  // 必须在 detection 线程调用（与 detect/submit/collect 串行），调用前清空在途帧。
  bool switch_prompt_row(int row) {
    std::string text;
    int total = 0;
    {
      std::lock_guard<std::mutex> lk(state_mu);
      if (!ok) return false;
      total = prompt_total;
      if (row < 0 || row >= prompt_total) return false;
      const size_t dim = static_cast<size_t>(embed_dim);
      if (all_prompts.size() != static_cast<size_t>(prompt_total) ||
          all_embeds.size() != static_cast<size_t>(prompt_total) * dim) {
        return false;
      }
      if (row != active_prompt) {
        std::vector<float> raw(dim), norm(dim);
        std::memcpy(raw.data(), all_embeds.data() + static_cast<size_t>(row) * dim,
                    dim * sizeof(float));
        double sum = 0.0;
        for (size_t k = 0; k < dim; ++k) sum += static_cast<double>(raw[k]) * raw[k];
        const float inv = 1.0f / (static_cast<float>(std::sqrt(sum)) + 1e-6f);
        for (size_t k = 0; k < dim; ++k) norm[k] = raw[k] * inv;
        text_embeds.swap(raw);
        te_norm.swap(norm);
        prompts = {all_prompts[static_cast<size_t>(row)]};
        active_prompt = row;
      }
      text = prompts.empty() ? std::string() : prompts[0];
    }
    std::cout << "  [owl] prompt_switch active_row=" << row << "/" << total
              << " prompt=\"" << text << "\"" << std::endl;
    return true;
  }

  bool read_and_validate_text(const std::string& js, const std::vector<std::string>& yaml_prompts,
                              int prompt_index, float prompt_threshold, const std::string& target,
                              TextState* out, std::string* err) const {
    auto bad = [&](const std::string& m) {
      if (err) *err = m;
      return false;
    };
    if (js.empty()) return bad("元数据为空");
    std::string mode;
    if (!json_get_string(js, "mode", &mode)) return bad("缺少 mode");
    if (mode != target) {
      return bad("json mode=" + mode + " 与所选检测目标 target=" + target +
                 " 不一致（需要 owl_text_" + target + ".json）");
    }
    std::vector<std::string> pr;
    if (!json_get_string_array(js, "prompts", &pr) || pr.empty()) {
      return bad("json 缺少 prompts 数组或为空（请重新生成 owl_text_" + target + ".bin/.json）");
    }
    if (pr != yaml_prompts) {
      std::ostringstream os;
      os << "model.prompts." << target << " 与 json 的 prompts 不一致（yaml " << yaml_prompts.size()
         << " 条 / json " << pr.size()
         << " 条）：请用 tools/owl_prompt.py --target " << target
         << " 或 tools/gen_owl_text_embed.py 重新生成 bin/json"
         << "（yaml=" << yaml_path << " meta=" << meta_path << "）";
      return bad(os.str());
    }
    for (const auto& p : pr) {
      if (p.empty()) return bad("prompts 里有空字符串");
    }
    const size_t q = pr.size();
    if (prompt_index < 0 || static_cast<size_t>(prompt_index) >= q) {
      return bad("model.prompt=" + std::to_string(prompt_index) + " 越界（有效范围 0.." +
                 std::to_string(q - 1) + "）");
    }
    // json thresholds 仅做结构校验；生效阈值来自 rm_config.yaml 的 model.thresholds.<target>。
    std::vector<double> thr_d;
    if (json_get_number_array(js, "thresholds", &thr_d)) {
      if (thr_d.size() != q) return bad("thresholds 数量与 prompts 不一致");
      for (double v : thr_d) {
        if (!std::isfinite(v) || v <= 0.0 || v >= 1.0) return bad("threshold 超出 (0,1)");
      }
    }
    double dv = 0.0;
    if (json_get_number(js, "embed_dim", &dv)) {
      if (static_cast<int>(dv) != embed_dim) {
        return bad("json embed_dim=" + std::to_string(static_cast<int>(dv)) + " 与 engine 的 embed_dim=" +
                   std::to_string(embed_dim) + " 不一致");
      }
    }
    if (json_get_number(js, "num_prompts", &dv)) {
      if (dv < 0 || static_cast<size_t>(dv) != q) return bad("json num_prompts 与 prompts 数量不一致");
    }

    TextState st;
    st.prompt_mode = target;
    st.active_prompt = prompt_index;
    st.prompt_total = static_cast<int>(q);
    st.prompt_threshold = prompt_threshold;
    st.prompts = {yaml_prompts[static_cast<size_t>(prompt_index)]};
    st.thresholds = {prompt_threshold};
    st.all_prompts = yaml_prompts;
    if (json_get_number(js, "nms_iou", &dv)) {
      if (!(dv > 0.0 && dv < 1.0)) return bad("nms_iou 非法");
      st.nms_iou = static_cast<float>(dv);
    }
    if (json_get_number(js, "max_area_frac", &dv)) {
      if (!(dv > 0.0 && dv <= 1.0)) return bad("max_area_frac 非法");
      st.max_area_frac = static_cast<float>(dv);
    }
    if (json_get_number(js, "min_box_px", &dv)) {
      if (dv < 1.0 || dv > 100000.0) return bad("min_box_px 非法");
      st.min_box_px = static_cast<int>(dv);
    }
    if (json_get_number(js, "max_props", &dv)) {
      if (dv < 1.0 || dv > 256.0) return bad("max_props 非法");
      st.max_props = static_cast<int>(dv);
    }
    if (json_get_number(js, "max_targets", &dv)) {
      if (dv < 1.0 || dv > 256.0) return bad("max_targets 非法");
      st.max_targets = static_cast<int>(dv);
    }
    if (json_get_bool(js, "subpixel", &st.subpixel)) { /* json 开关 */ }
    if (const char* env_sub = std::getenv("RM_OWL_SUBPIXEL")) {
      st.subpixel = (std::string(env_sub) == "1" || std::string(env_sub) == "true");
    }
    std::string expected_md5;
    const bool has_md5 = json_get_string(js, "embed_md5", &expected_md5) && !expected_md5.empty();
    if (!has_md5) return bad("json 缺少 embed_md5，无法校验 embedding：" + meta_path);

    std::ifstream f(embed_path, std::ios::binary | std::ios::ate);
    if (!f) return bad("打不开文本 embedding：" + embed_path);
    const std::streamsize sz = f.tellg();
    const size_t dim = static_cast<size_t>(embed_dim);
    const size_t expect = q * dim * sizeof(float);
    if (sz < 0 || static_cast<size_t>(sz) != expect) {
      std::ostringstream os;
      os << "文本 embedding 大小不匹配：" << embed_path << " 实际 " << sz << " 字节，应为 " << expect
         << "（" << q << "×" << embed_dim << " float32）";
      return bad(os.str());
    }
    std::vector<unsigned char> raw(expect);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(expect));
    if (!f) return bad("读取文本 embedding 失败：" + embed_path);
    const std::string actual_md5 = md5_hex(raw.data(), raw.size());
    std::string exp_lower = expected_md5;
    for (char& ch : exp_lower) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (exp_lower != actual_md5) {
      return bad("embed_md5 不匹配：json=" + expected_md5 + " bin=" + actual_md5);
    }
    st.embed_md5 = actual_md5;
    // 保存完整 [Q,D] raw 供运行时切行，同时算出生效行的 L2 归一化结果。
    const size_t total = q * dim;
    st.all_embeds.resize(total);
    std::memcpy(st.all_embeds.data(), raw.data(), total * sizeof(float));
    st.text_embeds.resize(dim);
    std::memcpy(st.text_embeds.data(),
                st.all_embeds.data() + static_cast<size_t>(prompt_index) * dim,
                dim * sizeof(float));
    st.te_norm.resize(dim);
    double sum = 0.0;
    for (size_t k = 0; k < dim; ++k) sum += static_cast<double>(st.text_embeds[k]) * st.text_embeds[k];
    const float inv = 1.0f / (static_cast<float>(std::sqrt(sum)) + 1e-6f);
    for (size_t k = 0; k < dim; ++k) st.te_norm[k] = st.text_embeds[k] * inv;
    *out = std::move(st);
    return true;
  }

  TensorBuf* find_output(const std::string& name) {
    for (auto& t : outputs) if (t.name == name) return &t;
    return nullptr;
  }

  bool load_engine(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return fail("打不开 OWL engine：" + path);
    std::vector<char> blob((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (blob.empty()) return fail("OWL engine 文件为空：" + path);

    runtime = nvinfer1::createInferRuntime(g_owl_logger);
    if (!runtime) return fail("createInferRuntime 失败");
    engine = runtime->deserializeCudaEngine(blob.data(), blob.size());
    if (!engine) return fail("deserializeCudaEngine 失败（engine 与 TensorRT 版本/芯片是否匹配？）：" + path);
    context = engine->createExecutionContext();
    if (!context) return fail("createExecutionContext 失败");
    if (cudaStreamCreate(&stream) != cudaSuccess) return fail("cudaStreamCreate 失败");
    for (int i = 0; i < kPipeSlots; ++i) {
      if (cudaEventCreate(&ev_start[i]) != cudaSuccess) return fail("cudaEventCreate(start) 失败");
      if (cudaEventCreate(&ev_done[i]) != cudaSuccess) return fail("cudaEventCreate(done) 失败");
    }

    const int n_io = engine->getNbIOTensors();
    for (int i = 0; i < n_io; ++i) {
      const char* name = engine->getIOTensorName(i);
      const auto mode = engine->getTensorIOMode(name);
      const auto dims = engine->getTensorShape(name);
      const auto dtype = engine->getTensorDataType(name);
      size_t elems = 1;
      std::vector<int64_t> dv;
      for (int d = 0; d < dims.nbDims; ++d) { elems *= static_cast<size_t>(dims.d[d]); dv.push_back(dims.d[d]); }
      std::cout << "  [owl] " << (mode == nvinfer1::TensorIOMode::kINPUT ? "in  " : "out ")
                << name << " dims=[";
      for (size_t d = 0; d < dv.size(); ++d) std::cout << (d ? "," : "") << dv[d];
      std::cout << "]" << std::endl;
      if (dtype != nvinfer1::DataType::kFLOAT) return fail(std::string("不支持的张量类型（只支持 float32）：") + name);
      if (mode == nvinfer1::TensorIOMode::kINPUT) {
        if (dv.size() != 4 || dv[0] != 1 || dv[1] != 3) return fail("输入张量形状不是 [1,3,H,W]");
        input_name = name;
        in_c = static_cast<int>(dv[1]);
        in_h = static_cast<int>(dv[2]);
        in_w = static_cast<int>(dv[3]);
        in_elems = elems;
        in_bytes = elems * sizeof(float);
        if (cudaMalloc(reinterpret_cast<void**>(&dev_in), in_bytes) != cudaSuccess)
          return fail("cudaMalloc(input) 失败");
        if (cudaHostAlloc(reinterpret_cast<void**>(&host_in), in_bytes, cudaHostAllocDefault) != cudaSuccess)
          return fail("cudaHostAlloc(input) 失败");
        if (cudaHostAlloc(reinterpret_cast<void**>(&host_in2), in_bytes, cudaHostAllocDefault) != cudaSuccess)
          return fail("cudaHostAlloc(input2) 失败");
      } else {
        TensorBuf tb;
        tb.name = name;
        tb.dims = dv;
        tb.bytes = elems * sizeof(float);
        if (cudaMalloc(&tb.dev, tb.bytes) != cudaSuccess) return fail("cudaMalloc(" + tb.name + ") 失败");
        if (cudaHostAlloc(reinterpret_cast<void**>(&tb.host), tb.bytes, cudaHostAllocDefault) != cudaSuccess)
          return fail("cudaHostAlloc(" + tb.name + ") 失败");
        if (cudaHostAlloc(reinterpret_cast<void**>(&tb.host2), tb.bytes, cudaHostAllocDefault) != cudaSuccess)
          return fail("cudaHostAlloc(" + tb.name + " #2) 失败");
        outputs.push_back(tb);
      }
    }
    if (input_name.empty()) return fail("engine 里没找到输入张量");

    TensorBuf* ce = find_output("image_class_embeds");
    TensorBuf* sh = find_output("logit_shift");
    TensorBuf* sc = find_output("logit_scale");
    TensorBuf* bx = find_output("pred_boxes");
    if (!ce || !sh || !sc || !bx) {
      return fail("engine 输出缺少 image_class_embeds / logit_shift / logit_scale / pred_boxes 之一");
    }
    if (ce->dims.size() != 3 || bx->dims.size() != 3 || bx->dims[2] != 4) return fail("输出张量形状不符合预期");
    num_boxes = static_cast<int>(ce->dims[1]);
    embed_dim = static_cast<int>(ce->dims[2]);
    // logit_shift/logit_scale 形状 [1,256,1] 或 [256] 都接受，按元素个数校验
    size_t sh_elems = 1, sc_elems = 1;
    for (auto d : sh->dims) sh_elems *= static_cast<size_t>(d);
    for (auto d : sc->dims) sc_elems *= static_cast<size_t>(d);
    if (bx->dims[1] != num_boxes || sh_elems != static_cast<size_t>(num_boxes) ||
        sc_elems != static_cast<size_t>(num_boxes)) {
      return fail("输出 proposal 数量不一致");
    }
    ce_host = ce->host;
    shift_host = sh->host;
    scale_host = sc->host;
    boxes_host = bx->host;

    if (!context->setTensorAddress(input_name.c_str(), dev_in)) return fail("setTensorAddress(input) 失败");
    for (auto& t : outputs) {
      if (!context->setTensorAddress(t.name.c_str(), t.dev)) return fail("setTensorAddress(" + t.name + ") 失败");
    }
    std::cout << "  [owl] engine 就绪：input=" << input_name << " [" << in_c << "," << in_h << "," << in_w
              << "]，num_boxes=" << num_boxes << "，embed_dim=" << embed_dim << std::endl;
    return true;
  }

  bool init_text_paths(const std::string& target, std::string* err) {
    namespace fs = std::filesystem;
    const fs::path eng(engine_path);
    const fs::path dir = eng.has_parent_path() ? eng.parent_path() : fs::path(".");
    const std::string base = "owl_text_" + target;
    const char* env_meta = std::getenv("RM_OWL_TEXT_META");
    meta_path = (env_meta && *env_meta) ? std::string(env_meta)
                                        : (dir / (base + ".json")).string();
    std::string js;
    if (!read_text_file(meta_path, &js)) {
      *err = "读不到 OWL 文本元数据：" + meta_path +
             "（当前目标 target=" + target + "，需要与 engine 同目录的 " + base + ".json + " +
             base + ".bin）";
      return false;
    }
    std::string embed_file;
    if (!json_get_string(js, "embed_file", &embed_file)) embed_file = base + ".bin";
    const char* env_embed = std::getenv("RM_OWL_TEXT_EMBED");
    if (env_embed && *env_embed) {
      embed_path = env_embed;
    } else {
      const fs::path ef(embed_file);
      embed_path = ef.is_absolute() ? embed_file : (dir / ef).string();
    }
    return true;
  }

  bool load_text_meta() {
    std::string err;
    const char* env_cfg = std::getenv("RM_OWL_CONFIG");
    yaml_path = (env_cfg && *env_cfg) ? std::string(env_cfg) : std::string("config/rm_config.yaml");
    cfg::Config rcfg;
    if (!rcfg.load(yaml_path)) {
      return fail("读不到 OWL 提示词配置 " + yaml_path + "：" + rcfg.error());
    }
    const std::string cfg_target = rcfg.get_string("model.prompt_mode", "");
    if (cfg_target.empty()) {
      return fail("OWL 配置缺少 model.prompt_mode（armor / green_tape / dot_matrix）：" + yaml_path);
    }
    // 命令行 --target（pipeline/rm_infer/test 会设 RM_OWL_TARGET）优先于 YAML prompt_mode。
    const char* env_target = std::getenv("RM_OWL_TARGET");
    const std::string target = (env_target && *env_target) ? std::string(env_target) : cfg_target;
    auto is_target = [](const std::string& t) {
      return t == "armor" || t == "green_tape" || t == "dot_matrix";
    };
    if (!is_target(target)) {
      return fail("检测目标非法：target=" + target + "（model.prompt_mode=" + cfg_target +
                  "，RM_OWL_TARGET=" + (env_target && *env_target ? std::string(env_target) : std::string("<unset>")) +
                  "；只支持 armor / green_tape / dot_matrix）：" + yaml_path);
    }
    // 2027 新方形 LED 点阵屏通道开关（armor / dot_matrix 各自独立；green_tape 不启用）。
    bool led_sq_cfg = true;
    {
      const std::string lkey = "target_filter.targets." + target + ".led_square";
      if (rcfg.has(lkey)) led_sq_cfg = rcfg.get_bool(lkey, true);
    }
    const std::string pkey = "model.prompts." + target;
    const cfg::Node* pnode = rcfg.get(pkey);
    if (!pnode || !pnode->is_list()) {
      return fail(pkey + " 缺失或不是 YAML 列表（每个目标一组提示词，如 prompts.armor/prompts.green_tape/"
                  "prompts.dot_matrix）：" + yaml_path);
    }
    for (const auto& item : pnode->list) {
      if (!item.is_scalar()) return fail(pkey + " 里有非字符串条目：" + yaml_path);
    }
    const std::vector<std::string> all_prompts = rcfg.get_strings(pkey);
    if (all_prompts.empty()) return fail(pkey + " 为空：" + yaml_path);
    // 每个目标只对应固定条数：armor/green_tape 各 1 条，dot_matrix 2 条（0=Blue / 1=Red）。
    const size_t expected_rows = (target == "dot_matrix") ? 2u : 1u;
    if (all_prompts.size() != expected_rows) {
      std::ostringstream os;
      os << pkey << " 有 " << all_prompts.size() << " 条，但 " << target
         << (target == "dot_matrix" ? " 必须恰好 2 条（0=Blue LED，1=Red LED）"
                                    : " 必须恰好 1 条")
         << "：" << yaml_path;
      return fail(os.str());
    }
    for (size_t i = 0; i < all_prompts.size(); ++i) {
      bool blank = true;
      for (unsigned char c : all_prompts[i]) {
        if (!std::isspace(c)) { blank = false; break; }
      }
      if (blank) {
        return fail(pkey + " 第 " + std::to_string(i) + " 条为空：" + yaml_path);
      }
    }
    // 提示词索引：命令行 --prompt-index（RM_OWL_PROMPT_INDEX）> YAML model.prompt
    int prompt_index = 0;
    const char* env_idx = std::getenv("RM_OWL_PROMPT_INDEX");
    if (env_idx && *env_idx) {
      char* end = nullptr;
      const long v = std::strtol(env_idx, &end, 10);
      if (!end || *end != '\0' || v < 0 || v > 100000) {
        return fail(std::string("RM_OWL_PROMPT_INDEX=") + env_idx + " 非法（需要非负整数）");
      }
      prompt_index = static_cast<int>(v);
    } else {
      if (!rcfg.has("model.prompt")) {
        return fail("缺少 model.prompt（提示词索引从 0 开始）：" + yaml_path);
      }
      prompt_index = rcfg.get_int("model.prompt", 0);
    }
    if (prompt_index < 0 || static_cast<size_t>(prompt_index) >= all_prompts.size()) {
      return fail("提示词索引 " + std::to_string(prompt_index) + "（model.prompt / --prompt-index）越界：" +
                  target + " 组有效范围 0.." + std::to_string(all_prompts.size() - 1) + "，共 " +
                  std::to_string(all_prompts.size()) + " 条：" + yaml_path);
    }
    const std::string tkey = "model.thresholds." + target;
    if (!rcfg.has(tkey)) {
      return fail("缺少 " + tkey + "（每个目标一条阈值，必须在 (0,1) 内）：" + yaml_path);
    }
    const double thr = rcfg.get_double(tkey, kDefaultThreshold);
    if (!std::isfinite(thr) || thr <= 0.0 || thr >= 1.0) {
      std::ostringstream os;
      os << tkey << "=" << thr << " 非法（必须在 (0,1) 内）：" << yaml_path;
      return fail(os.str());
    }

    if (!init_text_paths(target, &err)) return fail(err);
    std::string js;
    if (!read_text_file(meta_path, &js)) return fail("读不到 OWL 文本元数据：" + meta_path);
    TextState st;
    if (!read_and_validate_text(js, all_prompts, prompt_index, static_cast<float>(thr), target,
                                &st, &err)) {
      return fail("OWL 文本配置无效：" + err);
    }
    // 2027 LED 方屏通道由 target_filter.targets.<armor|dot_matrix>.led_square 直接控制：
    // 旧多词行已删除（armor/green_tape 各 1 条，dot_matrix 2 条颜色专用），不再按索引/文本门控。
    led_square = led_sq_cfg && (target == "armor" || target == "dot_matrix");
    apply_state(std::move(st));
    std::cout << "  [owl] prompt_config=" << yaml_path << " target=" << prompt_mode
              << " mode=" << prompt_mode << " prompt_index=" << active_prompt
              << " prompt_total=" << prompt_total << " prompt_threshold=" << yaml_threshold
              << std::endl;
    std::cout << "  [owl] prompt_selected=\"" << prompts[0] << "\" threshold=" << thresholds[0];
    std::cout << "（实际取 max(它, DetectOptions.conf_thres)；green_tape 用 ROI OWL prompt 分数门控）";
    std::cout << std::endl;
    std::cout << "  [owl] text_embeds=" << embed_path << " [" << prompt_total << "," << embed_dim
              << "] active_row=" << active_prompt << " md5=" << active_md5 << " meta=" << meta_path
              << " subpixel=" << (subpixel ? "true" : "false")
              << " led_square=" << (led_square ? "true" : "false")
              << " nms_iou=" << nms_iou << " max_area_frac=" << max_area_frac
              << " min_box_px=" << min_box_px << " max_props=" << max_props << std::endl;
    std::cout << "  [owl] prompts_yaml[" << prompt_mode << "]:";
    for (size_t i = 0; i < all_prompts.size(); ++i) {
      std::cout << " [" << i << (static_cast<int>(i) == active_prompt ? "*" : "") << "]=\""
                << all_prompts[i] << "\"";
    }
    if (target == "dot_matrix") {
      std::cout << "  (row 0=Blue/我方红时敌方蓝，row 1=Red/我方蓝时敌方红)";
    }
    std::cout << std::endl;
    return true;
  }

  bool load(const std::string& path) {
    release();
    dot_tracker.reset();
    engine_path = path;
    if (!load_engine(path)) { release(); return false; }
    if (!load_text_meta()) { release(); return false; }
    ok = true;
    return true;
  }

  // 预处理：letterbox 保持宽高比 → INTER_LINEAR resize → BGR2RGB → normalize → 0 填充
  void preprocess(const cv::Mat& bgr, float* dst, int* nw_o, int* nh_o, int* left_o, int* top_o) {
    const int w = bgr.cols, h = bgr.rows;
    const float scale = std::min(static_cast<float>(in_w) / static_cast<float>(w),
                                 static_cast<float>(in_h) / static_cast<float>(h));
    const int nw = std::max(1, std::min(in_w, round_even(w * static_cast<double>(scale))));
    const int nh = std::max(1, std::min(in_h, round_even(h * static_cast<double>(scale))));
    const int left = (in_w - nw) / 2;
    const int top = (in_h - nh) / 2;
    *nw_o = nw; *nh_o = nh; *left_o = left; *top_o = top;

    cv::Mat resized;
    if (nw != w || nh != h) cv::resize(bgr, resized, cv::Size(nw, nh), 0, 0, cv::INTER_LINEAR);
    else resized = bgr;
    cv::Mat rgb, ch[3];
    cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);
    cv::split(rgb, ch);
    const int plane = in_w * in_h;
    // 无填充满幅（green_tape 的 512×512 正方形 ROI 恒走这里）：3 个平面会被完整覆盖，
    // 跳过 3 MB 清零、也不经临时 float Mat 再逐行 memcpy，convertTo 直接写入 dst 平面。
    // 数值与“临时 Mat + memcpy”路径逐元素一致（板端实测差异 0 行）。
    const bool full_plane = (nw == in_w && nh == in_h && left == 0 && top == 0);
    if (!full_plane) std::fill(dst, dst + static_cast<size_t>(3) * plane, 0.f);
    for (int c = 0; c < 3; ++c) {
      float* base = dst + static_cast<size_t>(c) * plane + static_cast<size_t>(top) * in_w + left;
      if (full_plane) {
        cv::Mat out(in_h, in_w, CV_32F, base);
        ch[c].convertTo(out, CV_32F, static_cast<double>(kInvStdRgb[c]),
                        -static_cast<double>(kMeanRgb[c]) * static_cast<double>(kInvStdRgb[c]));
        continue;
      }
      cv::Mat f;
      ch[c].convertTo(f, CV_32F, static_cast<double>(kInvStdRgb[c]),
                      -static_cast<double>(kMeanRgb[c]) * static_cast<double>(kInvStdRgb[c]));
      for (int y = 0; y < nh; ++y) {
        std::memcpy(base + static_cast<size_t>(y) * in_w, f.ptr<float>(y),
                    sizeof(float) * static_cast<size_t>(nw));
      }
    }
  }

  struct RawCand {
    float box[4];
    int label = 0;
    float score = 0.f;
  };
  struct PropCand {
    float box[4];
    int label = 0;
    float score = 0.f;
  };

  std::vector<PropCand> decode(const int nw, const int nh, const int left, const int top,
                               const int img_w, const int img_h, float conf_floor,
                               const float* ce_h, const float* sh_h, const float* sc_h,
                               const float* bx_h) {
    const int Q = static_cast<int>(prompts.size());
    std::vector<float> thr(Q);
    for (int q = 0; q < Q; ++q) thr[q] = std::max(thresholds[q], conf_floor);

    std::vector<RawCand> cands;
    cands.reserve(32);
    // 诊断用：记录阈值过滤前的最高 3 个提案，便于现场判断“分数不够”还是“框被过滤”。
    float top_s[3] = {-1.f, -1.f, -1.f};
    int top_i[3] = {-1, -1, -1};
    int top_q[3] = {-1, -1, -1};
    float top_box[3][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    for (int i = 0; i < num_boxes; ++i) {
      const float* row = ce_h + static_cast<size_t>(i) * embed_dim;
      double sum = 0.0;
      for (int k = 0; k < embed_dim; ++k) sum += static_cast<double>(row[k]) * row[k];
      const float inv_ce = 1.0f / (static_cast<float>(std::sqrt(sum)) + 1e-6f);
      int best_q = -1;
      float best_s = -1.f;
      for (int q = 0; q < Q; ++q) {
        const float* tq = te_norm.data() + static_cast<size_t>(q) * embed_dim;
        float dot = 0.f;
        for (int k = 0; k < embed_dim; ++k) dot += (row[k] * inv_ce) * tq[k];
        const float z = (dot + sh_h[i]) * sc_h[i];
        const float s = sigmoid_clip(z);
        if (s > best_s) { best_s = s; best_q = q; }
      }
      if (best_q < 0) continue;
      const float* b = bx_h + static_cast<size_t>(i) * 4;
      float box_img[4];
      box_img[0] = std::max(0.f, std::min(static_cast<float>(img_w),
                                          (b[0] * in_w - left) * (static_cast<float>(img_w) / nw)));
      box_img[2] = std::max(0.f, std::min(static_cast<float>(img_w),
                                          (b[2] * in_w - left) * (static_cast<float>(img_w) / nw)));
      box_img[1] = std::max(0.f, std::min(static_cast<float>(img_h),
                                          (b[1] * in_h - top) * (static_cast<float>(img_h) / nh)));
      box_img[3] = std::max(0.f, std::min(static_cast<float>(img_h),
                                          (b[3] * in_h - top) * (static_cast<float>(img_h) / nh)));
      for (int t = 0; t < 3; ++t) {
        if (best_s > top_s[t]) {
          for (int k = 2; k > t; --k) {
            top_s[k] = top_s[k - 1];
            top_i[k] = top_i[k - 1];
            top_q[k] = top_q[k - 1];
            for (int j = 0; j < 4; ++j) top_box[k][j] = top_box[k - 1][j];
          }
          top_s[t] = best_s;
          top_i[t] = i;
          top_q[t] = best_q;
          for (int j = 0; j < 4; ++j) top_box[t][j] = box_img[j];
          break;
        }
      }
      if (!(best_s > thr[best_q])) continue;
      RawCand c;
      for (int k = 0; k < 4; ++k) c.box[k] = box_img[k];
      c.label = best_q;
      c.score = best_s;
      cands.push_back(c);
    }
    std::stable_sort(cands.begin(), cands.end(),
                     [](const RawCand& a, const RawCand& b) { return a.score > b.score; });

    const float farea = static_cast<float>(img_w) * static_cast<float>(img_h);
    std::vector<PropCand> props;
    for (const auto& c : cands) {
      const float bw = c.box[2] - c.box[0], bh = c.box[3] - c.box[1];
      if (bw < static_cast<float>(min_box_px) || bh < static_cast<float>(min_box_px)) continue;
      if (farea > 0.f && (bw * bh) / farea > max_area_frac) continue;
      bool dup = false;
      for (const auto& k : props) {
        if (iou_bbox(c.box, k.box) > nms_iou) { dup = true; break; }
      }
      if (dup) continue;
      PropCand p;
      for (int k = 0; k < 4; ++k) p.box[k] = c.box[k];
      p.label = c.label;
      p.score = c.score;
      props.push_back(p);
      if (static_cast<int>(props.size()) >= max_props) break;
    }
    if (const char* dbg_env = std::getenv("RM_OWL_DEBUG")) {
      static int dbg_n = 0;
      const std::string dbg_mode(dbg_env);
      const bool every_frame = (dbg_mode == "all" || dbg_mode == "2");
      const bool log_now = every_frame || (dbg_n % 30) == 0;
      ++dbg_n;
      if (log_now) {
        std::fprintf(stderr,
                     "[owl][dbg] proposals pass_thr=%zu/%d thr0=%.3f min_box=%d max_area=%.2f top:",
                     cands.size(), num_boxes, Q > 0 ? thr[0] : 0.f, min_box_px, max_area_frac);
        for (int t = 0; t < 3; ++t) {
          if (top_i[t] < 0) break;
          std::fprintf(stderr, " [#%d q=%d s=%.3f box=%.0f,%.0f,%.0f,%.0f %.0fx%.0f]",
                       top_i[t], top_q[t], top_s[t],
                       top_box[t][0], top_box[t][1], top_box[t][2], top_box[t][3],
                       top_box[t][2] - top_box[t][0], top_box[t][3] - top_box[t][1]);
        }
        std::fprintf(stderr, "\n");
      }
    }
    return props;
  }

  // ---- dot_matrix 时序层：OWL 实测 → PlateTracker（多板假设/四槽环/遮挡 ROI 恢复） ----
  // 主检测仍是本文件的 OWL 路线（颜色候选 → 4×ROI → OWL 评分框选 → refine_led_square_in_box）；
  // tracker 只接收每帧 OWL 实测，不回退到 led_square 全帧检测。RM_DOT_TRACK=0 时旁路。
  rm::dm_track::PlateTracker dot_tracker;
  // green_tape 轻量时序（2027-01-02）：同位置帧间加权平滑 + 位置跳变两帧确认；
  // 连续 3 帧无候选/OWL 未过则重置。reset_tracking() 清零（rm_owl_detector_test 逐图 reset
  // → 每张独立首帧直接输出，不丢正样本）。
  bool green_prev_valid = false;
  std::array<cv::Point2f, 4> green_prev{};
  bool green_pending_valid = false;
  std::array<cv::Point2f, 4> green_pending{};
  int green_miss = 0;

  static bool dot_track_enabled() {
    const char* e = std::getenv("RM_DOT_TRACK");
    return !(e != nullptr && std::strcmp(e, "0") == 0);
  }

  std::vector<Detection> track_dot(const cv::Mat& frame, const std::vector<Detection>& measured) {
    const int width = frame.cols, height = frame.rows;
    std::vector<rm::dm_track::TrackerObs> obs;
    obs.reserve(measured.size());
    for (const auto& d : measured) {
      rm::dm_track::TrackerObs o;
      for (int k = 0; k < 4; ++k) o.quad[k] = cv::Point2f(d.pts[k].x, d.pts[k].y);
      o.color = (d.class_id == kClassRedSmall) ? 2 : 1;
      o.score = d.conf;
      obs.push_back(o);
    }
    auto tracked = dot_tracker.step(frame, obs);
    const bool dbg = std::getenv("RM_OWL_DEBUG") != nullptr;
    std::vector<Detection> out;
    out.reserve(std::min<int>(static_cast<int>(tracked.size()), max_targets));
    for (const auto& t : tracked) {
      if (static_cast<int>(out.size()) >= max_targets) break;
      const bool recovered = (t.state == static_cast<int>(rm::dm_track::PlateState::kRecovered));
      Detection d;
      d.class_id = (t.color == 2) ? kClassRedSmall : kClassBlueSmall;
      d.conf = recovered ? std::max(0.05f, std::min(0.48f, t.conf))
                         : std::max(0.f, std::min(1.f, t.conf));
      float xmin = 1e9f, ymin = 1e9f, xmax = -1e9f, ymax = -1e9f;
      for (int k = 0; k < 4; ++k) {
        d.pts[k].x = std::max(0.f, std::min(static_cast<float>(width - 1), t.quad[k].x));
        d.pts[k].y = std::max(0.f, std::min(static_cast<float>(height - 1), t.quad[k].y));
        xmin = std::min(xmin, d.pts[k].x); xmax = std::max(xmax, d.pts[k].x);
        ymin = std::min(ymin, d.pts[k].y); ymax = std::max(ymax, d.pts[k].y);
      }
      d.bbox[0] = xmin; d.bbox[1] = ymin; d.bbox[2] = xmax; d.bbox[3] = ymax;
      out.push_back(d);
      if (dbg) {
        std::fprintf(stderr,
                     "[owl][dbg] cand type=dot_matrix state=%s tracker_id=%d slot=%d score=%.3f "
                     "recover_mode=%d -> class=%d(%s) quad=(%.1f,%.1f)(%.1f,%.1f)(%.1f,%.1f)(%.1f,%.1f)\n",
                     recovered ? "recovered" : "measured", t.track_id, t.slot, t.score, t.recover_mode,
                     d.class_id, kClassNames[d.class_id],
                     d.pts[0].x, d.pts[0].y, d.pts[1].x, d.pts[1].y,
                     d.pts[2].x, d.pts[2].y, d.pts[3].x, d.pts[3].y);
      }
    }
    return out;
  }

  // 当前生效 prompt（green_tape 只有 row 0 "a green tape board"）在全部 proposal 上的最大
  // sigmoid 分数：与 decode() 同口径 (dot(normalize(ce), te_norm) + shift) * scale → sigmoid。
  // 只用于 green_tape 的 ROI OWL 确认门控，不改变 decode()/NMS 的框选逻辑。
  float owl_prompt_max_score(const float* ce_h, const float* sh_h, const float* sc_h) const {
    if (!ce_h || !sh_h || !sc_h || te_norm.empty() || embed_dim <= 0) return 0.f;
    float best = -1.f;
    for (int i = 0; i < num_boxes; ++i) {
      const float* row = ce_h + static_cast<size_t>(i) * embed_dim;
      double sum = 0.0;
      for (int k = 0; k < embed_dim; ++k) {
        const double v = row[k];
        sum += v * v;
      }
      const float inv = 1.0f / (static_cast<float>(std::sqrt(sum)) + 1e-6f);
      float dot = 0.f;
      for (int k = 0; k < embed_dim; ++k) dot += (row[k] * inv) * te_norm[k];
      const float s = sigmoid_clip((dot + sh_h[i]) * sc_h[i]);
      if (s > best) best = s;
    }
    return std::max(0.f, best);
  }

  // 后处理（CPU）：proposal 解码 + 按当前目标框内精修 + 去重（+ armor 颜色分类）。
  // 同步 detect() 与异步 collect_async() 共用；ce/sh/sc/bx 指向本次推理槽的 host 输出。
  std::vector<Detection> postprocess(const cv::Mat& frame, const FocusRoi& focus,
                                     const float conf_floor,
                                     const int nw, const int nh, const int left, const int top,
                                     const float* ce_h, const float* sh_h, const float* sc_h,
                                     const float* bx_h,
                                     const green_tape::Candidate* green_cand = nullptr) {
    const int width = frame.cols, height = frame.rows;
    // green_tape：HSV 几何候选 → ROI（3.5× bbox 正方形，512×512）→ OWL-ViT 对当前 prompt
    // （row 0 "a green tape board"）的最大 sigmoid 分数门控 → 通过才输出几何候选（亚像素精修
    // quad，class=6 BS，conf=几何质量分，不做颜色分类）。阈值 = max(thresholds[0], conf_floor)。
    // OWL 分数不足（胶带卷/背景/非目标绿物）直接返回空。
    if (prompt_mode == "green_tape") {
      std::vector<Detection> dets;
      const bool dbg = std::getenv("RM_OWL_DEBUG") != nullptr;
      const float gthr = std::max(thresholds.empty() ? 0.f : thresholds[0], conf_floor);
      if (green_cand == nullptr) {
        if (dbg) {
          std::fprintf(stderr, "[owl][dbg] cand type=green_tape geom=none owl_score=0 thr=%.4f pass=0 -> reject\n",
                       gthr);
        }
        if (++green_miss >= 3) { green_prev_valid = false; green_pending_valid = false; }
        return dets;
      }
      const float owl_score = owl_prompt_max_score(ce_h, sh_h, sc_h);
      const bool pass = owl_score >= gthr;
      if (dbg) {
        std::fprintf(stderr,
                     "[owl][dbg] cand type=green_tape owl_score=%.4f thr=%.4f pass=%d geom_score=%.3f method=%s "
                     "roi=(%d,%d,%d,%d) area=%.0f aspect=%.3f qfill=%.3f fgreen=%.3f gr=%.2f -> class=%d(BS)\n",
                     owl_score, gthr, pass ? 1 : 0, green_cand->score, green_cand->method.c_str(),
                     focus.x, focus.y, focus.w, focus.h, green_cand->area, green_cand->aspect,
                     green_cand->qfill, green_cand->green_ratio, green_cand->gr_mean, kClassBlueSmall);
      }
      if (!pass) {
        if (++green_miss >= 3) { green_prev_valid = false; green_pending_valid = false; }
        return dets;
      }
      const auto& c = *green_cand;   // 目标唯一：HSV 几何规则选出的 top1 候选
      // 轻量时序：与上一帧输出位置接近（角点平均位移 ≤ max(6px, 0.08×对角线)）→ α=0.65
      // 加权平滑压抖动；位置跳变需连续 2 帧在同一新位置才确认输出（跳变第一帧不输出）；
      // 复位后首帧直接输出，单帧评测不受影响。
      std::array<cv::Point2f, 4> q = c.quad;
      {
        auto avg_disp = [](const std::array<cv::Point2f, 4>& a, const std::array<cv::Point2f, 4>& b) {
          double s = 0.0;
          for (int i = 0; i < 4; ++i) {
            s += std::hypot(static_cast<double>(a[i].x) - b[i].x,
                            static_cast<double>(a[i].y) - b[i].y);
          }
          return s * 0.25;
        };
        double diag = 1.0;
        if (green_prev_valid) {
          float minx = green_prev[0].x, maxx = green_prev[0].x, miny = green_prev[0].y, maxy = green_prev[0].y;
          for (int i = 1; i < 4; ++i) {
            minx = std::min(minx, green_prev[i].x); maxx = std::max(maxx, green_prev[i].x);
            miny = std::min(miny, green_prev[i].y); maxy = std::max(maxy, green_prev[i].y);
          }
          diag = std::hypot(static_cast<double>(maxx - minx), static_cast<double>(maxy - miny));
        }
        const double gate = std::max(6.0, 0.08 * diag);
        if (!green_prev_valid) {
          green_prev = q; green_prev_valid = true; green_pending_valid = false;
        } else if (avg_disp(q, green_prev) <= gate) {
          for (int i = 0; i < 4; ++i) {
            q[i] = cv::Point2f(0.65f * q[i].x + 0.35f * green_prev[i].x,
                               0.65f * q[i].y + 0.35f * green_prev[i].y);
          }
          green_prev = q; green_pending_valid = false;
        } else if (green_pending_valid && avg_disp(q, green_pending) <= gate) {
          green_prev = q; green_pending_valid = false;   // 连续两帧同位置 → 确认
        } else {
          green_pending = q; green_pending_valid = true;
          if (dbg) {
            std::fprintf(stderr, "[owl][dbg] green_track jump pending disp=%.1f gate=%.1f -> hold\n",
                         avg_disp(q, green_prev), gate);
          }
          return dets;   // 跳变第一帧暂不输出
        }
        green_miss = 0;
      }
      Detection d;
      d.class_id = kClassBlueSmall;
      d.conf = std::max(0.f, std::min(1.f, c.score));
      float xmin = 1e9f, ymin = 1e9f, xmax = -1e9f, ymax = -1e9f;
      for (int k = 0; k < 4; ++k) {
        d.pts[k].x = std::max(0.f, std::min(static_cast<float>(width - 1), q[k].x));
        d.pts[k].y = std::max(0.f, std::min(static_cast<float>(height - 1), q[k].y));
        xmin = std::min(xmin, d.pts[k].x); xmax = std::max(xmax, d.pts[k].x);
        ymin = std::min(ymin, d.pts[k].y); ymax = std::max(ymax, d.pts[k].y);
      }
      d.bbox[0] = xmin; d.bbox[1] = ymin; d.bbox[2] = xmax; d.bbox[3] = ymax;
      dets.push_back(d);
      return dets;
    }
    // focus.active：输入是原图里的一个方形 ROI，decode 得到的是 ROI 坐标，要加上偏移。
    const int src_w = focus.active ? focus.w : width;
    const int src_h = focus.active ? focus.h : height;
    auto props = decode(nw, nh, left, top, src_w, src_h, conf_floor, ce_h, sh_h, sc_h, bx_h);
    if (focus.active) {
      for (auto& p : props) {
        p.box[0] += static_cast<float>(focus.x);
        p.box[2] += static_cast<float>(focus.x);
        p.box[1] += static_cast<float>(focus.y);
        p.box[3] += static_cast<float>(focus.y);
      }
    }
    const bool is_armor = (prompt_mode == "armor");

    struct CandWithProp {
      std::string type;
      std::array<cv::Point2f, 4> quad;      // TL, BL, BR, TR（原图）
      std::array<cv::Point2f, 4> bar_left;  // armor 专用（TL,TR,BR,BL）
      std::array<cv::Point2f, 4> bar_right;
      float score = 0.f;
      float prop_score = 0.f;
      int prop_label = 0;
      std::string method;
      float contrast = 0.f;
      int led_color = 0;                    // 新 LED 方框路径：1=蓝 2=红（0=走旧灯条分类）
    };
    std::vector<CandWithProp> cands;
    for (const auto& p : props) {
      if (is_armor) {
        auto refined = refine_in_box_armor(frame, p.box, subpixel, 3);
        if (refined.empty() && led_square) {
          // 2027 新装甲板：方形 LED 点阵屏（没有两侧灯条，旧灯条配对返回空）→ LED 方框精修
          std::array<cv::Point2f, 4> q;
          float sc = 0.f, sf = 0.f;
          int lc = 0;
          if (refine_led_square_in_box(frame, p.box, &q, &sc, &sf, &lc)) {
            CandWithProp c;
            c.type = "armor";
            c.quad = q;
            c.score = sc;
            c.method = "led_square+contour";
            c.led_color = lc;
            c.prop_score = p.score;
            c.prop_label = p.label;
            cands.push_back(std::move(c));
          }
        }
        for (auto& r : refined) {
          CandWithProp c;
          c.type = "armor";
          c.quad = r.quad;
          c.bar_left = r.bar_left;
          c.bar_right = r.bar_right;
          c.score = r.score;
          c.method = std::move(r.method);
          c.prop_score = p.score;
          c.prop_label = p.label;
          cands.push_back(std::move(c));
        }
      } else {
        auto refined = refine_in_box_target(frame, p.box, prompt_mode, subpixel, 3);
        for (auto& r : refined) {
          CandWithProp c;
          c.type = r.type;
          c.quad = r.quad;
          c.score = r.score;
          c.method = std::move(r.method);
          c.contrast = r.contrast;
          c.led_color = r.led_color;
          c.prop_score = p.score;
          c.prop_label = p.label;
          cands.push_back(std::move(c));
        }
      }
    }

    // 跨提案去重（同类型：IoU>0.30 或包含>0.72 视为重复；按 score 降序保留）
    std::stable_sort(cands.begin(), cands.end(),
                     [](const CandWithProp& a, const CandWithProp& b) {
                       return a.score > b.score;
                     });
    std::vector<CandWithProp> kept;
    for (auto& c : cands) {
      const auto cb = box_of_quad(c.quad);
      bool dup = false;
      for (const auto& k : kept) {
        if (k.type != c.type) continue;
        const auto kb = box_of_quad(k.quad);
        if (iou_bbox(cb.data(), kb.data()) > 0.30f ||
            containment_bbox(cb.data(), kb.data()) > 0.72f) {
          dup = true;
          break;
        }
      }
      if (!dup) kept.push_back(std::move(c));
    }

    std::vector<Detection> dets;
    dets.reserve(std::min<int>(static_cast<int>(kept.size()), max_targets));
    const bool dbg = std::getenv("RM_OWL_DEBUG") != nullptr;
    for (const auto& c : kept) {
      if (static_cast<int>(dets.size()) >= max_targets) break;
      int class_id = kClassBlueSmall;
      if (is_armor) {
        float sig = 0.f, fpos = 0.f;
        int ncol = 0, ntot = 0;
        LightColor col = LightColor::kUnknown;
        if (c.led_color == 1) {
          col = LightColor::kBlue;
        } else if (c.led_color == 2) {
          col = LightColor::kRed;
        } else {
          col = classify_armor_color(frame, c.bar_left, c.bar_right, &sig, &fpos, &ncol, &ntot);
        }
        if (dbg) {
          std::fprintf(stderr,
                       "[owl][dbg] cand type=armor score=%.3f prop=%.3f(label=%d) method=%s quad="
                       "(%.1f,%.1f)(%.1f,%.1f)(%.1f,%.1f)(%.1f,%.1f) color=%d sig=%.1f fpos=%.2f ncol=%d/%d\n",
                       c.score, c.prop_score, c.prop_label, c.method.c_str(),
                       c.quad[0].x, c.quad[0].y, c.quad[1].x, c.quad[1].y,
                       c.quad[2].x, c.quad[2].y, c.quad[3].x, c.quad[3].y,
                       static_cast<int>(col), sig, fpos, ncol, ntot);
        }
        if (col == LightColor::kUnknown) continue;
        class_id = (col == LightColor::kBlue) ? kClassBlueSmall : kClassRedSmall;
      } else {
        // dot_matrix（green_tape 已在函数开头返回）：按 LED 颜色分类，蓝屏 BS(6) / 红屏 RS(13)。
        // led_color 来自 LED 方框精修的实测主导色（1=蓝 2=红）；旧彩色高饱和面板路径不带颜色
        // （led_color=0）时回退到当前生效提示词行：row 0=Blue → BS，row 1=Red → RS。
        LightColor col = LightColor::kUnknown;
        const char* col_src = "led";
        if (c.led_color == 1) {
          col = LightColor::kBlue;
        } else if (c.led_color == 2) {
          col = LightColor::kRed;
        } else {
          col = (active_prompt == 1) ? LightColor::kRed : LightColor::kBlue;
          col_src = "prompt_row";
        }
        class_id = (col == LightColor::kBlue) ? kClassBlueSmall : kClassRedSmall;
        if (dbg) {
          std::fprintf(stderr,
                       "[owl][dbg] cand type=%s score=%.3f prop=%.3f(label=%d) method=%s contrast=%.1f quad="
                       "(%.1f,%.1f)(%.1f,%.1f)(%.1f,%.1f)(%.1f,%.1f) led_color=%d color_src=%s "
                       "active_row=%d -> class=%d(%s)\n",
                       c.type.c_str(), c.score, c.prop_score, c.prop_label, c.method.c_str(),
                       c.contrast, c.quad[0].x, c.quad[0].y, c.quad[1].x, c.quad[1].y,
                       c.quad[2].x, c.quad[2].y, c.quad[3].x, c.quad[3].y, c.led_color, col_src,
                       active_prompt, class_id, kClassNames[class_id]);
        }
      }
      Detection d;
      d.class_id = class_id;
      d.conf = std::max(0.f, std::min(1.f, c.score));
      float xmin = 1e9f, ymin = 1e9f, xmax = -1e9f, ymax = -1e9f;
      for (int k = 0; k < 4; ++k) {
        d.pts[k].x = std::max(0.f, std::min(static_cast<float>(width - 1), c.quad[k].x));
        d.pts[k].y = std::max(0.f, std::min(static_cast<float>(height - 1), c.quad[k].y));
        xmin = std::min(xmin, d.pts[k].x); xmax = std::max(xmax, d.pts[k].x);
        ymin = std::min(ymin, d.pts[k].y); ymax = std::max(ymax, d.pts[k].y);
      }
      d.bbox[0] = xmin; d.bbox[1] = ymin; d.bbox[2] = xmax; d.bbox[3] = ymax;
      dets.push_back(d);
    }
    if (prompt_mode == "dot_matrix" && dot_track_enabled()) {
      return track_dot(frame, dets);
    }
    return dets;
  }

  std::vector<Detection> detect(const unsigned char* bgr, int width, int height, int step,
                                const DetectOptions& opt, DetectTiming* timing) {
    std::vector<Detection> empty;
    if (!ok || !bgr || width <= 0 || height <= 0 || step < width * 3) return empty;
    // 提示词/阈值/embedding 在 load() 时固定；改 rm_config.yaml 或模型文件后需重启程序。
    const double t0 = now_ms();
    const cv::Mat frame(height, width, CV_8UC3, const_cast<unsigned char*>(bgr),
                        static_cast<size_t>(step));
    FocusRoi focus;
    green_tape::Candidate green_cand;
    bool has_green = false;
    if (led_square && (prompt_mode == "armor" || prompt_mode == "dot_matrix")) {
      focus = choose_led_focus(frame, find_led_square_candidates(frame));
    } else if (prompt_mode == "green_tape") {
      // HSV 几何候选（亚像素拟合）→ 以候选 bbox 为中心的 3.5× 正方形 ROI 送 OWL 评分确认。
      auto gc = green_tape::detect(frame);
      if (!gc.empty()) {
        green_cand = gc.front();
        has_green = true;
        focus = choose_green_focus(frame, green_cand);
      }
    }
    int nw = 0, nh = 0, left = 0, top = 0;
    if (focus.active) {
      preprocess(frame(cv::Rect(focus.x, focus.y, focus.w, focus.h)), host_in, &nw, &nh, &left, &top);
    } else {
      preprocess(frame, host_in, &nw, &nh, &left, &top);
    }
    if (frames == 0) {
      if (const char* dump_dir = std::getenv("RM_OWL_DUMP_DIR")) {
        auto dump = [&](const std::string& name, const void* data, size_t bytes) {
          std::string p = std::string(dump_dir) + "/" + name;
          std::FILE* fp = std::fopen(p.c_str(), "wb");
          if (fp) { std::fwrite(data, 1, bytes, fp); std::fclose(fp); }
        };
        dump("owl_in.bin", host_in, in_bytes);
        std::fprintf(stderr, "[owl][dump] input -> %s/owl_in.bin (nw=%d nh=%d left=%d top=%d)\n",
                     dump_dir, nw, nh, left, top);
      }
    }
    const double t1 = now_ms();

    const cudaError_t e1 = cudaMemcpyAsync(dev_in, host_in, in_bytes, cudaMemcpyHostToDevice, stream);
    const bool enq = context->enqueueV3(stream);
    cudaError_t e2 = cudaSuccess;
    if (enq) {
      for (auto& t : outputs) {
        e2 = cudaMemcpyAsync(t.host, t.dev, t.bytes, cudaMemcpyDeviceToHost, stream);
        if (e2 != cudaSuccess) break;
      }
    }
    const cudaError_t e3 = cudaStreamSynchronize(stream);
    const double t2 = now_ms();
    if (e1 != cudaSuccess || !enq || e2 != cudaSuccess || e3 != cudaSuccess) {
      static bool warned = false;
      if (!warned) {
        warned = true;
        std::cerr << "[owl][error] TensorRT/CUDA 推理失败：memcpy=" << static_cast<int>(e1)
                  << " enqueue=" << (enq ? 0 : 1) << " d2h=" << static_cast<int>(e2)
                  << " sync=" << static_cast<int>(e3) << std::endl;
      }
      return empty;
    }
    if (frames == 0) {
      if (const char* dump_dir = std::getenv("RM_OWL_DUMP_DIR")) {
        for (const auto& t : outputs) {
          std::string p = std::string(dump_dir) + "/owl_" + t.name + ".bin";
          std::FILE* fp = std::fopen(p.c_str(), "wb");
          if (fp) { std::fwrite(t.host, 1, t.bytes, fp); std::fclose(fp); }
        }
      }
    }

    const float conf_floor = (opt.conf_thres > 0.f && opt.conf_thres < 1.f) ? opt.conf_thres : 0.f;
    auto dets = postprocess(frame, focus, conf_floor, nw, nh, left, top,
                            ce_host, shift_host, scale_host, boxes_host,
                            has_green ? &green_cand : nullptr);
    const double t3 = now_ms();
    if (timing) {
      timing->pre_ms = static_cast<float>(t1 - t0);
      timing->infer_ms = static_cast<float>(t2 - t1);
      timing->post_ms = static_cast<float>(t3 - t2);
    }
    ++frames;
    return dets;
  }

  // ---- 异步流水：submit 预处理 + 入队；collect 等最早一帧并后处理 ----
  bool submit_async(const unsigned char* bgr, int width, int height, int step,
                    const DetectOptions& opt) {
    if (!ok || !bgr || width <= 0 || height <= 0 || step < width * 3) return false;
    if (pipe_count >= kPipeSlots) return false;
    const int slot = pipe_tail;
    PipeSlot& s = pipe[slot];
    s = PipeSlot();
    s.bgr = bgr;
    s.width = width; s.height = height; s.step = step;
    s.conf_floor = (opt.conf_thres > 0.f && opt.conf_thres < 1.f) ? opt.conf_thres : 0.f;
    const double t0 = now_ms();
    const cv::Mat frame(height, width, CV_8UC3, const_cast<unsigned char*>(bgr),
                        static_cast<size_t>(step));
    if (led_square && (prompt_mode == "armor" || prompt_mode == "dot_matrix")) {
      s.focus = choose_led_focus(frame, find_led_square_candidates(frame));
    } else if (prompt_mode == "green_tape") {
      // 异步主循环（rm_pipeline）：在此阶段跑一次 HSV 几何候选并缓存，collect 后处理直接复用，
      // 避免 submit/postprocess 各算一遍；ROI 为该候选的 3.5× 正方形，OWL 在 ROI 内评分。
      auto gc = green_tape::detect(frame);
      if (!gc.empty()) {
        s.green_cand = gc.front();
        s.has_green = true;
        s.focus = choose_green_focus(frame, s.green_cand);
      }
    }
    float* hin = (slot == 0) ? host_in : host_in2;
    if (s.focus.active) {
      preprocess(frame(cv::Rect(s.focus.x, s.focus.y, s.focus.w, s.focus.h)), hin,
                 &s.nw, &s.nh, &s.left, &s.top);
    } else {
      preprocess(frame, hin, &s.nw, &s.nh, &s.left, &s.top);
    }
    const bool first = (submitted_frames == 0);
    ++submitted_frames;
    if (first) {
      if (const char* dump_dir = std::getenv("RM_OWL_DUMP_DIR")) {
        auto dump = [&](const std::string& name, const void* data, size_t bytes) {
          std::string p = std::string(dump_dir) + "/" + name;
          std::FILE* fp = std::fopen(p.c_str(), "wb");
          if (fp) { std::fwrite(data, 1, bytes, fp); std::fclose(fp); }
        };
        dump("owl_in.bin", hin, in_bytes);
        std::fprintf(stderr, "[owl][dump] input -> %s/owl_in.bin (nw=%d nh=%d left=%d top=%d)\n",
                     dump_dir, s.nw, s.nh, s.left, s.top);
      }
    }
    const double t1 = now_ms();
    s.pre_ms = static_cast<float>(t1 - t0);
    s.t_enq_ms = t1;
    s.dump_outputs = first;

    const cudaError_t e1 = cudaMemcpyAsync(dev_in, hin, in_bytes, cudaMemcpyHostToDevice, stream);
    cudaEventRecord(ev_start[slot], stream);
    bool enq = false;
    if (e1 == cudaSuccess) enq = context->enqueueV3(stream);
    cudaError_t e2 = cudaSuccess;
    if (enq) {
      for (auto& t : outputs) {
        float* dst = (slot == 0) ? t.host : t.host2;
        e2 = cudaMemcpyAsync(dst, t.dev, t.bytes, cudaMemcpyDeviceToHost, stream);
        if (e2 != cudaSuccess) break;
      }
    }
    cudaEventRecord(ev_done[slot], stream);
    if (e1 != cudaSuccess || !enq || e2 != cudaSuccess) {
      static bool warned = false;
      if (!warned) {
        warned = true;
        std::cerr << "[owl][error] TensorRT/CUDA 异步推理入队失败：memcpy=" << static_cast<int>(e1)
                  << " enqueue=" << (enq ? 0 : 1) << " d2h=" << static_cast<int>(e2) << std::endl;
      }
      s.failed = true;
    }
    pipe_tail = (pipe_tail + 1) % kPipeSlots;
    ++pipe_count;
    return true;
  }

  bool is_ready_async() const {
    if (!ok || pipe_count <= 0) return false;
    return cudaEventQuery(ev_done[pipe_head]) == cudaSuccess;
  }

  std::vector<Detection> collect_async(DetectTiming* timing) {
    std::vector<Detection> empty;
    if (!ok || pipe_count <= 0) return empty;
    const int slot = pipe_head;
    PipeSlot& s = pipe[slot];
    const cudaError_t es = cudaEventSynchronize(ev_done[slot]);
    float gpu_ms = -1.f;
    if (es == cudaSuccess) {
      if (cudaEventElapsedTime(&gpu_ms, ev_start[slot], ev_done[slot]) != cudaSuccess) gpu_ms = -1.f;
    }
    const double t2 = now_ms();
    const float* ce_h = nullptr;
    const float* sh_h = nullptr;
    const float* sc_h = nullptr;
    const float* bx_h = nullptr;
    for (const auto& t : outputs) {
      const float* hp = (slot == 0) ? t.host : t.host2;
      if (t.name == "image_class_embeds") ce_h = hp;
      else if (t.name == "logit_shift") sh_h = hp;
      else if (t.name == "logit_scale") sc_h = hp;
      else if (t.name == "pred_boxes") bx_h = hp;
    }
    std::vector<Detection> dets;
    if (!s.failed && es == cudaSuccess && ce_h && sh_h && sc_h && bx_h) {
      if (s.dump_outputs) {
        if (const char* dump_dir = std::getenv("RM_OWL_DUMP_DIR")) {
          for (const auto& t : outputs) {
            const float* hp = (slot == 0) ? t.host : t.host2;
            std::string p = std::string(dump_dir) + "/owl_" + t.name + ".bin";
            std::FILE* fp = std::fopen(p.c_str(), "wb");
            if (fp) { std::fwrite(hp, 1, t.bytes, fp); std::fclose(fp); }
          }
        }
      }
      const cv::Mat frame(s.height, s.width, CV_8UC3, const_cast<unsigned char*>(s.bgr),
                          static_cast<size_t>(s.step));
      dets = postprocess(frame, s.focus, s.conf_floor, s.nw, s.nh, s.left, s.top,
                         ce_h, sh_h, sc_h, bx_h,
                         s.has_green ? &s.green_cand : nullptr);
    } else if (es != cudaSuccess) {
      static bool warned = false;
      if (!warned) {
        warned = true;
        std::cerr << "[owl][error] 异步推理等待失败：sync=" << static_cast<int>(es) << std::endl;
      }
    }
    const double t3 = now_ms();
    if (timing) {
      timing->pre_ms = s.pre_ms;
      timing->infer_ms = (gpu_ms > 0.f) ? gpu_ms : static_cast<float>(t2 - s.t_enq_ms);
      timing->post_ms = static_cast<float>(t3 - t2);
    }
    ++frames;
    pipe_head = (pipe_head + 1) % kPipeSlots;
    --pipe_count;
    s = PipeSlot();
    return dets;
  }
};

OwlDetector::OwlDetector() : impl_(std::make_unique<Impl>()) {}
OwlDetector::~OwlDetector() = default;

bool OwlDetector::load(const std::string& model_path) { return impl_->load(model_path); }
bool OwlDetector::ok() const { return impl_ && impl_->ok; }

std::vector<Detection> OwlDetector::detect(const unsigned char* bgr, int width, int height,
                                           int step, const DetectOptions& opt,
                                           DetectTiming* timing) {
  if (!impl_ || !impl_->ok) return {};
  return impl_->detect(bgr, width, height, step, opt, timing);
}

bool OwlDetector::submit_async(const unsigned char* bgr, int width, int height, int step,
                               const DetectOptions& opt) {
  if (!impl_ || !impl_->ok) return false;
  return impl_->submit_async(bgr, width, height, step, opt);
}

bool OwlDetector::is_ready_async() const {
  if (!impl_ || !impl_->ok) return false;
  return impl_->is_ready_async();
}

std::vector<Detection> OwlDetector::collect_async(DetectTiming* timing) {
  if (!impl_ || !impl_->ok) return {};
  return impl_->collect_async(timing);
}

bool OwlDetector::set_active_prompt_row(int row) {
  if (!impl_) return false;
  return impl_->switch_prompt_row(row);
}

void OwlDetector::reset_tracking() {
  if (impl_) {
    impl_->dot_tracker.reset();
    impl_->green_prev_valid = false;
    impl_->green_pending_valid = false;
    impl_->green_miss = 0;
  }
}

const std::string& OwlDetector::engine_path() const { return impl_->engine_path; }
const std::string& OwlDetector::text_meta_path() const { return impl_->meta_path; }
const std::string& OwlDetector::text_embed_path() const { return impl_->embed_path; }
const std::string& OwlDetector::config_path() const { return impl_->yaml_path; }
const std::string& OwlDetector::prompt_mode() const { return impl_->prompt_mode; }
int OwlDetector::prompt_index() const {
  if (!impl_) return -1;
  std::lock_guard<std::mutex> lk(impl_->state_mu);
  return impl_->active_prompt;
}
int OwlDetector::prompt_count() const { return impl_->prompt_total; }
float OwlDetector::prompt_threshold() const { return impl_->yaml_threshold; }
std::vector<std::string> OwlDetector::prompts() const {
  if (!impl_) return {};
  std::lock_guard<std::mutex> lk(impl_->state_mu);
  return impl_->prompts;
}
std::vector<float> OwlDetector::thresholds() const {
  if (!impl_) return {};
  std::lock_guard<std::mutex> lk(impl_->state_mu);
  return impl_->thresholds;
}

// 默认检测器工厂：主循环（rm_pipeline / rm_infer）都走 OWL-ViT + OpenCV 装甲板检测。
// 旧的 YOLO26-pose TrtModule 仍保留在 trt_module.cpp，供对照/回退时显式使用。
std::unique_ptr<Detector> make_default_detector() {
  return std::make_unique<OwlDetector>();
}

}  // namespace rm
