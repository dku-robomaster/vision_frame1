// owl_detector.cpp —— OWL-ViT TensorRT 提案 + OpenCV 装甲板精修（主循环默认检测器）
//
// Python 参考实现在 owl/（Jetson ~/owlvit/）：owl_rt.py（预处理/TRT/解码）、
// target_refiner.py（refine_in_box 的 armor 路径）、owl_targets.py（proposal 过滤/NMS）。
// 本文件逐项移植这些逻辑，输出 rm::Detection（pts TL→BL→BR→TR，class_id 6=BS / 13=RS）。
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

// 默认值；若 owl_text_armor.json 里写了同名键则以 json 为准。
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

// ------------------------------------------------------------------ 文件变化检测（mtime+size）
struct FileSig {
  bool exists = false;
  long long mtime_ns = 0;
  unsigned long long size = 0;
  bool operator==(const FileSig& o) const {
    return exists == o.exists && mtime_ns == o.mtime_ns && size == o.size;
  }
  bool operator!=(const FileSig& o) const { return !(*this == o); }
};

FileSig stat_file_sig(const std::string& path) {
  FileSig s;
  std::error_code ec;
  const auto t = std::filesystem::last_write_time(path, ec);
  if (ec) return s;
  const auto sz = std::filesystem::file_size(path, ec);
  if (ec) return s;
  s.exists = true;
  s.mtime_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count();
  s.size = static_cast<unsigned long long>(sz);
  return s;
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
  };

  std::string engine_path;
  std::string meta_path;
  std::string embed_path;

  nvinfer1::IRuntime* runtime = nullptr;
  nvinfer1::ICudaEngine* engine = nullptr;
  nvinfer1::IExecutionContext* context = nullptr;
  cudaStream_t stream = nullptr;

  std::string input_name;
  int in_c = 3, in_h = 0, in_w = 0;
  size_t in_elems = 0, in_bytes = 0;
  float* dev_in = nullptr;
  float* host_in = nullptr;
  std::vector<TensorBuf> outputs;

  const float* ce_host = nullptr;
  const float* shift_host = nullptr;
  const float* scale_host = nullptr;
  const float* boxes_host = nullptr;
  int num_boxes = 0;
  int embed_dim = 0;

  std::vector<std::string> prompts;
  std::vector<float> thresholds;
  std::vector<float> text_embeds;   // [Q, D] raw
  std::vector<float> te_norm;       // [Q, D] L2 归一化
  float nms_iou = kDefaultNmsIou;
  float max_area_frac = kDefaultMaxAreaFrac;
  int min_box_px = kDefaultMinBoxPx;
  int max_props = kDefaultMaxProps;
  int max_targets = kDefaultMaxTargets;
  bool subpixel = false;
  bool ok = false;
  unsigned long long frames = 0;

  // 可热重载的文本配置（先在栈上完整校验，再一次性换入；失败保留旧值）
  struct TextState {
    std::vector<std::string> prompts;
    std::vector<float> thresholds;
    std::vector<float> text_embeds;
    std::vector<float> te_norm;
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
  FileSig meta_sig;
  FileSig embed_sig;
  std::string last_fail_sig;
  double last_fail_log_ms = -1e9;

  ~Impl() { release(); }

  void release() {
    if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
    if (dev_in) { cudaFree(dev_in); dev_in = nullptr; }
    if (host_in) { cudaFreeHost(host_in); host_in = nullptr; }
    for (auto& t : outputs) {
      if (t.dev) { cudaFree(t.dev); t.dev = nullptr; }
      if (t.host) { cudaFreeHost(t.host); t.host = nullptr; }
    }
    outputs.clear();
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
    nms_iou = st.nms_iou;
    max_area_frac = st.max_area_frac;
    min_box_px = st.min_box_px;
    max_props = st.max_props;
    max_targets = st.max_targets;
    subpixel = st.subpixel;
    active_md5 = std::move(st.embed_md5);
  }

  bool read_and_validate_text(const std::string& js, TextState* out, std::string* err) const {
    auto bad = [&](const std::string& m) {
      if (err) *err = m;
      return false;
    };
    if (js.empty()) return bad("元数据为空");
    std::string mode;
    if (!json_get_string(js, "mode", &mode)) return bad("缺少 mode");
    if (mode != "armor") {
      return bad("mode=" + mode + "（主循环只支持 armor，black_rect / dot_matrix 不接入）");
    }
    std::vector<std::string> pr;
    if (!json_get_string_array(js, "prompts", &pr) || pr.empty()) return bad("缺少 prompts 数组或为空");
    for (const auto& p : pr) {
      if (p.empty()) return bad("prompts 里有空字符串");
    }
    const size_t q = pr.size();
    std::vector<float> thr;
    std::vector<double> thr_d;
    if (json_get_number_array(js, "thresholds", &thr_d)) {
      if (thr_d.size() != q) return bad("thresholds 数量与 prompts 不一致");
      thr.reserve(q);
      for (double v : thr_d) {
        if (!std::isfinite(v) || v <= 0.0 || v >= 1.0) return bad("threshold 超出 (0,1)");
        thr.push_back(static_cast<float>(v));
      }
    } else {
      thr.assign(q, kDefaultThreshold);
    }

    TextState st;
    st.prompts = std::move(pr);
    st.thresholds = std::move(thr);
    double dv = 0.0;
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

    std::ifstream f(embed_path, std::ios::binary | std::ios::ate);
    if (!f) return bad("打不开文本 embedding：" + embed_path);
    const std::streamsize sz = f.tellg();
    const size_t qn = st.prompts.size();
    const size_t expect = qn * static_cast<size_t>(embed_dim) * sizeof(float);
    if (sz < 0 || static_cast<size_t>(sz) != expect) {
      std::ostringstream os;
      os << "文本 embedding 大小不匹配：" << embed_path << " 实际 " << sz << " 字节，应为 " << expect
         << "（" << qn << "×" << embed_dim << " float32）";
      return bad(os.str());
    }
    std::vector<unsigned char> raw(expect);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(expect));
    if (!f) return bad("读取文本 embedding 失败：" + embed_path);
    const std::string actual_md5 = md5_hex(raw.data(), raw.size());
    if (has_md5) {
      std::string exp_lower = expected_md5;
      for (char& ch : exp_lower) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
      if (exp_lower != actual_md5) {
        return bad("embed_md5 不匹配：json=" + expected_md5 + " bin=" + actual_md5);
      }
    }
    st.embed_md5 = actual_md5;
    st.text_embeds.resize(qn * static_cast<size_t>(embed_dim));
    std::memcpy(st.text_embeds.data(), raw.data(), expect);
    st.te_norm.resize(st.text_embeds.size());
    for (size_t qi = 0; qi < qn; ++qi) {
      const float* src = st.text_embeds.data() + qi * static_cast<size_t>(embed_dim);
      float* dst = st.te_norm.data() + qi * static_cast<size_t>(embed_dim);
      double sum = 0.0;
      for (int k = 0; k < embed_dim; ++k) sum += static_cast<double>(src[k]) * src[k];
      const float inv = 1.0f / (static_cast<float>(std::sqrt(sum)) + 1e-6f);
      for (int k = 0; k < embed_dim; ++k) dst[k] = src[k] * inv;
    }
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
      } else {
        TensorBuf tb;
        tb.name = name;
        tb.dims = dv;
        tb.bytes = elems * sizeof(float);
        if (cudaMalloc(&tb.dev, tb.bytes) != cudaSuccess) return fail("cudaMalloc(" + tb.name + ") 失败");
        if (cudaHostAlloc(reinterpret_cast<void**>(&tb.host), tb.bytes, cudaHostAllocDefault) != cudaSuccess)
          return fail("cudaHostAlloc(" + tb.name + ") 失败");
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

  bool init_text_paths(std::string* err) {
    namespace fs = std::filesystem;
    const fs::path eng(engine_path);
    const fs::path dir = eng.has_parent_path() ? eng.parent_path() : fs::path(".");
    const char* env_meta = std::getenv("RM_OWL_TEXT_META");
    meta_path = (env_meta && *env_meta) ? std::string(env_meta)
                                        : (dir / "owl_text_armor.json").string();
    std::string js;
    if (!read_text_file(meta_path, &js)) {
      *err = "读不到 OWL 文本元数据：" + meta_path +
             "（需要与 engine 同目录的 owl_text_armor.json + owl_text_armor.bin）";
      return false;
    }
    std::string embed_file;
    if (!json_get_string(js, "embed_file", &embed_file)) embed_file = "owl_text_armor.bin";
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
    if (!init_text_paths(&err)) return fail(err);
    std::string js;
    if (!read_text_file(meta_path, &js)) return fail("读不到 OWL 文本元数据：" + meta_path);
    TextState st;
    if (!read_and_validate_text(js, &st, &err)) return fail("OWL 文本配置无效：" + err);
    apply_state(std::move(st));
    meta_sig = stat_file_sig(meta_path);
    embed_sig = stat_file_sig(embed_path);
    std::cout << "  [owl] text_embeds=" << embed_path << " [" << prompts.size() << "," << embed_dim
              << "] md5=" << active_md5 << " meta=" << meta_path
              << " subpixel=" << (subpixel ? "true" : "false")
              << " nms_iou=" << nms_iou << " max_area_frac=" << max_area_frac
              << " min_box_px=" << min_box_px << " max_props=" << max_props << std::endl;
    std::cout << "  [owl] prompts:";
    for (size_t i = 0; i < prompts.size(); ++i) {
      std::cout << " \"" << prompts[i] << "\"@" << thresholds[i];
    }
    std::cout << std::endl;
    return true;
  }

  std::string sig_key(const FileSig& ms, const FileSig& es) const {
    std::ostringstream os;
    os << (ms.exists ? ms.mtime_ns : -1) << ":" << ms.size << "|"
       << (es.exists ? es.mtime_ns : -1) << ":" << es.size;
    return os.str();
  }

  // 每帧检查 meta/bin 的 mtime+size；有变化才重新读取并完整校验，失败保留旧配置。
  // 只在检测线程（detect 开头）调用；getter 用 state_mu 保护拷贝。
  void maybe_reload() {
    if (meta_path.empty() || embed_path.empty()) return;
    const FileSig ms = stat_file_sig(meta_path);
    const FileSig es = stat_file_sig(embed_path);
    if (ms == meta_sig && es == embed_sig) return;
    std::string err;
    std::string js;
    TextState st;
    bool good = read_text_file(meta_path, &js);
    if (!good) err = "读不到元数据：" + meta_path;
    else good = read_and_validate_text(js, &st, &err);
    if (!good) {
      // 同一失败签名不反复刷屏；持久错误 ≥2s 才再打一条（仍每帧重试，成功即恢复）
      const std::string fsig = sig_key(ms, es);
      const double now = now_ms();
      if (fsig != last_fail_sig || now - last_fail_log_ms >= 2000.0) {
        std::cerr << "[owl] reload failed (" << err << ") keep old; meta=" << meta_path
                  << " embed=" << embed_path << std::endl;
        last_fail_sig = fsig;
        last_fail_log_ms = now;
      }
      return;
    }
    apply_state(std::move(st));
    // 读完后再 stat 一次记录实际生效的版本，避免 reader 与 writer 交错时漏掉后续更新
    meta_sig = stat_file_sig(meta_path);
    embed_sig = stat_file_sig(embed_path);
    last_fail_sig.clear();
    last_fail_log_ms = -1e9;
    std::cout << "  [owl] reloaded prompts (" << prompts.size() << ", md5=" << active_md5
              << ", subpixel=" << (subpixel ? "true" : "false") << "):";
    for (size_t i = 0; i < prompts.size(); ++i) {
      std::cout << " \"" << prompts[i] << "\"@" << thresholds[i];
    }
    std::cout << " | embed=" << embed_path << " nms_iou=" << nms_iou
              << " max_area_frac=" << max_area_frac << " min_box_px=" << min_box_px
              << " max_props=" << max_props << " max_targets=" << max_targets << std::endl;
  }

  bool load(const std::string& path) {
    release();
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
    std::fill(dst, dst + static_cast<size_t>(3) * plane, 0.f);
    for (int c = 0; c < 3; ++c) {
      cv::Mat f;
      ch[c].convertTo(f, CV_32F, static_cast<double>(kInvStdRgb[c]),
                      -static_cast<double>(kMeanRgb[c]) * static_cast<double>(kInvStdRgb[c]));
      float* base = dst + static_cast<size_t>(c) * plane + static_cast<size_t>(top) * in_w + left;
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
                               const int img_w, const int img_h, float conf_floor) {
    const int Q = static_cast<int>(prompts.size());
    std::vector<float> thr(Q);
    for (int q = 0; q < Q; ++q) thr[q] = std::max(thresholds[q], conf_floor);

    std::vector<RawCand> cands;
    cands.reserve(32);
    for (int i = 0; i < num_boxes; ++i) {
      const float* row = ce_host + static_cast<size_t>(i) * embed_dim;
      double sum = 0.0;
      for (int k = 0; k < embed_dim; ++k) sum += static_cast<double>(row[k]) * row[k];
      const float inv_ce = 1.0f / (static_cast<float>(std::sqrt(sum)) + 1e-6f);
      int best_q = -1;
      float best_s = -1.f;
      for (int q = 0; q < Q; ++q) {
        const float* tq = te_norm.data() + static_cast<size_t>(q) * embed_dim;
        float dot = 0.f;
        for (int k = 0; k < embed_dim; ++k) dot += (row[k] * inv_ce) * tq[k];
        const float z = (dot + shift_host[i]) * scale_host[i];
        const float s = sigmoid_clip(z);
        if (s > best_s) { best_s = s; best_q = q; }
      }
      if (best_q < 0 || !(best_s > thr[best_q])) continue;
      const float* b = boxes_host + static_cast<size_t>(i) * 4;
      RawCand c;
      c.box[0] = std::max(0.f, std::min(static_cast<float>(img_w),
                                       (b[0] * in_w - left) * (static_cast<float>(img_w) / nw)));
      c.box[2] = std::max(0.f, std::min(static_cast<float>(img_w),
                                       (b[2] * in_w - left) * (static_cast<float>(img_w) / nw)));
      c.box[1] = std::max(0.f, std::min(static_cast<float>(img_h),
                                       (b[1] * in_h - top) * (static_cast<float>(img_h) / nh)));
      c.box[3] = std::max(0.f, std::min(static_cast<float>(img_h),
                                       (b[3] * in_h - top) * (static_cast<float>(img_h) / nh)));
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
    return props;
  }

  std::vector<Detection> detect(const unsigned char* bgr, int width, int height, int step,
                                const DetectOptions& opt, DetectTiming* timing) {
    std::vector<Detection> empty;
    if (!ok || !bgr || width <= 0 || height <= 0 || step < width * 3) return empty;
    // 热加载：每帧检查 models/owl_text_armor.json 与 .bin 的 mtime+size（RM_OWL_TEXT_META/_EMBED 覆盖时同样监视）
    maybe_reload();
    const double t0 = now_ms();
    const cv::Mat frame(height, width, CV_8UC3, const_cast<unsigned char*>(bgr),
                        static_cast<size_t>(step));
    int nw = 0, nh = 0, left = 0, top = 0;
    preprocess(frame, host_in, &nw, &nh, &left, &top);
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
    auto props = decode(nw, nh, left, top, width, height, conf_floor);

    struct CandWithProp {
      RefinedArmor armor;
      float prop_score;
      int prop_label;
    };
    std::vector<CandWithProp> cands;
    for (const auto& p : props) {
      auto refined = refine_in_box_armor(frame, p.box, subpixel, 3);
      for (auto& r : refined) {
        CandWithProp c;
        c.armor = std::move(r);
        c.prop_score = p.score;
        c.prop_label = p.label;
        cands.push_back(std::move(c));
      }
    }

    // 跨提案去重（同类型 armor：IoU>0.30 或包含>0.72 视为重复）
    std::stable_sort(cands.begin(), cands.end(),
                     [](const CandWithProp& a, const CandWithProp& b) {
                       return a.armor.score > b.armor.score;
                     });
    std::vector<CandWithProp> kept;
    for (auto& c : cands) {
      const auto cb = box_of_quad(c.armor.quad);
      bool dup = false;
      for (const auto& k : kept) {
        const auto kb = box_of_quad(k.armor.quad);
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
      float sig = 0.f, fpos = 0.f;
      int ncol = 0, ntot = 0;
      const LightColor col = classify_armor_color(frame, c.armor.bar_left, c.armor.bar_right,
                                                  &sig, &fpos, &ncol, &ntot);
      if (dbg) {
        std::fprintf(stderr,
                     "[owl][dbg] cand score=%.3f prop=%.3f(label=%d) method=%s quad="
                     "(%.1f,%.1f)(%.1f,%.1f)(%.1f,%.1f)(%.1f,%.1f) color=%d sig=%.1f fpos=%.2f ncol=%d/%d\n",
                     c.armor.score, c.prop_score, c.prop_label, c.armor.method.c_str(),
                     c.armor.quad[0].x, c.armor.quad[0].y, c.armor.quad[1].x, c.armor.quad[1].y,
                     c.armor.quad[2].x, c.armor.quad[2].y, c.armor.quad[3].x, c.armor.quad[3].y,
                     static_cast<int>(col), sig, fpos, ncol, ntot);
      }
      if (col == LightColor::kUnknown) continue;
      Detection d;
      d.class_id = (col == LightColor::kBlue) ? kClassBlueSmall : kClassRedSmall;
      d.conf = std::max(0.f, std::min(1.f, c.armor.score));
      float xmin = 1e9f, ymin = 1e9f, xmax = -1e9f, ymax = -1e9f;
      for (int k = 0; k < 4; ++k) {
        d.pts[k].x = std::max(0.f, std::min(static_cast<float>(width - 1), c.armor.quad[k].x));
        d.pts[k].y = std::max(0.f, std::min(static_cast<float>(height - 1), c.armor.quad[k].y));
        xmin = std::min(xmin, d.pts[k].x); xmax = std::max(xmax, d.pts[k].x);
        ymin = std::min(ymin, d.pts[k].y); ymax = std::max(ymax, d.pts[k].y);
      }
      d.bbox[0] = xmin; d.bbox[1] = ymin; d.bbox[2] = xmax; d.bbox[3] = ymax;
      dets.push_back(d);
    }
    const double t3 = now_ms();
    if (timing) {
      timing->pre_ms = static_cast<float>(t1 - t0);
      timing->infer_ms = static_cast<float>(t2 - t1);
      timing->post_ms = static_cast<float>(t3 - t2);
    }
    ++frames;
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

const std::string& OwlDetector::engine_path() const { return impl_->engine_path; }
const std::string& OwlDetector::text_meta_path() const { return impl_->meta_path; }
const std::string& OwlDetector::text_embed_path() const { return impl_->embed_path; }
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
