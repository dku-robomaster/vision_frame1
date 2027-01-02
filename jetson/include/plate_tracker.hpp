// plate_tracker.hpp —— dot_matrix 点阵屏时序跟踪 + 多板位假设 + 遮挡 ROI 局部恢复
//
// 在 OWL 检测路线中的位置：主循环每帧的 OWL 实测（颜色候选 → 4×ROI → OWL 评分框选 →
// refine_led_square_in_box 亮环外沿精修）由调用方转成 TrackerObs，经 step(frame, measured)
// 作为唯一全帧实测来源；本文件不替换 OWL 主检测，也不在全帧重跑 led_square 拒真。
// 解决的问题：OWL 框选是单帧独立的，高速自转/遮挡时相邻帧可见的往往是不同板位：
//   · 单帧拿不到"车上有几块板、转到哪了"；
//   · 局部遮挡/运动模糊使全帧候选消失时没有历史位置可用。
//
// 本文件只做"检测时序层"，不碰 Aimer/EKF：
//   1) 全帧实测：外部传入的 OWL 实测（每色可多个），quad/score/颜色保留 OWL 结果；
//      兼容入口 step(frame) 仍可用全帧 led_square 几何候选（仅离线对照/辅助）。
//   2) 板假设 PlateHyp（每色最多 max_plates_per_color=6 个）：图像空间中心/宽高/倾角/速度、
//      conf、missed（连续未实测帧数）、slot（环上 0..3 槽位）、cov_ref（健康实测时四边形内
//      同色 LED 像素覆盖率，作为遮挡核实的参考）。实测按"预测位置距离 + 尺寸比 + 颜色"
//      贪心一对一关联；未关联的实测新建假设；未实测的假设用速度外推并存活 ttl_frames 帧。
//   3) 环模型 RingGroup（每色 1 个）：把 4 块板建模为绕车心、相位差 90° 的圆环在图像上的投影：
//      车心 (cx,cy)+速度、半径 rx、基础板宽高 base_w/base_h、槽 0 相位 phi、每帧角速度 omega。
//      实测板按 top-view 方位角 theta=asin((x-cx)/rx) 关联到最近槽位（残差按 90° 取模）；
//      用锁相环更新 phi/omega/cx/rx。phi 每帧按 omega 外推，所以即使当前帧只看到一块板，
//      其它槽位（或同一槽位下一帧的位置）也能预测出来，用于遮挡 ROI 与提前追踪。
//      注：受单目信息限制，环是"图像水平轴上的正圆投影"简化模型，不估计地面单应/3D 姿态。
//   4) ROI 局部恢复：对 (a) 未实测的板假设、(b) 环上预测可见（|theta|<=70°）且本帧未被实测占据
//      的槽位，把预测板位投影回图像，在规定 ROI 小图内做两件事（不扩散到整帧背景）：
//        · 局部降阈值候选（恢复辅助，仍用纯 OpenCV 的 led_square 局部搜索）：gen_candidates(ROI, mode 0/1) → refine_candidate → 与预测几何
//          （中心 ≤0.55 side、宽高比 0.5~1.75、score≥0.30、edge≥0.52、hull_iou≥0.78 等）
//          一致才接受；quad 用局部精修结果（亮环外沿口径，不做 outer_quad_fit 外扩），
//          conf=0.5×局部几何分（≤0.48）。
//        · 颜色支撑核实：预测四边形内同色 LED 像素覆盖率 / 健康时 cov_ref ≥0.16、ROI 内同色
//          像素落在预测四边形内的比例 ≥0.60、可见像素质心偏离 ≤0.35 对角 → 接受，quad 用
//          预测四边形（遮挡时几何由历史给出），conf 按剩余覆盖率衰减（≤0.48）。
//      恢复目标 state=Recovered、conf 明显低于实测；下游 Aimer 仍按普通 Detection 做 PnP/EKF。
//   5) 纯预测（无像素证据，state=Predicted）只留在跟踪器内部用于下一帧 ROI / 诊断，不输出为
//      Detection：否则 EKF 会把伪造四角当量测更新，比外推更糟。Aimer 本身已有 10 帧外推。
//
// 局限：全遮挡（ROI 内没有任何同色 LED 像素）无法靠视觉恢复，仍靠 EKF 外推；真实遮挡物若是
// 同色/高亮会干扰颜色支撑；相机自运动无 EC 输入时由"板速度 + 车心速度"在图像空间吸收。
#pragma once

#include <opencv2/opencv.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "led_square_detector.hpp"

namespace rm {
namespace dm_track {

constexpr int kClassBlueSmall = 6;   // BS
constexpr int kClassRedSmall = 13;   // RS
constexpr float kPi = 3.14159265358979323846f;
constexpr float kHalfPi = 1.57079632679489661923f;

struct TrackerConfig {
  int max_plates_per_color = 6;      // 每色板假设上限
  int ttl_frames = 12;               // 最后一次实测后最多存活帧数（30fps≈0.4s）
  bool enable_roi_search = true;     // 遮挡/漏检时是否做预测 ROI 局部搜索
  int max_roi_searches_per_frame = 3;
  float recover_conf_cap = 0.48f;    // 恢复/局部观测 conf 上限，与实测高分区分
  // 环模型
  bool enable_ring = true;
  float max_omega_rad_per_frame = 0.77f;   // ≈44°/帧（槽位相位按 90° 取模，上限 ±45°）
  float slot_visible_cos = 0.34f;          // |theta|<=70° 的槽位才预测/搜索
  // 局部颜色支撑门限（基于 cov_ref 的比值）
  float support_min_pixels = 12.f;
  float support_min_ratio = 0.10f;
  float support_min_inside_frac = 0.60f;
  float support_max_centroid_shift = 0.35f;  // ×四边形对角
  float support_min_mean_v = 95.f;
  float support_margin_scale = 1.10f;        // 核实四边形比预测略外扩，容纳 LED 外圈点阵
};

enum class PlateState : int { kPredicted = 0, kMeasured = 1, kRecovered = 2 };

using Quad = std::array<cv::Point2f, 4>;   // TL, BL, BR, TR（原图像素，与 led_square 一致）

struct PlateHyp {
  int id = 0;
  int color = 1;                 // 1=blue 2=red
  int slot = -1;                 // 环上槽位 0..3，-1=未定
  cv::Point2f center{0.f, 0.f};
  cv::Point2f vel{0.f, 0.f};     // px/帧（实测更新；遮挡期衰减）
  float w = 0.f, h = 0.f;        // 四边形上/下边均值宽、左/右边均值高
  float angle = 0.f;             // 上边倾角 rad
  float conf = 0.f;              // 最近一次置信度
  float last_score = 0.f;        // 最近一次实测几何分（恢复时用于衰减 conf）
  float cov_ref = 0.22f;         // 健康实测时同色 LED 像素覆盖率（遮挡参考）
  int missed = 0;                // 连续未实测帧数（恢复不重置）
  int hits = 0;                  // 累计实测次数
  int age = 0;
  int last_measured_frame = -1;
  PlateState state = PlateState::kPredicted;
};

struct RingGroup {
  bool valid = false;
  int color = 1;
  cv::Point2f center{0.f, 0.f};  // 车心（图像投影）
  cv::Point2f vel{0.f, 0.f};     // px/帧
  float rx = 0.f;                // 板中心圆环半径（图像水平方向，px）
  float base_w = 0.f, base_h = 0.f;  // 正对相机时的板宽高（px）
  float phi = 0.f;               // 槽 0 的 top-view 方位角 rad（0=正对相机）
  float omega = 0.f;             // rad/帧
  float conf = 0.f;
  int frames = 0;                // 参与更新的帧数
  int last_frame = -1;
  int last_seen_frame = -1;
  float prev_phi = 0.f;
  float prev_cx = 0.f, prev_cy = 0.f;
  // 本帧更新前的预测值（诊断用）
  float pred_phi = 0.f, pred_cx = 0.f, pred_cy = 0.f;
};

// 给调用方（OwlDetector::detect_pure）的检测输出：实测 + 恢复；不含纯预测。
struct TrackedDet {
  Quad quad{};
  int color = 1;                 // 1=blue → BS(6)，2=red → RS(13)
  float conf = 0.f;
  int state = static_cast<int>(PlateState::kMeasured);   // 1=实测 2=ROI 恢复/局部观测
  int track_id = -1;
  int slot = -1;
  float score = 0.f;             // 几何分（实测=led_square score；恢复=衰减后）
  int recover_mode = 0;          // 0=无 1=局部候选精修 2=颜色支撑
  cv::Rect2f box{};
};

// 外部实测输入：主循环把每帧 OWL 路线（颜色候选 → 4×ROI → OWL 评分框选 → refine_led_square_in_box）
// 的 Detection 转成 TrackerObs 作为 measurements。OWL 实测不走 led_square 全帧候选/拒真。
struct TrackerObs {
  Quad quad{};                   // TL, BL, BR, TR（原图像素，亮环外沿口径）
  int color = 1;                 // 1=blue 2=red
  float score = 0.f;
};

struct FrameDebug {
  int frame = 0;
  int n_full_obs = 0;
  int n_recovered = 0;
  int n_recover_candidate = 0;
  int n_recover_support = 0;
  int n_roi_searches = 0;
  int n_measured_by_color[2] = {0, 0};
  // top-view 环一致性（本帧实测板相对更新前相位预测的残差，度）
  int n_ring_assoc = 0;
  float angle_resid_deg_mean = 0.f;
  float angle_resid_deg_absmax = 0.f;
  float center_pred_err_px_mean = 0.f;   // 实测中心 vs 环槽位预测中心的距离（更新前）
  float ring_omega_deg = 0.f;
  float ring_rx = 0.f;
  struct ReqDbg {
    int color = 1;
    float x = 0.f, y = 0.f, w = 0.f, h = 0.f;
    int hyp = -1, slot = -1;
    bool searched = false, ok = false;
    int mode = 0;
    float cov = 0.f, ratio = 0.f, inside = 0.f, shift = 0.f;
    float rx = 0.f, ry = 0.f;
  };
  std::vector<ReqDbg> reqs;
};

namespace detail {

inline float clampf(float v, float lo, float hi) { return std::max(lo, std::min(hi, v)); }

inline float wrap_pi(float a) {
  while (a > kPi) a -= 2.f * kPi;
  while (a <= -kPi) a += 2.f * kPi;
  return a;
}

// 取模到 (-45°, 45°]：板位每 90° 等价（4 块板不可区分编号）
inline float wrap_quarter(float a) {
  const float q = 0.5f * kPi;
  while (a > 0.25f * kPi) a -= q;
  while (a <= -0.25f * kPi) a += q;
  return a;
}

inline cv::Point2f quad_center(const Quad& q) {
  cv::Point2f c(0.f, 0.f);
  for (int i = 0; i < 4; ++i) c += q[i];
  return c * 0.25f;
}

inline float quad_w(const Quad& q) {
  // TL,BL,BR,TR：上边 TL→TR，下边 BL→BR
  const float a = static_cast<float>(cv::norm(q[3] - q[0]));
  const float b = static_cast<float>(cv::norm(q[2] - q[1]));
  return 0.5f * (a + b);
}

inline float quad_h(const Quad& q) {
  const float a = static_cast<float>(cv::norm(q[1] - q[0]));
  const float b = static_cast<float>(cv::norm(q[2] - q[3]));
  return 0.5f * (a + b);
}

inline float quad_angle(const Quad& q) {
  const cv::Point2f u = q[3] - q[0];   // 上边 TL→TR
  return std::atan2(u.y, u.x);
}

inline float quad_area_poly(const std::array<cv::Point2f, 4>& c) {
  double s = 0.0;
  for (int i = 0; i < 4; ++i) {
    const cv::Point2f& a = c[i];
    const cv::Point2f& b = c[(i + 1) % 4];
    s += static_cast<double>(a.x) * b.y - static_cast<double>(a.y) * b.x;
  }
  return static_cast<float>(0.5 * std::fabs(s));
}

inline cv::Rect2f quad_bbox(const Quad& q) {
  float x0 = q[0].x, x1 = q[0].x, y0 = q[0].y, y1 = q[0].y;
  for (int i = 1; i < 4; ++i) {
    x0 = std::min(x0, q[i].x); x1 = std::max(x1, q[i].x);
    y0 = std::min(y0, q[i].y); y1 = std::max(y1, q[i].y);
  }
  return cv::Rect2f(x0, y0, x1 - x0, y1 - y0);
}

// 以中心/宽高/倾角生成 TL,BL,BR,TR 四边形（倾角 = 上边方向）。
inline Quad make_rect_quad(const cv::Point2f& c, float w, float h, float angle) {
  const cv::Point2f u(std::cos(angle), std::sin(angle));
  const cv::Point2f v(-std::sin(angle), std::cos(angle));
  const cv::Point2f hw = u * (0.5f * w), hh = v * (0.5f * h);
  return Quad{c - hw - hh, c - hw + hh, c + hw + hh, c + hw - hh};
}

inline float iou_rect(const cv::Rect2f& a, const cv::Rect2f& b) {
  const float x1 = std::max(a.x, b.x), y1 = std::max(a.y, b.y);
  const float x2 = std::min(a.x + a.width, b.x + b.width);
  const float y2 = std::min(a.y + a.height, b.y + b.height);
  const float inter = std::max(0.f, x2 - x1) * std::max(0.f, y2 - y1);
  const float uni = a.width * a.height + b.width * b.height - inter;
  return uni > 0.f ? inter / uni : 0.f;
}

// 与 led_square::detect 相同的两段式流程（mode0 主路径；仅当主路径"没有任何候选且无通过"时
// 才回退 mode1），区别只是保留每色全部通过拒真的候选。排序按 score 降序；每种颜色的第一个
// 就是旧 detect() 的输出。
inline std::vector<rm::led_square::Candidate> detect_all_candidates(const cv::Mat& frame) {
  using namespace rm::led_square;
  std::vector<Candidate> out;
  if (frame.empty() || frame.type() != CV_8UC3) return out;
  auto run_pass = [&](int mode) -> bool {
    std::vector<Candidate> cands = rm::led_square::detail::gen_candidates(frame, mode);
    const bool had_candidates = !cands.empty();
    std::stable_sort(cands.begin(), cands.end(),
                     [](const Candidate& a, const Candidate& b) { return a.area > b.area; });
    if (cands.size() > 16) cands.resize(16);
    for (auto& c : cands) {
      if (std::min(c.box.width, c.box.height) < 24) continue;
      if (!rm::led_square::detail::refine_candidate(frame, &c)) continue;
      if (!rm::led_square::detail::accept(c)) continue;
      // 口径统一为亮环外沿：不追加 outer_quad_fit（屏模块/灰壳外沿口径已被否决，
      // 且与 OWL 路线 Detection 的亮环外沿不一致，恢复框会偏大一圈）。
      out.push_back(c);
    }
    return had_candidates;
  };
  const bool mid_had = run_pass(0);
  if (out.empty() && !mid_had) run_pass(1);
  std::stable_sort(out.begin(), out.end(),
                   [](const Candidate& a, const Candidate& b) { return a.score > b.score; });
  return out;
}

// 同色 LED 像素在四边形内/ROI 内的支撑统计。
struct Support {
  int n_in = 0;          // 四边形内同色像素（strict 主，relaxed 兜底同时统计）
  int n_in_strict = 0;
  int n_in_relaxed = 0;
  int n_roi_strict = 0;
  int n_roi_relaxed = 0;
  float area = 0.f;
  float cov = 0.f;       // n_in_strict / 四边形面积
  float cov_relaxed = 0.f;
  cv::Point2f centroid{0.f, 0.f};
  float mean_v = 0.f;
  cv::Point2f centroid_relaxed{0.f, 0.f};
  float mean_v_relaxed = 0.f;
};

inline Support measure_support(const cv::Mat& frame, const Quad& q, int color) {
  Support s;
  const int W = frame.cols, H = frame.rows;
  s.area = quad_area_poly(q);
  const cv::Rect2f bb = quad_bbox(q);
  cv::Rect r(static_cast<int>(std::floor(bb.x)), static_cast<int>(std::floor(bb.y)),
             static_cast<int>(std::ceil(bb.width)) + 1, static_cast<int>(std::ceil(bb.height)) + 1);
  r &= cv::Rect(0, 0, W, H);
  if (r.width < 3 || r.height < 3 || s.area < 1.f) return s;
  cv::Mat qm = cv::Mat::zeros(r.height, r.width, CV_8U);
  std::vector<cv::Point> pts;
  pts.reserve(4);
  for (int k = 0; k < 4; ++k) {
    pts.emplace_back(static_cast<int>(std::lround(q[k].x - r.x)), static_cast<int>(std::lround(q[k].y - r.y)));
  }
  cv::fillConvexPoly(qm, pts, cv::Scalar(255));
  double sx = 0.0, sy = 0.0, sv = 0.0;
  double sxr = 0.0, syr = 0.0, svr = 0.0;
  for (int y = 0; y < r.height; ++y) {
    const cv::Vec3b* src = frame.ptr<cv::Vec3b>(r.y + y);
    const uchar* m = qm.ptr<uchar>(y);
    for (int x = 0; x < r.width; ++x) {
      const int b = src[r.x + x][0], g = src[r.x + x][1], rr = src[r.x + x][2];
      bool strict, relaxed;
      if (color == 1) {
        strict = (b >= 150 && b - g >= 40 && b - rr >= 60);
        relaxed = (b >= 100 && b - g >= 24 && b - rr >= 36 && b >= g && b >= rr);
      } else {
        strict = (rr >= 150 && rr - g >= 40 && rr - b >= 60);
        relaxed = (rr >= 100 && rr - g >= 24 && rr - b >= 36 && rr >= g && rr >= b);
      }
      if (strict) ++s.n_roi_strict;
      if (relaxed) ++s.n_roi_relaxed;
      if (!m[x]) continue;
      if (strict) {
        ++s.n_in_strict;
        sx += x + r.x; sy += y + r.y;
        sv += std::max(b, std::max(g, rr));
      }
      if (relaxed) {
        ++s.n_in_relaxed;
        if (m[x]) {
          sxr += x + r.x; syr += y + r.y;
          svr += std::max(b, std::max(g, rr));
        }
      }
    }
  }
  s.n_in = s.n_in_strict;
  s.cov = s.n_in_strict / std::max(1.f, s.area);
  s.cov_relaxed = s.n_in_relaxed / std::max(1.f, s.area);
  if (s.n_in_strict > 0) {
    s.centroid = cv::Point2f(static_cast<float>(sx / s.n_in_strict), static_cast<float>(sy / s.n_in_strict));
    s.mean_v = static_cast<float>(sv / s.n_in_strict);
  }
  if (s.n_in_relaxed > 0) {
    s.centroid_relaxed = cv::Point2f(static_cast<float>(sxr / s.n_in_relaxed), static_cast<float>(syr / s.n_in_relaxed));
    s.mean_v_relaxed = static_cast<float>(svr / s.n_in_relaxed);
  }
  return s;
}

struct Recovery {
  bool ok = false;
  int mode = 0;            // 1=局部候选精修 2=颜色支撑（预测四边形）
  Quad quad{};
  float conf = 0.f;
  float score = 0.f;
  float cov = 0.f;
  float ratio = 0.f;
  float support_frac = 0.f;
  float centroid_shift = 0.f;
};

// 局部降阈值候选：只在预测板位附近 ROI 小图内重跑 gen_candidates/refine_candidate，
// 用比 accept() 宽的门限 + 与预测几何一致性验收。命中时返回局部精修后的 quad。
inline bool local_candidate_search(const cv::Mat& frame, const cv::Point2f& pred_c,
                                   float pred_w, float pred_h, int color, Recovery* out) {
  using namespace rm::led_square;
  const int W = frame.cols, H = frame.rows;
  const float side = std::max(8.f, std::max(pred_w, pred_h));
  int rs = static_cast<int>(std::lround(side * 2.1f + 18.f));
  rs = std::max(44, std::min(260, rs));
  const int cx = static_cast<int>(std::lround(pred_c.x));
  const int cy = static_cast<int>(std::lround(pred_c.y));
  int rx0 = std::max(0, std::min(W - rs, cx - rs / 2));
  int ry0 = std::max(0, std::min(H - rs, cy - rs / 2));
  if (W < 44 || H < 44) return false;
  rs = std::min(rs, std::min(W, H));
  rx0 = std::max(0, std::min(W - rs, rx0));
  ry0 = std::max(0, std::min(H - rs, ry0));
  const cv::Rect roi_rect(rx0, ry0, rs, rs);
  const cv::Mat roi = frame(roi_rect);
  float best_score = -1.f;
  Candidate best;
  for (int mode = 1; mode >= 0; --mode) {
    std::vector<Candidate> cands = rm::led_square::detail::gen_candidates(roi, mode);
    if (cands.empty()) continue;
    std::stable_sort(cands.begin(), cands.end(),
                     [](const Candidate& a, const Candidate& b) { return a.area > b.area; });
    if (cands.size() > 8) cands.resize(8);
    for (auto& c : cands) {
      if (c.color != color) continue;
      if (!rm::led_square::detail::refine_candidate(roi, &c)) continue;
      if (c.score < 0.30f) continue;
      if (c.aspect < 0.45f || c.aspect > 2.20f) continue;
      if (c.q_vstd < 26.f || c.edge_density < 0.52f) continue;
      if (c.hull_iou < 0.78f || c.qfill < 0.42f) continue;
      // 与全帧实测相同的口径：亮环外沿（不追加 outer_quad_fit 外扩到屏模块/灰壳外沿）。
      Quad q;
      for (int k = 0; k < 4; ++k) q[k] = c.quad[k] + cv::Point2f(static_cast<float>(rx0), static_cast<float>(ry0));
      const cv::Point2f cc = quad_center(q);
      const float dist = static_cast<float>(cv::norm(cc - pred_c));
      if (dist > std::max(0.55f * side, 12.f)) continue;
      const float ww = quad_w(q), hh = quad_h(q);
      const float rw = ww / std::max(1.f, pred_w), rh = hh / std::max(1.f, pred_h);
      if (rw < 0.50f || rw > 1.75f || rh < 0.50f || rh > 1.75f) continue;
      if (c.score > best_score) {
        best_score = c.score;
        best = c;
        out->quad = q;
      }
    }
    if (best_score > 0.f) break;   // 宽松路径已命中就不再跑严格路径
  }
  if (best_score <= 0.f) return false;
  out->ok = true;
  out->mode = 1;
  out->score = best_score;
  out->conf = clampf(0.5f * best_score, 0.05f, 0.48f);
  return true;
}

// 颜色支撑核实：预测四边形内仍有足够同色 LED 像素（遮挡后剩余部分），且像素集中在预测位置。
inline bool support_verify(const cv::Mat& frame, const Quad& pred_quad, int color,
                           float cov_ref, float last_score, const TrackerConfig& cfg, Recovery* out) {
  // 预测板位来自环模型/上一帧实测，宽度常因透视估算略偏小；核实前把四边形绕中心外扩
  // support_margin_scale，保证 LED 外圈点阵落在核实区域内（输出也使用这个四边形）。
  Quad check_quad = pred_quad;
  {
    const cv::Point2f c = quad_center(pred_quad);
    const float k = cfg.support_margin_scale;
    for (int i = 0; i < 4; ++i) check_quad[i] = c + k * (pred_quad[i] - c);
  }
  const Support s = measure_support(frame, check_quad, color);
  const float exp_cov = std::max(0.04f, cov_ref);
  const float w = quad_w(check_quad), h = quad_h(check_quad);
  const float diam = std::sqrt(w * w + h * h);
  // strict 主路径
  const float ratio_s = s.cov / exp_cov;
  const float inside_s = s.n_roi_strict > 0 ? static_cast<float>(s.n_in_strict) / s.n_roi_strict : 0.f;
  const float shift_s = s.n_in_strict > 0
      ? static_cast<float>(cv::norm(s.centroid - quad_center(check_quad))) / std::max(1.f, diam) : 1e9f;
  out->cov = s.cov;
  out->ratio = ratio_s;
  out->support_frac = inside_s;
  out->centroid_shift = shift_s;
  bool ok = static_cast<float>(s.n_in_strict) >= cfg.support_min_pixels && ratio_s >= cfg.support_min_ratio &&
            inside_s >= cfg.support_min_inside_frac && shift_s <= cfg.support_max_centroid_shift;
  float ratio = ratio_s, cov = s.cov, inside = inside_s, shift = shift_s;
  if (!ok) {
    // relaxed 兜底：偏暗/偏色 LED；要求更高覆盖比与平均亮度，防止暗塑料误入
    const float ratio_r = s.cov_relaxed / (exp_cov * 1.6f);
    const float inside_r = s.n_roi_relaxed > 0 ? static_cast<float>(s.n_in_relaxed) / s.n_roi_relaxed : 0.f;
    const float shift_r = s.n_in_relaxed > 0
        ? static_cast<float>(cv::norm(s.centroid_relaxed - quad_center(check_quad))) / std::max(1.f, diam) : 1e9f;
    if (s.n_in_relaxed >= 24 && ratio_r >= 0.20f && inside_r >= 0.65f &&
        shift_r <= 0.40f && s.mean_v_relaxed >= cfg.support_min_mean_v) {
      ok = true;
      ratio = ratio_r; cov = s.cov_relaxed; inside = inside_r; shift = shift_r;
    }
  }
  if (!ok) return false;
  out->ok = true;
  out->mode = 2;
  out->quad = check_quad;
  out->cov = cov;
  out->ratio = ratio;
  out->support_frac = inside;
  out->centroid_shift = shift;
  out->score = clampf(0.5f * std::max(0.2f, last_score) * clampf(ratio, 0.25f, 1.f), 0.05f, 0.48f);
  out->conf = out->score;
  return true;
}

}  // namespace detail

class PlateTracker {
 public:
  explicit PlateTracker(const TrackerConfig& cfg = TrackerConfig()) : cfg_(cfg) {
    for (auto& g : groups_) g = RingGroup();
  }

  void reset() {
    plates_.clear();
    for (auto& g : groups_) g = RingGroup();
    frame_no_ = 0;
    next_id_ = 1;
    dbg_ = FrameDebug();
  }

  const TrackerConfig& config() const { return cfg_; }
  TrackerConfig& mutable_config() { return cfg_; }
  const std::vector<PlateHyp>& plates() const { return plates_; }
  const RingGroup& group(int color) const { return groups_[color == 2 ? 1 : 0]; }
  const FrameDebug& debug() const { return dbg_; }
  int frame_no() const { return frame_no_; }
  int total_recovered() const { return total_recovered_; }
  int total_measured() const { return total_measured_; }
  int total_searches() const { return total_searches_; }
  int frame_with_multi_measured() const { return frames_multi_measured_; }
  int max_measured_in_frame() const { return max_measured_; }

  // 兼容旧入口：全帧 led_square 几何候选作为实测（仅离线对照/辅助用）。
  std::vector<TrackedDet> step(const cv::Mat& frame_bgr) {
    return step_impl(frame_bgr, true, nullptr);
  }

  // 主循环入口：外部实测（OWL 路线的 Detection 转换结果）作为 measurements，不再全帧跑
  // led_square；led_square 只用于缺失假设/环槽位的局部 ROI 候选恢复，并叠加颜色支撑核实。
  std::vector<TrackedDet> step(const cv::Mat& frame_bgr, const std::vector<TrackerObs>& measured) {
    return step_impl(frame_bgr, false, &measured);
  }

 private:
  // 处理一帧 BGR 图像（按时间顺序逐帧调用）。返回本帧应交给下游的 Detection 级结果。
  std::vector<TrackedDet> step_impl(const cv::Mat& frame_bgr, bool full_frame_led,
                                    const std::vector<TrackerObs>* external) {
    std::vector<TrackedDet> out;
    if (frame_bgr.empty() || frame_bgr.type() != CV_8UC3) return out;
    using namespace detail;
    ++frame_no_;
    dbg_ = FrameDebug();
    dbg_.frame = frame_no_;

    // ---------- 1. 预测：板假设按速度外推，环按 omega / 车心速度外推 ----------
    for (auto& p : plates_) {
      p.age++;
      p.center += p.vel;
      if (p.missed > 0) p.vel *= 0.85f;   // 遮挡期速度衰减，防止长外推跑飞
      p.missed++;
      p.state = PlateState::kPredicted;
    }
    for (auto& g : groups_) {
      if (!g.valid) continue;
      g.pred_phi = g.phi;
      g.pred_cx = g.center.x;
      g.pred_cy = g.center.y;
      g.phi += g.omega;
      g.center += g.vel;
      g.last_seen_frame = g.last_frame;
    }

    // ---------- 2. 实测：主路径 = 外部 measurements（OWL）；旧入口 = 全帧 led_square 候选 ----------
    struct Obs {
      Quad quad{};
      cv::Point2f center{0.f, 0.f};
      float w = 0.f, h = 0.f, angle = 0.f, score = 0.f, cov = 0.f;
      int color = 1;
    };
    std::vector<Obs> obs;
    if (external != nullptr) {
      obs.reserve(external->size());
      for (const auto& m : *external) {
        if (m.color != 1 && m.color != 2) continue;
        Obs o;
        o.quad = m.quad;
        o.center = quad_center(o.quad);
        o.w = quad_w(o.quad);
        o.h = quad_h(o.quad);
        o.angle = quad_angle(o.quad);
        if (!(o.w > 2.f) || !(o.h > 2.f)) continue;
        o.score = m.score;
        o.color = m.color;
        o.cov = measure_support(frame_bgr, o.quad, o.color).cov;
        obs.push_back(o);
      }
    } else if (full_frame_led) {
      std::vector<rm::led_square::Candidate> cands = detect_all_candidates(frame_bgr);
      obs.reserve(cands.size());
      for (const auto& c : cands) {
        Obs o;
        for (int k = 0; k < 4; ++k) o.quad[k] = c.quad[k];
        o.center = quad_center(o.quad);
        o.w = quad_w(o.quad);
        o.h = quad_h(o.quad);
        o.angle = quad_angle(o.quad);
        o.score = c.score;
        o.color = c.color;
        o.cov = measure_support(frame_bgr, o.quad, o.color).cov;
        obs.push_back(o);
      }
    }
    dbg_.n_full_obs = static_cast<int>(obs.size());
    dbg_.n_measured_by_color[0] = 0;
    dbg_.n_measured_by_color[1] = 0;
    for (const auto& o : obs) dbg_.n_measured_by_color[o.color == 2 ? 1 : 0]++;
    total_measured_ += static_cast<int>(obs.size());
    if (dbg_.n_measured_by_color[0] + dbg_.n_measured_by_color[1] > max_measured_)
      max_measured_ = dbg_.n_measured_by_color[0] + dbg_.n_measured_by_color[1];
    if (dbg_.n_measured_by_color[0] + dbg_.n_measured_by_color[1] >= 2) ++frames_multi_measured_;

    // ---------- 3. 实测 → 板假设关联（按颜色分开，贪心最近、一对一） ----------
    struct AssignedHyp { int hyp_index = -1; int obs_index = -1; float cost = 1e9f; };
    std::vector<int> obs_to_hyp(obs.size(), -1);
    std::vector<AssignedHyp> pairs;
    for (size_t oi = 0; oi < obs.size(); ++oi) {
      const Obs& o = obs[oi];
      for (size_t pi = 0; pi < plates_.size(); ++pi) {
        const PlateHyp& p = plates_[pi];
        if (p.color != o.color) continue;
        const float diag = std::sqrt(p.w * p.w + p.h * p.h);
        const float dist = static_cast<float>(cv::norm(o.center - p.center));
        float gate = std::max(0.95f * diag, 22.f) + std::min(p.missed, 4) * 0.22f * diag;
        const float dt_ring = (groups_[p.color == 2 ? 1 : 0].valid && p.slot >= 0) ? 0.25f * diag : 0.f;
        gate += dt_ring;
        gate = std::min(gate, 210.f);
        if (dist > gate) continue;
        const float wr = o.w / std::max(1.f, p.w), hr = o.h / std::max(1.f, p.h);
        const float lo = p.missed > 0 ? 0.50f : 0.62f, hi = p.missed > 0 ? 1.90f : 1.65f;
        if (wr < lo || wr > hi || hr < lo || hr > hi) continue;
        AssignedHyp a;
        a.hyp_index = static_cast<int>(pi);
        a.obs_index = static_cast<int>(oi);
        a.cost = dist + 0.25f * diag * (std::fabs(wr - 1.f) + std::fabs(hr - 1.f));
        pairs.push_back(a);
      }
    }
    std::stable_sort(pairs.begin(), pairs.end(),
                     [](const AssignedHyp& a, const AssignedHyp& b) { return a.cost < b.cost; });
    std::vector<bool> hyp_taken(plates_.size(), false);
    for (const auto& a : pairs) {
      if (obs_to_hyp[a.obs_index] >= 0 || hyp_taken[a.hyp_index]) continue;
      obs_to_hyp[a.obs_index] = a.hyp_index;
      hyp_taken[a.hyp_index] = true;
      // 用预测位置计算残差做速度更新
      PlateHyp& p = plates_[a.hyp_index];
      const Obs& o = obs[a.obs_index];
      const cv::Point2f pred_c = p.center;
      const cv::Point2f r = o.center - pred_c;
      if (p.hits > 0) {
        p.center = pred_c + 0.68f * r;
        cv::Point2f nv = 0.55f * p.vel + 0.45f * r;
        const float diag = std::sqrt(p.w * p.w + p.h * p.h);
        const float maxv = std::max(90.f, 2.2f * diag);
        const float vn = static_cast<float>(cv::norm(nv));
        if (vn > maxv) nv *= maxv / vn;
        p.vel = nv;
      } else {
        p.center = o.center;
        p.vel = cv::Point2f(0.f, 0.f);
      }
      p.w = p.hits > 0 ? 0.5f * p.w + 0.5f * o.w : o.w;
      p.h = p.hits > 0 ? 0.5f * p.h + 0.5f * o.h : o.h;
      p.angle = p.hits > 0 ? p.angle + 0.5f * wrap_pi(o.angle - p.angle) : o.angle;
      p.conf = clampf(o.score, 0.05f, 0.999f);
      p.last_score = o.score;
      p.cov_ref = p.hits > 0 ? clampf(0.6f * p.cov_ref + 0.4f * o.cov, 0.05f, 0.9f)
                             : clampf(o.cov, 0.06f, 0.9f);
      p.missed = 0;
      p.hits++;
      p.last_measured_frame = frame_no_;
      p.state = PlateState::kMeasured;
    }
    // 未关联实测 → 新假设
    for (size_t oi = 0; oi < obs.size(); ++oi) {
      if (obs_to_hyp[oi] >= 0) continue;
      const Obs& o = obs[oi];
      PlateHyp p;
      p.id = next_id_++;
      p.color = o.color;
      p.center = o.center;
      p.w = o.w; p.h = o.h;
      p.angle = o.angle;
      p.conf = clampf(o.score, 0.05f, 0.999f);
      p.last_score = o.score;
      p.cov_ref = clampf(o.cov, 0.06f, 0.9f);
      p.missed = 0;
      p.hits = 1;
      p.age = 0;
      p.last_measured_frame = frame_no_;
      p.state = PlateState::kMeasured;
      plates_.push_back(p);
      obs_to_hyp[oi] = static_cast<int>(plates_.size()) - 1;
    }
    // 每色假设上限：挤掉 missed 最大、conf 最低的
    for (int color = 1; color <= 2; ++color) {
      while (true) {
        std::vector<int> idx;
        for (size_t i = 0; i < plates_.size(); ++i) if (plates_[i].color == color) idx.push_back(static_cast<int>(i));
        if (static_cast<int>(idx.size()) <= cfg_.max_plates_per_color) break;
        int victim = -1;
        float worst = 1e9f;
        for (int i : idx) {
          if (plates_[i].state == PlateState::kMeasured) continue;
          const float key = plates_[i].conf - 0.05f * plates_[i].missed;
          if (key < worst) { worst = key; victim = i; }
        }
        if (victim < 0) victim = idx.front();
        plates_.erase(plates_.begin() + victim);
        for (int& x : obs_to_hyp) if (x > victim) --x;
      }
    }

    // ---------- 4. 环模型更新（只用全帧实测；记录 top-view 角度残差/中心预测误差） ----------
    for (int color = 1; color <= 2; ++color) {
      std::vector<const Obs*> g_obs;
      for (const auto& o : obs) if (o.color == color) g_obs.push_back(&o);
      dbg_.ring_omega_deg = 0.f;
      if (cfg_.enable_ring) update_group(color, g_obs, &dbg_);
    }
    // 实测假设挂槽位
    for (size_t oi = 0; oi < obs.size(); ++oi) {
      const int hi = obs_to_hyp[oi];
      if (hi < 0) continue;
      const RingGroup& g = groups_[obs[oi].color == 2 ? 1 : 0];
      if (!g.valid || g.rx < 1.f) continue;
      const float th = theta_of(g, obs[oi].center.x);
      const int k = static_cast<int>(std::lround((th - g.phi) / kHalfPi));
      plates_[hi].slot = ((k % 4) + 4) % 4;
    }

    // ---------- 5. 预测 ROI 局部恢复 ----------
    std::vector<cv::Point2f> out_centers;     // 已占据的位置（实测 + 已恢复），用于去重
    std::vector<bool> out_is_measured;
    std::vector<int> out_hyp_index;
    for (size_t oi = 0; oi < obs.size(); ++oi) {
      out_centers.push_back(obs[oi].center);
      out_is_measured.push_back(true);
      out_hyp_index.push_back(obs_to_hyp[oi]);
    }
    // 每色每槽是否已被本帧输出占据
    bool slot_occupied[2][4] = {{false, false, false, false}, {false, false, false, false}};
    auto mark_slot = [&](int color, int hi) {
      if (hi < 0) return;
      const RingGroup& g = groups_[color == 2 ? 1 : 0];
      if (!g.valid || g.rx < 1.f) return;
      const float th = theta_of(g, plates_[hi].center.x);
      const int k = static_cast<int>(std::lround((th - g.phi) / kHalfPi));
      slot_occupied[color == 2 ? 1 : 0][((k % 4) + 4) % 4] = true;
    };
    for (size_t oi = 0; oi < obs.size(); ++oi) mark_slot(obs[oi].color, obs_to_hyp[oi]);
    // 未实测的旧假设也占据它上次所在的槽位，交给 (a) 的板速度 ROI 处理，不再重复搜同槽位
    for (const auto& p : plates_) {
      if (p.state != PlateState::kPredicted || p.slot < 0) continue;
      slot_occupied[p.color == 2 ? 1 : 0][((p.slot % 4) + 4) % 4] = true;
    }

    struct RoiReq {
      int color = 1;
      cv::Point2f center{0.f, 0.f};
      float w = 0.f, h = 0.f, angle = 0.f;
      int hyp_index = -1;      // >=0：已有假设
      int slot = -1;           // >=0：环槽位新建
      float cov_ref = 0.22f;
      float last_score = 0.5f;
      float priority = 0.f;
    };
    std::vector<RoiReq> reqs;
    if (cfg_.enable_roi_search) {
      // (a) 未实测的板假设（Predicted）
      for (size_t hi = 0; hi < plates_.size(); ++hi) {
        const PlateHyp& p = plates_[hi];
        if (p.state != PlateState::kPredicted) continue;
        if (p.missed > cfg_.ttl_frames) continue;
        RoiReq r;
        r.color = p.color;
        r.center = p.center;
        r.w = p.w; r.h = p.h; r.angle = p.angle;
        // 有环且槽位已知：板位由环模型当前帧的槽位投影给出（旋转由 omega/phi 驱动），
        // 不再用可能已过时的"最后位置 + 速度"外推。
        const RingGroup& gp = groups_[p.color == 2 ? 1 : 0];
        if (cfg_.enable_ring && gp.valid && gp.rx > 2.f && gp.base_w > 4.f && p.slot >= 0) {
          const float th_now = theta_of(gp, p.center.x);
          int k = static_cast<int>(std::lround((th_now - gp.phi) / kHalfPi));
          // 调整 k 使槽位编号一致（k mod 4 == p.slot）
          const int want = ((p.slot % 4) + 4) % 4;
          int km = ((k % 4) + 4) % 4;
          k += (want - km);
          float th = gp.phi + k * kHalfPi;
          const float c = std::cos(th);
          if (c < cfg_.slot_visible_cos) continue;   // 该槽位已转到背面/侧面，不再搜索
          th = wrap_pi(th);
          r.center = cv::Point2f(gp.center.x + gp.rx * std::sin(th), gp.center.y);
          r.w = gp.base_w * (0.45f + 0.55f * std::max(0.f, c));
          r.h = gp.base_h * (0.90f + 0.10f * std::max(0.f, c));
          r.angle = 0.f;
        }
        r.hyp_index = static_cast<int>(hi);
        r.slot = p.slot;
        r.cov_ref = p.cov_ref;
        r.last_score = p.last_score;
        r.priority = 100.f - p.missed * 4.f + p.conf * 10.f;
        reqs.push_back(r);
      }
      // (b) 环上预测可见、但本帧尚无实测/假设输出占据的槽位
      if (cfg_.enable_ring) {
        bool slot_req_added[2][4] = {{false, false, false, false}, {false, false, false, false}};
        for (int color = 1; color <= 2; ++color) {
          const RingGroup& g = groups_[color == 2 ? 1 : 0];
          if (!g.valid || g.rx < 2.f || g.base_w < 4.f) continue;
          const int gi = color == 2 ? 1 : 0;
          for (int k = -5; k <= 5; ++k) {
            float th = g.phi + k * kHalfPi;
            th = wrap_pi(th);
            const int slot = ((k % 4) + 4) % 4;
            const float c = std::cos(th);
            if (c < cfg_.slot_visible_cos) continue;
            if (slot_occupied[gi][slot]) continue;
            if (slot_req_added[gi][slot]) continue;
            // 已有同色未实测假设落在这个槽位附近时，交给 (a) 处理（不重复搜索）
            RoiReq r;
            r.color = color;
            r.center = cv::Point2f(g.center.x + g.rx * std::sin(th), g.center.y);
            r.w = g.base_w * (0.45f + 0.55f * c);
            r.h = g.base_h * (0.90f + 0.10f * c);
            r.angle = 0.f;
            r.slot = slot;
            float cov_med = 0.22f, score_med = 0.6f;
            int cnt = 0;
            for (const auto& p : plates_) {
              if (p.color != color) continue;
              cov_med += p.cov_ref; score_med += p.last_score; ++cnt;
            }
            if (cnt > 0) { cov_med /= (cnt + 1); score_med = (score_med - 0.6f) / cnt; }
            r.cov_ref = cov_med;
            r.last_score = score_med;
            r.priority = 55.f + 15.f * c;
            reqs.push_back(r);
            slot_req_added[gi][slot] = true;
          }
        }
      }
    }
    std::stable_sort(reqs.begin(), reqs.end(), [](const RoiReq& a, const RoiReq& b) { return a.priority > b.priority; });
    dbg_.reqs.clear();
    for (const auto& r : reqs) {
      FrameDebug::ReqDbg d;
      d.color = r.color; d.x = r.center.x; d.y = r.center.y; d.w = r.w; d.h = r.h;
      d.hyp = r.hyp_index; d.slot = r.slot;
      dbg_.reqs.push_back(d);
    }
    int searched = 0;
    struct OutRec {
      Recovery rec;
      int color = 1;
      int track_id = -1;
      int slot = -1;
    };
    std::vector<OutRec> recovered_held;   // 存下颜色/编号，避免后续假设数组变动使索引失效
    for (const auto& r : reqs) {
      if (searched >= cfg_.max_roi_searches_per_frame) break;
      // 去重：靠近已经输出的实测/恢复目标就不再搜
      bool dup = false;
      const float side = std::max(r.w, r.h);
      for (size_t i = 0; i < out_centers.size(); ++i) {
        if (static_cast<float>(cv::norm(out_centers[i] - r.center)) < 0.55f * side) { dup = true; break; }
      }
      if (dup) continue;
      ++searched;
      ++total_searches_;
      Recovery rec;
      bool ok = local_candidate_search(frame_bgr, r.center, r.w, r.h, r.color, &rec);
      if (!ok) {
        const Quad pq = make_rect_quad(r.center, r.w, r.h, r.angle);
        ok = support_verify(frame_bgr, pq, r.color, r.cov_ref, r.last_score, cfg_, &rec);
      }
      for (auto& rd : dbg_.reqs) {
        if (rd.searched) continue;
        if (rd.color == r.color && rd.hyp == r.hyp_index && rd.slot == r.slot &&
            std::fabs(rd.x - r.center.x) < 1e-3f && std::fabs(rd.y - r.center.y) < 1e-3f) {
          rd.searched = true; rd.ok = ok; rd.mode = rec.mode; rd.cov = rec.cov; rd.ratio = rec.ratio;
          rd.inside = rec.support_frac; rd.shift = rec.centroid_shift;
          if (ok) { rd.rx = quad_center(rec.quad).x; rd.ry = quad_center(rec.quad).y; }
          break;
        }
      }
      if (!ok) continue;
      // 与预测几何一致性再核一遍（候选路径已查过；支撑路径 quad 即预测）
      const cv::Point2f rc = quad_center(rec.quad);
      if (static_cast<float>(cv::norm(rc - r.center)) > std::max(0.55f * side, 12.f)) continue;

      int hi = r.hyp_index;
      if (hi >= 0 && plates_[hi].state != PlateState::kPredicted) hi = -1;   // 已被实测更新则不再写
      if (hi < 0) {
        PlateHyp p;
        p.id = next_id_++;
        p.color = r.color;
        p.slot = r.slot;
        p.center = rc;
        p.vel = cv::Point2f(0.f, 0.f);
        p.w = quad_w(rec.quad);
        p.h = quad_h(rec.quad);
        p.angle = quad_angle(rec.quad);
        p.conf = rec.conf;
        p.last_score = rec.mode == 1 ? rec.score * 2.f : std::max(0.25f, r.last_score);
        p.cov_ref = r.cov_ref;
        p.missed = 1;
        p.hits = 0;
        p.age = 1;
        p.last_measured_frame = -1;
        p.state = PlateState::kRecovered;
        plates_.push_back(p);
        hi = static_cast<int>(plates_.size()) - 1;
      } else {
        PlateHyp& p = plates_[hi];
        p.state = PlateState::kRecovered;
        p.conf = rec.conf;
        p.center = rc;
        p.vel *= 0.7f;
        if (rec.mode == 1) {
          p.w = 0.5f * p.w + 0.5f * quad_w(rec.quad);
          p.h = 0.5f * p.h + 0.5f * quad_h(rec.quad);
          p.angle += 0.5f * wrap_pi(quad_angle(rec.quad) - p.angle);
        }
      }
      if (r.slot >= 0 && !slot_occupied[r.color == 2 ? 1 : 0][r.slot]) {
        slot_occupied[r.color == 2 ? 1 : 0][r.slot] = true;
        if (hi >= 0) plates_[hi].slot = r.slot;
      }
      out_centers.push_back(rc);
      out_is_measured.push_back(false);
      OutRec orc;
      orc.rec = rec;
      orc.color = r.color;
      orc.track_id = hi >= 0 ? plates_[hi].id : -1;
      orc.slot = hi >= 0 ? plates_[hi].slot : r.slot;
      recovered_held.push_back(orc);
      ++dbg_.n_recovered;
      if (rec.mode == 1) ++dbg_.n_recover_candidate; else ++dbg_.n_recover_support;
      ++total_recovered_;
    }
    dbg_.n_roi_searches = searched;

    // ---------- 6. 组装输出：实测在前（按 score 降序），恢复在后（按 conf 降序） ----------
    struct Item { TrackedDet d; };
    std::vector<Item> measured_items, recovered_items;
    for (size_t oi = 0; oi < obs.size(); ++oi) {
      const Obs& o = obs[oi];
      TrackedDet d;
      d.quad = o.quad;
      d.color = o.color;
      d.conf = clampf(o.score, 0.05f, 0.999f);
      d.state = static_cast<int>(PlateState::kMeasured);
      d.track_id = obs_to_hyp[oi] >= 0 ? plates_[obs_to_hyp[oi]].id : -1;
      d.slot = obs_to_hyp[oi] >= 0 ? plates_[obs_to_hyp[oi]].slot : -1;
      d.score = o.score;
      d.recover_mode = 0;
      d.box = quad_bbox(o.quad);
      measured_items.push_back({d});
    }
    std::stable_sort(measured_items.begin(), measured_items.end(),
                     [](const Item& a, const Item& b) { return a.d.conf > b.d.conf; });
    size_t ri = 0;
    for (size_t i = 0; i < out_centers.size(); ++i) {
      if (out_is_measured[i]) continue;
      if (ri >= recovered_held.size()) break;
      const OutRec& orc = recovered_held[ri++];
      const Recovery& rec = orc.rec;
      TrackedDet d;
      d.quad = rec.quad;
      d.color = orc.color;
      d.conf = rec.conf;
      d.state = static_cast<int>(PlateState::kRecovered);
      d.track_id = orc.track_id;
      d.slot = orc.slot;
      d.score = rec.score;
      d.recover_mode = rec.mode;
      d.box = quad_bbox(rec.quad);
      recovered_items.push_back({d});
    }
    std::stable_sort(recovered_items.begin(), recovered_items.end(),
                     [](const Item& a, const Item& b) { return a.d.conf > b.d.conf; });
    out.reserve(measured_items.size() + recovered_items.size());
    for (auto& it : measured_items) out.push_back(it.d);
    for (auto& it : recovered_items) out.push_back(it.d);
    // ---------- 7. 清理过期假设（输出组装完再做，避免 obs_to_hyp 索引失效） ----------
    for (size_t i = 0; i < plates_.size();) {
      if (plates_[i].missed > cfg_.ttl_frames) plates_.erase(plates_.begin() + i);
      else ++i;
    }
    return out;
  }

 private:
  static float theta_of(const RingGroup& g, float x) {
    if (g.rx < 1.f) return 0.f;
    return std::asin(detail::clampf((x - g.center.x) / g.rx, -1.f, 1.f));
  }

  // 环模型更新（color 1/2；g_obs 为本帧该色全帧实测）
  template <typename ObsT>
  void update_group(int color, const std::vector<const ObsT*>& g_obs, FrameDebug* dbg) {
    using namespace detail;
    RingGroup& g = groups_[color == 2 ? 1 : 0];
    if (g_obs.empty()) return;
    // 非连续序列（官方帧后段/额外集后段是抽样帧，不是同一段视频）或换目标：实测位置明显
    // 落在环外、或板宽相对基础宽突变 → 不拿它污染环参数，按当前帧重新建环。
    if (g.valid) {
      bool outlier = false;
      for (const ObsT* o : g_obs) {
        // 只按位置判离群：遮挡/斜视时宽度本来就会缩到 0.6x，不能按宽度重置。
        if (std::fabs(o->center.x - g.center.x) > 1.25f * std::max(1.f, g.rx)) { outlier = true; break; }
        if (std::fabs(o->center.y - g.center.y) > std::max(70.f, 1.2f * g.base_h)) { outlier = true; break; }
      }
      if (outlier) g.valid = false;
    }
    if (!g.valid) {
      g = RingGroup();
      g.valid = true;
      g.color = color;
      float sx = 0.f, sy = 0.f, sw = 0.f, sh = 0.f;
      for (const ObsT* o : g_obs) { sx += o->center.x; sy += o->center.y; sw += o->w; sh += o->h; }
      const float n = static_cast<float>(g_obs.size());
      g.center = cv::Point2f(sx / n, sy / n);
      g.base_w = sw / n;
      g.base_h = sh / n;
      float sep = 0.f;
      for (size_t i = 0; i < g_obs.size(); ++i)
        for (size_t j = i + 1; j < g_obs.size(); ++j)
          sep = std::max(sep, std::fabs(g_obs[i]->center.x - g_obs[j]->center.x));
      if (g_obs.size() >= 2 && sep > 0.6f * g.base_w) {
        // 相邻两块板可见时一般位于车心两侧 ±45°：sep = 2 rx sin45°
        g.rx = sep / std::sqrt(2.f);
        g.base_w = std::max(g.base_w, sep * 0.40f);
      } else {
        // 板宽来自亮环外沿亚像素拟合（与 OWL 实测 Detection 同口径），环半径约 2.2×板宽。
        g.rx = 2.20f * g.base_w;
      }
      g.rx = clampf(g.rx, 1.75f * g.base_w, 2.65f * g.base_w);
      // 以最左的实测板作为槽 0
      const ObsT* left = g_obs[0];
      for (const ObsT* o : g_obs) if (o->center.x < left->center.x) left = o;
      const float th0 = theta_of(g, left->center.x);
      g.phi = th0;
      g.omega = 0.f;
      g.prev_phi = g.phi;
      g.prev_cx = g.center.x;
      g.prev_cy = g.center.y;
      g.last_frame = frame_no_;
      g.last_seen_frame = frame_no_;
      g.frames = 1;
      g.conf = 0.5f;
      g.pred_phi = g.phi; g.pred_cx = g.center.x; g.pred_cy = g.center.y;
      return;
    }
    // 预测值来自 step() 的 tick：g.pred_phi/pred_cx/pred_cy 为 tick 前，g.phi/center 为 tick 后
    struct A { const ObsT* o; int k; float theta; float theta_k; float resid; float pred_x; float pred_err; };
    std::vector<A> as;
    for (const ObsT* o : g_obs) {
      const float th = theta_of(g, o->center.x);
      const int k = static_cast<int>(std::lround((th - (g.pred_phi + g.omega)) / kHalfPi));
      const float th_k = g.pred_phi + g.omega + k * kHalfPi;
      const float resid = wrap_quarter(th - th_k);
      if (std::fabs(resid) > 0.78f) continue;   // >44.7°：不属于这个环
      A a;
      a.o = o; a.k = k; a.theta = th; a.theta_k = th_k; a.resid = resid;
      a.pred_x = g.pred_cx + g.rx * std::sin(th_k);
      a.pred_err = std::fabs(o->center.x - a.pred_x);
      as.push_back(a);
    }
    if (as.empty()) return;
    float resid_mean = 0.f;
    for (const auto& a : as) resid_mean += a.resid;
    resid_mean /= static_cast<float>(as.size());

    // 相位/角速度：二阶锁相环。tick 已做 phi_pred = pred_phi + omega_old，残差是观测相对
    // 该预测的相位误差：phi 按残差校正，omega 按残差积分（不再做帧间差分，差分在 mod 90°
    // 相位跳槽/残差回绕时会污染 omega，实测会把高速自转的 omega 从 -37°/f 拉到 -6°/f）。
    const float omega_old = g.omega;
    g.omega = clampf(omega_old + 0.25f * resid_mean, -cfg_.max_omega_rad_per_frame, cfg_.max_omega_rad_per_frame);
    g.phi = g.pred_phi + omega_old + 0.70f * resid_mean;

    // 车心 x / 半径
    float dx = 0.f, dy = 0.f, rsum = 0.f, wsum = 0.f, hsum = 0.f;
    int rn = 0;
    for (const auto& a : as) {
      const float th_new = a.theta_k + 0.70f * resid_mean;
      dx += a.o->center.x - (g.center.x + g.rx * std::sin(th_new));
      dy += a.o->center.y - g.center.y;
      const float s = std::sin(a.theta);
      if (std::fabs(s) > 0.42f) {
        rsum += std::fabs(a.o->center.x - g.center.x) / std::fabs(s);
        ++rn;
      }
      const float c = std::cos(a.theta);
      wsum += a.o->w / (0.45f + 0.55f * std::max(0.f, c));
      hsum += a.o->h / (0.90f + 0.10f * std::max(0.f, c));
    }
    dx /= static_cast<float>(as.size());
    dy /= static_cast<float>(as.size());
    g.center.x += 0.04f * dx;   // 单目下 cx 与槽位相位弱耦合，低增益防被单块可见板拖走
    g.center.y += 0.25f * dy;
    if (rn > 0) {
      const float r_est = rsum / rn;
      g.rx += 0.04f * (r_est - g.rx);
    }
    g.rx = clampf(g.rx, 1.75f * g.base_w, 2.65f * g.base_w);
    g.base_w += 0.06f * (wsum / static_cast<float>(as.size()) - g.base_w);
    g.base_h += 0.08f * (hsum / static_cast<float>(as.size()) - g.base_h);
    g.base_w = std::max(4.f, g.base_w);
    g.base_h = std::max(4.f, g.base_h);
    g.rx = clampf(g.rx, 1.75f * g.base_w, 2.65f * g.base_w);
    if (g.last_frame == frame_no_ - 1) {
      const float dcx = g.center.x - g.prev_cx;
      const float dcy = g.center.y - g.prev_cy;
      g.vel.x = clampf(0.90f * g.vel.x + 0.10f * dcx, -10.f, 10.f);
      g.vel.y = clampf(0.80f * g.vel.y + 0.20f * dcy, -15.f, 15.f);
    } else {
      g.vel = cv::Point2f(0.f, 0.f);
    }
    g.prev_phi = g.phi;
    g.prev_cx = g.center.x;
    g.prev_cy = g.center.y;
    g.last_frame = frame_no_;
    g.last_seen_frame = frame_no_;
    g.frames++;
    g.conf = clampf(0.8f * g.conf + 0.2f, 0.f, 1.f);

    // 诊断：更新前相位预测残差 / 槽位中心预测误差
    float sabs = 0.f, amax = 0.f, perr = 0.f;
    for (const auto& a : as) {
      const float deg = std::fabs(a.resid) * 180.f / kPi;
      sabs += deg;
      amax = std::max(amax, deg);
      perr += a.pred_err;
    }
    dbg->n_ring_assoc = static_cast<int>(as.size());
    dbg->angle_resid_deg_mean = sabs / static_cast<float>(as.size());
    dbg->angle_resid_deg_absmax = amax;
    dbg->center_pred_err_px_mean = perr / static_cast<float>(as.size());
    dbg->ring_omega_deg = g.omega * 180.f / kPi;
    dbg->ring_rx = g.rx;
  }

  TrackerConfig cfg_;
  std::vector<PlateHyp> plates_;
  RingGroup groups_[2];
  int frame_no_ = 0;
  int next_id_ = 1;
  FrameDebug dbg_;
  int total_recovered_ = 0;
  int total_measured_ = 0;
  int total_searches_ = 0;
  int frames_multi_measured_ = 0;
  int max_measured_ = 0;
};

}  // namespace dm_track
}  // namespace rm
