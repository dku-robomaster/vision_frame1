// led_square_detector.hpp —— 2027 方形 LED 点阵屏检测（纯 OpenCV，无 OWL/NanoOWL/TensorRT 依赖）
//
// 流程：
//   1) 0.5× 最近邻缩略图：中等阈值蓝/红光色 mask（blue B≥150,B−G≥40,B−R≥60；
//      red R≥150,R−G≥40,R−B≥60）→ 3×3 闭 + 3×3 膨 → 连通域 bbox；原图 ROI 上做
//      LED 结构初筛（过曝亮芯 / 亮度方差 / 内圈饱和度，排除实心塑料）；中阈值无候选时
//      退回宽松阈值兜底；候选按面积取前 32 个；
//   2) 每个候选 ROI（bbox 外扩 35%，≥8px）内重建同色 mask（过暗/极小目标退回自适应
//      V/sat/主色通道 mask）→ 最大外轮廓填充 → 凸包 → minAreaRect 仅作初值；
//   3) subpixel_quad_fit.hpp：对凸包边界做四条边 TLS 直线拟合 + 四线交点，得到亚像素
//      角点（TL→BL→BR→TR）；
//   4) 几何质量评分 + 拒真门槛：候选短边 ≥24px、aspect∈[0.72,1.60]、凸包 IoU≥0.88、
//      内圈 Sobel 边缘密度≥0.64、轮廓填充率≥0.47、亮度方差≥30、过曝占比
//      q220∈[0.012,0.50] 且亮度中位≤225、综合分≥0.44；每种颜色只保留最高分 1 个；
//   5) 颜色由该候选实际使用的光色 mask 决定：blue → BS(6)，red → RS(13)。
//      不再使用 OWL 提示词行决定颜色；set_active_prompt_row() 仅保留配置兼容。
// 说明：阈值来自 2027 官方 216 帧 + 额外 200 帧正样本与 150 张绿色胶带场景负样本
// （150 张含大量蓝色/红色塑料、灯条、屏幕与失焦光斑）实测；面对严重过曝的白芯屏、
// 强反光同色方牌、较小(<24px)远距屏或被部分遮挡的屏仍可能漏检/误检，见交付报告。
#pragma once

#include <opencv2/opencv.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "outer_quad_fit.hpp"
#include "subpixel_quad_fit.hpp"

namespace rm {
namespace led_square {

constexpr int kClassBlueSmall = 6;
constexpr int kClassRedSmall = 13;

struct Candidate {
  cv::Rect box;                         // 原图候选 bbox
  int color = 0;                        // 1=blue 2=red
  float area = 0.f;                     // 颜色连通域面积
  bool relaxed = false;
  // 精修结果
  std::array<cv::Point2f, 4> quad{};    // TL, BL, BR, TR（原图像素；屏模块外沿 = 亮环外沿 + outer_quad_fit 外扩）
  std::array<cv::Point2f, 4> ring_quad{};  // 亮环亮芯外沿（外沿细化前，诊断用）
  std::array<cv::Point2f, 4> init_quad{};
  float outer_shift = 0.f;              // 亮环外沿→屏外沿 四边平均外扩量（px；0=未应用外沿细化）
  float score = 0.f;
  float hull_iou = 0.f;
  float qfill = 0.f;
  float aspect = 0.f;                   // 左右边均值 / 上下边均值（TL→BL→BR→TR 口径）
  float q_vstd = 0.f;
  float q_vmean = 0.f;
  float q_vp50 = 0.f;
  float q_frac240 = 0.f;
  float q_frac220 = 0.f;
  float q_satmean = 0.f;
  float ring_contrast = 0.f;
  float edge_density = 0.f;
  std::string method = "led_square+line";
};

namespace detail {

inline std::array<cv::Point2f, 4> order_quad_rm(const std::vector<cv::Point2f>& pts) {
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
    return {rot[0], rot[3], rot[2], rot[1]};
  }
  return rot;
}

inline double percentile_u8(const cv::Mat& v, double p) {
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

inline bool in_bounds(int x, int y, int w, int h) {
  return x >= 0 && y >= 0 && x < w && y < h;
}

// mode 0 = 中阈值主路径；mode 1 = 宽松兜底（颜色阈值降低 + 暗屏/高方差结构门）
inline std::vector<Candidate> gen_candidates(const cv::Mat& frame_bgr, int mode) {
  std::vector<Candidate> out;
  const int W = frame_bgr.cols, H = frame_bgr.rows;
  if (W < 32 || H < 32) return out;
  const int SW = std::max(16, W / 2), SH = std::max(16, H / 2);
  cv::Mat small;
  cv::resize(frame_bgr, small, cv::Size(SW, SH), 0, 0, cv::INTER_NEAREST);
  const float sx = static_cast<float>(W) / static_cast<float>(SW);
  const float sy = static_cast<float>(H) / static_cast<float>(SH);
  cv::Mat ch[3];
  cv::split(small, ch);
  cv::Mat b16, g16, r16, bg, br, rg, rb, tmp, mb, mr;
  ch[0].convertTo(b16, CV_16S);
  ch[1].convertTo(g16, CV_16S);
  ch[2].convertTo(r16, CV_16S);
  cv::subtract(b16, g16, bg);
  cv::subtract(b16, r16, br);
  cv::subtract(r16, g16, rg);
  cv::subtract(r16, b16, rb);
  const double bg_t = (mode == 0) ? 40.0 : 24.0;
  const double br_t = (mode == 0) ? 60.0 : 24.0;
  const double b_t = (mode == 0) ? 150.0 : 60.0;
  const double rg_t = (mode == 0) ? 40.0 : 24.0;
  const double rb_t = (mode == 0) ? 60.0 : 24.0;
  const double r_t = (mode == 0) ? 150.0 : 60.0;
  cv::threshold(bg, mb, bg_t, 255.0, cv::THRESH_BINARY);
  cv::threshold(br, tmp, br_t, 255.0, cv::THRESH_BINARY);
  cv::bitwise_and(mb, tmp, mb);
  cv::threshold(b16, tmp, b_t, 255.0, cv::THRESH_BINARY);
  cv::bitwise_and(mb, tmp, mb);
  cv::threshold(rg, mr, rg_t, 255.0, cv::THRESH_BINARY);
  cv::threshold(rb, tmp, rb_t, 255.0, cv::THRESH_BINARY);
  cv::bitwise_and(mr, tmp, mr);
  cv::threshold(r16, tmp, r_t, 255.0, cv::THRESH_BINARY);
  cv::bitwise_and(mr, tmp, mr);
  mb.convertTo(mb, CV_8U);
  mr.convertTo(mr, CV_8U);
  const int min_raw = (mode == 0) ? 30 : 20;
  const int min_wh = (mode == 0) ? 6 : 5;
  const int min_area = (mode == 0) ? 30 : 20;
  const float ar_lo = (mode == 0) ? 0.55f : 0.50f;
  const float ar_hi = (mode == 0) ? 1.85f : 2.00f;
  const cv::Mat k3 = cv::Mat::ones(3, 3, CV_8U);
  for (int ci = 0; ci < 2; ++ci) {
    cv::Mat m = (ci == 0) ? mb : mr;
    if (cv::countNonZero(m) < min_raw) continue;
    cv::morphologyEx(m, m, cv::MORPH_CLOSE, k3);
    cv::dilate(m, m, k3);
    cv::Mat labels, stats, cent;
    const int n = cv::connectedComponentsWithStats(m, labels, stats, cent, 8, CV_32S);
    for (int k = 1; k < n; ++k) {
      const int x = stats.at<int>(k, cv::CC_STAT_LEFT);
      const int y = stats.at<int>(k, cv::CC_STAT_TOP);
      const int w = stats.at<int>(k, cv::CC_STAT_WIDTH);
      const int h = stats.at<int>(k, cv::CC_STAT_HEIGHT);
      const int area = stats.at<int>(k, cv::CC_STAT_AREA);
      if (w < min_wh || h < min_wh || w > 350 || h > 350 || area < min_area) continue;
      const float ar = static_cast<float>(w) / static_cast<float>(h);
      if (ar < ar_lo || ar > ar_hi) continue;
      const int bx0 = std::max(0, std::min(W - 1, static_cast<int>(std::floor(x * sx))));
      const int by0 = std::max(0, std::min(H - 1, static_cast<int>(std::floor(y * sy))));
      const int bx1 = std::max(bx0 + 1, std::min(W, static_cast<int>(std::ceil((x + w) * sx))));
      const int by1 = std::max(by0 + 1, std::min(H, static_cast<int>(std::ceil((y + h) * sy))));
      if (bx1 - bx0 < 4 || by1 - by0 < 4) continue;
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
      const double mean = sv / ntot;
      const double vstd = std::sqrt(std::max(0.0, sv2 / ntot - mean * mean));
      const double sat_inner = inner_n > 0 ? static_cast<double>(inner_sat) / inner_n : 0.0;
      const double frac255 = static_cast<double>(n255) / ntot;
      if (mode == 0) {
        if (frac255 < 0.010 && vstd < 45.0) continue;
        if (sat_inner > 0.75 && frac255 < 0.010 && vstd < 52.0) continue;
      } else {
        const bool has_led_dots = frac255 >= 0.010;
        const bool dim_led = (mean < 120.0) && (vstd >= 52.0) && (sat_inner < 0.30);
        if (!(has_led_dots || dim_led)) continue;
      }
      Candidate c;
      c.box = cv::Rect(bx0, by0, bx1 - bx0, by1 - by0);
      c.color = ci == 0 ? 1 : 2;
      c.area = static_cast<float>(area) * sx * sy;
      c.relaxed = (mode != 0);
      out.push_back(std::move(c));
    }
  }
  return out;
}

inline void build_patch_mask(const cv::Mat& patch, int color, int mode, cv::Mat* mask_out) {
  const int rh = patch.rows, rw = patch.cols;
  cv::Mat raw(rh, rw, CV_8U);
  if (mode == 0) {
    for (int y = 0; y < rh; ++y) {
      const cv::Vec3b* src = patch.ptr<cv::Vec3b>(y);
      uchar* dst = raw.ptr<uchar>(y);
      for (int x = 0; x < rw; ++x) {
        const int b = src[x][0], g = src[x][1], r = src[x][2];
        const bool ok = (color == 1) ? (b >= 150 && b - g >= 40 && b - r >= 60)
                                     : (r >= 150 && r - g >= 40 && r - b >= 60);
        dst[x] = ok ? 255 : 0;
      }
    }
  } else {
    cv::Mat bgr[3];
    cv::split(patch, bgr);
    cv::Mat V8 = cv::max(cv::max(bgr[0], bgr[1]), bgr[2]);
    const double vmin = std::max(60.0, 0.30 * percentile_u8(V8, 99.0));
    for (int y = 0; y < rh; ++y) {
      const cv::Vec3b* src = patch.ptr<cv::Vec3b>(y);
      uchar* dst = raw.ptr<uchar>(y);
      for (int x = 0; x < rw; ++x) {
        const int b = src[x][0], g = src[x][1], r = src[x][2];
        const int v = std::max(b, std::max(g, r));
        const int mn = std::min(b, std::min(g, r));
        const float sat = static_cast<float>(v - mn) / static_cast<float>(std::max(1, v));
        const bool dom = (color == 1) ? (b >= g && b >= r) : (r >= g && r >= b);
        dst[x] = (v >= vmin && sat >= 0.60f && dom) ? 255 : 0;
      }
    }
  }
  *mask_out = raw;
}

inline float clamp01(float v) { return std::max(0.f, std::min(1.f, v)); }

inline float quality_score(const Candidate& c) {
  const float sq = std::exp(-std::fabs(std::log(std::max(1e-3f, c.aspect))) / 0.45f);
  const float edge = clamp01((c.edge_density - 0.35f) / 0.45f);
  const float bright = std::max(std::min(1.f, c.q_frac240 / 0.06f), std::min(1.f, c.q_frac220 / 0.14f));
  const float tex = clamp01((c.q_vstd - 25.0f) / 30.0f);
  const float geom = clamp01((c.hull_iou - 0.80f) / 0.14f) * clamp01((c.qfill - 0.45f) / 0.35f);
  return 0.30f * sq + 0.25f * edge + 0.25f * bright + 0.10f * tex + 0.10f * geom;
}

inline bool accept(const Candidate& c) {
  const int short_side = std::min(c.box.width, c.box.height);
  if (short_side < 24) return false;
  if (!(c.aspect >= 0.72f && c.aspect <= 1.60f)) return false;
  if (c.hull_iou < 0.86f) return false;
  if (c.edge_density < 0.64f) return false;
  if (c.qfill < 0.47f) return false;
  if (c.q_vstd < 30.f) return false;
  if (!(c.q_frac220 >= 0.012f && c.q_frac220 <= 0.50f)) return false;
  if (c.q_vp50 > 225.f) return false;
  if (c.score < 0.44f) return false;
  return true;
}

inline bool refine_candidate(const cv::Mat& frame_bgr, Candidate* cand) {
  const int W = frame_bgr.cols, H = frame_bgr.rows;
  const int x1 = cand->box.x, y1 = cand->box.y;
  const int x2 = x1 + cand->box.width, y2 = y1 + cand->box.height;
  const float bw = static_cast<float>(cand->box.width), bh = static_cast<float>(cand->box.height);
  const float mx = std::max(8.f, 0.35f * bw), my = std::max(8.f, 0.35f * bh);
  const int ox = static_cast<int>(std::max(0.0, std::floor(static_cast<double>(x1) - mx)));
  const int oy = static_cast<int>(std::max(0.0, std::floor(static_cast<double>(y1) - my)));
  const int ex = static_cast<int>(std::min(static_cast<double>(W), std::ceil(static_cast<double>(x2) + mx)));
  const int ey = static_cast<int>(std::min(static_cast<double>(H), std::ceil(static_cast<double>(y2) + my)));
  const int rw = ex - ox, rh = ey - oy;
  if (rw < 10 || rh < 10) return false;
  const cv::Mat patch = frame_bgr(cv::Rect(ox, oy, rw, rh));
  cv::Mat raw;
  build_patch_mask(patch, cand->color, 0, &raw);
  if (cv::countNonZero(raw) < std::max(12.0, 0.02 * rw * rh)) {
    build_patch_mask(patch, cand->color, 1, &raw);
  }
  const int k = (std::min(rh, rw) < 60) ? 3 : ((std::min(rh, rw) < 160) ? 5 : 7);
  cv::Mat mask;
  cv::morphologyEx(raw, mask, cv::MORPH_CLOSE, cv::Mat::ones(k, k, CV_8U));
  std::vector<std::vector<cv::Point>> cnts;
  cv::findContours(mask, cnts, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
  if (cnts.empty()) return false;
  size_t best = 0;
  double best_a = -1.0;
  for (size_t i = 0; i < cnts.size(); ++i) {
    const double a = cv::contourArea(cnts[i]);
    if (a > best_a) { best_a = a; best = i; }
  }
  const std::vector<cv::Point>& c = cnts[best];
  if (best_a < std::max(24.0, 0.03 * rw * rh)) return false;
  cv::Mat filled = cv::Mat::zeros(rh, rw, CV_8U);
  const std::vector<std::vector<cv::Point>> polys = {c};
  cv::drawContours(filled, polys, 0, cv::Scalar(255), cv::FILLED);
  std::vector<cv::Point> nz;
  cv::findNonZero(filled, nz);
  if (nz.size() < 8) return false;
  std::vector<cv::Point> hull;
  cv::convexHull(nz, hull);
  cv::Mat hm = cv::Mat::zeros(rh, rw, CV_8U);
  cv::fillConvexPoly(hm, hull, cv::Scalar(255));
  const cv::RotatedRect rr = cv::minAreaRect(c);
  cv::Mat bp_mat;
  cv::boxPoints(rr, bp_mat);
  if (bp_mat.rows != 4 || bp_mat.cols != 2) return false;
  std::vector<cv::Point2f> bp;
  bp.reserve(4);
  for (int i = 0; i < 4; ++i) bp.emplace_back(bp_mat.at<float>(i, 0), bp_mat.at<float>(i, 1));
  const std::array<cv::Point2f, 4> initq = order_quad_rm(bp);
  std::array<cv::Point2f, 4> refq = rm::quadfit::fit_quad_to_mask(
      initq, hm, 0.16, 1.0, 64, 0.10, 0.90, 0.60, 1.50);
  if (!rm::quadfit::is_convex_quad(refq)) return false;
  // 边线扫描取最外侧 mask 像素中心，实测比凸包边界略外扩 ~0.15~0.35px；
  // 向中心收缩 1% 校正采样偏置（官方/额外集上同时提高 IoU 并降低边缘 Chamfer 距离）。
  {
    cv::Point2f cen(0.f, 0.f);
    for (int i = 0; i < 4; ++i) cen += refq[i];
    cen *= 0.25f;
    for (int i = 0; i < 4; ++i) refq[i] = cen + 0.99f * (refq[i] - cen);
  }
  const double qa = rm::quadfit::quad_area(refq);
  const double init_qa = rm::quadfit::quad_area(initq);
  if (qa <= 1.0 || !(0.55 * init_qa <= qa && qa <= 1.60 * init_qa)) return false;
  double sides[4];
  for (int i = 0; i < 4; ++i) {
    const cv::Point2f d = refq[(i + 1) % 4] - refq[i];
    sides[i] = std::sqrt(static_cast<double>(d.x) * d.x + static_cast<double>(d.y) * d.y);
    if (sides[i] < 4.0) return false;
  }
  const double aspect = (0.5 * (sides[0] + sides[2])) / std::max(1e-6, 0.5 * (sides[1] + sides[3]));
  if (aspect < 0.40 || aspect > 2.50) return false;
  cv::Mat qim = cv::Mat::zeros(rh, rw, CV_8U);
  std::vector<cv::Point> qpts;
  qpts.reserve(4);
  for (int i = 0; i < 4; ++i) qpts.emplace_back(static_cast<int>(std::lround(refq[i].x)),
                                                 static_cast<int>(std::lround(refq[i].y)));
  cv::fillConvexPoly(qim, qpts, cv::Scalar(255));
  const int inter = cv::countNonZero(qim & hm);
  const int uni = cv::countNonZero(qim | hm);
  const float hull_iou = static_cast<float>(inter) / static_cast<float>(std::max(1, uni));
  const float qfill = static_cast<float>(cv::countNonZero(filled)) / static_cast<float>(std::max(1.0, qa));
  // qmask = 精修四边形填充（像素中心取整，用于内部光度统计）
  cv::Mat qmask = cv::Mat::zeros(rh, rw, CV_8U);
  qpts.clear();
  for (int i = 0; i < 4; ++i) qpts.emplace_back(static_cast<int>(std::lround(refq[i].x)),
                                                 static_cast<int>(std::lround(refq[i].y)));
  cv::fillConvexPoly(qmask, qpts, cv::Scalar(255));
  // 内部光度统计
  double sum_v = 0.0, sum_v2 = 0.0, sum_sat = 0.0;
  long long n_in = 0, n240 = 0, n220 = 0;
  std::vector<float> vals;
  vals.reserve(static_cast<size_t>(rw) * rh / 4);
  cv::Mat V8(rh, rw, CV_8U);
  for (int y = 0; y < rh; ++y) {
    const cv::Vec3b* src = patch.ptr<cv::Vec3b>(y);
    const uchar* qm = qmask.ptr<uchar>(y);
    uchar* vp = V8.ptr<uchar>(y);
    for (int x = 0; x < rw; ++x) {
      const int b = src[x][0], g = src[x][1], r = src[x][2];
      const int v = std::max(b, std::max(g, r));
      const int mn = std::min(b, std::min(g, r));
      vp[x] = static_cast<uchar>(v);
      if (!qm[x]) continue;
      const float sat = static_cast<float>(v - mn) / static_cast<float>(std::max(1, v));
      sum_v += v;
      sum_v2 += static_cast<double>(v) * v;
      sum_sat += sat;
      if (v >= 240) ++n240;
      if (v >= 220) ++n220;
      ++n_in;
      vals.push_back(static_cast<float>(v));
    }
  }
  if (n_in < 16) return false;
  const float q_vmean = static_cast<float>(sum_v / n_in);
  const float q_vstd = static_cast<float>(std::sqrt(std::max(0.0, sum_v2 / n_in - (sum_v / n_in) * (sum_v / n_in))));
  std::nth_element(vals.begin(), vals.begin() + vals.size() / 2, vals.end());
  const float q_vp50 = vals[vals.size() / 2];
  const float q_frac240 = static_cast<float>(n240) / static_cast<float>(n_in);
  const float q_frac220 = static_cast<float>(n220) / static_cast<float>(n_in);
  const float q_satmean = static_cast<float>(sum_sat / n_in);
  // 外圈 vs 内圈亮度（ring_contrast）
  // 内圈 = 四边形向中心收缩到 60%（O(像素) 的 fillConvexPoly，避免大核 erode 在大候选上退化）
  cv::Point2f cen(0.f, 0.f);
  for (int i = 0; i < 4; ++i) cen += refq[i];
  cen *= 0.25f;
  std::vector<cv::Point> inner_pts;
  inner_pts.reserve(4);
  for (int i = 0; i < 4; ++i) {
    const cv::Point2f p = cen + 0.60f * (refq[i] - cen);
    inner_pts.emplace_back(static_cast<int>(std::lround(p.x)), static_cast<int>(std::lround(p.y)));
  }
  cv::Mat inner_mask = cv::Mat::zeros(rh, rw, CV_8U);
  cv::fillConvexPoly(inner_mask, inner_pts, cv::Scalar(255));
  double border_sum = 0.0, inner_sum = 0.0;
  long long n_border = 0, n_inner = 0;
  for (int y = 0; y < rh; ++y) {
    const cv::Vec3b* src = patch.ptr<cv::Vec3b>(y);
    const uchar* qm = qmask.ptr<uchar>(y);
    const uchar* er = inner_mask.ptr<uchar>(y);
    for (int x = 0; x < rw; ++x) {
      if (!qm[x]) continue;
      const int v = std::max(src[x][0], std::max(src[x][1], src[x][2]));
      if (er[x]) { inner_sum += v; ++n_inner; }
      else { border_sum += v; ++n_border; }
    }
  }
  const float ring_contrast = (n_border && n_inner)
      ? static_cast<float>(border_sum / n_border - inner_sum / n_inner) : 0.f;
  // 内圈 Sobel 边缘密度
  cv::Mat v32;
  V8.convertTo(v32, CV_32F);
  cv::Mat gx, gy, gm;
  cv::Sobel(v32, gx, CV_32F, 1, 0, 3);
  cv::Sobel(v32, gy, CV_32F, 0, 1, 3);
  cv::magnitude(gx, gy, gm);
  long long n_inner2 = 0, n_edge = 0;
  for (int y = 0; y < rh; ++y) {
    const uchar* er = inner_mask.ptr<uchar>(y);
    const float* gr = gm.ptr<float>(y);
    for (int x = 0; x < rw; ++x) {
      if (!er[x]) continue;
      ++n_inner2;
      if (gr[x] > 60.f) ++n_edge;
    }
  }
  const float edge_density = n_inner2 > 0 ? static_cast<float>(n_edge) / static_cast<float>(n_inner2) : 0.f;
  // 写入候选（变换回原图坐标）
  for (int i = 0; i < 4; ++i) {
    cand->quad[i] = cv::Point2f(refq[i].x + static_cast<float>(ox), refq[i].y + static_cast<float>(oy));
    cand->init_quad[i] = cv::Point2f(initq[i].x + static_cast<float>(ox), initq[i].y + static_cast<float>(oy));
  }
  cand->hull_iou = hull_iou;
  cand->qfill = qfill;
  cand->aspect = static_cast<float>(aspect);
  cand->q_vstd = q_vstd;
  cand->q_vmean = q_vmean;
  cand->q_vp50 = q_vp50;
  cand->q_frac240 = q_frac240;
  cand->q_frac220 = q_frac220;
  cand->q_satmean = q_satmean;
  cand->ring_contrast = ring_contrast;
  cand->edge_density = edge_density;
  cand->score = quality_score(*cand);
  cand->method = cand->relaxed ? "led_square+line+relaxed" : "led_square+line";
  return true;
}

inline void debug_dump(const Candidate& c, const char* tag) {
  if (std::getenv("RM_OWL_DEBUG") == nullptr) return;
  std::fprintf(stderr,
               "[led][dbg] %s color=%d box=(%d,%d,%d,%d) score=%.3f hull_iou=%.3f qfill=%.3f aspect=%.3f "
               "vstd=%.1f vmean=%.1f vp50=%.1f q240=%.3f q220=%.3f edge=%.3f ring=%.1f quad="
               "(%.1f,%.1f)(%.1f,%.1f)(%.1f,%.1f)(%.1f,%.1f) method=%s\n",
               tag, c.color, c.box.x, c.box.y, c.box.width, c.box.height, c.score, c.hull_iou, c.qfill,
               c.aspect, c.q_vstd, c.q_vmean, c.q_vp50, c.q_frac240, c.q_frac220, c.edge_density,
               c.ring_contrast, c.quad[0].x, c.quad[0].y, c.quad[1].x, c.quad[1].y, c.quad[2].x,
               c.quad[2].y, c.quad[3].x, c.quad[3].y, c.method.c_str());
}

}  // namespace detail

// 全图检测：每种颜色最多返回最高分 1 个通过拒真门槛的 LED 方屏候选（按 score 降序）。
inline std::vector<Candidate> detect(const cv::Mat& frame_bgr) {
  std::vector<Candidate> out;
  if (frame_bgr.empty() || frame_bgr.type() != CV_8UC3) return out;
  auto run_pass = [&](int mode, std::vector<Candidate>* dst) -> bool {
    std::vector<Candidate> cands = detail::gen_candidates(frame_bgr, mode);
    const bool had_candidates = !cands.empty();
    std::stable_sort(cands.begin(), cands.end(),
                     [](const Candidate& a, const Candidate& b) { return a.area > b.area; });
    if (cands.size() > 16) cands.resize(16);
    Candidate best[2];
    bool have[2] = {false, false};
    for (auto& c : cands) {
      if (std::min(c.box.width, c.box.height) < 24) continue;   // 与拒真门槛一致，避免无谓精修
      if (!detail::refine_candidate(frame_bgr, &c)) continue;
      if (!detail::accept(c)) {
        detail::debug_dump(c, "reject");
        continue;
      }
      // 亮环外沿 → 屏模块外沿（光晕/灰壳外轮廓）。仅在已通过拒真后执行，不参与任何 accept 特征。
      c.ring_quad = c.quad;
      {
        std::array<cv::Point2f, 4> outerq;
        rm::quadfit::OuterRefineInfo oi;
        if (rm::quadfit::refine_outer_quad(frame_bgr, c.ring_quad, &outerq, &oi)) {
          c.quad = outerq;
          c.outer_shift = oi.mean_shift;
        }
      }
      detail::debug_dump(c, "pass");
      const int idx = c.color == 1 ? 0 : 1;
      if (!have[idx] || c.score > best[idx].score) {
        best[idx] = c;
        have[idx] = true;
      }
    }
    for (int i = 0; i < 2; ++i) {
      if (have[i]) dst->push_back(best[i]);
    }
    return had_candidates;
  };
  const bool mid_had = run_pass(0, &out);
  if (out.empty() && !mid_had) run_pass(1, &out);
  std::stable_sort(out.begin(), out.end(),
                   [](const Candidate& a, const Candidate& b) { return a.score > b.score; });
  return out;
}

}  // namespace led_square
}  // namespace rm
