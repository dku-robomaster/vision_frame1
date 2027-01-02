// outer_quad_fit.hpp —— 点阵屏外沿细化（亮环外沿 quad → 屏模块/光晕/外壳外轮廓），纯 OpenCV
//
// 背景：led_square_detector 的颜色 mask 边线拟合得到的是“亮环亮芯外沿”quad；LED 点阵屏模块
// 的物理外沿还包括亮环外的光晕和灰色圆角外壳（物点 160×160 mm 对应整块屏外形）。本文件在
// 已通过拒真门槛的候选上，把 quad 从亮环外沿向外推到屏外沿：
//   1) 对四条边各取中段 10%..90% 的 K 列，沿外法线以 0.25px 步长采样最大通道亮度 V；
//   2) 每条法线列：v0=V(0)，vbg=向外带 [1,Rmax] 的 20 分位；T=max(30, vbg+0.10*(v0-vbg))；
//      从内向外第一次跌破 T、且之后 1.5px 内确实到暗背景（<52）的位置 = 暗背景外沿（亚像素线性插值）；
//   3) 暗背景对比弱/上沿紧邻白亮条时：在 [1.2, 1.15*Rmax] 内找“中灰屏材质 → 亮背景（≥175）”的
//      陡升沿（v_out-v_in≥45），取半高位置；
//   4) 每条边对有效列取中位数 + MAD 剔除离群，再做两轮 TLS+残差剔除拟合直线；
//      任何一边失败时，用其余成功边的外扩量中位数沿外法线平移该边（保持四角一致）；
//   5) 四线求交得到新 quad；要求凸、面积比∈[1.02,2.05]、每角位移∈[0.5, 1.8*Rmax+2]，
//      否则返回 false 保留原 quad。
// Rmax = clamp(0.15*side + 2.0, 6.0, 16.0)。不改动任何拒真特征/阈值，仅在 accept 之后调用。
#pragma once

#include <opencv2/opencv.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

#include "subpixel_quad_fit.hpp"

namespace rm {
namespace quadfit {

struct OuterRefineInfo {
  bool applied = false;
  float mean_shift = 0.f;                     // 四边外扩量均值（px）
  std::array<float, 4> side_shift{{0.f, 0.f, 0.f, 0.f}};   // 各边外扩量（px；失败兜底为均值）
  std::array<bool, 4> side_from_fit{{false, false, false, false}};
};

namespace outer_detail {

constexpr double kStep = 0.25;

inline float bilinear_v(const cv::Mat& v32, double x, double y) {
  const int W = v32.cols, H = v32.rows;
  if (W <= 1 || H <= 1) return 0.f;
  x = std::max(0.0, std::min(static_cast<double>(W) - 1.001, x));
  y = std::max(0.0, std::min(static_cast<double>(H) - 1.001, y));
  const int x0 = static_cast<int>(x), y0 = static_cast<int>(y);
  const float fx = static_cast<float>(x - x0), fy = static_cast<float>(y - y0);
  const float* r0 = v32.ptr<float>(y0);
  const float* r1 = v32.ptr<float>(y0 + 1);
  return (1 - fy) * ((1 - fx) * r0[x0] + fx * r0[x0 + 1]) +
         fy * ((1 - fx) * r1[x0] + fx * r1[x0 + 1]);
}

inline float pct20(const float* a, int n) {
  if (n <= 0) return 0.f;
  std::vector<float> tmp(a, a + n);
  const int k = static_cast<int>(0.20f * static_cast<float>(n - 1));
  std::nth_element(tmp.begin(), tmp.begin() + k, tmp.end());
  return tmp[k];
}
inline float median_of(const float* a, int n) {
  if (n <= 0) return 0.f;
  std::vector<float> tmp(a, a + n);
  std::nth_element(tmp.begin(), tmp.begin() + n / 2, tmp.end());
  return tmp[n / 2];
}

inline bool fit_robust_line(std::vector<cv::Point2d> pts, double line[3]) {
  for (int it = 0; it < 2; ++it) {
    if (pts.size() < 6 || !fit_line_tls(pts, line)) return false;
    std::vector<double> d;
    d.reserve(pts.size());
    for (const auto& p : pts) d.push_back(std::fabs(p.x * line[0] + p.y * line[1] + line[2]));
    std::vector<double> sd = d;
    std::sort(sd.begin(), sd.end());
    const size_t n = sd.size();
    const double med = (n & 1) ? sd[n / 2] : 0.5 * (sd[n / 2 - 1] + sd[n / 2]);
    const double thr = std::max(0.9, 3.0 * med);
    std::vector<cv::Point2d> keep;
    keep.reserve(pts.size());
    for (size_t i = 0; i < pts.size(); ++i) if (d[i] <= thr) keep.push_back(pts[i]);
    if (keep.size() < 6 || keep.size() == pts.size()) break;
    pts.swap(keep);
  }
  return pts.size() >= 6 && fit_line_tls(pts, line);
}

// 单条边外沿直线。成功返回 true 并写 line[3] 与外扩中位位移 shift（px，沿外法线）。
inline bool fit_outer_side(const cv::Mat& v32, const cv::Point2d& p0, const cv::Point2d& p1,
                           const cv::Point2d& cen, double Rmax, double line[3], float* shift) {
  const cv::Point2d e(p1.x - p0.x, p1.y - p0.y);
  const double L = std::sqrt(e.x * e.x + e.y * e.y);
  if (L < 8.0) return false;
  const cv::Point2d d(e.x / L, e.y / L);
  cv::Point2d n(-d.y, d.x);
  const cv::Point2d mid(0.5 * (p0.x + p1.x), 0.5 * (p0.y + p1.y));
  if (n.x * (mid.x - cen.x) + n.y * (mid.y - cen.y) < 0.0) { n.x = -n.x; n.y = -n.y; }
  const int K = static_cast<int>(std::max(14.0, std::min(48.0, std::round(L / 1.6))));
  const double Rmax_ext = 2.0 * Rmax;
  const double Rbright = 1.15 * Rmax;
  const int NS = static_cast<int>(std::floor(Rmax_ext / kStep)) + 1;
  const int n_rmax = static_cast<int>(std::ceil(Rmax / kStep));
  std::vector<float> row(NS), vs(NS), se(K, -1.f);
  std::vector<cv::Point2d> pts;
  pts.reserve(K);
  for (int k = 0; k < K; ++k) {
    const double t = 0.10 + 0.80 * static_cast<double>(k) / static_cast<double>(std::max(1, K - 1));
    const double bx = p0.x + e.x * t, by = p0.y + e.y * t;
    for (int j = 0; j < NS; ++j) {
      const double s = j * kStep;
      row[j] = bilinear_v(v32, bx + n.x * s, by + n.y * s);
    }
    vs[0] = row[0]; vs[NS - 1] = row[NS - 1];
    for (int j = 1; j < NS - 1; ++j) vs[j] = 0.25f * row[j - 1] + 0.5f * row[j] + 0.25f * row[j + 1];
    const float v0 = vs[0];
    int nr = std::min(n_rmax, NS - 1);
    const float vbg = pct20(&vs[1], std::max(1, nr));
    bool done = false;
    if (v0 - vbg >= 28.f) {
      const float T = std::max(30.f, vbg + 0.10f * (v0 - vbg));
      if (v0 >= T) {
        int j = -1;
        for (int q = 0; q <= nr; ++q) { if (vs[q] < T) { j = q; break; } }
        if (j >= 0) {
          const int i = std::max(0, j - 1);
          float min_after = 1e9f;
          for (int q = i; q < std::min(NS, i + 7); ++q) min_after = std::min(min_after, vs[q]);
          if (min_after < 52.f) {
            const float denom = vs[i] - vs[i + 1];
            const float frac = std::max(0.f, std::min(1.f, (vs[i] - T) / std::max(1e-6f, denom)));
            se[k] = static_cast<float>(i * kStep) + static_cast<float>(kStep) * frac;
            done = true;
          }
        }
      }
    }
    if (!done) {
      float best = -1.f;
      for (int i = 5; i < NS - 5; ++i) {
        const double s_i = (i + 0.5) * kStep;
        if (s_i < 1.2 || s_i > Rbright) continue;
        float v_in = 0.f, v_out = 0.f;
        for (int q = i - 3; q <= i; ++q) v_in += vs[q];
        v_in /= 4.f;
        for (int q = i + 2; q <= i + 5; ++q) v_out += vs[q];
        v_out /= 4.f;
        if (v_in >= 48.f && v_out >= 175.f && v_out - v_in >= 45.f) {
          const float mid = 0.5f * (v_in + v_out);
          const int j0 = std::max(0, i - 4), j1 = std::min(NS - 2, i + 4);
          for (int q = j0; q <= j1; ++q) {
            if (vs[q] < mid && vs[q + 1] >= mid) {
              const float frac = std::max(0.f, std::min(1.f, (mid - vs[q]) / std::max(1e-6f, vs[q + 1] - vs[q])));
              best = static_cast<float>(q * kStep) + static_cast<float>(kStep) * frac;
              break;
            }
          }
          if (best >= 0.f) break;
        }
      }
      if (best >= 0.f) { se[k] = best; done = true; }
    }
  }
  std::vector<float> valid;
  valid.reserve(K);
  for (int k = 0; k < K; ++k) if (se[k] >= 0.f) valid.push_back(se[k]);
  const int min_keep = std::max(6, K / 3);
  if (static_cast<int>(valid.size()) < min_keep) return false;
  const float med = median_of(valid.data(), static_cast<int>(valid.size()));
  std::vector<float> ad;
  ad.reserve(valid.size());
  for (float s : valid) ad.push_back(std::fabs(s - med));
  const float mad = median_of(ad.data(), static_cast<int>(ad.size()));
  const float tol = std::max(0.8f, 3.0f * mad);
  for (int k = 0; k < K; ++k) {
    if (se[k] < 0.f || std::fabs(se[k] - med) > tol) continue;
    const double t = 0.10 + 0.80 * static_cast<double>(k) / static_cast<double>(std::max(1, K - 1));
    pts.emplace_back(p0.x + e.x * t + n.x * se[k], p0.y + e.y * t + n.y * se[k]);
  }
  if (static_cast<int>(pts.size()) < min_keep) return false;
  if (!fit_robust_line(pts, line)) return false;
  if (shift) *shift = med;
  return true;
}

}  // namespace outer_detail

// frame_bgr：整幅 CV_8UC3；ring_quad：亮环外沿 [TL,BL,BR,TR]（原图坐标）。
// 成功返回 true 并写 out_quad；失败返回 false，调用方保留 ring_quad。
inline bool refine_outer_quad(const cv::Mat& frame_bgr, const std::array<cv::Point2f, 4>& ring_quad,
                              std::array<cv::Point2f, 4>* out_quad, OuterRefineInfo* info = nullptr) {
  if (frame_bgr.empty() || frame_bgr.type() != CV_8UC3 || out_quad == nullptr) return false;
  const int W = frame_bgr.cols, H = frame_bgr.rows;
  std::array<cv::Point2d, 4> q;
  for (int i = 0; i < 4; ++i) q[i] = cv::Point2d(ring_quad[i].x, ring_quad[i].y);
  cv::Point2d cen(0.0, 0.0);
  for (int i = 0; i < 4; ++i) { cen.x += q[i].x * 0.25; cen.y += q[i].y * 0.25; }
  double side = 1e9;
  for (int i = 0; i < 4; ++i) {
    const cv::Point2d& a = q[i]; const cv::Point2d& b = q[(i + 1) % 4];
    side = std::min(side, std::sqrt((b.x - a.x) * (b.x - a.x) + (b.y - a.y) * (b.y - a.y)));
  }
  if (!(side >= 12.0)) return false;
  const double Rmax = std::max(6.0, std::min(16.0, 0.15 * side + 2.0));
  const double Rmax_ext = 2.0 * Rmax;
  // ROI 最大通道亮度图（只覆盖 quad 外扩 Rmax_ext 的带状邻域）
  double minx = q[0].x, maxx = q[0].x, miny = q[0].y, maxy = q[0].y;
  for (int i = 1; i < 4; ++i) {
    minx = std::min(minx, q[i].x); maxx = std::max(maxx, q[i].x);
    miny = std::min(miny, q[i].y); maxy = std::max(maxy, q[i].y);
  }
  const int rx0 = std::max(0, static_cast<int>(std::floor(minx - Rmax_ext - 2.0)));
  const int ry0 = std::max(0, static_cast<int>(std::floor(miny - Rmax_ext - 2.0)));
  const int rx1 = std::min(W, static_cast<int>(std::ceil(maxx + Rmax_ext + 2.0)) + 1);
  const int ry1 = std::min(H, static_cast<int>(std::ceil(maxy + Rmax_ext + 2.0)) + 1);
  const int rw = rx1 - rx0, rh = ry1 - ry0;
  if (rw < 4 || rh < 4) return false;
  cv::Mat v32(rh, rw, CV_32F);
  for (int y = 0; y < rh; ++y) {
    const cv::Vec3b* src = frame_bgr.ptr<cv::Vec3b>(ry0 + y);
    float* dst = v32.ptr<float>(y);
    for (int x = 0; x < rw; ++x) {
      const cv::Vec3b& p = src[rx0 + x];
      dst[x] = static_cast<float>(std::max(p[0], std::max(p[1], p[2])));
    }
  }
  std::array<cv::Point2d, 4> ql;
  for (int i = 0; i < 4; ++i) ql[i] = cv::Point2d(q[i].x - rx0, q[i].y - ry0);
  const cv::Point2d cenl(cen.x - rx0, cen.y - ry0);
  double lines[4][3];
  bool ok[4] = {false, false, false, false};
  float sh[4] = {0.f, 0.f, 0.f, 0.f};
  for (int i = 0; i < 4; ++i) {
    ok[i] = outer_detail::fit_outer_side(v32, ql[i], ql[(i + 1) % 4], cenl, Rmax, lines[i], &sh[i]);
  }
  int n_ok = 0;
  float sum_sh = 0.f;
  for (int i = 0; i < 4; ++i) if (ok[i]) { ++n_ok; sum_sh += sh[i]; }
  if (n_ok < 2) return false;
  const float mean_sh = sum_sh / static_cast<float>(n_ok);
  // 失败边：沿外法线平移其余成功边的平均外扩量
  for (int i = 0; i < 4; ++i) {
    if (ok[i]) continue;
    const cv::Point2d e(ql[(i + 1) % 4].x - ql[i].x, ql[(i + 1) % 4].y - ql[i].y);
    const double L = std::sqrt(e.x * e.x + e.y * e.y);
    if (L < 1e-6) return false;
    cv::Point2d n(-e.y / L, e.x / L);
    const cv::Point2d mid(0.5 * (ql[i].x + ql[(i + 1) % 4].x), 0.5 * (ql[i].y + ql[(i + 1) % 4].y));
    if (n.x * (mid.x - cenl.x) + n.y * (mid.y - cenl.y) < 0.0) { n.x = -n.x; n.y = -n.y; }
    lines[i][0] = n.x; lines[i][1] = n.y;
    lines[i][2] = -(n.x * ql[i].x + n.y * ql[i].y) - mean_sh;
    sh[i] = mean_sh;
  }
  std::array<cv::Point2d, 4> qn = ql;
  double moves[4] = {0.0, 0.0, 0.0, 0.0};
  for (int i = 0; i < 4; ++i) {
    const double* a = lines[(i + 3) % 4];
    const double* b = lines[i];
    const double det = a[0] * b[1] - b[0] * a[1];
    if (std::fabs(det) < 1e-9) return false;
    const cv::Point2d P((a[1] * b[2] - b[1] * a[2]) / det, (a[2] * b[0] - b[2] * a[0]) / det);
    const double dx = P.x - ql[i].x, dy = P.y - ql[i].y;
    moves[i] = std::sqrt(dx * dx + dy * dy);
    if (moves[i] > 1.8 * Rmax + 2.0) return false;
    qn[i] = P;
  }
  double mn = moves[0];
  for (int i = 1; i < 4; ++i) mn = std::min(mn, moves[i]);
  if (mn < 0.5) return false;   // 每角都必须真正外移；不限制 max/min（斜视/顶边贴亮条时透视位移比可达 3~3.7）
  std::array<cv::Point2f, 4> qf;
  for (int i = 0; i < 4; ++i) qf[i] = cv::Point2f(static_cast<float>(qn[i].x + rx0), static_cast<float>(qn[i].y + ry0));
  if (!is_convex_quad(qf)) return false;
  const double a0 = quad_area(ring_quad), a1 = quad_area(qf);
  if (!(a0 > 0.0 && a1 >= 1.02 * a0 && a1 <= 2.05 * a0)) return false;
  *out_quad = qf;
  if (info) {
    info->applied = true;
    info->mean_shift = mean_sh;
    for (int i = 0; i < 4; ++i) { info->side_shift[i] = sh[i]; info->side_from_fit[i] = ok[i]; }
  }
  return true;
}

}  // namespace quadfit
}  // namespace rm
