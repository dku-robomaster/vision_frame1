// subpixel_quad_fit.hpp —— 四边形亚像素边线拟合（纯 OpenCV，无 TensorRT/OWL 依赖）
//
// 输入一个初始四边形 q0（TL, BL, BR, TR，像素中心坐标）和一张凸目标 8 位 mask：
//   1) 对四条边各自沿法线方向在 ±R 带宽内从外向内扫描，取最外侧 mask 像素中心作为边缘采样点；
//   2) 每条边做总体最小二乘（TLS）直线拟合，按残差中位数剔除离群点后再拟合；
//   3) 相邻边直线求交得到四角，迭代 2 次（第 2 次带宽收窄到 0.65R）。
// 拟合结果须保持凸且面积在初值的 [area_lo, area_hi] 倍内，否则停止/回退初值。
// 供 green_tape_detector.hpp 与 led_square_detector.hpp 共用。
#pragma once

#include <opencv2/opencv.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace rm {
namespace quadfit {

inline double cross2(double ax, double ay, double bx, double by) { return ax * by - ay * bx; }

inline bool is_convex_quad(const std::array<cv::Point2f, 4>& q) {
  int sign = 0;
  for (int i = 0; i < 4; ++i) {
    const cv::Point2f& a = q[i];
    const cv::Point2f& b = q[(i + 1) % 4];
    const cv::Point2f& c = q[(i + 2) % 4];
    const double cr = cross2(static_cast<double>(b.x) - a.x, static_cast<double>(b.y) - a.y,
                             static_cast<double>(c.x) - b.x, static_cast<double>(c.y) - b.y);
    if (std::fabs(cr) < 1e-6) continue;
    const int s = cr > 0.0 ? 1 : -1;
    if (sign == 0) sign = s;
    else if (s != sign) return false;
  }
  return sign != 0;
}

inline double quad_area(const std::array<cv::Point2f, 4>& q) {
  double s = 0.0;
  for (int i = 0; i < 4; ++i) {
    const cv::Point2f& a = q[i];
    const cv::Point2f& b = q[(i + 1) % 4];
    s += static_cast<double>(a.x) * b.y - static_cast<double>(b.x) * a.y;
  }
  return 0.5 * std::fabs(s);
}

// 总体最小二乘（TLS）直线：返回单位法线 (nx,ny) 与 c，直线满足 nx*x+ny*y+c=0。
inline bool fit_line_tls(const std::vector<cv::Point2d>& pts, double line[3]) {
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
  if (sxx + syy < 1e-12) return false;
  const double theta = 0.5 * std::atan2(2.0 * sxy, sxx - syy);
  const double nx = -std::sin(theta), ny = std::cos(theta);
  line[0] = nx; line[1] = ny; line[2] = -(nx * cx + ny * cy);
  return true;
}

// 按到直线距离的中位数剔除离群点（阈值 max(0.75, 2.5*median)），最多两轮。
inline bool fit_line_robust(std::vector<cv::Point2d> pts, double line[3]) {
  if (pts.size() < 2) return false;
  for (int it = 0; it < 2; ++it) {
    if (!fit_line_tls(pts, line)) return false;
    std::vector<double> d;
    d.reserve(pts.size());
    for (const auto& p : pts) d.push_back(std::fabs(p.x * line[0] + p.y * line[1] + line[2]));
    std::vector<double> sorted = d;
    std::sort(sorted.begin(), sorted.end());
    const size_t n = sorted.size();
    const double med = (n & 1) ? sorted[n / 2] : 0.5 * (sorted[n / 2 - 1] + sorted[n / 2]);
    const double thr = std::max(0.75, 2.5 * med);
    std::vector<cv::Point2d> keep;
    keep.reserve(pts.size());
    for (size_t i = 0; i < pts.size(); ++i) {
      if (d[i] <= thr) keep.push_back(pts[i]);
    }
    if (keep.size() < 4 || keep.size() == pts.size()) break;
    pts.swap(keep);
  }
  return fit_line_tls(pts, line);
}

// q0：[TL, BL, BR, TR]。R_factor 为扫描带宽相对最短边比例；sample_step_px 为沿边采样步长；
// max_samples 限制每边采样数；t_lo..t_hi 避开角点（圆角/端点污染）。
inline std::array<cv::Point2f, 4> fit_quad_to_mask(
    const std::array<cv::Point2f, 4>& q0, const cv::Mat& mask,
    double R_factor, double sample_step_px, int max_samples,
    double t_lo, double t_hi, double area_lo, double area_hi) {
  std::array<cv::Point2d, 4> q;
  for (int i = 0; i < 4; ++i) q[i] = cv::Point2d(q0[i].x, q0[i].y);
  const int W = mask.cols, H = mask.rows;
  if (mask.empty() || mask.type() != CV_8U) return q0;
  auto edge_len = [&](int i) {
    const cv::Point2d& a = q[i];
    const cv::Point2d& b = q[(i + 1) % 4];
    return std::sqrt((b.x - a.x) * (b.x - a.x) + (b.y - a.y) * (b.y - a.y));
  };
  double side0 = edge_len(0);
  for (int i = 1; i < 4; ++i) side0 = std::min(side0, edge_len(i));
  if (!(side0 > 0.0)) return q0;
  double R = std::max(2.5, R_factor * side0);
  for (int it = 0; it < 2; ++it) {
    const double Rit = (it == 0) ? R : std::max(2.0, 0.65 * R);
    cv::Point2d cen(0.0, 0.0);
    for (int i = 0; i < 4; ++i) { cen.x += q[i].x * 0.25; cen.y += q[i].y * 0.25; }
    double lines[4][3];
    bool have[4] = {false, false, false, false};
    bool any_fail = false;
    for (int i = 0; i < 4; ++i) {
      const cv::Point2d p0 = q[i], p1 = q[(i + 1) % 4];
      const cv::Point2d e(p1.x - p0.x, p1.y - p0.y);
      const double L = std::sqrt(e.x * e.x + e.y * e.y);
      if (L < 4.0) { any_fail = true; continue; }
      const cv::Point2d d(e.x / L, e.y / L);
      cv::Point2d n(-d.y, d.x);
      const cv::Point2d mid(0.5 * (p0.x + p1.x), 0.5 * (p0.y + p1.y));
      if (n.x * (mid.x - cen.x) + n.y * (mid.y - cen.y) < 0.0) { n.x = -n.x; n.y = -n.y; }
      const int N = static_cast<int>(std::max(10.0, std::min(static_cast<double>(max_samples),
                                                              std::round(L / std::max(0.25, sample_step_px)))));
      std::vector<cv::Point2d> pts;
      pts.reserve(static_cast<size_t>(N));
      for (int k = 0; k < N; ++k) {
        const double t = t_lo + (t_hi - t_lo) * static_cast<double>(k) / std::max(1, N - 1);
        const cv::Point2d base(p0.x + e.x * t, p0.y + e.y * t);
        bool found = false;
        for (double s = Rit; s >= -Rit - 1e-9; s -= 0.25) {
          const cv::Point2d P(base.x + n.x * s, base.y + n.y * s);
          const int xi = static_cast<int>(std::lround(P.x));
          const int yi = static_cast<int>(std::lround(P.y));
          if (xi < 0 || yi < 0 || xi >= W || yi >= H) continue;
          if (mask.at<uchar>(yi, xi) != 0) {
            pts.push_back(P);
            found = true;
            break;
          }
        }
        (void)found;
      }
      if (pts.size() < 4) { any_fail = true; continue; }
      if (fit_line_robust(pts, lines[i])) have[i] = true;
      else any_fail = true;
    }
    if (any_fail) break;
    auto newq = q;
    bool changed = false;
    for (int i = 0; i < 4; ++i) {
      const int ip = (i + 3) % 4;
      if (!have[ip] || !have[i]) continue;
      const double* a = lines[ip];
      const double* b = lines[i];
      const double det = a[0] * b[1] - b[0] * a[1];
      if (std::fabs(det) < 1e-9) continue;
      const cv::Point2d P((a[1] * b[2] - b[1] * a[2]) / det,
                          (a[2] * b[0] - b[2] * a[0]) / det);
      const double dx = P.x - q[i].x, dy = P.y - q[i].y;
      if (std::sqrt(dx * dx + dy * dy) <= 2.5 * Rit + 1.0) {
        newq[i] = P;
        changed = true;
      }
    }
    if (!changed) break;
    std::array<cv::Point2f, 4> qf;
    for (int i = 0; i < 4; ++i) qf[i] = cv::Point2f(static_cast<float>(newq[i].x), static_cast<float>(newq[i].y));
    if (!is_convex_quad(qf)) break;
    const double a0 = quad_area(q0);
    // 用当前 q 与 newq 面积比判断收敛（每轮都相对上一轮）
    std::array<cv::Point2f, 4> qcur;
    for (int i = 0; i < 4; ++i) qcur[i] = cv::Point2f(static_cast<float>(q[i].x), static_cast<float>(q[i].y));
    const double a1 = quad_area(qf);
    const double ac = quad_area(qcur);
    if (!(ac > 0.0 && a1 >= ac * area_lo && a1 <= ac * area_hi && a1 >= a0 * area_lo && a1 <= a0 * area_hi)) break;
    q = newq;
  }
  std::array<cv::Point2f, 4> out;
  for (int i = 0; i < 4; ++i) out[i] = cv::Point2f(static_cast<float>(q[i].x), static_cast<float>(q[i].y));
  return out;
}

// 备用拟合：直接用 mask 非零像素的凸包顶点。按最近边把凸包顶点分组到四条边，
// 每条边对位于边中段（t∈[0.06,0.94]）的顶点做稳健 TLS 直线拟合，相邻直线求交得到四角。
// 相比 fit_quad_to_mask 的法向扫描，不依赖扫描步长/带宽；对 24~60px 小目标和圆角亮环更稳。
// 仍在亮环 mask 的凸包边界上拟合，不做任何外扩（不调用 outer_quad_fit）。
// q0：[TL, BL, BR, TR]；iters 默认 2。
inline std::array<cv::Point2f, 4> fit_quad_to_convex_hull(
    const cv::Mat& mask, const std::array<cv::Point2f, 4>& q0, int iters = 2) {
  if (mask.empty() || mask.type() != CV_8U) return q0;
  std::vector<cv::Point> nz;
  cv::findNonZero(mask, nz);
  if (nz.size() < 8) return q0;
  std::vector<cv::Point> hull;
  cv::convexHull(nz, hull);
  if (hull.size() < 4) return q0;
  std::array<cv::Point2d, 4> q;
  for (int i = 0; i < 4; ++i) q[i] = cv::Point2d(q0[i].x, q0[i].y);
  const double a0 = quad_area(q0);
  for (int it = 0; it < iters; ++it) {
    cv::Point2d p0[4], d[4], n[4];
    double L[4];
    for (int i = 0; i < 4; ++i) {
      const cv::Point2d& a = q[i];
      const cv::Point2d& b = q[(i + 1) % 4];
      const cv::Point2d e(b.x - a.x, b.y - a.y);
      L[i] = std::sqrt(e.x * e.x + e.y * e.y);
      if (L[i] < 4.0) return q0;
      p0[i] = a;
      d[i] = cv::Point2d(e.x / L[i], e.y / L[i]);
      n[i] = cv::Point2d(-d[i].y, d[i].x);
    }
    std::vector<std::pair<cv::Point2d, double>> assign[4];
    for (const auto& hp : hull) {
      const cv::Point2d p(hp.x, hp.y);
      int best_i = -1;
      double best_dist = 1e18, best_t = 0.0;
      for (int i = 0; i < 4; ++i) {
        const cv::Point2d v(p.x - p0[i].x, p.y - p0[i].y);
        const double dist = std::fabs(v.x * n[i].x + v.y * n[i].y);
        if (dist < best_dist) {
          best_dist = dist;
          best_i = i;
          best_t = (v.x * d[i].x + v.y * d[i].y) / L[i];
        }
      }
      if (best_i >= 0 && best_dist <= std::max(2.5, 0.06 * L[best_i]) &&
          best_t >= -0.02 && best_t <= 1.02) {
        assign[best_i].emplace_back(p, best_t);
      }
    }
    double lines[4][3];
    bool have[4] = {false, false, false, false};
    for (int i = 0; i < 4; ++i) {
      std::vector<cv::Point2d> pts;
      for (const auto& a : assign[i]) {
        if (a.second >= 0.06 && a.second <= 0.94) pts.push_back(a.first);
      }
      if (pts.size() < 2) {
        pts.clear();
        for (const auto& a : assign[i]) pts.push_back(a.first);
      }
      if (pts.size() >= 2 && fit_line_robust(pts, lines[i])) have[i] = true;
    }
    std::array<cv::Point2d, 4> newq = q;
    bool changed = false;
    for (int i = 0; i < 4; ++i) {
      const int ip = (i + 3) % 4;
      if (!have[ip] || !have[i]) continue;
      const double det = lines[ip][0] * lines[i][1] - lines[i][0] * lines[ip][1];
      if (std::fabs(det) < 1e-9) continue;
      const cv::Point2d P((lines[ip][1] * lines[i][2] - lines[i][1] * lines[ip][2]) / det,
                          (lines[ip][2] * lines[i][0] - lines[i][2] * lines[ip][0]) / det);
      const double dx = P.x - q[i].x, dy = P.y - q[i].y;
      if (std::sqrt(dx * dx + dy * dy) <= std::max(4.0, 0.12 * L[i])) {
        newq[i] = P;
        changed = true;
      }
    }
    if (!changed) break;
    std::array<cv::Point2f, 4> qf;
    for (int i = 0; i < 4; ++i) qf[i] = cv::Point2f(static_cast<float>(newq[i].x), static_cast<float>(newq[i].y));
    if (!is_convex_quad(qf)) break;
    const double a1 = quad_area(qf);
    const double ac = quad_area([&] {
      std::array<cv::Point2f, 4> qc;
      for (int i = 0; i < 4; ++i) qc[i] = cv::Point2f(static_cast<float>(q[i].x), static_cast<float>(q[i].y));
      return qc;
    }());
    if (!(ac > 0.0 && a1 >= ac * 0.60 && a1 <= ac * 1.50 && a1 >= a0 * 0.60 && a1 <= a0 * 1.50)) break;
    q = newq;
  }
  std::array<cv::Point2f, 4> out;
  for (int i = 0; i < 4; ++i) out[i] = cv::Point2f(static_cast<float>(q[i].x), static_cast<float>(q[i].y));
  return out;
}

}  // namespace quadfit
}  // namespace rm
