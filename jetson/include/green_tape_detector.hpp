// green_tape_detector.hpp —— green_tape 专用检测：绿色电工胶带目标（颜色几何全图检出）
//
// 目标：旧装甲板上贴满哑光绿色电工胶带（强反光/背光时发亮青绿），物理尺寸按 132×54 mm，
// 输出统一 class_id=6（BS），不做颜色分类。与环境里同色的胶带卷/绿色贴纸区分靠形状+面积：
//   1) BGR→HSV + 通道约束做绿色 mask：H∈[58,102]、S≥50、V≥35、G≥R+16、G≥B-2（含高光青绿）；
//   2) 5×5 椭圆闭运算补反光小洞 + 3×3 开运算去噪；
//   3) 外轮廓面积 ≥ max(800 px², 0.05% 整图面积)；凸包 → approxPolyDP 首次 4 点近似
//      （eps 扫描 0.010..0.095 周长）→ 排序 TL→BL→BR→TR；
//   4) 四边形门槛：fill = 轮廓面积/四边形面积 ∈ [0.86, 1.10]、aspect(上下边均值/左右边均值)
//      ∈ [0.40, 2.80]、且直接路径要求首次成四边形时 eps ≤ 0.035（粘连胶带卷/圆卷首次
//      4 点近似 eps 大或 fill 高，被挡掉）；
//   5) 近距大目标（bbox 最长边 ≥320 px 且最短边 ≥120 px）首次四边形不过门槛时，对单个
//      连通域依次做 r=12/16/20/24 椭圆开运算剥掉粘连的胶带卷，取首次通过门槛的剩余主体
//      4 点四边形（150 帧实测首次通过半径：r=12 三帧、r=16 一帧、r=24 两帧，见
//      greentape_code 报告与 green_fps_50/REPORT.md）；
//   6) 候选按绿色面积降序，只保留第 1 个作为唯一输出（目标唯一，同色胶带卷/前景绿胶带片
//      面积更小，不进入结果）。conf = 0.55 + 0.25·min(1,fill) + 0.20·min(1,area/(5% 整图))。
//   7) 四角复验：凸包边线 TLS 拟合/亚像素精修会改写四角，改写后的四角必须重新通过
//      凸性 + 最短边 ≥4 px + 四边形面积 ≥80 px² + aspect∈[0.45,2.60]（与
//      target_filter.targets.green_tape 的 PnP 前几何规则同口径）+ fill∈[0.86,1.10]；
//      不过就回退到未拟合的粗四角（它已通过 gate），粗四角也不满足则丢弃该候选。
//      防止拟合把合法粗四角拉成极瘦长/畸形四边形（2027-01-02 真机出现过 aspect≈0.2 的框）。
//
// 纯 OpenCV core/imgproc，不依赖 TensorRT/OWL 分数，便于 PC 切片编译（greentape_code）与
// Jetson 共用同一份实现。150 张照片实测 150/150 命中、0 漏检/0 误选（含 46 张远景 ~70px
// 小目标；同色胶带卷/背景干扰均被门槛排除），详见 greentape_code/REPORT.md。
#pragma once

#include <opencv2/opencv.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <vector>

#include "subpixel_quad_fit.hpp"

namespace rm {
namespace green_tape {

// ---- 颜色 mask（OpenCV HSV：H 0..179）----
constexpr int kHueLo = 58;
constexpr int kHueHi = 102;
constexpr int kSatMin = 50;
constexpr int kValMin = 35;
constexpr int kGreenMinusRedMin = 16;   // G - R >= 16
constexpr int kGreenMinusBlueMin = -2;  // G - B >= -2（青绿目标 B≈G）

// ---- 几何门槛 ----
constexpr double kMinAreaPx = 800.0;
constexpr double kMinAreaFrac = 0.0005;   // 0.05% 整图面积（1440×1080 → 777.6 < 800）
constexpr double kQuadFillMin = 0.86;
constexpr double kQuadFillMax = 1.10;
constexpr double kAspectMin = 0.40;
constexpr double kAspectMax = 2.80;
constexpr double kDirectEpsMax = 0.035;   // 直接路径首次 4 点近似的 eps 上限

// ---- 粘连胶带卷剥离（仅近距大目标：bbox 最长边 ≥320 px 且最短边 ≥120 px）----
// 半径表上限 24：再大的 r（28..96）在 150 帧里从未让任何轮廓首次通过，只会让胶带卷等
// 干扰轮廓穷举大椭圆核（photo_012/014 单帧 171/661 ms）。收到的半径集合在这 150 帧上
// 产生与旧表完全相同的候选与四角。
constexpr int kOpenMinLongSide = 320;
constexpr int kOpenMinShortSide = 120;
constexpr int kOpenRadii[] = {12, 16, 20, 24};

struct Candidate {
  double area = 0.0;                        // 绿色连通域面积（px²）
  std::array<cv::Point2f, 4> quad{};        // TL, BL, BR, TR（原图像素）
  double aspect = 0.0;                      // 宽/高：上下边均值 / 左右边均值
  double qfill = 0.0;                       // 轮廓面积 / 四边形面积
  double qarea = 0.0;                       // 四边形面积（px²）
  double eps = -1.0;                        // 首次得到 4 点近似的 eps（开运算路径为残余主体）
  float score = 0.f;
  std::string method;                       // "green_quad+contour" / "green_quad+open<r>"
};

inline float cross2f(float ax, float ay, float bx, float by) { return ax * by - ay * bx; }

// 四条边叉积同号（异号 = 自交/角点顺序错）
inline bool is_convex_quad(const std::array<cv::Point2f, 4>& q) {
  int s[4];
  for (int i = 0; i < 4; ++i) {
    const cv::Point2f& a = q[i];
    const cv::Point2f& b = q[(i + 1) % 4];
    const cv::Point2f& c = q[(i + 2) % 4];
    const float cr = cross2f(b.x - a.x, b.y - a.y, c.x - b.x, c.y - b.y);
    s[i] = cr > 0.f ? 1 : (cr < 0.f ? -1 : 0);
    if (s[i] == 0) return false;
  }
  return s[0] == s[1] && s[1] == s[2] && s[2] == s[3];
}

// 任意顺序 4 点 → [TL, BL, BR, TR]，与 owl_detector.cpp 的 order_quad_rm 完全一致。
inline std::array<cv::Point2f, 4> order_quad(const std::array<cv::Point2f, 4>& pts) {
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

inline double quad_area(const std::array<cv::Point2f, 4>& q) {
  double s = 0.0;
  for (int i = 0; i < 4; ++i) {
    const cv::Point2f& a = q[i];
    const cv::Point2f& b = q[(i + 1) % 4];
    s += static_cast<double>(a.x) * b.y - static_cast<double>(b.x) * a.y;
  }
  return 0.5 * std::fabs(s);
}

// 与 armor_quad_metrics 同口径：宽 = 上下边均值，高 = 左右边均值，aspect = 宽/高。
inline bool quad_metrics(const std::array<cv::Point2f, 4>& q, double contour_area,
                         double* aspect, double* qfill, double* qarea) {
  auto edge_len = [&](int i, int j) {
    const double dx = static_cast<double>(q[j].x) - q[i].x;
    const double dy = static_cast<double>(q[j].y) - q[i].y;
    return std::sqrt(dx * dx + dy * dy);
  };
  const double top = edge_len(0, 3);
  const double bottom = edge_len(1, 2);
  const double left = edge_len(0, 1);
  const double right = edge_len(3, 2);
  const double w = 0.5 * (top + bottom);
  const double h = 0.5 * (left + right);
  const double qa = quad_area(q);
  if (qa <= 1e-3) return false;
  *aspect = w / std::max(h, 1e-6);
  *qarea = qa;
  *qfill = contour_area / qa;
  return true;
}

// 首次得到 4 点近似的凸包多边形（eps 从小到大扫描）。
inline bool first_quad(const std::vector<cv::Point>& cnt, Candidate* out) {
  std::vector<cv::Point> hull;
  cv::convexHull(cnt, hull);
  const double ca = cv::contourArea(cnt);
  const double per = cv::arcLength(hull, true);
  if (per <= 1e-6) return false;
  static const double kEps[] = {0.010, 0.012, 0.015, 0.018, 0.020, 0.025, 0.030,
                                0.035, 0.040, 0.050, 0.060, 0.070, 0.080, 0.095};
  for (double epsf : kEps) {
    std::vector<cv::Point> ap;
    cv::approxPolyDP(hull, ap, epsf * per, true);
    if (ap.size() != 4) continue;
    std::array<cv::Point2f, 4> q;
    for (int i = 0; i < 4; ++i) {
      q[i] = cv::Point2f(static_cast<float>(ap[i].x), static_cast<float>(ap[i].y));
    }
    q = order_quad(q);
    if (!is_convex_quad(q)) continue;
    double asp = 0.0, qf = 0.0, qa = 0.0;
    if (!quad_metrics(q, ca, &asp, &qf, &qa)) continue;
    out->quad = q;
    out->aspect = asp;
    out->qfill = qf;
    out->qarea = qa;
    out->eps = epsf;
    return true;
  }
  return false;
}

inline bool gate(const Candidate& c, bool check_eps) {
  if (!(c.qfill >= kQuadFillMin && c.qfill <= kQuadFillMax)) return false;
  if (!(c.aspect >= kAspectMin && c.aspect <= kAspectMax)) return false;
  if (check_eps && c.eps > kDirectEpsMax) return false;
  return true;
}

// 最终输出四角的几何复验（与 target_filter.targets.green_tape 的检测级规则一致）：
// 凸性、最短边 ≥4 px、四边形面积 ≥80 px²、aspect∈[0.45,2.60]、fill∈[0.86,1.10]，
// 直接路径另外要求首次四边形近似 eps ≤0.035。
inline bool validate_final_quad(const std::array<cv::Point2f, 4>& q, double contour_area,
                                double eps, bool check_eps, double* aspect_out,
                                double* qfill_out, double* qarea_out) {
  if (!is_convex_quad(q)) return false;
  for (int i = 0; i < 4; ++i) {
    const cv::Point2f& a = q[i];
    const cv::Point2f& b = q[(i + 1) % 4];
    const double dx = static_cast<double>(b.x) - a.x;
    const double dy = static_cast<double>(b.y) - a.y;
    if (std::sqrt(dx * dx + dy * dy) < 4.0) return false;
  }
  double asp = 0.0, qf = 0.0, qa = 0.0;
  if (!quad_metrics(q, contour_area, &asp, &qf, &qa)) return false;
  if (qa < 80.0) return false;
  if (!(asp >= 0.45 && asp <= 2.60)) return false;
  if (!(qf >= kQuadFillMin && qf <= kQuadFillMax)) return false;
  if (check_eps && eps > kDirectEpsMax) return false;
  if (aspect_out) *aspect_out = asp;
  if (qfill_out) *qfill_out = qf;
  if (qarea_out) *qarea_out = qa;
  return true;
}

// 在连通域的凸包边界上做亚像素边线拟合（TLS + 离群点剔除 → 四线交点）。
// 拟合后四边形必须仍为凸且面积在初值的 [0.85,1.25] 倍内，否则保留初值。
inline std::array<cv::Point2f, 4> refine_quad_on_hull(const std::array<cv::Point2f, 4>& quad,
                                                      const std::vector<cv::Point>& hull) {
  if (hull.size() < 4) return quad;
  cv::Rect bx = cv::boundingRect(hull);
  const int pad = 4;
  const int x0 = std::max(0, bx.x - pad);
  const int y0 = std::max(0, bx.y - pad);
  const int x1 = bx.x + bx.width + pad;
  const int y1 = bx.y + bx.height + pad;
  cv::Mat hm = cv::Mat::zeros(y1 - y0, x1 - x0, CV_8U);
  std::vector<cv::Point> shifted;
  shifted.reserve(hull.size());
  for (const auto& p : hull) shifted.emplace_back(p.x - x0, p.y - y0);
  cv::fillConvexPoly(hm, shifted, cv::Scalar(255));
  std::array<cv::Point2f, 4> ql;
  for (int i = 0; i < 4; ++i) ql[i] = cv::Point2f(quad[i].x - static_cast<float>(x0),
                                                  quad[i].y - static_cast<float>(y0));
  std::array<cv::Point2f, 4> ref = rm::quadfit::fit_quad_to_mask(
      ql, hm, 0.25, 2.0, 96, 0.06, 0.94, 0.85, 1.25);
  if (!rm::quadfit::is_convex_quad(ref)) return quad;
  const double a0 = rm::quadfit::quad_area(ql), a1 = rm::quadfit::quad_area(ref);
  if (!(a1 > 0.0 && a1 >= 0.85 * a0 && a1 <= 1.25 * a0)) return quad;
  for (int i = 0; i < 4; ++i) {
    ref[i].x += static_cast<float>(x0);
    ref[i].y += static_cast<float>(y0);
  }
  return ref;
}

// 已通过 gate 的粗四角 → 尝试 TLS 精修；精修结果必须重新通过 validate_final_quad 才采用，
// 否则回退到未拟合的 info.quad（再用 validate_final_quad 确认一次）；两者都不过返回 false。
inline bool refine_or_fallback(const Candidate& info, double contour_area,
                               const std::vector<cv::Point>& hull, bool check_eps,
                               Candidate* out) {
  const std::array<cv::Point2f, 4> refined = refine_quad_on_hull(info.quad, hull);
  double asp = 0.0, qf = 0.0, qa = 0.0;
  if (validate_final_quad(refined, contour_area, info.eps, check_eps, &asp, &qf, &qa)) {
    Candidate res = info;
    res.quad = refined;
    res.aspect = asp;
    res.qfill = qf;
    res.qarea = qa;
    *out = res;
    return true;
  }
  if (!validate_final_quad(info.quad, contour_area, info.eps, check_eps, nullptr, nullptr, nullptr)) {
    return false;
  }
  *out = info;   // 回退：保留未拟合的粗四角及其已通过的 gate 指标
  return true;
}

// 绿色电工胶带 mask：H/S/V + G-R / G-B 约束 → 5×5 椭圆闭 + 3×3 开。
inline cv::Mat build_mask(const cv::Mat& frame_bgr) {
  cv::Mat hsv;
  cv::cvtColor(frame_bgr, hsv, cv::COLOR_BGR2HSV);
  cv::Mat mask(hsv.rows, hsv.cols, CV_8U);
  for (int y = 0; y < hsv.rows; ++y) {
    const cv::Vec3b* hp = hsv.ptr<cv::Vec3b>(y);
    const cv::Vec3b* bp = frame_bgr.ptr<cv::Vec3b>(y);
    uchar* dst = mask.ptr<uchar>(y);
    for (int x = 0; x < hsv.cols; ++x) {
      const int h = hp[x][0], s = hp[x][1], v = hp[x][2];
      const int b = bp[x][0], g = bp[x][1], r = bp[x][2];
      dst[x] = (h >= kHueLo && h <= kHueHi && s >= kSatMin && v >= kValMin &&
                g >= r + kGreenMinusRedMin && g >= b + kGreenMinusBlueMin)
                   ? 255
                   : 0;
    }
  }
  const cv::Mat k5 = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5));
  cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, k5);
  cv::morphologyEx(mask, mask, cv::MORPH_OPEN, cv::Mat::ones(3, 3, CV_8U));
  return mask;
}

// 单个绿色连通域 → 通过门槛的四边形候选。
inline bool candidate_quad(const std::vector<cv::Point>& cnt, const cv::Mat& mask,
                           Candidate* out) {
  Candidate info;
  if (first_quad(cnt, &info) && gate(info, true)) {
    std::vector<cv::Point> hull;
    cv::convexHull(cnt, hull);
    const double ca = cv::contourArea(cnt);
    Candidate fin;
    // 精修后的四角必须重新通过几何复验；不过则回退粗四角，粗四角也不过则丢弃。
    if (!refine_or_fallback(info, ca, hull, true, &fin)) return false;
    fin.method = "green_quad+contour";
    *out = fin;
    return true;
  }
  const cv::Rect bx = cv::boundingRect(cnt);
  // 远景小目标（~70px）不可能是卷-板粘连；小连通域首次 4 点不过门槛直接拒绝。
  if (std::max(bx.width, bx.height) < kOpenMinLongSide ||
      std::min(bx.width, bx.height) < kOpenMinShortSide) {
    return false;
  }
  const int pad = 4;
  const int x0 = std::max(0, bx.x - pad);
  const int y0 = std::max(0, bx.y - pad);
  const int x1 = std::min(mask.cols, bx.x + bx.width + pad);
  const int y1 = std::min(mask.rows, bx.y + bx.height + pad);
  cv::Mat comp = cv::Mat::zeros(y1 - y0, x1 - x0, CV_8U);
  std::vector<cv::Point> shifted;
  shifted.reserve(cnt.size());
  for (const auto& p : cnt) shifted.emplace_back(p.x - x0, p.y - y0);
  const std::vector<std::vector<cv::Point>> polys = {shifted};
  cv::fillPoly(comp, polys, cv::Scalar(255));
  cv::bitwise_and(comp, mask(cv::Rect(x0, y0, x1 - x0, y1 - y0)), comp);

  for (int r : kOpenRadii) {
    if (2 * r + 1 > std::min(bx.width, bx.height)) break;
    cv::Mat opened;
    cv::morphologyEx(comp, opened, cv::MORPH_OPEN,
                     cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(2 * r + 1, 2 * r + 1)));
    std::vector<std::vector<cv::Point>> cnts;
    cv::findContours(opened, cnts, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    if (cnts.empty()) continue;
    size_t best = 0;
    double best_a = -1.0;
    for (size_t i = 0; i < cnts.size(); ++i) {
      const double a = cv::contourArea(cnts[i]);
      if (a > best_a) { best_a = a; best = i; }
    }
    if (best_a < 400.0) continue;
    Candidate res;
    if (!first_quad(cnts[best], &res)) continue;
    if (!gate(res, false)) continue;
    std::vector<cv::Point> hull;
    cv::convexHull(cnts[best], hull);
    const double ca = cv::contourArea(cnts[best]);
    Candidate fin;
    // open 路径本身允许 eps > 0.035；精修后同样复验 aspect/fill/最短边/面积，不过回退粗四角。
    if (!refine_or_fallback(res, ca, hull, false, &fin)) continue;
    for (int i = 0; i < 4; ++i) {
      fin.quad[i].x += static_cast<float>(x0);
      fin.quad[i].y += static_cast<float>(y0);
    }
    fin.method = "green_quad+open" + std::to_string(r);
    *out = fin;
    return true;
  }
  return false;
}

// 全图绿色电工胶带候选（按绿色面积降序；调用方取第 1 个）。
inline std::vector<Candidate> detect(const cv::Mat& frame_bgr) {
  std::vector<Candidate> out;
  if (frame_bgr.empty() || frame_bgr.type() != CV_8UC3) return out;
  const int W = frame_bgr.cols, H = frame_bgr.rows;
  const cv::Mat mask = build_mask(frame_bgr);
  const double min_area = std::max(kMinAreaPx, kMinAreaFrac * static_cast<double>(W) * H);
  std::vector<std::vector<cv::Point>> cnts;
  cv::findContours(mask, cnts, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
  for (const auto& c : cnts) {
    const double a = cv::contourArea(c);
    if (a < min_area) continue;
    Candidate cd;
    if (!candidate_quad(c, mask, &cd)) continue;
    cd.area = a;
    cd.score = static_cast<float>(0.55 + 0.25 * std::min(1.0, cd.qfill) +
                                  0.20 * std::min(1.0, a / (0.05 * static_cast<double>(W) * H)));
    out.push_back(std::move(cd));
  }
  std::stable_sort(out.begin(), out.end(), [](const Candidate& a, const Candidate& b) {
    if (a.area != b.area) return a.area > b.area;
    return a.score > b.score;
  });
  // 目标唯一：只保留几何综合最优（绿色面积降序）的 top-1，调用方只会对它做 OWL prompt
  // 评分门控（通过输出这 1 个 Detection，不通过返回空），同一帧不允许多个候选流出。
  if (out.size() > 1) out.resize(1);
  return out;
}

}  // namespace green_tape
}  // namespace rm
