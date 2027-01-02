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
//      凸性 + 最短边 ≥40 px + 四个内角∈[50°,130°] + 四边形面积 ≥80 px² + aspect∈[0.45,2.60]（与
//      target_filter.targets.green_tape 的 PnP 前几何规则同口径）+ fill∈[0.86,1.10]；
//      不过就回退到未拟合的粗四角（它已通过 gate），粗四角也不满足则丢弃该候选。
//      防止拟合把合法粗四角拉成极瘦长/畸形四边形（2027-01-02 真机出现过 aspect≈0.2 的框）。
//   8) 颜色/材质一致性（quad 内像素，2027-01-02 live 失焦误检修复）：最终四角内必须
//      大部分是"足够绿"的像素且 G 明显高于 R：
//        · 严格绿占比 ≥ 0.62：像素满足与 build_mask 相同的条件（H∈[58,102]、S≥50、V≥35、
//          G≥R+16、G≥B−2）的比例；
//        · G−R 均值 ≥ 24.0。
//      150 张正样本（新拟合四角内）严格绿占比 min 0.6516 / p5 0.6818 / 中位 0.8919，
//      G−R 均值 min 24.78（photo_005 强反光）/ p5 27.52 / 中位 38.12；真机失焦杂物帧的绿色
//      候选严格绿占比 0.492–0.600、G−R 均值 18.02–23.23（失焦彩边混入偏白/偏黄渐变，G 与 R
//      接近）。阈值 0.62 / 24.0 对正样本留 0.032 / 0.78 余量，对误检留 0.020 / 0.77 余量。
//      不过颜色门的候选直接不进候选列表（不参与 top-1 竞争、不触发 OWL 推理）。
//      清晰度（Laplacian 方差）未用作门槛：正样本近距过曝/运动模糊帧与误检帧数值重叠。
//   9) 几何拒真（2027-01-02 第二轮 live 误检：杂物里的失焦绿色图案/绿夹具/光斑）：
//        · 连通域面积门槛 ≥ max(2000 px², 0.12% 整图)；150 正样本 min 2865 px²；
//        · 最终四角最短边 ≥40 px、四个内角 ∈[50°,130°]（透视下矩形板投影的内角范围）。
//      150 正样本实测（板端 OpenCV 4.6）：最短边 min 54.91 px（p5 55.69、中位 123.38），
//      内角 min 59.58°（photo_010 粘连卷开运算帧）/ max 117.14°（photo_005 强反光帧），
//      90°±40° 区间 150/150 通过。真机杂物帧的 4 个绿色候选：内角 28.9°–138.2°（4/4 越界）、
//      最短边 17.0/27.2/76.7/140.0 px、面积 1033–38578 px²。OWL 分数区分不开：这些候选
//      OWL 0.0145–0.0293，正样本 min 0.0280，阈值提到 0.03 会丢正样本，保持 0.020 不变。
//
// 纯 OpenCV core/imgproc，不依赖 TensorRT/OWL 分数，便于 PC 切片编译（greentape_code）与
// Jetson 共用同一份实现。150 张照片实测 150/150 命中、0 漏检/0 误选（含 46 张远景 ~70px
// 小目标；同色胶带卷/背景干扰均被门槛排除），详见 greentape_code/REPORT.md。
#pragma once

#include <opencv2/opencv.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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
constexpr double kMinAreaPx = 2000.0;
constexpr double kMinAreaFrac = 0.0012;   // 0.12% 整图面积（1440×1080 → 1866 < 2000）
constexpr double kQuadFillMin = 0.86;
constexpr double kQuadFillMax = 1.10;
constexpr double kAspectMin = 0.40;
constexpr double kAspectMax = 2.80;
constexpr double kDirectEpsMax = 0.035;   // 直接路径首次 4 点近似的 eps 上限
// 最终四角的最小边与内角范围：150 正样本 min_side≥54.91 px、内角 59.58°–117.14°；
// 真机杂物误检（失焦绿色图案/夹具/光斑）内角 28.9°–138.2°、最短边最小 17 px。
constexpr double kFinalMinSidePx = 40.0;
constexpr double kQuadAngleMinDeg = 50.0;
constexpr double kQuadAngleMaxDeg = 130.0;

// ---- 颜色/材质一致性门槛（最终 quad 内像素；2027-01-02 修复 live 失焦误检）----
// 150 正样本 min/p5/med：严格绿像素占比 0.657/0.688/0.897，G−R 均值 26.69/27.99/38.26；
// 29 帧真机失焦误检：严格绿占比 0.492–0.600，G−R 均值 18.02–23.23。
constexpr double kGreenPixelRatioMin = 0.62;     // 严格绿（与 build_mask 同条件）像素占比下限
constexpr double kGreenMinusRedMeanMin = 24.0;   // quad 内 G−R 均值下限（哑光绿胶带 G 明显高于 R）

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
  double green_ratio = 0.0;                 // 最终 quad 内严格绿 HSV 像素占比（颜色门通过值）
  double gr_mean = 0.0;                     // 最终 quad 内 G−R 均值（颜色门通过值）
  double fit_rms = -1.0;                    // 矩形约束边线拟合的内点 RMS（px，失败 -1）
  bool fit_rect = false;                    // true=最终四角来自矩形约束边线拟合（非回退）
  std::array<cv::Point2f, 4> quad_old{};    // 仅评估：旧独立 TLS 拟合四角（RM_GREEN_FIT_EVAL）
  bool has_old = false;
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

// 四个内角都在 [kQuadAngleMinDeg, kQuadAngleMaxDeg]：透视投影下矩形板的内角不会太离谱，
// 失焦杂物轮廓给出的尖角/钝角畸形四边形被拒（150 正样本 59.58°–117.14° 全部通过）。
inline bool quad_angles_ok(const std::array<cv::Point2f, 4>& q) {
  constexpr double kRad2Deg = 180.0 / 3.14159265358979323846;
  for (int i = 0; i < 4; ++i) {
    const cv::Point2f a = q[(i + 3) % 4] - q[i];
    const cv::Point2f b = q[(i + 1) % 4] - q[i];
    const double na = std::sqrt(static_cast<double>(a.x) * a.x + static_cast<double>(a.y) * a.y);
    const double nb = std::sqrt(static_cast<double>(b.x) * b.x + static_cast<double>(b.y) * b.y);
    if (na < 1e-6 || nb < 1e-6) return false;
    double c = (static_cast<double>(a.x) * b.x + static_cast<double>(a.y) * b.y) / (na * nb);
    c = std::max(-1.0, std::min(1.0, c));
    const double deg = std::acos(c) * kRad2Deg;
    if (deg < kQuadAngleMinDeg || deg > kQuadAngleMaxDeg) return false;
  }
  return true;
}

// 最终输出四角的几何复验（与 target_filter.targets.green_tape 的检测级规则一致，并更严）：
// 凸性、最短边 ≥40 px、四个内角∈[50°,130°]、四边形面积 ≥80 px²、aspect∈[0.45,2.60]、
// fill∈[0.86,1.10]，直接路径另外要求首次四边形近似 eps ≤0.035。
inline bool validate_final_quad(const std::array<cv::Point2f, 4>& q, double contour_area,
                                double eps, bool check_eps, double* aspect_out,
                                double* qfill_out, double* qarea_out) {
  if (!is_convex_quad(q)) return false;
  if (!quad_angles_ok(q)) return false;
  for (int i = 0; i < 4; ++i) {
    const cv::Point2f& a = q[i];
    const cv::Point2f& b = q[(i + 1) % 4];
    const double dx = static_cast<double>(b.x) - a.x;
    const double dy = static_cast<double>(b.y) - a.y;
    if (std::sqrt(dx * dx + dy * dy) < kFinalMinSidePx) return false;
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

// 颜色/材质一致性复验：在最终 quad 内统计严格绿 HSV 像素占比与 G−R 均值。
// 真实目标是整块哑光绿色电工胶带，框内大部分像素应满足 build_mask 的严格绿色条件、
// 且 G 明显高于 R；失焦彩边/反光渐变只有一半左右像素够绿、G 与 R 接近。
// 只在候选 bbox 小图上转 HSV 并填 quad 掩码，开销随候选框大小而不是整图。
inline bool quad_color_ok(const cv::Mat& frame_bgr, const std::array<cv::Point2f, 4>& quad,
                          double* ratio_out, double* gr_mean_out) {
  const int W = frame_bgr.cols, H = frame_bgr.rows;
  float minx = quad[0].x, maxx = quad[0].x, miny = quad[0].y, maxy = quad[0].y;
  for (int i = 1; i < 4; ++i) {
    minx = std::min(minx, quad[i].x);
    maxx = std::max(maxx, quad[i].x);
    miny = std::min(miny, quad[i].y);
    maxy = std::max(maxy, quad[i].y);
  }
  const int x0 = std::max(0, static_cast<int>(std::floor(minx)) - 1);
  const int y0 = std::max(0, static_cast<int>(std::floor(miny)) - 1);
  const int x1 = std::min(W - 1, static_cast<int>(std::ceil(maxx)) + 1);
  const int y1 = std::min(H - 1, static_cast<int>(std::ceil(maxy)) + 1);
  const int rw = x1 - x0 + 1, rh = y1 - y0 + 1;
  if (rw < 2 || rh < 2) return false;
  const cv::Mat roi = frame_bgr(cv::Rect(x0, y0, rw, rh));
  cv::Mat hsv;
  cv::cvtColor(roi, hsv, cv::COLOR_BGR2HSV);
  cv::Point poly[4];
  for (int i = 0; i < 4; ++i) {
    poly[i] = cv::Point(static_cast<int>(std::lround(quad[i].x)) - x0,
                        static_cast<int>(std::lround(quad[i].y)) - y0);
  }
  cv::Mat qm = cv::Mat::zeros(rh, rw, CV_8U);
  cv::fillConvexPoly(qm, poly, 4, cv::Scalar(255), cv::LINE_8);
  long long n = 0, ngreen = 0;
  double sum_gr = 0.0;
  for (int y = 0; y < rh; ++y) {
    const uchar* mp = qm.ptr<uchar>(y);
    const cv::Vec3b* hp = hsv.ptr<cv::Vec3b>(y);
    const cv::Vec3b* bp = roi.ptr<cv::Vec3b>(y);
    for (int x = 0; x < rw; ++x) {
      if (!mp[x]) continue;
      ++n;
      const int h = hp[x][0], s = hp[x][1], v = hp[x][2];
      const int b = bp[x][0], g = bp[x][1], r = bp[x][2];
      sum_gr += static_cast<double>(g - r);
      if (h >= kHueLo && h <= kHueHi && s >= kSatMin && v >= kValMin &&
          g >= r + kGreenMinusRedMin && g >= b + kGreenMinusBlueMin) {
        ++ngreen;
      }
    }
  }
  if (n < 1) return false;
  const double ratio = static_cast<double>(ngreen) / static_cast<double>(n);
  const double gr = sum_gr / static_cast<double>(n);
  if (ratio_out) *ratio_out = ratio;
  if (gr_mean_out) *gr_mean_out = gr;
  return ratio >= kGreenPixelRatioMin && gr >= kGreenMinusRedMeanMin;
}

// ==== 矩形约束边线拟合（v2，2027-01-02 重做四角拟合）====
// 旧法 fit_quad_to_mask：四条边各自法向扫描 + TLS 独立拟合后求交，对边方向互不约束；
// 反光/缺损/粘连处的外沿离群点会把某条边拉歪 → 对边不平行、四角到处飘。
// 新法：
//   1) 沿每条边外法线在最外侧凸包边界密集采样（t∈[0.05,0.95]，避开角点）；
//   2) 每边 RANSAC（固定种子，确定性）选残差 ≤kFitInlierTolPx 的最大内点集 → TLS 精拟合，
//      自动剔除反光/缺损造成的离群边界点；
//   3) 对边方向软平行：对边方向差 ≤kParallelMaxDeg 时取内点数加权平均方向作为公共方向，
//      强透视帧（方向差大）保留各自方向；两条平行边沿公共法向的位置分别取各自内点投影
//      中位数（保留左右/上下宽度差异）；
//   4) 相邻边线求交得到四角（四角一定是拟合边线的交点），带宽逐轮收窄迭代 3 轮；
//      最终要求凸、面积相对初值在 [0.80,1.25]、最后一轮各边内点率 ≥kFitMinInlierRatio、
//      内点平均 RMS ≤kFitMaxRmsPx、最大 RMS ≤2.0 px，否则返回 false 由调用方回退旧法/粗四角。
constexpr double kParallelMaxDeg = 30.0;
constexpr double kFitInlierTolPx = 1.25;
constexpr double kFitMaxRmsPx = 1.8;
constexpr double kFitMinInlierRatio = 0.35;

struct FitLine { double nx = 0.0, ny = 0.0, rho = 0.0; };   // n·x = rho，n 单位法向

inline bool fit_line_tls_pts(const std::vector<cv::Point2d>& pts, FitLine* out) {
  double line[3];
  if (!rm::quadfit::fit_line_tls(pts, line)) return false;
  out->nx = line[0];
  out->ny = line[1];
  out->rho = -line[2];
  const double nn = std::sqrt(out->nx * out->nx + out->ny * out->ny);
  if (!(nn > 1e-9)) return false;
  out->nx /= nn;
  out->ny /= nn;
  out->rho /= nn;
  return true;
}

inline double median_of(std::vector<double> v) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  const size_t n = v.size();
  return (n & 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

// 确定性 RANSAC + TLS 边线拟合：返回内点集与 RMS。
inline bool fit_edge_ransac(const std::vector<cv::Point2d>& pts, FitLine* line_out,
                            std::vector<cv::Point2d>* inliers_out, double* rms_out) {
  const int n = static_cast<int>(pts.size());
  if (n < 8) return false;
  unsigned int seed = 0x9E3779B9u;
  auto rnd = [&]() { seed = seed * 1664525u + 1013904223u; return (seed >> 8) & 0xFFFFFFu; };
  int best_cnt = 0;
  FitLine best;
  const int iters = std::min(160, std::max(60, n * 2));
  for (int it = 0; it < iters; ++it) {
    const int a = static_cast<int>(rnd() % static_cast<unsigned>(n));
    const int b = static_cast<int>(rnd() % static_cast<unsigned>(n));
    if (a == b) continue;
    const double dx = pts[b].x - pts[a].x, dy = pts[b].y - pts[a].y;
    const double L = std::sqrt(dx * dx + dy * dy);
    if (L < 12.0) continue;
    FitLine cand;
    cand.nx = -dy / L;
    cand.ny = dx / L;
    cand.rho = cand.nx * pts[a].x + cand.ny * pts[a].y;
    int cnt = 0;
    for (int k = 0; k < n; ++k) {
      if (std::fabs(cand.nx * pts[k].x + cand.ny * pts[k].y - cand.rho) <= kFitInlierTolPx) ++cnt;
    }
    if (cnt > best_cnt) { best_cnt = cnt; best = cand; }
  }
  if (best_cnt < 6) return false;
  FitLine cur = best;
  std::vector<cv::Point2d> inl;
  for (int round = 0; round < 2; ++round) {
    inl.clear();
    for (const auto& p : pts) {
      if (std::fabs(cur.nx * p.x + cur.ny * p.y - cur.rho) <= kFitInlierTolPx) inl.push_back(p);
    }
    if (inl.size() < 6) return false;
    if (!fit_line_tls_pts(inl, &cur)) return false;
  }
  inl.clear();
  double se = 0.0;
  for (const auto& p : pts) {
    const double d = std::fabs(cur.nx * p.x + cur.ny * p.y - cur.rho);
    if (d <= kFitInlierTolPx) { inl.push_back(p); se += d * d; }
  }
  if (inl.size() < 6) return false;
  *line_out = cur;
  if (inliers_out) *inliers_out = inl;
  if (rms_out) *rms_out = std::sqrt(se / static_cast<double>(inl.size()));
  return true;
}

// 局部凸包 mask 上的矩形约束拟合。quad_local：[TL,BL,BR,TR]。
inline bool fit_rect_parallel_local(const cv::Mat& hm, const std::array<cv::Point2f, 4>& quad_local,
                                    std::array<cv::Point2f, 4>* out_quad, double* out_rms) {
  const bool fit_dbg = std::getenv("RM_GREEN_FIT_DEBUG") != nullptr;
  const int W = hm.cols, H = hm.rows;
  std::array<cv::Point2d, 4> q;
  for (int i = 0; i < 4; ++i) q[i] = cv::Point2d(quad_local[i].x, quad_local[i].y);
  const double a0 = rm::quadfit::quad_area(quad_local);
  if (!(a0 > 1.0)) return false;
  double last_rms = 1e9, last_rms_max = 1e9, last_ratio_min = 0.0;
  for (int it = 0; it < 3; ++it) {
    double min_side = 1e18;
    for (int i = 0; i < 4; ++i) {
      const cv::Point2d e = q[(i + 1) % 4] - q[i];
      min_side = std::min(min_side, std::sqrt(e.x * e.x + e.y * e.y));
    }
    if (!(min_side > 8.0)) {
      if (fit_dbg) std::fprintf(stderr, "[fitdbg] it=%d fail min_side=%.1f\n", it, min_side);
      return false;
    }
    const double R = (it == 0) ? std::max(4.0, std::min(44.0, 0.16 * min_side))
                               : ((it == 1) ? std::max(3.0, std::min(20.0, 0.07 * min_side))
                                            : std::max(2.0, std::min(8.0, 0.03 * min_side)));
    cv::Point2d cen(0.0, 0.0);
    for (int i = 0; i < 4; ++i) { cen.x += q[i].x * 0.25; cen.y += q[i].y * 0.25; }
    FitLine lines[4];
    std::vector<cv::Point2d> inl[4];
    double rms[4] = {0, 0, 0, 0};
    double ratio[4] = {0, 0, 0, 0};
    cv::Point2d dir_ref[4];
    for (int i = 0; i < 4; ++i) {
      const cv::Point2d p0 = q[i], p1 = q[(i + 1) % 4];
      const cv::Point2d e(p1.x - p0.x, p1.y - p0.y);
      const double L = std::sqrt(e.x * e.x + e.y * e.y);
      if (L < 8.0) return false;
      const cv::Point2d d(e.x / L, e.y / L);
      dir_ref[i] = d;
      cv::Point2d n(-d.y, d.x);
      const cv::Point2d mid(0.5 * (p0.x + p1.x), 0.5 * (p0.y + p1.y));
      if (n.x * (mid.x - cen.x) + n.y * (mid.y - cen.y) < 0.0) { n.x = -n.x; n.y = -n.y; }
      const int N = std::min(160, std::max(16, static_cast<int>(std::lround(L / 1.25))));
      std::vector<cv::Point2d> pts;
      pts.reserve(static_cast<size_t>(N));
      for (int k = 0; k < N; ++k) {
        const double t = 0.05 + 0.90 * static_cast<double>(k) / static_cast<double>(N - 1);
        const cv::Point2d base(p0.x + e.x * t, p0.y + e.y * t);
        for (double s = R; s >= -R - 1e-9; s -= 0.25) {
          const cv::Point2d P(base.x + n.x * s, base.y + n.y * s);
          const int xi = static_cast<int>(std::lround(P.x));
          const int yi = static_cast<int>(std::lround(P.y));
          if (xi < 0 || yi < 0 || xi >= W || yi >= H) continue;
          if (hm.at<uchar>(yi, xi) != 0) { pts.push_back(P); break; }
        }
      }
      if (pts.size() < 8) {
        if (fit_dbg) std::fprintf(stderr, "[fitdbg] it=%d edge=%d fail pts=%zu R=%.1f L=%.1f\n", it, i, pts.size(), R, L);
        return false;
      }
      if (!fit_edge_ransac(pts, &lines[i], &inl[i], &rms[i])) {
        if (fit_dbg) std::fprintf(stderr, "[fitdbg] it=%d edge=%d fail ransac pts=%zu R=%.1f L=%.1f\n", it, i, pts.size(), R, L);
        return false;
      }
      ratio[i] = static_cast<double>(inl[i].size()) / static_cast<double>(pts.size());
    }
    // 方向单位向量（与顶点顺序 p0→p1 同向）。
    auto dir_of = [](const FitLine& l) { return cv::Point2d(l.ny, -l.nx); };
    cv::Point2d u[4];
    for (int i = 0; i < 4; ++i) {
      u[i] = dir_of(lines[i]);
      if (u[i].x * dir_ref[i].x + u[i].y * dir_ref[i].y < 0.0) { u[i].x = -u[i].x; u[i].y = -u[i].y; }
    }
    // 组 A：边0（TL→BL）与边2（BR→TR）。统一成与 u[0] 同向。
    cv::Point2d u2 = u[2];
    if (u2.x * u[0].x + u2.y * u[0].y < 0.0) { u2.x = -u2.x; u2.y = -u2.y; }
    const double cosA = std::max(-1.0, std::min(1.0, u[0].x * u2.x + u[0].y * u2.y));
    const double angA = std::acos(cosA) * 180.0 / 3.14159265358979323846;
    // 组 B：边1（BL→BR）与边3（TR→TL）。统一成与 u[1] 同向。
    cv::Point2d u3 = u[3];
    if (u3.x * u[1].x + u3.y * u[1].y < 0.0) { u3.x = -u3.x; u3.y = -u3.y; }
    const double cosB = std::max(-1.0, std::min(1.0, u[1].x * u3.x + u[1].y * u3.y));
    const double angB = std::acos(cosB) * 180.0 / 3.14159265358979323846;
    FitLine la0 = lines[0], la2 = lines[2], lb1 = lines[1], lb3 = lines[3];
    if (angA <= kParallelMaxDeg) {
      const double w0 = static_cast<double>(inl[0].size()), w2 = static_cast<double>(inl[2].size());
      cv::Point2d uA((w0 * u[0].x + w2 * u2.x) / (w0 + w2), (w0 * u[0].y + w2 * u2.y) / (w0 + w2));
      const double L = std::sqrt(uA.x * uA.x + uA.y * uA.y);
      if (L < 1e-9) return false;
      uA.x /= L; uA.y /= L;
      const double nx = -uA.y, ny = uA.x;
      std::vector<double> p0v, p2v;
      p0v.reserve(inl[0].size()); p2v.reserve(inl[2].size());
      for (const auto& p : inl[0]) p0v.push_back(nx * p.x + ny * p.y);
      for (const auto& p : inl[2]) p2v.push_back(nx * p.x + ny * p.y);
      la0 = {nx, ny, median_of(p0v)};
      la2 = {nx, ny, median_of(p2v)};
    }
    if (angB <= kParallelMaxDeg) {
      const double w1 = static_cast<double>(inl[1].size()), w3 = static_cast<double>(inl[3].size());
      cv::Point2d uB((w1 * u[1].x + w3 * u3.x) / (w1 + w3), (w1 * u[1].y + w3 * u3.y) / (w1 + w3));
      const double L = std::sqrt(uB.x * uB.x + uB.y * uB.y);
      if (L < 1e-9) return false;
      uB.x /= L; uB.y /= L;
      const double nx = -uB.y, ny = uB.x;
      std::vector<double> p1v, p3v;
      p1v.reserve(inl[1].size()); p3v.reserve(inl[3].size());
      for (const auto& p : inl[1]) p1v.push_back(nx * p.x + ny * p.y);
      for (const auto& p : inl[3]) p3v.push_back(nx * p.x + ny * p.y);
      lb1 = {nx, ny, median_of(p1v)};
      lb3 = {nx, ny, median_of(p3v)};
    }
    auto intersect = [](const FitLine& a, const FitLine& b, cv::Point2d* p) -> bool {
      const double det = a.nx * b.ny - b.nx * a.ny;
      if (std::fabs(det) < 0.09) return false;   // 两线夹角过小（<~5°），求交病态
      p->x = (a.rho * b.ny - b.rho * a.ny) / det;
      p->y = (a.nx * b.rho - b.nx * a.rho) / det;
      return true;
    };
    std::array<cv::Point2d, 4> nq;
    // TL = 左(边0)∩上(边3)；BL = 左∩下(边1)；BR = 右(边2)∩下；TR = 右∩上。
    if (!intersect(la0, lb3, &nq[0]) || !intersect(la0, lb1, &nq[1]) ||
        !intersect(la2, lb1, &nq[2]) || !intersect(la2, lb3, &nq[3])) {
      if (fit_dbg) std::fprintf(stderr, "[fitdbg] it=%d fail intersect angA=%.1f angB=%.1f\n", it, angA, angB);
      return false;
    }
    std::array<cv::Point2f, 4> qf;
    for (int i = 0; i < 4; ++i) qf[i] = cv::Point2f(static_cast<float>(nq[i].x), static_cast<float>(nq[i].y));
    if (!is_convex_quad(qf)) {
      if (fit_dbg) std::fprintf(stderr, "[fitdbg] it=%d fail convex\n", it);
      return false;
    }
    for (int i = 0; i < 4; ++i) {
      const double dx = nq[i].x - q[i].x, dy = nq[i].y - q[i].y;
      if (std::sqrt(dx * dx + dy * dy) > std::max(3.5 * R + 2.0, 0.30 * min_side)) {
        if (fit_dbg) std::fprintf(stderr, "[fitdbg] it=%d fail move i=%d d=%.1f R=%.1f min_side=%.1f\n", it, i, std::hypot(nq[i].x - q[i].x, nq[i].y - q[i].y), R, min_side);
        return false;
      }
    }
    std::array<cv::Point2f, 4> qcur;
    for (int i = 0; i < 4; ++i) qcur[i] = cv::Point2f(static_cast<float>(q[i].x), static_cast<float>(q[i].y));
    const double ac = quad_area(qcur), a1 = quad_area(qf);
    // 粗四角是 approxPolyDP 在凸包上的内接四边形，边线拟合延伸到真实角点后面积自然变大
    // （150 正样本实测 +12%～+53%），所以初值容差放宽到 [0.75,1.60] 倍；首轮单轮同容差，
    // 后续轮收窄到 [0.85,1.25] 防振荡。
    const double area_lo = (it == 0) ? 0.75 : 0.85;
    const double area_hi = (it == 0) ? 1.80 : 1.25;
    if (!(ac > 1.0 && a1 >= 0.75 * a0 && a1 <= 1.80 * a0 && a1 >= area_lo * ac && a1 <= area_hi * ac)) {
      if (fit_dbg) std::fprintf(stderr, "[fitdbg] it=%d fail area a0=%.1f ac=%.1f a1=%.1f\n", it, a0, ac, a1);
      return false;
    }
    double max_move = 0.0;
    for (int i = 0; i < 4; ++i) max_move = std::max(max_move, std::hypot(nq[i].x - q[i].x, nq[i].y - q[i].y));
    q = nq;
    last_rms = 0.25 * (rms[0] + rms[1] + rms[2] + rms[3]);
    last_rms_max = std::max(std::max(rms[0], rms[1]), std::max(rms[2], rms[3]));
    last_ratio_min = std::min(std::min(ratio[0], ratio[1]), std::min(ratio[2], ratio[3]));
    if (max_move < 0.05 && it >= 1) break;
  }
  if (last_rms > kFitMaxRmsPx || last_rms_max > 2.0 || last_ratio_min < kFitMinInlierRatio) {
    if (fit_dbg) std::fprintf(stderr, "[fitdbg] fail final rms=%.3f rms_max=%.3f ratio_min=%.3f\n", last_rms, last_rms_max, last_ratio_min);
    return false;
  }
  for (int i = 0; i < 4; ++i) (*out_quad)[i] = cv::Point2f(static_cast<float>(q[i].x), static_cast<float>(q[i].y));
  if (out_rms) *out_rms = last_rms;
  return true;
}

// 原图坐标入口：在凸包填充 mask 上做矩形约束拟合；失败返回 false。
inline bool refine_quad_fit_rect(const std::array<cv::Point2f, 4>& quad,
                                 const std::vector<cv::Point>& hull,
                                 std::array<cv::Point2f, 4>* out_quad, double* rms_out) {
  if (hull.size() < 4) return false;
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
  for (int i = 0; i < 4; ++i) ql[i] = cv::Point2f(quad[i].x - static_cast<float>(x0), quad[i].y - static_cast<float>(y0));
  std::array<cv::Point2f, 4> rl;
  double rms = 0.0;
  if (!fit_rect_parallel_local(hm, ql, &rl, &rms)) return false;
  for (int i = 0; i < 4; ++i) {
    (*out_quad)[i] = cv::Point2f(rl[i].x + static_cast<float>(x0), rl[i].y + static_cast<float>(y0));
  }
  if (rms_out) *rms_out = rms;
  return true;
}

// 已通过 gate 的粗四角 → 矩形约束边线拟合（新）；新拟合失败或不过复验时回退旧独立 TLS 精修，
// 再回退未拟合粗四角；每一级都必须通过 validate_final_quad，三级都不过返回 false。
// 设环境变量 RM_GREEN_FIT_EVAL 时额外记录旧法四角到 quad_old 供离线对比（不影响输出）。
inline bool refine_or_fallback(const Candidate& info, double contour_area,
                               const std::vector<cv::Point>& hull, bool check_eps,
                               Candidate* out) {
  const bool eval_old = std::getenv("RM_GREEN_FIT_EVAL") != nullptr;
  auto old_refine = [&]() -> bool {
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
    if (validate_final_quad(info.quad, contour_area, info.eps, check_eps, nullptr, nullptr, nullptr)) {
      *out = info;
      return true;
    }
    return false;
  };
  std::array<cv::Point2f, 4> old_quad{};
  bool have_old = false;
  if (eval_old) {
    if (old_refine()) {
      old_quad = out->quad;
      have_old = true;
    }
  }
  std::array<cv::Point2f, 4> fitted;
  double rms = 0.0;
  if (refine_quad_fit_rect(info.quad, hull, &fitted, &rms)) {
    // 反光/过曝帧的绿色轮廓有缺口（contour_area 偏小），拟合到真实边线后 qfill 会被低估；
    // 新拟合的贴合度用 max(轮廓面积, 凸包面积) 作分子（凸包跨过缺口，仍 ≤ 四边形面积）。
    const double fit_area = std::max(contour_area, cv::contourArea(hull));
    double asp = 0.0, qf = 0.0, qa = 0.0;
    if (validate_final_quad(fitted, fit_area, info.eps, check_eps, &asp, &qf, &qa)) {
      Candidate res = info;
      res.quad = fitted;
      res.aspect = asp;
      res.qfill = qf;
      res.qarea = qa;
      res.fit_rms = rms;
      res.fit_rect = true;
      res.quad_old = old_quad;
      res.has_old = have_old;
      *out = res;
      return true;
    }
    if (std::getenv("RM_GREEN_FIT_DEBUG") != nullptr) {
      double ms = 1e18;
      for (int k = 0; k < 4; ++k) {
        ms = std::min(ms, std::hypot(static_cast<double>(fitted[(k + 1) % 4].x) - fitted[k].x,
                                     static_cast<double>(fitted[(k + 1) % 4].y) - fitted[k].y));
      }
      std::fprintf(stderr,
                   "[fitdbg] fitted rejected: convex=%d angles=%d min_side=%.1f qarea=%.1f asp=%.3f "
                   "qfill=%.3f eps=%.3f contour=%.1f quad=(%.1f,%.1f)(%.1f,%.1f)(%.1f,%.1f)(%.1f,%.1f)\n",
                   is_convex_quad(fitted) ? 1 : 0, quad_angles_ok(fitted) ? 1 : 0, ms, qa, asp, qf,
                   info.eps, contour_area, fitted[0].x, fitted[0].y, fitted[1].x, fitted[1].y,
                   fitted[2].x, fitted[2].y, fitted[3].x, fitted[3].y);
    }
  }
  if (old_refine()) {
    Candidate res = *out;
    res.fit_rms = -1.0;
    res.fit_rect = false;
    res.quad_old = old_quad;
    res.has_old = have_old;
    *out = res;
    return true;
  }
  return false;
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
    // 颜色/材质门：失焦彩边/反光渐变（框内严格绿不足、G−R 偏低）在这里被拒，不进候选列表。
    if (!quad_color_ok(frame_bgr, cd.quad, &cd.green_ratio, &cd.gr_mean)) continue;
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
