// armor_filter.hpp —— 按**真实装甲板尺寸**筛掉误检
//
// 为什么要有这个：
//   目标转起来以后，运动模糊 + 灯条本身很细，YOLO 偶尔会在灯条边上给出
//   一组乱七八糟的关键点。这些误检的特征很稳定：
//     · 两条灯条是**等长**的物理段 → 它们的投影长度必须接近（实测训练集：
//       |L左-L右|/max 的 P50=0.059、P95=0.233、P99=0.343）
//     · 两条灯条是**平行**的 → 夹角实测 P50=2.2°、P95=11.5°、P99=20.2°
//     · 四点必须构成**凸**四边形（模型把角点顺序搞错时就会自交）
//   这些量都与距离无关，可以直接当判据，而且**容差是从训练集标签实测出来的**，
//   不是拍脑袋写的。
//
// 为什么单独放在头文件里、不引 OpenCV：
//   这样 PC 上用 MSYS2 的 g++ 就能编能跑（armor_filter_test.cpp），
//   板子上再和 aimer.cpp 一起编。同一份逻辑，两处验证。
//
// 关键点顺序（全项目统一）：左上 → 左下 → 右下 → 右上，
// 即 p0/p1 是左边那条灯条的两端，p2/p3 是右边那条的两端。
#pragma once

#include <cmath>
#include <cstddef>

namespace rm {

struct ArmorFilterConfig {
  bool enabled = true;

  // ① 两条灯条的投影长度之差：|L左-L右| / max(L左,L右)
  //    训练集 P99=0.343 → 给 0.40，留一点余量
  float strip_len_diff_tol = 0.40f;

  // ② 两条灯条的夹角（度）。训练集 P99=20.2° → 给 30°
  float strip_parallel_tol_deg = 30.0f;

  // ③ 板横向长度 / 灯条长度 的允许区间。
  //    正对时 = 132/54 = 2.44；板被俯视时灯条被压缩，比值变大（实测最大 9.15）；
  //    侧对时趋近 0（yaw=88° 时理论值 0.086）。训练集 P0.1=0.19、P99.9=7.24，
  //    这里放宽到 [0.05, 12]，只拦真正离谱的。
  //    ⚠ 注意这里的"板横向长度"是**投影后**两条灯条中点间距，不是物理尺寸。
  float ratio_min = 0.05f;
  float ratio_max = 12.0f;

  // ④ 灯条在图上至少这么长（像素），否则太小，检测出来也没用。
  //    训练集 P1=6.6 px
  float min_strip_px = 4.0f;

  // ⑤ 深度范围（米）
  float min_depth_m = 0.30f;
  float max_depth_m = 12.0f;

  // ⑥ 板法线必须朝向相机。
  //    我们只看得见**发光面**，所以正面朝向相机是硬约束。
  //    平面 PnP 有 180° 二义性，原来代码用 acos(|dot|) 把两个面都收下，
  //    于是解翻面的观测也进了 EKF（φ 会跳 180°、ω 跟着炸）。
  bool require_front_facing = true;

  // ⑦ IPPE 两支的深度差超过这个倍数 → 关键点退化，四点几乎共线/共点
  float branch_depth_ratio = 3.0f;

  // ⑧ 重投影误差上限（像素）
  float max_reproj_px = 8.0f;
};

struct ArmorQuadMetrics {
  float hl = 0.f;            // 左灯条像素长度
  float hr = 0.f;            // 右灯条像素长度
  float sep = 0.f;           // 两条灯条中点间距（板横向）
  float ratio = 0.f;         // sep / 平均灯条长
  float len_diff = 0.f;      // |hl-hr| / max(hl,hr)
  float parallel_deg = 0.f;  // 两条灯条的夹角（度）
  bool convex = false;       // 四点构成凸四边形（不自交）
  float area = 0.f;          // 有符号面积（像素²）
};

inline float cross2(float ax, float ay, float bx, float by) {
  return ax * by - ay * bx;
}

// p = 8 个 float：p[0]=x0,p[1]=y0, p[2]=x1,p[3]=y1, p[4]=x2,p[5]=y2, p[6]=x3,p[7]=y3
// 顺序：左上 → 左下 → 右下 → 右上
inline bool armor_quad_metrics(const float* p, ArmorQuadMetrics* m) {
  if (!p || !m) return false;
  const float x0 = p[0], y0 = p[1];
  const float x1 = p[2], y1 = p[3];
  const float x2 = p[4], y2 = p[5];
  const float x3 = p[6], y3 = p[7];

  const float v1x = x1 - x0, v1y = y1 - y0;      // 左灯条：上→下
  const float v2x = x2 - x3, v2y = y2 - y3;      // 右灯条：上→下
  m->hl = std::sqrt(v1x * v1x + v1y * v1y);
  m->hr = std::sqrt(v2x * v2x + v2y * v2y);
  const float hmax = m->hl > m->hr ? m->hl : m->hr;
  const float havg = 0.5f * (m->hl + m->hr);
  m->len_diff = (hmax > 1e-6f) ? std::fabs(m->hl - m->hr) / hmax : 1.f;

  // 两条灯条中点的距离 = 板的横向长度（投影后）
  const float clx = 0.5f * (x0 + x1), cly = 0.5f * (y0 + y1);
  const float crx = 0.5f * (x3 + x2), cry = 0.5f * (y3 + y2);
  const float dx = crx - clx, dy = cry - cly;
  m->sep = std::sqrt(dx * dx + dy * dy);
  m->ratio = (havg > 1e-6f) ? m->sep / havg : 0.f;

  // 夹角：两条灯条方向（都取上→下）之间的夹角
  const float n1 = m->hl, n2 = m->hr;
  if (n1 > 1e-6f && n2 > 1e-6f) {
    float c = (v1x * v2x + v1y * v2y) / (n1 * n2);
    if (c > 1.f) c = 1.f;
    if (c < -1.f) c = -1.f;
    m->parallel_deg = std::acos(c) * 57.29578f;
  } else {
    m->parallel_deg = 180.f;
  }

  // 凸性：四条边的叉积必须同号（异号 = 自交 = 角点顺序错了）
  const float c0 = cross2(v1x, v1y, x2 - x1, y2 - y1);
  const float c1 = cross2(x2 - x1, y2 - y1, x3 - x2, y3 - y2);
  const float c2 = cross2(x3 - x2, y3 - y2, x0 - x3, y0 - y3);
  const float c3 = cross2(x0 - x3, y0 - y3, v1x, v1y);
  const int s0 = c0 > 0 ? 1 : (c0 < 0 ? -1 : 0);
  const int s1 = c1 > 0 ? 1 : (c1 < 0 ? -1 : 0);
  const int s2 = c2 > 0 ? 1 : (c2 < 0 ? -1 : 0);
  const int s3 = c3 > 0 ? 1 : (c3 < 0 ? -1 : 0);
  m->convex = (s0 != 0 && s0 == s1 && s1 == s2 && s2 == s3);

  m->area = 0.5f * std::fabs(cross2(x1 - x0, y1 - y0, x3 - x0, y3 - y0));
  return true;
}

// ---- 检测级（PnP 之前）----
enum class ArmorReject {
  kOk = 0,
  kNotConvex,
  kTooSmall,
  kLenDiff,
  kNotParallel,
  kRatio,
};

inline const char* armor_reject_name(ArmorReject r) {
  switch (r) {
    case ArmorReject::kOk: return "ok";
    case ArmorReject::kNotConvex: return "四点不构成凸四边形（角点顺序错或自交）";
    case ArmorReject::kTooSmall: return "灯条太短（像素不足）";
    case ArmorReject::kLenDiff: return "两条灯条长度差太多";
    case ArmorReject::kNotParallel: return "两条灯条不平行";
    case ArmorReject::kRatio: return "灯条长宽比超出允许范围";
  }
  return "未知";
}

// 返回 true = 通过；false = 应当剔除
inline bool armor_filter_quad(const float* p, const ArmorFilterConfig& cfg,
                              const ArmorQuadMetrics& m, ArmorReject* why) {
  if (why) *why = ArmorReject::kOk;
  if (!cfg.enabled) return true;

  if (!m.convex) {
    if (why) *why = ArmorReject::kNotConvex;
    return false;
  }
  const float hmin = m.hl < m.hr ? m.hl : m.hr;
  if (hmin < cfg.min_strip_px) {
    if (why) *why = ArmorReject::kTooSmall;
    return false;
  }
  if (m.len_diff > cfg.strip_len_diff_tol) {
    if (why) *why = ArmorReject::kLenDiff;
    return false;
  }
  if (m.parallel_deg > cfg.strip_parallel_tol_deg) {
    if (why) *why = ArmorReject::kNotParallel;
    return false;
  }
  if (m.ratio < cfg.ratio_min || m.ratio > cfg.ratio_max) {
    if (why) *why = ArmorReject::kRatio;
    return false;
  }
  return true;
}

// ---- 位姿级（PnP 之后）----
struct ArmorPoseMetrics {
  float depth = 0.f;       // 到板心的距离（米）
  float face_dot = 0.f;    // 板法线 · (板→相机方向)；> 0 = 正面朝相机
  float reproj_px = 0.f;   // 重投影 RMS 误差
  float branch_ratio = 1.f;// IPPE 两支的深度比
};

enum class ArmorPoseReject {
  kOk = 0,
  kDepth,
  kBackFacing,
  kReproj,
  kBranch,
};

inline const char* armor_pose_reject_name(ArmorPoseReject r) {
  switch (r) {
    case ArmorPoseReject::kOk: return "ok";
    case ArmorPoseReject::kDepth: return "距离超出范围";
    case ArmorPoseReject::kBackFacing: return "解出了背面（法线背对相机）";
    case ArmorPoseReject::kReproj: return "重投影误差过大";
    case ArmorPoseReject::kBranch: return "关键点退化（PnP 两支深度差过大）";
  }
  return "未知";
}

inline bool armor_filter_pose(const ArmorPoseMetrics& pm, const ArmorFilterConfig& cfg,
                              ArmorPoseReject* why) {
  if (why) *why = ArmorPoseReject::kOk;
  if (!cfg.enabled) return true;
  if (pm.depth < cfg.min_depth_m || pm.depth > cfg.max_depth_m) {
    if (why) *why = ArmorPoseReject::kDepth;
    return false;
  }
  if (cfg.require_front_facing && pm.face_dot <= 0.f) {
    if (why) *why = ArmorPoseReject::kBackFacing;
    return false;
  }
  if (pm.reproj_px > cfg.max_reproj_px) {
    if (why) *why = ArmorPoseReject::kReproj;
    return false;
  }
  if (pm.branch_ratio > cfg.branch_depth_ratio) {
    if (why) *why = ArmorPoseReject::kBranch;
    return false;
  }
  return true;
}

}  // namespace rm
