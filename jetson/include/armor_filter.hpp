// armor_filter.hpp —— 误检过滤：旧的装甲板专用判据 + 三目标通用 target_filter
//
// 一、旧的装甲板专用判据（ArmorFilterConfig / armor_filter_quad / armor_filter_pose）
//   保留给现有调用与 armor_filter_test 使用，行为不变：
//   目标转起来以后，运动模糊 + 灯条本身很细，YOLO 偶尔会在灯条边上给出
//   一组乱七八糟的关键点。这些误检的特征很稳定：
//     · 两条灯条是**等长**的物理段 → 它们的投影长度必须接近（实测训练集：
//       |L左-L右|/max 的 P50=0.059、P95=0.233、P99=0.343）
//     · 两条灯条是**平行**的 → 夹角实测 P50=2.2°、P95=11.5°、P99=20.2°
//     · 四点必须构成**凸**四边形（模型把角点顺序搞错时就会自交）
//   这些量都与距离无关，可以直接当判据，而且**容差是从训练集标签实测出来的**，
//   不是拍脑袋写的。
//
// 二、三目标通用的 target_filter（TargetFilterConfig / TargetFilterRule /
//   target_filter_quad / target_filter_pose）：
//   装甲板（armor）、绿色电工胶带目标（green_tape）、点阵屏（dot_matrix）都过同一套通用几何检查
//   （凸性、最短边、面积、面积占整图比例、长宽比），灯条等长/平行只作为 armor
//   的额外规则（rule.strip_checks）。每个目标有自己的 aspect_min/aspect_max 和
//   位姿限制（深度范围、是否要求正面朝向、重投影、IPPE 两支深度比）。
//   长宽比用**投影后的四边**：宽 = 0.5*(|p0-p3| + |p1-p2|)（上下边均值），
//   高 = 0.5*(|p0-p1| + |p3-p2|)（左右边均值），aspect = 宽/高。板/屏在画面里
//   会随偏航、俯仰、横滚改变投影形状，所以这是各目标可调的允许范围，不是物理比例。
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
#include <string>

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
  float area = 0.f;          // 四边形面积（像素²，取绝对值）
  float width = 0.f;         // 通用长宽比的宽：上下边均值 0.5*(|p0-p3|+|p1-p2|)（像素）
  float height = 0.f;        // 通用长宽比的高：左右边均值 0.5*(|p0-p1|+|p3-p2|)（像素）
  float aspect = 0.f;        // width / height（通用长宽比，三个目标共用同一公式）
  float min_side = 0.f;      // 四条边中最短的一条（像素）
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
  // 通用四边：上边 p0→p3、下边 p1→p2、左边 p0→p1、右边 p3→p2
  auto edge_len = [](float ax, float ay, float bx, float by) {
    const float dx = bx - ax, dy = by - ay;
    return std::sqrt(dx * dx + dy * dy);
  };
  const float top = edge_len(x0, y0, x3, y3);
  const float bottom = edge_len(x1, y1, x2, y2);
  const float left = m->hl;
  const float right = m->hr;
  m->width = 0.5f * (top + bottom);
  m->height = 0.5f * (left + right);
  m->aspect = (m->height > 1e-6f) ? m->width / m->height : 0.f;
  m->min_side = top;
  if (bottom < m->min_side) m->min_side = bottom;
  if (left < m->min_side) m->min_side = left;
  if (right < m->min_side) m->min_side = right;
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

  // 四边形面积：按对角线 p0-p2 拆成两个三角形（凸四边形时就是真实面积）
  m->area = 0.5f * std::fabs(cross2(x1 - x0, y1 - y0, x2 - x0, y2 - y0) +
                             cross2(x2 - x0, y2 - y0, x3 - x0, y3 - y0));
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

// ===========================================================================
//  三目标误检过滤（armor / green_tape / dot_matrix）
// ===========================================================================
// 每个目标一条规则：长宽比范围、是否跑 armor 灯条特殊检查（等长/平行）及其容差、
// 位姿限制（深度、正面朝向、重投影、IPPE 两支深度比）。
struct TargetFilterRule {
  float aspect_min = 0.05f;             // 宽/高 下限
  float aspect_max = 12.0f;             // 宽/高 上限
  // PnP 物点物理尺寸（毫米）。armor / green_tape 用真实 132×54（green_tape 贴在旧装甲板上，
  // 按 132×54 处理）；dot_matrix 独立配置（默认 192×192 占位，YAML 里 160×160）。
  float width_mm = 132.0f;
  float height_mm = 54.0f;
  bool allow_swap_wh = false;           // 横竖屏/绿色胶带板：按观测宽高比自动交换 PnP 宽高
  bool strip_checks = false;            // true = 启用灯条特殊规则（仅 armor）
  float strip_len_diff_tol = 0.40f;     // 两灯条长度差/较长者上限（armor 专用）
  float strip_parallel_tol_deg = 30.0f; // 两灯条夹角上限，度（armor 专用）
  float min_depth_m = 0.30f;
  float max_depth_m = 12.0f;
  bool require_front_facing = true;
  float branch_depth_ratio = 3.0f;
  float max_reproj_px = 8.0f;
  // true = 启用 2027 新装甲板 / 暗底 LED 方形点阵屏的快速通道：
  //   OwlDetector 先用高亮蓝/红 LED 颜色找方形候选，再以候选为中心裁小 ROI 放大送 OWL
  //   （5m 远距目标整图缩到 512 只有 ~13px，OWL 直接看不清），提案交 LED 方框精修。
  //   旧式双灯条装甲板（armor）与旧全亮 LED 大屏（dot_matrix）的原有路径保持不变。
  bool led_square = false;
};

// 默认值和 config/rm_config.yaml 的 target_filter 段保持一致
struct TargetFilterConfig {
  bool enabled = true;
  float min_side_px = 4.0f;    // 四条边最短边下限（像素）
  float min_area_px = 80.0f;   // 四边形面积下限（像素²）
  float max_area_frac = 0.95f; // 四边形面积 / 整图面积 上限
  TargetFilterRule armor;
  TargetFilterRule green_tape;
  TargetFilterRule dot_matrix;

  TargetFilterConfig() {
    // 2027：除旧双灯条板（正对 ≈2.44）外还要容下新的方形 LED 点阵装甲板（≈1）；
    // 范围从 [0.05,12] 收窄到 [0.35,6]，仍覆盖旧板斜视与大倾角。
    armor.aspect_min = 0.35f;
    armor.aspect_max = 6.0f;
    armor.width_mm = 132.0f;
    armor.height_mm = 54.0f;
    armor.allow_swap_wh = false;
    armor.strip_checks = true;
    armor.strip_len_diff_tol = 0.40f;
    armor.strip_parallel_tol_deg = 30.0f;
    armor.require_front_facing = true;
    armor.led_square = true;

    // 绿色电工胶带目标（贴在旧装甲板上，132×54 mm；仅 --mode test，不做颜色分类 → 6=BS）。
    // 150 张实测（1440×1080）：投影四边形 aspect 0.551~1.626；IPPE 位姿 depth 0.201~2.528 m、
    // 两支深度比 1.000~1.049、重投影 RMS 0.14~97.2 px（近距大目标畸变+近方形投影导致，上限放到 120）；
    // allow_swap_wh=true 让 aspect<1 的帧走 54×132 分支（重投影最大 97.2 px，不 swap 为 165.9 px）。
    green_tape.aspect_min = 0.45f;    // 实测最小 0.551（留余量）；aspect 上限 2.60 覆盖 132/54=2.44
    green_tape.aspect_max = 2.60f;
    green_tape.width_mm = 132.0f;
    green_tape.height_mm = 54.0f;
    green_tape.allow_swap_wh = true;
    green_tape.strip_checks = false;
    green_tape.min_depth_m = 0.15f;   // 实测 0.201~2.528 m（内部面积门槛下最远可检出约 4.5 m）
    green_tape.max_depth_m = 6.0f;
    green_tape.require_front_facing = false;   // 胶带两面无发光面；photo_153 单帧实测 dot=-0.44
    green_tape.branch_depth_ratio = 3.0f;      // 实测最大 1.049
    green_tape.max_reproj_px = 120.0f;         // 实测最大 97.2 px（photo_153 单帧），p99 66.0 px

    // 2027 新点阵屏/装甲板是方形 LED 框（投影宽/高 0.72~1.32 实测），收紧到 [0.50,2.0]，
    // 旧横/竖屏（0.222~4.5 的原范围是给非方形屏留的）若需要可回调。
    dot_matrix.aspect_min = 0.50f;
    dot_matrix.aspect_max = 2.0f;
    dot_matrix.width_mm = 192.0f;     // 常见点阵模块占位尺寸；按实际屏幕改
    dot_matrix.height_mm = 192.0f;
    dot_matrix.allow_swap_wh = true;
    dot_matrix.strip_checks = false;
    dot_matrix.require_front_facing = true;
    // 5m@15mm 官方素材里目标只有 ~35px，按 160mm 物点 + 本机 fx=2403 解出的距离约
    // 9.5~14.3m（p50 12.0m），四角略收时到 16.0m；放宽到 18m（尺寸 160×160 不变）。
    dot_matrix.max_depth_m = 18.0f;
    dot_matrix.led_square = true;
  }
};

inline bool is_valid_target_name(const std::string& target) {
  return target == "armor" || target == "green_tape" || target == "dot_matrix";
}

// 未知目标回退到 armor 规则（Aimer::set_target 会先拒绝非法目标名）
inline const TargetFilterRule& target_filter_rule_for(const TargetFilterConfig& cfg,
                                                      const std::string& target) {
  if (target == "green_tape") return cfg.green_tape;
  if (target == "dot_matrix") return cfg.dot_matrix;
  return cfg.armor;
}

enum class TargetQuadReject {
  kOk = 0,
  kNotConvex,
  kEdgeTooShort,
  kAreaTooSmall,
  kAreaTooLarge,
  kAspect,
  kLenDiff,
  kNotParallel,
};

inline const char* target_quad_reject_name(TargetQuadReject r) {
  switch (r) {
    case TargetQuadReject::kOk: return "ok";
    case TargetQuadReject::kNotConvex: return "四点不构成凸四边形（角点顺序错或自交）";
    case TargetQuadReject::kEdgeTooShort: return "四边形最短边太短（像素不足）";
    case TargetQuadReject::kAreaTooSmall: return "四边形面积太小（像素²不足）";
    case TargetQuadReject::kAreaTooLarge: return "四边形面积占整图比例过大";
    case TargetQuadReject::kAspect: return "长宽比超出该目标允许范围";
    case TargetQuadReject::kLenDiff: return "两条灯条长度差太多（armor 灯条规则）";
    case TargetQuadReject::kNotParallel: return "两条灯条不平行（armor 灯条规则）";
  }
  return "未知";
}

// 检测级（PnP 之前）。返回 true = 通过。
// image_area_px：整图面积（frame_width*frame_height）；<=0 表示尺寸未知，跳过 max_area_frac 检查。
// metrics 可为 nullptr；metrics->aspect/width/height/area/min_side 每次都会填好，供日志使用。
inline bool target_filter_quad(const float* p, const TargetFilterRule& rule,
                               const TargetFilterConfig& cfg, ArmorQuadMetrics* metrics,
                               TargetQuadReject* why, float image_area_px = 0.f) {
  if (why) *why = TargetQuadReject::kOk;
  ArmorQuadMetrics local;
  ArmorQuadMetrics& m = metrics ? *metrics : local;
  if (!p || !armor_quad_metrics(p, &m)) {
    if (why) *why = TargetQuadReject::kNotConvex;
    return false;
  }
  if (!cfg.enabled) return true;
  if (!m.convex) {
    if (why) *why = TargetQuadReject::kNotConvex;
    return false;
  }
  if (m.min_side < cfg.min_side_px) {
    if (why) *why = TargetQuadReject::kEdgeTooShort;
    return false;
  }
  if (m.area < cfg.min_area_px) {
    if (why) *why = TargetQuadReject::kAreaTooSmall;
    return false;
  }
  if (image_area_px > 0.f && m.area > cfg.max_area_frac * image_area_px) {
    if (why) *why = TargetQuadReject::kAreaTooLarge;
    return false;
  }
  if (m.aspect < rule.aspect_min || m.aspect > rule.aspect_max) {
    if (why) *why = TargetQuadReject::kAspect;
    return false;
  }
  if (rule.strip_checks) {
    if (m.len_diff > rule.strip_len_diff_tol) {
      if (why) *why = TargetQuadReject::kLenDiff;
      return false;
    }
    if (m.parallel_deg > rule.strip_parallel_tol_deg) {
      if (why) *why = TargetQuadReject::kNotParallel;
      return false;
    }
  }
  return true;
}

// 位姿级（PnP 之后）。复用 ArmorPoseMetrics / ArmorPoseReject 的字段与理由文案。
inline bool target_filter_pose(const ArmorPoseMetrics& pm, const TargetFilterRule& rule,
                               const TargetFilterConfig& cfg, ArmorPoseReject* why) {
  if (why) *why = ArmorPoseReject::kOk;
  if (!cfg.enabled) return true;
  if (pm.depth < rule.min_depth_m || pm.depth > rule.max_depth_m) {
    if (why) *why = ArmorPoseReject::kDepth;
    return false;
  }
  if (rule.require_front_facing && pm.face_dot <= 0.f) {
    if (why) *why = ArmorPoseReject::kBackFacing;
    return false;
  }
  if (pm.reproj_px > rule.max_reproj_px) {
    if (why) *why = ArmorPoseReject::kReproj;
    return false;
  }
  if (pm.branch_ratio > rule.branch_depth_ratio) {
    if (why) *why = ArmorPoseReject::kBranch;
    return false;
  }
  return true;
}

}  // namespace rm
