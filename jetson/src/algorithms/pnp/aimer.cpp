// aimer.cpp —— PnP + 最近目标选择 + 一致性门
#include "aimer.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <opencv2/calib3d.hpp>
#include <sstream>

namespace rm {
namespace {

constexpr float kPi = 3.14159265358979f;
constexpr float kRad2Deg = 57.29578f;

// 装甲板编号 → 相对车体的角度偏移。步兵 4 块板：1/2/3/4 = 0°/90°/180°/270°。
// 编号 0（O 超出/看不到）没有确定偏移，返回 0 并让调用方决定要不要信。
inline float plate_offset_rad(int class_id) {
  if (class_id < 0 || class_id >= kNumClasses) return 0.f;
  const char c = kClassNames[class_id][1];
  if (c < '1' || c > '4') return 0.f;
  return (c - '1') * (kPi / 2.f);
}

inline float wrap_pi(float a) {
  while (a > kPi) a -= 2.f * kPi;
  while (a < -kPi) a += 2.f * kPi;
  return a;
}

std::string trim(const std::string& s) {
  size_t a = 0, b = s.size();
  while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
  while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
  return s.substr(a, b - a);
}

}  // namespace

AimerConfig load_aimer_config(const cfg::Config& c) {
  AimerConfig cfg;
  // 内参（intrinsics 段）
  cfg.fx = c.get_double("intrinsics.fx", cfg.fx);
  cfg.fy = c.get_double("intrinsics.fy", cfg.fy);
  cfg.cx = c.get_double("intrinsics.cx", cfg.cx);
  cfg.cy = c.get_double("intrinsics.cy", cfg.cy);
  cfg.k1 = c.get_double("intrinsics.k1", cfg.k1);
  cfg.k2 = c.get_double("intrinsics.k2", cfg.k2);
  cfg.p1 = c.get_double("intrinsics.p1", cfg.p1);
  cfg.p2 = c.get_double("intrinsics.p2", cfg.p2);
  cfg.k3 = c.get_double("intrinsics.k3", cfg.k3);
  // 物点（armor 段）
  cfg.armor_half_w = c.get_double("armor.half_w", cfg.armor_half_w);
  cfg.armor_half_h = c.get_double("armor.half_h", cfg.armor_half_h);
  // 误检过滤（target_filter 段）：通用几何检查 + 三目标各自规则
  TargetFilterConfig& tf = cfg.target_filter;
  tf.enabled = c.get_bool("target_filter.enabled", tf.enabled);
  tf.min_side_px = static_cast<float>(c.get_double("target_filter.min_side_px", tf.min_side_px));
  tf.min_area_px = static_cast<float>(c.get_double("target_filter.min_area_px", tf.min_area_px));
  tf.max_area_frac = static_cast<float>(c.get_double("target_filter.max_area_frac", tf.max_area_frac));
  auto read_rule = [&](const char* name, TargetFilterRule* r, bool read_strip) {
    const std::string p = std::string("target_filter.targets.") + name + ".";
    r->aspect_min = static_cast<float>(c.get_double(p + "aspect_min", r->aspect_min));
    r->aspect_max = static_cast<float>(c.get_double(p + "aspect_max", r->aspect_max));
    r->width_mm = static_cast<float>(c.get_double(p + "width_mm", r->width_mm));
    r->height_mm = static_cast<float>(c.get_double(p + "height_mm", r->height_mm));
    r->allow_swap_wh = c.get_bool(p + "allow_swap_wh", r->allow_swap_wh);
    if (read_strip) {
      r->strip_len_diff_tol =
          static_cast<float>(c.get_double(p + "strip_len_diff_tol", r->strip_len_diff_tol));
      r->strip_parallel_tol_deg =
          static_cast<float>(c.get_double(p + "strip_parallel_tol_deg", r->strip_parallel_tol_deg));
    }
    r->min_depth_m = static_cast<float>(c.get_double(p + "min_depth_m", r->min_depth_m));
    r->max_depth_m = static_cast<float>(c.get_double(p + "max_depth_m", r->max_depth_m));
    r->require_front_facing = c.get_bool(p + "require_front_facing", r->require_front_facing);
    r->branch_depth_ratio =
        static_cast<float>(c.get_double(p + "branch_depth_ratio", r->branch_depth_ratio));
    r->max_reproj_px = static_cast<float>(c.get_double(p + "max_reproj_px", r->max_reproj_px));
    // green_tape（绿色电工胶带）不启用 2027 LED 方屏通道，也不要求 YAML 里有 green_tape.led_square
    if (std::string(name) != "green_tape") {
      r->led_square = c.get_bool(p + "led_square", r->led_square);
    }
  };
  tf.armor.strip_checks = true;       // 只有 armor 跑灯条等长/平行特殊规则
  tf.green_tape.strip_checks = false;
  tf.dot_matrix.strip_checks = false;
  read_rule("armor", &tf.armor, true);
  read_rule("green_tape", &tf.green_tape, false);
  read_rule("dot_matrix", &tf.dot_matrix, false);
  // 选板（aimer 段）
  cfg.ours = parse_team_color(c.get_string("aimer.ours", "red"));
  cfg.switch_deg = static_cast<float>(c.get_double("aimer.switch_deg", cfg.switch_deg));
  cfg.confirm_frames = c.get_int("aimer.confirm_frames", cfg.confirm_frames);
  cfg.min_dwell_frames = c.get_int("aimer.min_dwell_frames", cfg.min_dwell_frames);
  cfg.extrapolate_frames = c.get_int("aimer.extrapolate_frames", cfg.extrapolate_frames);
  cfg.lead_ms = c.get_int("aimer.lead_ms", cfg.lead_ms);
  // EKF（ekf 段）
  cfg.pred.plate_radius = static_cast<float>(c.get_double("ekf.plate_radius", cfg.pred.plate_radius));
  cfg.pred.q_pos = static_cast<float>(c.get_double("ekf.q_pos", cfg.pred.q_pos));
  cfg.pred.q_vel = static_cast<float>(c.get_double("ekf.q_vel", cfg.pred.q_vel));
  cfg.pred.q_w = static_cast<float>(c.get_double("ekf.q_w", cfg.pred.q_w));
  cfg.pred.q_phi = static_cast<float>(c.get_double("ekf.q_phi", cfg.pred.q_phi));
  cfg.pred.r_pos = static_cast<float>(c.get_double("ekf.r_pos", cfg.pred.r_pos));
  cfg.pred.r_yaw = static_cast<float>(c.get_double("ekf.r_yaw", cfg.pred.r_yaw));
  cfg.pred.max_dt = static_cast<float>(c.get_double("ekf.max_dt", cfg.pred.max_dt));
  std::printf("[aimer] 参数：内参 fx=%.1f fy=%.1f cx=%.1f cy=%.1f，我方=%s，"
              "外推 %d 帧，EKF q_pos=%.4f\n",
              cfg.fx, cfg.fy, cfg.cx, cfg.cy, team_color_name(cfg.ours),
              cfg.extrapolate_frames, cfg.pred.q_pos);
  return cfg;
}

bool solve_armor_pnp(const Detection& det, const AimerConfig& cfg, MeasArmor* out) {
  // ---- 误检过滤（PnP 之前）：按当前检测目标选规则 ----
  // 通用检查（凸性/最短边/面积/面积占比/长宽比）三目标都跑；灯条等长/平行只有 armor 跑。
  // 长宽比 = (上下边均值)/(左右边均值)，定义和默认值见 armor_filter.hpp。
  const TargetFilterRule& rule = target_filter_rule_for(cfg.target_filter, cfg.target);
  const float image_area_px =
      (cfg.frame_width > 0 && cfg.frame_height > 0)
          ? static_cast<float>(static_cast<double>(cfg.frame_width) * cfg.frame_height)
          : 0.f;
  ArmorQuadMetrics qm;
  {
    float pts[8];
    for (int i = 0; i < 4; ++i) {
      pts[i * 2 + 0] = det.pts[i].x;
      pts[i * 2 + 1] = det.pts[i].y;
    }
    TargetQuadReject why = TargetQuadReject::kOk;
    if (!target_filter_quad(pts, rule, cfg.target_filter, &qm, &why, image_area_px)) {
      if (std::getenv("RM_AIMER_DEBUG")) {
        std::fprintf(stderr,
                     "[dbg] 剔除 target=%s %s conf=%.3f：%s（aspect=%.3f w=%.1fpx h=%.1fpx；"
                     "规则 aspect∈[%.3f,%.3f] strip=%d lenDiffTol=%.2f paralTol=%.1f°；"
                     "面积=%.0fpx² 最短边=%.1fpx 规则 minSide=%.1f minArea=%.0f maxAreaFrac=%.2f "
                     "imageArea=%.0f）\n",
                     cfg.target.c_str(),
                     kClassNames[det.class_id < 0 || det.class_id >= kNumClasses ? 0 : det.class_id],
                     det.conf, target_quad_reject_name(why), qm.aspect, qm.width, qm.height,
                     rule.aspect_min, rule.aspect_max, rule.strip_checks ? 1 : 0,
                     rule.strip_len_diff_tol, rule.strip_parallel_tol_deg, qm.area, qm.min_side,
                     cfg.target_filter.min_side_px, cfg.target_filter.min_area_px,
                     cfg.target_filter.max_area_frac, image_area_px);
      }
      return false;
    }
  }

  // PnP 物点：armor 沿用 armor.half_w/half_h；其它目标用各自 target_filter 里的物理宽高。
  // 点阵屏/绿色胶带板有横竖方向，allow_swap_wh 时按观测到的投影宽高比自动交换 width/height。
  double w = cfg.armor_half_w;
  double h = cfg.armor_half_h;
  if (cfg.target != "armor" && rule.width_mm > 0.0f && rule.height_mm > 0.0f) {
    w = static_cast<double>(rule.width_mm) / 2000.0;
    h = static_cast<double>(rule.height_mm) / 2000.0;
    if (rule.allow_swap_wh && ((qm.aspect > 1.0f) != (w > h))) {
      std::swap(w, h);
    }
  }

  // 物点顺序与模型输出一致：左上 → 左下 → 右下 → 右上
  const cv::Point3d obj[4] = {
      {-w, h, 0.0}, {-w, -h, 0.0}, {w, -h, 0.0}, {w, h, 0.0}};
  cv::Mat obj_pts(4, 1, CV_64FC3, const_cast<cv::Point3d*>(obj));
  std::vector<cv::Point2d> img_pts(4);
  for (int i = 0; i < 4; ++i) img_pts[i] = cv::Point2d(det.pts[i].x, det.pts[i].y);

  const cv::Mat K = (cv::Mat_<double>(3, 3) << cfg.fx, 0, cfg.cx,
                     0, cfg.fy, cfg.cy, 0, 0, 1);
  const cv::Mat D = (cv::Mat_<double>(1, 5) << cfg.k1, cfg.k2, cfg.p1, cfg.p2, cfg.k3);

  cv::Mat rvec, tvec;
  bool ok = false;
  double best_err = 1e18;
  double branch_ratio = 1.0;
  // 平移/旋转向量各两个候选：IPPE 给平面目标两解。两解的深度可能差好几倍，
  // 而且其中一解是**背面**（法线背对相机）——我们只看得见发光面，背面那解是错的。
  // 原来只按"重投影误差更小"选，两解误差几乎一样时就会选到背面，
  // 于是 φ 跳 180°、ω 跟着炸（代码里"一致性门"就是在补这个漏）。
  // 现在改成：**优先选正面朝相机的那一解**，同号时再比重投影误差。
  try {
    std::vector<cv::Mat> rvecs, tvecs;
    const int n = cv::solvePnPGeneric(obj_pts, img_pts, K, D, rvecs, tvecs, false,
                                      cv::SOLVEPNP_IPPE);
    // 先算每支的误差、正面与否、深度
    struct Cand {
      double err = 1e18;
      double depth = 0.0;
      double dot = -2.0;      // 板法线 · (板→相机)；> 0 = 正面
    };
    std::vector<Cand> cands;
    for (int i = 0; i < n; ++i) {
      std::vector<cv::Point2d> proj;
      cv::projectPoints(obj_pts, rvecs[i], tvecs[i], K, D, proj);
      double err = 0;
      for (int k = 0; k < 4; ++k) {
        const double dx = proj[k].x - img_pts[k].x, dy = proj[k].y - img_pts[k].y;
        err += dx * dx + dy * dy;
      }
      cv::Mat R;
      cv::Rodrigues(rvecs[i], R);
      const cv::Mat nrm = R * (cv::Mat_<double>(3, 1) << 0.0, 0.0, 1.0);
      const double tx = tvecs[i].at<double>(0), ty = tvecs[i].at<double>(1),
                   tz = tvecs[i].at<double>(2);
      const double dist = std::sqrt(tx * tx + ty * ty + tz * tz);
      if (dist < 1e-6) continue;
      const double vx = -tx / dist, vy = -ty / dist, vz = -tz / dist;
      double dot = nrm.at<double>(0) * vx + nrm.at<double>(1) * vy + nrm.at<double>(2) * vz;
      dot = std::max(-1.0, std::min(1.0, dot));
      Cand c;
      c.err = err;
      c.depth = dist;
      c.dot = dot;
      cands.push_back(c);
    }
    if (cands.empty()) {
      ok = false;
    } else {
      // 两支深度的比值（退化判据用）
      double dmin = cands[0].depth, dmax = cands[0].depth;
      for (const auto& c : cands) {
        if (c.depth < dmin) dmin = c.depth;
        if (c.depth > dmax) dmax = c.depth;
      }
      branch_ratio = (dmin > 1e-6) ? dmax / dmin : 1.0;
      // 选解：正面优先，其次误差小
      int best = 0;
      for (size_t i = 0; i < cands.size(); ++i) {
        const bool bf = cands[best].dot > 0.f;
        const bool cf = cands[i].dot > 0.f;
        if (cf && !bf) { best = static_cast<int>(i); continue; }
        if (cf == bf && cands[i].err < cands[best].err) best = static_cast<int>(i);
      }
      rvec = rvecs[best];
      tvec = tvecs[best];
      best_err = cands[best].err;
      ok = true;
    }
  } catch (const cv::Exception&) {
    ok = false;
  }
  if (!ok) {
    try {
      ok = cv::solvePnP(obj_pts, img_pts, K, D, rvec, tvec, false, cv::SOLVEPNP_ITERATIVE);
    } catch (const cv::Exception&) {
      ok = false;
    }
  }
  if (!ok || tvec.empty()) return false;

  // 重投影误差（两条路径都要算：ITERATIVE 兜底时 best_err 还没值）
  {
    std::vector<cv::Point2d> proj;
    cv::projectPoints(obj_pts, rvec, tvec, K, D, proj);
    double err = 0;
    for (int k = 0; k < 4; ++k) {
      const double dx = proj[k].x - img_pts[k].x, dy = proj[k].y - img_pts[k].y;
      err += dx * dx + dy * dy;
    }
    if (best_err > 1e17) best_err = err;
  }

  const cv::Mat R = [&] {
    cv::Mat r;
    cv::Rodrigues(rvec, r);
    return r;
  }();
  // 相机系：x右 y下 z前
  const cv::Mat n = R * (cv::Mat_<double>(3, 1) << 0.0, 0.0, 1.0);   // 板法线
  const double tx = tvec.at<double>(0), ty = tvec.at<double>(1), tz = tvec.at<double>(2);
  const double dist = std::sqrt(tx * tx + ty * ty + tz * tz);
  if (dist < 1e-3) return false;

  // 法线与视线的夹角（0 = 正对相机）。
  const double vx = -tx / dist, vy = -ty / dist, vz = -tz / dist;   // 板 → 相机
  double dot = n.at<double>(0) * vx + n.at<double>(1) * vy + n.at<double>(2) * vz;
  dot = std::max(-1.0, std::min(1.0, dot));

  // ---- 误检过滤（PnP 之后）：按当前目标规则检查深度/正面朝向/重投影/两支深度比 ----
  // armor/dot_matrix 要求正面朝向相机（只看得见发光面）；green_tape 胶带板不要求。
  {
    ArmorPoseMetrics pm;
    pm.depth = static_cast<float>(dist);
    pm.face_dot = static_cast<float>(dot);          // 带符号：>0 = 正面朝相机
    pm.reproj_px = static_cast<float>(std::sqrt(best_err / 4.0));
    pm.branch_ratio = static_cast<float>(branch_ratio);
    ArmorPoseReject why = ArmorPoseReject::kOk;
    if (!target_filter_pose(pm, rule, cfg.target_filter, &why)) {
      if (std::getenv("RM_AIMER_DEBUG")) {
        std::fprintf(stderr,
                     "[dbg] 剔除 target=%s %s conf=%.3f：%s（depth=%.2fm dot=%+.2f "
                     "reproj=%.1fpx branch=%.1f；规则 depth∈[%.2f,%.2f]m require_front=%d "
                     "maxReproj=%.1fpx maxBranch=%.2f）\n",
                     cfg.target.c_str(),
                     kClassNames[det.class_id < 0 || det.class_id >= kNumClasses ? 0 : det.class_id],
                     det.conf, armor_pose_reject_name(why), dist, dot, pm.reproj_px,
                     pm.branch_ratio, rule.min_depth_m, rule.max_depth_m,
                     rule.require_front_facing ? 1 : 0, rule.max_reproj_px,
                     rule.branch_depth_ratio);
      }
      return false;
    }
  }

  const double face = std::acos(std::fabs(dot));    // 正反面都算「正对」
  // ★ 方位角用**原始法线**，不做翻转到朝相机的处理：
  //   EKF 的 φ 是「板的绝对角」，翻转会让方位角整整偏 180°。
  //   平面 PnP 本身有二义性，翻转风险由 Aimer 里的一致性门兜住（见下）。
  const double nx = n.at<double>(0);
  const double nz = n.at<double>(2);

  out->pos[0] = static_cast<float>(tx);
  out->pos[1] = static_cast<float>(ty);
  out->pos[2] = static_cast<float>(tz);
  out->depth = static_cast<float>(dist);
  out->face_rad = static_cast<float>(face);
  out->class_id = det.class_id;
  out->conf = det.conf;
  out->hit = false;
  out->obs.pos[0] = out->pos[0];
  out->obs.pos[1] = out->pos[1];
  out->obs.pos[2] = out->pos[2];
  out->obs.yaw_rad = static_cast<float>(std::atan2(nx, nz));   // 法线方位角（供 EKF 的 φ）
  out->obs.yaw_valid = (face < 60.f * kPi / 180.f) ? 1.f : 0.f;  // 太斜就别信朝向
  out->obs.phi_offset = plate_offset_rad(det.class_id);          // 这块板相对车体的偏移
  out->obs.ts_ms = 0;
  return true;
}

Aimer::Aimer(const AimerConfig& cfg) : cfg_(cfg), ekf_(cfg.pred) {}

void Aimer::set_ours(TeamColor c) {
  if (cfg_.ours == c) return;
  cfg_.ours = c;
  std::printf("[aimer] 我方阵营切换为 %s → 只打 %s装甲板\n",
              team_color_name(c), c == TeamColor::kRed ? "蓝方" : "红方");
  // 旧锁定目标现在属于我方；清掉状态，不能继续外推或输出
  ekf_.reset();
  locked_class_ = -1;
  lost_ = 0;
}

void Aimer::set_target(const std::string& target) {
  if (!is_valid_target_name(target)) {
    std::fprintf(stderr,
                 "[aimer] 非法检测目标 \"%s\"，忽略（有效值：armor / green_tape / dot_matrix），"
                 "保持 %s\n",
                 target.c_str(), cfg_.target.c_str());
    return;
  }
  if (cfg_.target == target) return;
  const std::string old = cfg_.target;
  cfg_.target = target;
  // 目标变了，旧锁定和 EKF 状态属于上一种目标的观测，不能继续外推或输出
  ekf_.reset();
  locked_class_ = -1;
  lost_ = 0;
  const TargetFilterRule& r = target_filter_rule_for(cfg_.target_filter, cfg_.target);
  std::printf("[aimer] 检测目标 %s → %s：target_filter=%s aspect∈[%.3f, %.3f] "
              "灯条规则=%s depth∈[%.2f, %.2f]m 正面朝向=%s\n",
              old.c_str(), cfg_.target.c_str(),
              cfg_.target_filter.enabled ? "开" : "关", r.aspect_min, r.aspect_max,
              r.strip_checks ? "开" : "关", r.min_depth_m, r.max_depth_m,
              r.require_front_facing ? "要求" : "不要求");
}

void Aimer::set_frame_size(int w, int h) {
  if (w <= 0 || h <= 0) {
    cfg_.frame_width = 0;
    cfg_.frame_height = 0;
    return;
  }
  cfg_.frame_width = w;
  cfg_.frame_height = h;
}

bool Aimer::predict_armor_at(double t_ms, float out[3]) const {
  if (!ekf_.initialized() || locked_class_ < 0) return false;
  ekf_.predict_armor_ms(static_cast<float>(t_ms),
                        plate_offset_rad(locked_class_), out);
  return true;
}

// 统一入口：切到某个目标。所有改动 locked_class_ 的地方都走这里，保证日志一致。
void Aimer::lock_to(int class_id, float face_deg, float dist_m, const char* reason) {
  if (class_id == locked_class_) return;
  if (locked_class_ >= 0) {
    std::printf("[aimer] 切换目标 %s → %s（%s，正对 %.1f°，%.2f m）\n",
                kClassNames[locked_class_], kClassNames[class_id], reason, face_deg, dist_m);
  } else {
    std::printf("[aimer] 锁定 %s（%s，正对 %.1f°，%.2f m）\n",
                kClassNames[class_id], reason, face_deg, dist_m);
  }
  locked_class_ = class_id;
}

// 输入帧和标定尺寸不一致时按比例缩放内参（见 aimer.hpp 的说明）
void Aimer::scale_intrinsics(double s) {
  if (s <= 0.0 || s == 1.0) return;
  cfg_.fx *= s;
  cfg_.fy *= s;
  cfg_.cx *= s;
  cfg_.cy *= s;
  std::fprintf(stderr, "[aimer] 输入尺寸和标定尺寸不一致，内参按 %.4f 缩放："
                       "fx=%.1f fy=%.1f cx=%.1f cy=%.1f\n",
               s, cfg_.fx, cfg_.fy, cfg_.cx, cfg_.cy);
}

TargetDecision Aimer::step(const std::vector<Detection>& dets, uint64_t ts_ms) {
  TargetDecision out;
  out.omega_deg = ekf_.initialized() ? ekf_.phi_rate_deg_per_s() : 0.f;

  // ---- ① 转观测：armor / dot_matrix 只要敌方颜色；仅 green_tape 颜色无关，跳过颜色过滤 ----
  // armor：蓝 BS(6) / 红 RS(13)。dot_matrix：按 LED 颜色分类，蓝屏 BS(6) / 红屏 RS(13)。
  // 两者都按 class 颜色与所选阵营 is_enemy 过滤（我方红打蓝 BS，我方蓝打红 RS；错配色被滤掉）。
  // green_tape 不做颜色分类，固定输出 BS(6)、与红蓝无关，只有它跳过 is_enemy。
  const bool color_agnostic = (cfg_.target == "green_tape");
  std::vector<MeasArmor> ms;
  for (const auto& d : dets) {
    if (!color_agnostic && !d.is_enemy(cfg_.ours)) continue;
    MeasArmor m;
    if (!solve_armor_pnp(d, cfg_, &m)) continue;
    if (m.hit) continue;
    ms.push_back(m);
  }
  out.n_obs = static_cast<int>(ms.size());
  if (ms.empty()) {
    ++lost_;
    if (lost_ <= cfg_.extrapolate_frames && ekf_.initialized()) {
      // 外推：模型自己往前走，不做更新
      ekf_.predict(ts_ms);
      out.hold_frames = lost_;
      out.class_id = locked_class_;
      if (locked_class_ >= 0) std::snprintf(out.name, sizeof(out.name), "%s",
                                            kClassNames[locked_class_]);
      out.center[0] = ekf_.center_pos(0);
      out.center[1] = ekf_.center_pos(1);
      out.center[2] = ekf_.center_pos(2);
      // 外推时把当前板角继续转，取「我们锁的那块」的预测位
      ekf_.predict_armor_ms(static_cast<float>(cfg_.lead_ms),
                            plate_offset_rad(locked_class_), out.armor);
      out.distance = std::sqrt(out.armor[0] * out.armor[0] +
                               out.armor[1] * out.armor[1] +
                               out.armor[2] * out.armor[2]);
      out.valid = true;
    } else {
      if (lost_ == cfg_.extrapolate_frames + 1) {
        std::printf("[aimer] 目标丢失超过 %d 帧 → 判无效（云台回中）\n",
                    cfg_.extrapolate_frames);
      }
      ekf_.reset();
      locked_class_ = -1;
      out.valid = false;
    }
    return out;
  }

  // ---- ② 选观测：PnP 距离最近（离相机最近），每帧重新确定，无滞回 ----
  const MeasArmor* chosen = &ms[0];
  for (const auto& m : ms) {
    if (m.depth < chosen->depth) chosen = &m;
  }
  const bool changed = (chosen->class_id != locked_class_);
  if (changed) {
    // 换目标统一走 lock_to，类别/日志与 locked_class_ 保持同步
    lock_to(chosen->class_id, chosen->face_rad * kRad2Deg, chosen->depth, "最近目标");
  }
  out.switched = changed;

  // ---- ③ 一致性门 + 喂给 EKF ----
  // 平面 PnP 的法线有 180° 二义性：如果观测到的板角与 EKF 预测差太多，
  // 多半是这次解翻了面 —— 位置照用，朝向不用（否则 φ 会跳 180°、ω 跟着炸）。
  ArmorObs obs = chosen->obs;
  obs.ts_ms = ts_ms;
  if (ekf_.initialized()) {
    const float pred_phi = ekf_.phi() + obs.phi_offset;
    float dyaw = wrap_pi(obs.yaw_rad - pred_phi);
    // 平面 PnP 的法线有 180° 二义性：板越斜越容易解翻面。
    // 不能简单丢弃——丢掉朝向就等于丢掉 ω 的唯一观测源，滤波器会漂到发散
    // （实测未处理时 ω 从 120°/s 冲到 1.5e8°/s）。这里**把面折回来**再判定。
    if (std::fabs(dyaw) > kPi / 2.f) {
      obs.yaw_rad = wrap_pi(obs.yaw_rad + kPi);
      dyaw = wrap_pi(obs.yaw_rad - pred_phi);
    }
    const float dev = std::fabs(dyaw) * kRad2Deg;
    if (dev > 45.f) obs.yaw_valid = 0.f;
    if (std::getenv("RM_AIMER_DEBUG")) {
      std::fprintf(stderr,
          "[dbg] cls=%-3s face=%5.1f obs_yaw=%+7.1f pred=%+7.1f dev=%6.1f valid=%d "
          "theta=%+7.1f omega=%+8.1f\\n",
          kClassNames[chosen->class_id], chosen->face_rad * kRad2Deg,
          obs.yaw_rad * kRad2Deg, pred_phi * kRad2Deg, dev,
          (int)obs.yaw_valid, ekf_.phi() * kRad2Deg, ekf_.phi_rate_deg_per_s());
    }
  }
  ekf_.step(obs);
  lost_ = 0;
  // ω 物理上限：真实机器人转不到 500°/s。超了就是估计发散了，夹住并标记
  if (std::fabs(ekf_.phi_rate_deg_per_s()) > 500.f) {
    ekf_.clamp_omega(static_cast<float>(500.0 * kPi / 180.0));
  }

  // ---- ④ 打提前量 ----
  out.valid = true;
  out.class_id = chosen->class_id;
  std::snprintf(out.name, sizeof(out.name), "%s", kClassNames[chosen->class_id]);
  out.center[0] = ekf_.center_pos(0);
  out.center[1] = ekf_.center_pos(1);
  out.center[2] = ekf_.center_pos(2);
  ekf_.predict_armor_ms(static_cast<float>(cfg_.lead_ms),
                        plate_offset_rad(chosen->class_id), out.armor);
  out.omega_deg = ekf_.phi_rate_deg_per_s();
  out.distance = std::sqrt(out.armor[0] * out.armor[0] +
                           out.armor[1] * out.armor[1] +
                           out.armor[2] * out.armor[2]);
  return out;
}

}  // namespace rm
