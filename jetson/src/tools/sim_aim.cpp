// sim_aim.cpp —— 给 Blender 仿真台用的"目标状态估计"命令行。
//
// 为什么需要它：
//   仿真台原来画的绿环 `aim` 其实就是**检测出来的板心本身**（sim_solve.cpp 里
//   "ring" 直接输出的就是 target），根本没做提前量预测；红十字 `cur` 是当前炮口
//   方向的落点。于是 "MISS" 那个数字量的是"不提前量会差多少"，而不是
//   "框架的预测准不准"。要验框架，就得用**框架自己的 EKF**（predictor.cpp）。
//
// 用的是 jetson/src/algorithms/prediction/predictor.cpp 里那份 SpinningTargetEkf —— 同一份代码，
// 同一份参数（rm_config.yaml 的 ekf 段）。不改算法，只是把它包成能跑的 CLI。
//
// 用法：stdin 一行一个 JSON，stdout 一行一个 JSON
//   输入：{"ts_ms":12345,"yaw_off":0.0,
//          "obs":[{"pos":[x,y,z],"yaw_rad":0.5,"phi_offset":1.5708}]}
//   输出：{"ok":true,"initialized":true,"center":[..],"armor":[..],
//          "omega_deg":..,"yaw_rad":..,"n_obs":1}
//
//   lead_ms 从 rm_config.yaml 的 aimer.lead_ms 读；也可以在输入里覆盖。
//
// ⚠ obs 里必须给**板的绝对方位角**（相机系里的 atan2(nx,nz)）和
//   **该板相对车体的角度偏移** phi_offset（0/90/180/270 度）。
//   真实系统里板号（1~4）决定 phi_offset；仿真里四块板长得一样（同一个数字），
//   靠底盘姿态（odometry）把方位角折算成板偏移。
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "config.hpp"
#include "predictor.hpp"

namespace {

constexpr float kPi = 3.14159265358979f;

inline float wrap_pi(float a) {
  while (a > kPi) a -= 2.f * kPi;
  while (a < -kPi) a += 2.f * kPi;
  return a;
}

// 极简 JSON：找 "key" 后面第一个数字
bool json_num(const std::string& s, const char* key, size_t from, double* out,
              size_t* next = nullptr) {
  const std::string pat = std::string("\"") + key + "\"";
  size_t p = s.find(pat, from);
  if (p == std::string::npos) return false;
  p = s.find(':', p);
  if (p == std::string::npos) return false;
  const char* b = s.c_str() + p + 1;
  char* e = nullptr;
  const double v = std::strtod(b, &e);
  if (e == b) return false;
  *out = v;
  if (next) *next = static_cast<size_t>(e - s.c_str());
  return true;
}

// 取 "key":[a,b,c]
bool json_arr3(const std::string& s, const char* key, size_t from, double out[3],
               size_t* next = nullptr) {
  const std::string pat = std::string("\"") + key + "\"";
  size_t p = s.find(pat, from);
  if (p == std::string::npos) return false;
  p = s.find('[', p);
  if (p == std::string::npos) return false;
  const char* b = s.c_str() + p + 1;
  for (int i = 0; i < 3; ++i) {
    char* e = nullptr;
    out[i] = std::strtod(b, &e);
    if (e == b) return false;
    b = e;
    while (*b == ',' || *b == ' ') ++b;
  }
  if (next) *next = static_cast<size_t>(b - s.c_str());
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  std::string cfg_path = "config/rm_config.yaml";
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--config") == 0 && i + 1 < argc) cfg_path = argv[++i];
  }

  rm::PredictorConfig pcfg;
  float lead_ms = 30.f;
  {
    rm::cfg::Config conf;
    if (conf.load(cfg_path)) {
      pcfg.plate_radius = static_cast<float>(conf.get_double("ekf.plate_radius", pcfg.plate_radius));
      pcfg.q_pos = static_cast<float>(conf.get_double("ekf.q_pos", pcfg.q_pos));
      pcfg.q_vel = static_cast<float>(conf.get_double("ekf.q_vel", pcfg.q_vel));
      pcfg.q_w = static_cast<float>(conf.get_double("ekf.q_w", pcfg.q_w));
      pcfg.q_phi = static_cast<float>(conf.get_double("ekf.q_phi", pcfg.q_phi));
      pcfg.r_pos = static_cast<float>(conf.get_double("ekf.r_pos", pcfg.r_pos));
      pcfg.r_yaw = static_cast<float>(conf.get_double("ekf.r_yaw", pcfg.r_yaw));
      pcfg.max_dt = static_cast<float>(conf.get_double("ekf.max_dt", pcfg.max_dt));
      lead_ms = static_cast<float>(conf.get_int("aimer.lead_ms", static_cast<int>(lead_ms)));
    } else {
      std::fprintf(stderr, "[sim_aim] 没读到配置 %s，用默认参数\n", cfg_path.c_str());
    }
  }

  rm::SpinningTargetEkf ekf(pcfg);
  bool have_lock = false;
  float locked_phi_offset = 0.f;
  uint64_t last_ts = 0;

  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.empty()) continue;
    double ts_ms = 0;
    size_t pos = 0;
    if (!json_num(line, "ts_ms", 0, &ts_ms, &pos)) {
      std::printf("{\"ok\":false,\"err\":\"没有 ts_ms\"}\n");
      std::fflush(stdout);
      continue;
    }
    double lead = lead_ms;
    json_num(line, "lead_ms", pos, &lead);
    double predict_only = 0;
    json_num(line, "predict_only", pos, &predict_only);
    double predict_phi_offset = 0.0;
    const bool has_predict_phi = json_num(line, "predict_phi_offset", pos, &predict_phi_offset);

    // 观测：可以有多条（多块板），逐条喂
    std::vector<rm::ArmorObs> obs;
    size_t p = line.find("\"obs\"");
    if (p != std::string::npos) {
      size_t q = p;
      while (true) {
        double xyz[3] = {0, 0, 0}, yaw = 0, off = 0;
        size_t after = 0;
        if (!json_arr3(line, "pos", q, xyz, &after)) break;
        if (!json_num(line, "yaw_rad", after, &yaw, &after)) break;
        json_num(line, "phi_offset", after, &off, &after);
        rm::ArmorObs o;
        o.pos[0] = xyz[0]; o.pos[1] = xyz[1]; o.pos[2] = xyz[2];
        o.yaw_rad = static_cast<float>(yaw);
        o.yaw_valid = 1.f;
        o.phi_offset = static_cast<float>(off);
        o.ts_ms = static_cast<uint64_t>(ts_ms);
        obs.push_back(o);
        q = after;
        if (line.find('{', q) == std::string::npos) break;
      }
    }

    // 选观测：EKF 已初始化时按「预测板位 vs 观测板位」的残差选，并且残差过大
    // 直接当外点丢掉（例如把两块板的相邻灯条配成的一块超宽误检：它的 PnP 深度
    // 会比真实车心近 0.5 m，以前按 |x|/|z| 选会把它喂进 EKF，把 ω 和 z 拉崩）。
    // 未初始化时仍按离光轴最近选。
    const rm::ArmorObs* chosen = nullptr;
    if (ekf.initialized() && !obs.empty()) {
      const double dt_now = ts_ms - static_cast<double>(ekf.last_ts_ms());
      const float dt_f = dt_now > 0.0 ? static_cast<float>(dt_now) : 0.f;
      float best_resid = 1e9f;
      for (const auto& o : obs) {
        float pred[3] = {0.f, 0.f, 0.f};
        ekf.predict_armor_ms(dt_f, o.phi_offset, pred);
        const float dx = o.pos[0] - pred[0];
        const float dz = o.pos[2] - pred[2];
        const float r = std::sqrt(dx * dx + dz * dz);
        if (r < best_resid) {
          best_resid = r;
          chosen = &o;
        }
      }
      if (best_resid > 0.30f) chosen = nullptr;   // 全是外点：只外推，不更新
    } else {
      for (const auto& o : obs) {
        const float ax = std::fabs(o.pos[0]);
        const float az = std::fabs(o.pos[2]);
        if (!chosen || ax / (az + 1e-3f) < std::fabs(chosen->pos[0]) / (std::fabs(chosen->pos[2]) + 1e-3f)) {
          chosen = &o;
        }
      }
    }

    if (predict_only > 0.5) {
      // 只重新预测，不动滤波器状态（仿真要先解弹道拿到飞行时间再按它预测）
    } else if (!chosen) {
      // 这一帧没有观测：丢目标，外推（和 Aimer 一样，最多 extrapolate_frames 帧）
      if (ekf.initialized() && have_lock) {
        ekf.predict(static_cast<uint64_t>(ts_ms));
      }
    } else {
      rm::ArmorObs obs2 = *chosen;
      if (!ekf.initialized()) {
        ekf.init(obs2);
        have_lock = true;
        locked_phi_offset = obs2.phi_offset;
      } else {
        const uint64_t dt_ms = (ts_ms > static_cast<double>(last_ts))
                                   ? static_cast<uint64_t>(ts_ms - static_cast<double>(last_ts))
                                   : 0;
        if (dt_ms > 0 && static_cast<float>(dt_ms) > pcfg.max_dt * 1000.f) {
          // 间隔太大 → 重新初始化（和 Aimer 的 max_dt 一致）
          ekf.reset();
          ekf.init(obs2);
          locked_phi_offset = obs2.phi_offset;
        } else {
          // 和 aimer.cpp 一样：把面折回来再判定（平面 PnP 的 180° 二义性）
          const float pred_phi = ekf.phi() + obs2.phi_offset;
          float dyaw = wrap_pi(obs2.yaw_rad - pred_phi);
          if (std::fabs(dyaw) > kPi / 2.f) {
            obs2.yaw_rad = wrap_pi(obs2.yaw_rad + kPi);
            dyaw = wrap_pi(obs2.yaw_rad - pred_phi);
          }
          const float dev = std::fabs(dyaw) * 57.29578f;
          if (dev > 45.f) obs2.yaw_valid = 0.f;
          ekf.step(obs2);
          if (std::fabs(ekf.phi_rate_deg_per_s()) > 500.f) {
            ekf.clamp_omega(static_cast<float>(500.0 * kPi / 180.0));
          }
          locked_phi_offset = obs2.phi_offset;
        }
      }
      last_ts = static_cast<uint64_t>(ts_ms);
    }

    float armor[3] = {0, 0, 0};
    if (ekf.initialized()) {
      const float armor_offset = has_predict_phi
                                     ? static_cast<float>(predict_phi_offset)
                                     : locked_phi_offset;
      ekf.predict_armor_ms(static_cast<float>(lead), armor_offset, armor);
    }
    const float c[3] = {ekf.center_pos(0), ekf.center_pos(1), ekf.center_pos(2)};
    std::printf("{\"ok\":%s,\"initialized\":%s,\"n_obs\":%zu,\"omega_deg\":%.4f,"
                "\"phi_offset_deg\":%.2f,"
                "\"center\":[%.5f,%.5f,%.5f],\"armor\":[%.5f,%.5f,%.5f],"
                "\"lead_ms\":%.1f}\n",
                ekf.initialized() ? "true" : "false",
                ekf.initialized() ? "true" : "false", obs.size(),
                ekf.phi_rate_deg_per_s(), locked_phi_offset * 57.29578f,
                c[0], c[1], c[2],
                armor[0], armor[1], armor[2], lead);
    std::fflush(stdout);
  }
  return 0;
}
