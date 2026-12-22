// sim_solve.cpp —— 给 Blender 仿真台用的"弹道/解算"命令行。
//
// **为什么不自己写一套弹道**：仿真要验的是**真实框架**的预测准不准，
// 所以这里直接调用 jetson/src 里已经在用的 ballistics.cpp / angle_solver.cpp，
// 同一份 ODE、同一份延迟模型、同一份外参。仿真侧只负责把三维点喂进来、
// 把角度和轨迹拿回去画。两边对不上的话，那是框架的问题，不是仿真的问题。
//
// 用法（从 stdin 读 JSON，往 stdout 写 JSON）：
//   rm_sim_solve --config rm_config.yaml
//   {"target":[0.1,-0.2,3.0], "cur_yaw_deg":0.0, "cur_pitch_deg":0.0,
//    "v0":25.0, "traj_n":32}
//
// 输出：
//   {"ok":true,"sol_yaw_deg":..,"sol_pitch_deg":..,"dist_m":..,"flight_ms":..,
//    "hit_time_ms":..,"cross":[x,y,z],"ring":[x,y,z],
//    "traj":[[x,y,z],...]        // 建议发射方向的弹道，相机系
//    "traj_cur":[[x,y,z],...]}   // 当前炮口方向的弹道，相机系
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "angle_solver.hpp"
#include "ballistics.hpp"
#include "config.hpp"

namespace {

// 极简 JSON 取值：只认我们要的那几个键，够用就行，不引第三方库
bool json_num(const std::string& s, const char* key, double* out) {
  const std::string pat = std::string("\"") + key + "\"";
  size_t p = s.find(pat);
  if (p == std::string::npos) return false;
  p = s.find(':', p);
  if (p == std::string::npos) return false;
  const char* b = s.c_str() + p + 1;
  char* e = nullptr;
  const double v = std::strtod(b, &e);
  if (e == b) return false;
  *out = v;
  return true;
}

bool json_arr3(const std::string& s, const char* key, double out[3]) {
  const std::string pat = std::string("\"") + key + "\"";
  size_t p = s.find(pat);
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
  return true;
}

// 枪口系（x 前、y 上、z 右）→ 相机系。相机系是 x 右、y 下、z 前。
// 这里只做"围绕光轴的平移 + 旋转"，因为仿真里炮管和相机是刚性连接、
// 光轴与炮管轴线平行（角度差由 yaw_off/pitch_off 表达）。
//  枪口系：x 向前、y 向上、z 向右
//  相机系：x 向右、y 向下、z 向前
//  （板子装在枪管上方/侧面时，x_off/y_off/z_off 就是这两个坐标系之间的平移）
void muzzle_to_cam(double fx, double fy, double fz, const rm::SolverConfig& sc,
                   double out[3]) {
  out[0] = fz + sc.z_off;    // 右  → 相机 x
  out[1] = -fy + sc.y_off;   // 上  → 相机 -y
  out[2] = fx + sc.x_off;    // 前  → 相机 z
}

}  // namespace

int main(int argc, char** argv) {
  std::string cfg_path;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--config") == 0 && i + 1 < argc) cfg_path = argv[++i];
  }

  rm::SolverConfig scfg;
  rm::cfg::Config conf;
  if (!cfg_path.empty() && conf.load(cfg_path)) {
    rm::AngleSolver solver(scfg);
    solver.load(conf);                 // 从 rm_config.yaml 读 ballistics + extrinsics
    scfg = solver.config();
  } else {
    std::fprintf(stderr, "[sim] 没读到配置，用默认参数（v0=%.1f k1=%.2e）\n",
                 scfg.ball.v0, scfg.ball.k1);
  }

  // 读 stdin 的 JSON
  std::string in;
  {
    char buf[4096];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof(buf), stdin)) > 0) in.append(buf, n);
  }

  double target[3] = {0, 0, 3.0};
  json_arr3(in, "target", target);
  double cur_yaw_deg = 0.0, cur_pitch_deg = 0.0, traj_n = 32.0;
  json_num(in, "cur_yaw_deg", &cur_yaw_deg);
  json_num(in, "cur_pitch_deg", &cur_pitch_deg);
  json_num(in, "v0", &scfg.ball.v0);        // 允许命令行覆盖初速
  json_num(in, "k1", &scfg.ball.k1);
  json_num(in, "traj_n", &traj_n);
  double off[3];
  if (json_arr3(in, "cam_gun_offset", off)) {  // 相机→枪口平移（米）
    scfg.x_off = off[0];
    scfg.y_off = off[1];
    scfg.z_off = off[2];
  }

  rm::AngleSolver solver(scfg);
  const float cam_pos[3] = {static_cast<float>(target[0]), static_cast<float>(target[1]),
                            static_cast<float>(target[2])};
  const rm::AimSolution sol = solver.solve(cam_pos);

  std::printf("{\"ok\":%s", sol.ok ? "true" : "false");
  std::printf(",\"v0\":%.3f,\"k1\":%.6g", scfg.ball.v0, scfg.ball.k1);
  if (sol.ok) {
    std::printf(",\"sol_yaw_deg\":%.4f,\"sol_pitch_deg\":%.4f,\"dist_m\":%.4f",
                sol.yaw_rad * 180.0 / M_PI, sol.pitch_rad * 180.0 / M_PI, sol.dist);
    std::printf(",\"flight_ms\":%.2f,\"hit_time_ms\":%.2f",
                sol.flight_time_s * 1000.0, sol.hit_time_ms);

    // 目标在相机系里的水平/竖直分解 —— 和 angle_solver 里一致的口径
    const double dx = target[0] - scfg.z_off;
    const double dy = target[1] - scfg.y_off;
    const double dz = target[2] - scfg.x_off;
    const double d = std::hypot(dx, dz);

    const int n = std::max(2, static_cast<int>(traj_n));

    // ① 建议方向：按解出来的 pitch 飞，看落点
    {
      const rm::ShotResult r = rm::simulate(sol.pitch_rad, d, scfg.ball);
      std::printf(",\"ring\":[%.5f,%.5f,%.5f]",
                  target[0], static_cast<float>(target[1]), target[2]);
      std::printf(",\"impact_m\":%.4f", r.impact_height);
    }

    // ② 当前炮口方向：用当前 pitch 飞，落到目标距离处的高度就是"不抬枪打哪儿"
    {
      const rm::ShotResult r = rm::simulate(cur_pitch_deg * M_PI / 180.0, d, scfg.ball);
      // 落点在相机系的位置：和炮管同方位，往前 d，往下 y
      const double yaw_cur = cur_yaw_deg * M_PI / 180.0;
      const double px = d * std::sin(yaw_cur);
      const double pz = d * std::cos(yaw_cur);
      std::printf(",\"cross\":[%.5f,%.5f,%.5f]", px, -r.impact_height, pz);
      std::printf(",\"cross_impact_m\":%.4f", r.impact_height);
    }

    // ③ 两条弹道的采样点（枪口系 → 相机系）
    std::vector<double> xs(n), ys(n), ts(n);
    auto emit = [&](const char* key, double pitch_rad, double yaw_rad) {
      const rm::ShotResult r = rm::simulate(pitch_rad, d, scfg.ball);
      const double tmax = r.ok ? r.flight_time_s : 0.5;
      const int got = rm::sample_trajectory(pitch_rad, scfg.ball, tmax,
                                            xs.data(), ys.data(), ts.data(), n);
      std::printf(",\"%s\":[", key);
      for (int i = 0; i < got; ++i) {
        double cam[3];
        muzzle_to_cam(xs[i], ys[i], 0.0, scfg, cam);
        // 枪口系里弹道在"yaw 所在的竖直平面"内；按 yaw 转到相机系
        const double px = cam[2] * std::sin(yaw_rad) + cam[0] * std::cos(yaw_rad);
        const double pz = cam[2] * std::cos(yaw_rad) - cam[0] * std::sin(yaw_rad);
        std::printf("%s[%.5f,%.5f,%.5f]", i ? "," : "", px, cam[1], pz);
      }
      std::printf("]");
    };
    emit("traj", sol.pitch_rad, sol.yaw_rad);
    emit("traj_cur", cur_pitch_deg * M_PI / 180.0, cur_yaw_deg * M_PI / 180.0);
  }
  std::printf("}\n");
  return 0;
}
