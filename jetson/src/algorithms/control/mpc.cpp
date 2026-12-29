// mpc.cpp —— MPC 增益求解与每步控制
#include "mpc.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>

namespace rm {
namespace {

constexpr int kNx = 4;   // [yaw, pitch, vyaw, vpitch]
constexpr int kNu = 2;   // [ayaw, apitch]

using Mat = std::vector<std::vector<double>>;

Mat zeros(int r, int c) { return Mat(r, std::vector<double>(c, 0.0)); }

Mat matmul(const Mat& A, const Mat& B) {
  const int r = static_cast<int>(A.size());
  const int k = static_cast<int>(B.size());
  const int c = static_cast<int>(B[0].size());
  // 内维必须一致，否则会越界读——这个坑踩过一次，别再踩
  if (static_cast<int>(A[0].size()) != k) {
    std::fprintf(stderr, "[mpc] matmul 内维不匹配：A %dx%d, B %dx%d\\n",
                 r, static_cast<int>(A[0].size()), k, c);
    return zeros(r, c);
  }
  Mat C = zeros(r, c);
  for (int i = 0; i < r; ++i)
    for (int p = 0; p < k; ++p) {
      const double a = A[i][p];
      if (a == 0.0) continue;
      for (int j = 0; j < c; ++j) C[i][j] += a * B[p][j];
    }
  return C;
}

Mat transpose(const Mat& A) {
  const int r = static_cast<int>(A.size());
  const int c = static_cast<int>(A[0].size());
  Mat T = zeros(c, r);
  for (int i = 0; i < r; ++i)
    for (int j = 0; j < c; ++j) T[j][i] = A[i][j];
  return T;
}

// 高斯消元解 A X = B（就地求解，B 为 n×m）
Mat solve_lin(Mat A, Mat B) {
  const int n = static_cast<int>(A.size());
  const int m = static_cast<int>(B[0].size());
  for (int col = 0; col < n; ++col) {
    int piv = col;
    for (int r = col + 1; r < n; ++r)
      if (std::fabs(A[r][col]) > std::fabs(A[piv][col])) piv = r;
    std::swap(A[col], A[piv]);
    std::swap(B[col], B[piv]);
    const double d = A[col][col];
    if (std::fabs(d) < 1e-14) continue;
    for (int r = 0; r < n; ++r) {
      if (r == col) continue;
      const double f = A[r][col] / d;
      if (f == 0.0) continue;
      for (int j = col; j < n; ++j) A[r][j] -= f * A[col][j];
      for (int j = 0; j < m; ++j) B[r][j] -= f * B[col][j];
    }
  }
  Mat X = zeros(n, m);
  for (int i = 0; i < n; ++i) {
    const double d = A[i][i];
    for (int j = 0; j < m; ++j) X[i][j] = (std::fabs(d) > 1e-14) ? B[i][j] / d : 0.0;
  }
  return X;
}

}  // namespace

MpcController::MpcController(const MpcConfig& cfg) : cfg_(cfg) { build_gain(); }

bool MpcController::load(const cfg::Config& c) {
  cfg_.step = c.get_int("mpc.step", cfg_.step);
  cfg_.dt = c.get_double("mpc.dt", cfg_.dt);
  cfg_.q_angle = c.get_double("mpc.q_angle", cfg_.q_angle);
  cfg_.q_rate = c.get_double("mpc.q_rate", cfg_.q_rate);
  cfg_.r_acc = c.get_double("mpc.r_acc", cfg_.r_acc);
  cfg_.f_angle = c.get_double("mpc.f_angle", cfg_.f_angle);
  cfg_.f_rate = c.get_double("mpc.f_rate", cfg_.f_rate);
  cfg_.max_yaw_rate = c.get_double("mpc.max_yaw_rate", cfg_.max_yaw_rate);
  cfg_.max_pitch_rate = c.get_double("mpc.max_pitch_rate", cfg_.max_pitch_rate);
  cfg_.max_yaw_acc = c.get_double("mpc.max_yaw_acc", cfg_.max_yaw_acc);
  cfg_.max_pitch_acc = c.get_double("mpc.max_pitch_acc", cfg_.max_pitch_acc);
  cfg_.yaw_min = c.get_double("mpc.yaw_min", cfg_.yaw_min);
  cfg_.yaw_max = c.get_double("mpc.yaw_max", cfg_.yaw_max);
  cfg_.pitch_min = c.get_double("mpc.pitch_min", cfg_.pitch_min);
  cfg_.pitch_max = c.get_double("mpc.pitch_max", cfg_.pitch_max);
  cfg_.max_step_angle = c.get_double("mpc.max_step_angle", cfg_.max_step_angle);
  build_gain();
  std::printf("[mpc] N=%d, R=%.0e, q_rate=%.3f, yaw 限幅 +-%.2f rad\n",
              cfg_.step, cfg_.r_acc, cfg_.q_rate, cfg_.yaw_max);
  return true;
}

void MpcController::build_gain() {
  const int N = std::max(2, cfg_.step);
  const double dt = cfg_.dt;
  N_ = N;

  Mat A = zeros(kNx, kNx);
  Mat B = zeros(kNx, kNu);
  A[0][2] = dt; A[1][3] = dt;
  A[0][0] = 1; A[1][1] = 1; A[2][2] = 1; A[3][3] = 1;
  B[0][0] = 0.5 * dt * dt; B[1][1] = 0.5 * dt * dt;
  B[2][0] = dt; B[3][1] = dt;

  // Φ: N·nx × nx ；Γ: N·nx × (N·nu)
  const int Xr = N * kNx;
  const int Uc = N * kNu;
  Mat Phi = zeros(Xr, kNx);
  Mat Gam = zeros(Xr, Uc);

  // Φ_{k+1} = A Φ_k
  {
    Mat Ak = zeros(kNx, kNx);
    Ak[0][0] = 1; Ak[1][1] = 1; Ak[2][2] = 1; Ak[3][3] = 1;
    Ak[0][2] = dt; Ak[1][3] = dt;
    for (int k = 0; k < N; ++k) {
      for (int i = 0; i < kNx; ++i)
        for (int j = 0; j < kNx; ++j) Phi[k * kNx + i][j] = Ak[i][j];
      Ak = matmul(Ak, A);
    }
  }
  // Γ：Γ_{k+1} = A·Γ_k + [B; 0]
  {
    Mat Gk = zeros(kNx, Uc);
    for (int k = 0; k < N; ++k) {
      // 第 k 步的列 [k*nu .. k*nu+nu-1] 加上 A^{k-1-j}B
      // 直接用递推： G_k = A G_{k-1} + B e_k
      Mat next = matmul(A, Gk);
      for (int i = 0; i < kNx; ++i) {
        next[i][k * kNu + 0] += B[i][0];
        next[i][k * kNu + 1] += B[i][1];
      }
      Gk = next;
      for (int i = 0; i < kNx; ++i)
        for (int j = 0; j < Uc; ++j) Gam[k * kNx + i][j] = Gk[i][j];
    }
  }

  // 权重：Q̄（对角），R̄（对角），终端 F
  Mat Qb = zeros(Xr, Xr);
  Mat Rb = zeros(Uc, Uc);
  for (int k = 0; k < N; ++k) {
    Qb[k * kNx + 0][k * kNx + 0] = cfg_.q_angle;
    Qb[k * kNx + 1][k * kNx + 1] = cfg_.q_angle;
    Qb[k * kNx + 2][k * kNx + 2] = cfg_.q_rate;
    Qb[k * kNx + 3][k * kNx + 3] = cfg_.q_rate;
    Rb[k * kNu + 0][k * kNu + 0] = cfg_.r_acc;
    Rb[k * kNu + 1][k * kNu + 1] = cfg_.r_acc;
  }
  // 终端（F）：第 N-1 步那一行用 F 覆盖
  Qb[(N - 1) * kNx + 0][(N - 1) * kNx + 0] = cfg_.f_angle;
  Qb[(N - 1) * kNx + 1][(N - 1) * kNx + 1] = cfg_.f_angle;
  Qb[(N - 1) * kNx + 2][(N - 1) * kNx + 2] = cfg_.f_rate;
  Qb[(N - 1) * kNx + 3][(N - 1) * kNx + 3] = cfg_.f_rate;

  // H = ΓᵀQ̄Γ + R̄ ;  G = ΓᵀQ̄Φ ;  K = −H⁻¹G
  const Mat QtG = matmul(transpose(Qb), Gam);   // (Xr×Xr)(Xr×Uc)
  Mat H = matmul(transpose(Gam), QtG);
  for (int i = 0; i < Uc; ++i) H[i][i] += Rb[i][i];
  // G = Γᵀ·Q̄·Φ = (Uc×Xr)(Xr×nx)  —— 注意 QtG 是 Q̄·Γ（Xr×Uc），要先转置
  const Mat Gm = matmul(transpose(QtG), Phi);

  Mat X = solve_lin(H, Gm);                     // Uc×nx
  K_.assign(Uc * kNx, 0.0);
  for (int i = 0; i < Uc; ++i)
    for (int j = 0; j < kNx; ++j) K_[i * kNx + j] = -X[i][j];
  ready_ = true;
}

void MpcController::reset() {
  x_[0] = x_[1] = x_[2] = x_[3] = 0.0;
  u_[0] = u_[1] = 0.0;
}

void MpcController::set_state(double yaw, double pitch, double yaw_rate,
                              double pitch_rate) {
  x_[0] = yaw; x_[1] = pitch; x_[2] = yaw_rate; x_[3] = pitch_rate;
}

double MpcController::clampd(double v, double lo, double hi) const {
  return v < lo ? lo : (v > hi ? hi : v);
}

MpcOutput MpcController::step(double ref_yaw, double ref_pitch, double ref_yaw_rate,
                              double ref_pitch_rate, double dt_actual) {
  MpcOutput out;
  if (!ready_) build_gain();

  // 误差 e0 = x − ref0
  const double e[4] = {x_[0] - ref_yaw, x_[1] - ref_pitch, x_[2] - ref_yaw_rate,
                       x_[3] - ref_pitch_rate};

  // u = K e0（2N 个，取前两组控制量）
  const int Uc = N_ * kNu;
  double U[64];
  for (int i = 0; i < Uc; ++i) {
    double s = 0.0;
    for (int j = 0; j < kNx; ++j) s += K_[i * kNx + j] * e[j];
    U[i] = s;
  }
  // U 的排列是 [ayaw_0, apitch_0, ayaw_1, apitch_1, ...]（Gam 的列按 k*kNu+轴 排），
  // 每步 kNu=2 个控制量。第二轴（pitch）第一步控制量是 U[1]，不是 U[kNu]：
  // U[kNu]=U[2] 是第 1 步的 ayaw，旧写法会把 yaw 误差当成 pitch 加速度
  // （yaw 阶跃时 pitch 被推着乱动，直到撞上 ±30° 边界），2026-12-29 修正。
  double ay = U[0];
  double ap = U[1];

  // ---- 硬限幅 ----
  const double ay_lim = clampd(ay, -cfg_.max_yaw_acc, cfg_.max_yaw_acc);
  const double ap_lim = clampd(ap, -cfg_.max_pitch_acc, cfg_.max_pitch_acc);
  if (std::fabs(ay_lim - ay) > 1e-9 || std::fabs(ap_lim - ap) > 1e-9)
    out.saturated = true;

  // ---- 积分状态 ----
  // dt_actual：真实帧间隔。增益按 cfg.dt 建，状态按真实间隔积分
  // （帧率与标称不一致时会有轻微偏差，可接受；标称 dt 设成实际帧周期即可）。
  const double dt = (dt_actual > 1e-4) ? dt_actual : cfg_.dt;
  double n_yaw = x_[0] + dt * x_[2] + 0.5 * dt * dt * ay_lim;
  double n_pitch = x_[1] + dt * x_[3] + 0.5 * dt * dt * ap_lim;
  double n_vyaw = x_[2] + dt * ay_lim;
  double n_vpitch = x_[3] + dt * ap_lim;

  // 指令范围限幅（pitch 为电控操作窗口 ±30°，yaw 为 atan2 值域 ±π）
  n_yaw = clampd(n_yaw, cfg_.yaw_min, cfg_.yaw_max);
  n_pitch = clampd(n_pitch, cfg_.pitch_min, cfg_.pitch_max);
  // 角速度限幅
  n_vyaw = clampd(n_vyaw, -cfg_.max_yaw_rate, cfg_.max_yaw_rate);
  n_vpitch = clampd(n_vpitch, -cfg_.max_pitch_rate, cfg_.max_pitch_rate);
  // 斜率限制：每帧角度变化 ≤ max_step_angle，且帧差 / dt ≤ max_*_rate。
  // 上面位置积分用的是限幅前的加速度，速度状态钳住后单帧位置增量仍会多出
  // 0.5*acc*dt²；这里把每帧增量上限取 min(max_step_angle, max_rate*dt)，
  // 保证位置模式发出的 yaw_deg/pitch_deg 帧间等效角速度也不超过速率上限。
  const double max_d_yaw = std::min(cfg_.max_step_angle, cfg_.max_yaw_rate * dt);
  const double max_d_pitch = std::min(cfg_.max_step_angle, cfg_.max_pitch_rate * dt);
  const double d_yaw = clampd(n_yaw - x_[0], -max_d_yaw, max_d_yaw);
  const double d_pitch = clampd(n_pitch - x_[1], -max_d_pitch, max_d_pitch);
  n_yaw = clampd(x_[0] + d_yaw, cfg_.yaw_min, cfg_.yaw_max);
  n_pitch = clampd(x_[1] + d_pitch, cfg_.pitch_min, cfg_.pitch_max);

  x_[0] = n_yaw; x_[1] = n_pitch; x_[2] = n_vyaw; x_[3] = n_vpitch;
  u_[0] = ay_lim; u_[1] = ap_lim;

  out.yaw = x_[0];
  out.pitch = x_[1];
  out.yaw_rate = x_[2];
  out.pitch_rate = x_[3];
  out.yaw_acc = ay_lim;
  out.pitch_acc = ap_lim;
  return out;
}

}  // namespace rm
