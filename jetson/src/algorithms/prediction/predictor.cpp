// predictor.cpp —— 自旋目标 EKF（8 维：位置3 + 速度3 + 角速度 + 角位置）
//
// 手写 8x8 矩阵，不引 Eigen：这块板没装 Eigen，而 8 维的运算量对 Orin 来说可以忽略。
#include "predictor.hpp"

#include <cmath>
#include <cstring>

namespace rm {
namespace {

constexpr float kPi = 3.14159265358979f;

inline float wrap_pi(float a) {
  while (a > kPi) a -= 2.f * kPi;
  while (a < -kPi) a += 2.f * kPi;
  return a;
}

}  // namespace

SpinningTargetEkf::SpinningTargetEkf(const PredictorConfig& cfg) : cfg_(cfg) {}

void SpinningTargetEkf::reset() {
  initialized_ = false;
  std::memset(x_, 0, sizeof(x_));
  std::memset(P_, 0, sizeof(P_));
  last_ts_ = 0;
  n_update_ = 0;
}

void SpinningTargetEkf::init(const ArmorObs& obs) {
  std::memset(x_, 0, sizeof(x_));
  std::memset(P_, 0, sizeof(P_));
  // 板中心 ≠ 车心：先按正对假设把车心放在板后方一个半径处
  const float phi = obs.yaw_rad;
  x_[0] = obs.pos[0] - cfg_.plate_radius * std::sin(phi);
  x_[1] = obs.pos[1];
  x_[2] = obs.pos[2] - cfg_.plate_radius * std::cos(phi);
  x_[3] = x_[4] = x_[5] = 0.f;
  x_[6] = 0.f;              // 角速度未知，先 0
  x_[7] = wrap_pi(phi - obs.phi_offset);   // φ 是**车体**朝向，不是这块板的绝对角
  for (int i = 0; i < 8; ++i) P_[i * 8 + i] = (i < 3) ? 0.05f : 0.5f;
  P_[6 * 8 + 6] = 4.0f;     // 角速度先验给大
  last_ts_ = obs.ts_ms;
  initialized_ = true;
  n_update_ = 0;
}

void SpinningTargetEkf::symmetrize() {
  for (int i = 0; i < 8; ++i)
    for (int j = i + 1; j < 8; ++j) {
      const float v = 0.5f * (P_[i * 8 + j] + P_[j * 8 + i]);
      P_[i * 8 + j] = P_[j * 8 + i] = v;
    }
}

void SpinningTargetEkf::predict(uint64_t ts_ms) {
  if (!initialized_) return;
  float dt = (static_cast<float>(ts_ms) - static_cast<float>(last_ts_)) / 1000.f;
  if (dt <= 0.f) return;
  if (dt > cfg_.max_dt) {   // 断档太久，状态不可信
    reset();
    return;
  }
  last_ts_ = ts_ms;

  // 状态推进
  x_[0] += x_[3] * dt;
  x_[1] += x_[4] * dt;
  x_[2] += x_[5] * dt;
  x_[7] = wrap_pi(x_[7] + x_[6] * dt);

  // F = I + A·dt（A 只有 p←v、φ←ω 两处）
  float F[64] = {0};
  std::memcpy(F, P_, 0);            // 先清空（下面逐项填）
  for (int i = 0; i < 64; ++i) F[i] = 0.f;
  for (int i = 0; i < 8; ++i) F[i * 8 + i] = 1.f;
  F[0 * 8 + 3] = dt;
  F[1 * 8 + 4] = dt;
  F[2 * 8 + 5] = dt;
  F[7 * 8 + 6] = dt;

  // P = F P Fᵀ + Q
  float FP[64] = {0}, FPF[64] = {0};
  for (int i = 0; i < 8; ++i)
    for (int j = 0; j < 8; ++j) {
      float s = 0.f;
      for (int k = 0; k < 8; ++k) s += F[i * 8 + k] * P_[k * 8 + j];
      FP[i * 8 + j] = s;
    }
  for (int i = 0; i < 8; ++i)
    for (int j = 0; j < 8; ++j) {
      float s = 0.f;
      for (int k = 0; k < 8; ++k) s += FP[i * 8 + k] * F[j * 8 + k];
      FPF[i * 8 + j] = s;
    }
  std::memcpy(P_, FPF, sizeof(P_));

  P_[0 * 8 + 0] += cfg_.q_pos * dt;
  P_[1 * 8 + 1] += cfg_.q_pos * dt;
  P_[2 * 8 + 2] += cfg_.q_pos * dt;
  P_[3 * 8 + 3] += cfg_.q_vel * dt;
  P_[4 * 8 + 4] += cfg_.q_vel * dt;
  P_[5 * 8 + 5] += cfg_.q_vel * dt;
  P_[6 * 8 + 6] += cfg_.q_w * dt;
  P_[7 * 8 + 7] += cfg_.q_phi * dt;
  symmetrize();
}

void SpinningTargetEkf::update(const ArmorObs& obs) {
  if (!initialized_) { init(obs); return; }

  const float r = cfg_.plate_radius;
  const float phi = wrap_pi(x_[7] + obs.phi_offset);   // 这块板的绝对角
  const float s = std::sin(phi), c = std::cos(phi);

  // 观测维数：位置 3 + （可选）朝向 1
  const int m = obs.yaw_valid > 0.5f ? 4 : 3;
  float H[4 * 8] = {0};
  float z[4], h[4];
  // ① 板中心位置
  h[0] = x_[0] + r * s;
  h[1] = x_[1];
  h[2] = x_[2] + r * c;
  H[0 * 8 + 0] = 1.f;
  H[0 * 8 + 7] = r * c;
  H[1 * 8 + 1] = 1.f;
  H[2 * 8 + 2] = 1.f;
  H[2 * 8 + 7] = -r * s;
  z[0] = obs.pos[0];
  z[1] = obs.pos[1];
  z[2] = obs.pos[2];
  // ② 朝向
  float yaw_err = 0.f;
  if (m == 4) {
    h[3] = phi;                       // 观测是板的绝对角
    H[3 * 8 + 7] = 1.f;
    // 角度差要绕回 (-π, π]，否则 179° 和 -179° 会被当成 358° 的误差
    yaw_err = wrap_pi(obs.yaw_rad - phi);
    z[3] = obs.yaw_rad;
  }

  // 残差 y = z - h（朝向那一维用绕回后的差）
  float y[4];
  y[0] = z[0] - h[0];
  y[1] = z[1] - h[1];
  y[2] = z[2] - h[2];
  if (m == 4) y[3] = yaw_err;

  // S = H P Hᵀ + R
  float R[4 * 4] = {0};
  R[0 * 4 + 0] = R[1 * 4 + 1] = R[2 * 4 + 2] = cfg_.r_pos;
  if (m == 4) R[3 * 4 + 3] = cfg_.r_yaw;
  float PHt[8 * 4] = {0}, S[4 * 4] = {0};
  for (int i = 0; i < 8; ++i)
    for (int j = 0; j < m; ++j) {
      float acc = 0.f;
      for (int k = 0; k < 8; ++k) acc += P_[i * 8 + k] * H[j * 8 + k];
      PHt[i * 4 + j] = acc;
    }
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < m; ++j) {
      float acc = 0.f;
      for (int k = 0; k < 8; ++k) acc += H[i * 8 + k] * PHt[k * 4 + j];
      S[i * 4 + j] = acc + R[i * 4 + j];
    }

  // S 求逆（m ≤ 4，直接高斯-约当）
  float A[4 * 8];
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < m; ++j) A[i * 8 + j] = S[i * 4 + j];
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < m; ++j) A[i * 8 + m + j] = (i == j) ? 1.f : 0.f;
  for (int col = 0; col < m; ++col) {
    int piv = col;
    for (int r2 = col + 1; r2 < m; ++r2)
      if (std::fabs(A[r2 * 8 + col]) > std::fabs(A[piv * 8 + col])) piv = r2;
    if (std::fabs(A[piv * 8 + col]) < 1e-9f) return;    // 奇异，跳过这次更新
    if (piv != col)
      for (int j = 0; j < 2 * m; ++j) std::swap(A[col * 8 + j], A[piv * 8 + j]);
    const float inv = 1.f / A[col * 8 + col];
    for (int j = 0; j < 2 * m; ++j) A[col * 8 + j] *= inv;
    for (int r2 = 0; r2 < m; ++r2) {
      if (r2 == col) continue;
      const float f = A[r2 * 8 + col];
      if (f == 0.f) continue;
      for (int j = 0; j < 2 * m; ++j) A[r2 * 8 + j] -= f * A[col * 8 + j];
    }
  }
  float Sinv[4 * 4] = {0};
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < m; ++j) Sinv[i * 4 + j] = A[i * 8 + m + j];

  // K = P Hᵀ S⁻¹   (8×m)
  float K[8 * 4] = {0};
  for (int i = 0; i < 8; ++i)
    for (int j = 0; j < m; ++j) {
      float acc = 0.f;
      for (int k = 0; k < m; ++k) acc += PHt[i * 4 + k] * Sinv[k * 4 + j];
      K[i * 4 + j] = acc;
    }

  // x += K y
  for (int i = 0; i < 8; ++i) {
    float acc = 0.f;
    for (int j = 0; j < m; ++j) acc += K[i * 4 + j] * y[j];
    x_[i] += acc;
  }
  x_[7] = wrap_pi(x_[7]);

  // P = (I - K H) P
  float KH[64] = {0};
  for (int i = 0; i < 8; ++i)
    for (int k = 0; k < 8; ++k) {
      float acc = 0.f;
      for (int j = 0; j < m; ++j) acc += K[i * 4 + j] * H[j * 8 + k];
      KH[i * 8 + k] = acc;
    }
  float Pnew[64];
  for (int i = 0; i < 8; ++i)
    for (int j = 0; j < 8; ++j) {
      float acc = 0.f;
      for (int k = 0; k < 8; ++k) {
        const float I = (i == k) ? 1.f : 0.f;
        acc += (I - KH[i * 8 + k]) * P_[k * 8 + j];
      }
      Pnew[i * 8 + j] = acc;
    }
  std::memcpy(P_, Pnew, sizeof(P_));
  symmetrize();
  ++n_update_;
}

void SpinningTargetEkf::step(const ArmorObs& obs) {
  if (initialized_) predict(obs.ts_ms);
  update(obs);
}

void SpinningTargetEkf::predict_armor_ms(float t_ms, float phi_offset, float out_pos[3]) const {
  const float dt = t_ms / 1000.f;
  const float phi = wrap_pi(x_[7] + x_[6] * dt + phi_offset);
  out_pos[0] = x_[0] + x_[3] * dt + cfg_.plate_radius * std::sin(phi);
  out_pos[1] = x_[1] + x_[4] * dt;
  out_pos[2] = x_[2] + x_[5] * dt + cfg_.plate_radius * std::cos(phi);
}

float SpinningTargetEkf::pos_std(int axis) const {
  const int i = (axis >= 0 && axis < 3) ? axis : 0;
  return std::sqrt(std::fabs(P_[i * 8 + i]));
}

}  // namespace rm
