// armor_filter_test.cpp —— 尺寸过滤器的自测（**不引 OpenCV**，PC 上就能编能跑）
//
//   g++ -std=c++17 -O2 -I jetson/include jetson/src/tests/armor_filter_test.cpp -o pc/out/bin/armor_filter_test
//   ./out/bin/armor_filter_test
//
// 测两类东西：
//   ① 真板：把 132×54 的矩形按各种位姿投影出来，过滤器必须**全部放行**
//   ② 误检：角点顺序错、自交、两条灯条长度差太多、不平行、比例离谱、太小
//      —— 过滤器必须**全部拦下**
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "armor_filter.hpp"

namespace {

int g_pass = 0, g_fail = 0;

void check(bool cond, const std::string& what) {
  if (cond) {
    ++g_pass;
  } else {
    ++g_fail;
    std::printf("  [FAIL] %s\n", what.c_str());
  }
}

// 把 132×54 的矩形按位姿投影到像面。
// yaw  : 绕竖直轴（左右转）  pitch: 绕水平轴（上下俯仰）
void project_plate(float yaw_deg, float pitch_deg, float roll_deg, float dist_m,
                   float fx, float fy, float cx_img, float cy_img, float* out4) {
  const float kDeg = 0.0174532925f;
  const float cyaw = std::cos(yaw_deg * kDeg), syaw = std::sin(yaw_deg * kDeg);
  const float cpit = std::cos(pitch_deg * kDeg), spit = std::sin(pitch_deg * kDeg);
  const float crol = std::cos(roll_deg * kDeg), srol = std::sin(roll_deg * kDeg);
  // 板在自身坐标系：x 右、y 上、z 向观察者。灯条在 x=±66mm 处，y ∈ [-27,27]mm。
  const float corners[4][2] = {
      {-0.066f, 0.027f}, {-0.066f, -0.027f}, {0.066f, -0.027f}, {0.066f, 0.027f}};
  for (int i = 0; i < 4; ++i) {
    float x = corners[i][0], y = corners[i][1], z = 0.f;
    // roll（绕光轴）
    const float xr = x * crol - y * srol, yr = x * srol + y * crol;
    x = xr; y = yr;
    // pitch（绕 x 轴）
    const float yp = y * cpit - z * spit, zp = y * spit + z * cpit;
    y = yp; z = zp;
    // yaw（绕 y 轴）
    const float xp = x * cyaw + z * syaw, zp2 = -x * syaw + z * cyaw;
    x = xp; z = zp2;
    // 相机系：x 右、y 下、z 前 → 板自身 y 向上要翻
    const float X = x;
    const float Y = -y;
    const float Z = z + dist_m;
    out4[i * 2 + 0] = fx * X / Z + cx_img;
    out4[i * 2 + 1] = fy * Y / Z + cy_img;
  }
}

}  // namespace

int main() {
  rm::ArmorFilterConfig cfg;
  const float fx = 1335.f, fy = 1319.f, cx_img = 385.f, cy_img = 272.f;

  std::printf("=== ① 真板：各种位姿都必须放行 ===\n");
  const float yaws[] = {0.f, 10.f, 25.f, 45.f, 60.f, 75.f, 88.f};
  const float pitches[] = {0.f, 10.f, 25.f, 40.f};
  const float dists[] = {1.0f, 2.0f, 3.0f, 6.0f};
  int n_true = 0;
  for (float yaw : yaws) {
    for (float pitch : pitches) {
      for (float d : dists) {
        float q[8];
        project_plate(yaw, pitch, 0.f, d, fx, fy, cx_img, cy_img, q);
        rm::ArmorQuadMetrics m;
        rm::armor_quad_metrics(q, &m);
        rm::ArmorReject why = rm::ArmorReject::kOk;
        const bool ok = rm::armor_filter_quad(q, cfg, m, &why);
        char buf[160];
        std::snprintf(buf, sizeof(buf),
                      "yaw=%.0f pitch=%.0f d=%.1f ratio=%.2f ldiff=%.3f paral=%.1f° → %s",
                      yaw, pitch, d, m.ratio, m.len_diff, m.parallel_deg,
                      ok ? "放行" : rm::armor_reject_name(why));
        check(ok, buf);
        ++n_true;
      }
    }
  }
  std::printf("  真板 %d 个位姿\n", n_true);

  std::printf("\n=== ② 误检：必须拦下 ===\n");
  {
    // (a) 角点顺序错：四点自交
    float q[8] = {100, 100, 300, 200, 300, 100, 100, 200};
    rm::ArmorQuadMetrics m;
    rm::armor_quad_metrics(q, &m);
    rm::ArmorReject why = rm::ArmorReject::kOk;
    check(!rm::armor_filter_quad(q, cfg, m, &why), "自交四边形被放行了");
    check(why == rm::ArmorReject::kNotConvex, "自交四边形给的理由不对");
  }
  {
    // (b) 两条灯条长度差太多（误检常见：把一条灯条和一个杂点配成一对）
    float q[8] = {100, 100, 100, 160, 400, 160, 400, 140};   // 左 60px / 右 20px
    rm::ArmorQuadMetrics m;
    rm::armor_quad_metrics(q, &m);
    rm::ArmorReject why = rm::ArmorReject::kOk;
    check(!rm::armor_filter_quad(q, cfg, m, &why), "两条灯条长度差太多被放行了");
    check(why == rm::ArmorReject::kLenDiff, "灯条长度差的理由不对");
  }
  {
    // (c) 两条灯条不平行
    float q[8] = {100, 100, 100, 160, 360, 160, 400, 100};   // 右边斜 33°
    rm::ArmorQuadMetrics m;
    rm::armor_quad_metrics(q, &m);
    rm::ArmorReject why = rm::ArmorReject::kOk;
    check(!rm::armor_filter_quad(q, cfg, m, &why), "不平行被放行了");
    check(why == rm::ArmorReject::kNotParallel, "不平行的理由不对");
  }
  {
    // (d) 比例离谱（横向 100 倍灯条长）
    float q[8] = {10, 100, 10, 110, 1010, 110, 1010, 100};
    rm::ArmorQuadMetrics m;
    rm::armor_quad_metrics(q, &m);
    rm::ArmorReject why = rm::ArmorReject::kOk;
    check(!rm::armor_filter_quad(q, cfg, m, &why), "比例离谱被放行了");
    check(why == rm::ArmorReject::kRatio, "比例的理由不对");
  }
  {
    // (e) 太小
    float q[8] = {100, 100, 100, 102, 106, 102, 106, 100};
    rm::ArmorQuadMetrics m;
    rm::armor_quad_metrics(q, &m);
    rm::ArmorReject why = rm::ArmorReject::kOk;
    check(!rm::armor_filter_quad(q, cfg, m, &why), "太小的被放行了");
    check(why == rm::ArmorReject::kTooSmall, "太小的理由不对");
  }

  std::printf("\n=== ③ 位姿级判据 ===\n");
  {
    rm::ArmorPoseMetrics pm;
    pm.depth = 3.f; pm.face_dot = 0.8f; pm.reproj_px = 1.f; pm.branch_ratio = 1.2f;
    rm::ArmorPoseReject why;
    check(rm::armor_filter_pose(pm, cfg, &why), "正常位姿被误杀");

    pm.depth = 30.f;
    check(!rm::armor_filter_pose(pm, cfg, &why), "超远距离被放行");
    check(why == rm::ArmorPoseReject::kDepth, "超远距离理由不对");
    pm.depth = 3.f;

    pm.face_dot = -0.9f;
    check(!rm::armor_filter_pose(pm, cfg, &why), "背面被放行");
    check(why == rm::ArmorPoseReject::kBackFacing, "背面理由不对");
    pm.face_dot = 0.8f;

    pm.reproj_px = 30.f;
    check(!rm::armor_filter_pose(pm, cfg, &why), "重投影误差大被放行");
    check(why == rm::ArmorPoseReject::kReproj, "重投影理由不对");
    pm.reproj_px = 1.f;

    pm.branch_ratio = 9.f;
    check(!rm::armor_filter_pose(pm, cfg, &why), "分支深度差大被放行");
    check(why == rm::ArmorPoseReject::kBranch, "分支理由不对");
  }

  std::printf("\n通过 %d，失败 %d\n", g_pass, g_fail);
  return g_fail == 0 ? 0 : 1;
}
