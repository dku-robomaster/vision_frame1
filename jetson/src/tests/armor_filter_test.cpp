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

  std::printf("\n=== ④ 三目标独立过滤（target_filter）===\n");
  {
    rm::TargetFilterConfig tc;
    const float image_area = 1440.f * 1080.f;
    const rm::TargetFilterRule& ra = tc.armor;
    const rm::TargetFilterRule& rg = tc.green_tape;
    const rm::TargetFilterRule& rd = tc.dot_matrix;
    check(rm::is_valid_target_name("armor") && rm::is_valid_target_name("green_tape") &&
              rm::is_valid_target_name("dot_matrix") && !rm::is_valid_target_name("carbon_paper"),
          "target_filter：合法目标名单应为 armor/green_tape/dot_matrix");
    check(&rm::target_filter_rule_for(tc, "green_tape") == &rg,
          "target_filter：green_tape 应取 green_tape 规则");
    check(std::fabs(rg.aspect_min - 0.45f) < 1e-6f && std::fabs(rg.aspect_max - 2.60f) < 1e-6f &&
              std::fabs(rg.width_mm - 132.f) < 1e-6f && std::fabs(rg.height_mm - 54.f) < 1e-6f &&
              rg.allow_swap_wh && !rg.strip_checks && !rg.require_front_facing &&
              std::fabs(rg.min_depth_m - 0.15f) < 1e-6f && std::fabs(rg.max_depth_m - 6.0f) < 1e-6f &&
              std::fabs(rg.branch_depth_ratio - 3.0f) < 1e-6f &&
              std::fabs(rg.max_reproj_px - 120.0f) < 1e-6f && !rg.led_square,
          "target_filter：green_tape 默认规则与 rm_config.yaml 不一致");

    // (a) 300×80（aspect=3.75）：armor [0.35,6.0] 放行；green_tape [0.45,2.60] 与 dot_matrix [0.50,2.0] 按上限拒绝
    float wide[8] = {100, 100, 100, 180, 400, 180, 400, 100};
    rm::ArmorQuadMetrics m;
    rm::TargetQuadReject why;
    check(rm::target_filter_quad(wide, ra, tc, &m, &why, image_area),
          "target_filter：300×80 对 armor 应放行");
    check(std::fabs(m.aspect - 300.f / 80.f) < 1e-3f,
          "target_filter：宽=上下边均值、高=左右边均值 的长宽比公式不对");
    check(!rm::target_filter_quad(wide, rg, tc, &m, &why, image_area),
          "target_filter：300×80（aspect=3.75）对 green_tape 应拒绝");
    check(why == rm::TargetQuadReject::kAspect, "target_filter：green_tape 上限拒绝理由应为 kAspect");
    check(!rm::target_filter_quad(wide, rd, tc, &m, &why, image_area),
          "target_filter：300×80（aspect=3.75）对 dot_matrix 应拒绝");
    check(why == rm::TargetQuadReject::kAspect, "target_filter：dot_matrix 拒绝理由应为 kAspect");
    check(std::fabs(m.aspect - 300.f / 80.f) < 1e-3f,
          "target_filter：拒绝后 metrics 仍应填好 aspect/宽高");

    // (b) 窄四边形 32×80（aspect=0.40）：armor 放行；green_tape 下限 0.45 与 dot_matrix 下限 0.50 拒绝
    float narrow[8] = {100, 100, 100, 180, 132, 180, 132, 100};
    check(rm::target_filter_quad(narrow, ra, tc, &m, &why, image_area),
          "target_filter：32×80（aspect=0.40）对 armor 应放行");
    check(!rm::target_filter_quad(narrow, rg, tc, &m, &why, image_area),
          "target_filter：32×80（aspect=0.40 < 0.45）对 green_tape 应拒绝");
    check(why == rm::TargetQuadReject::kAspect, "target_filter：窄四边形 green_tape 拒绝理由不对");
    check(!rm::target_filter_quad(narrow, rd, tc, &m, &why, image_area),
          "target_filter：32×80（aspect=0.40 < 0.50）对 dot_matrix 应拒绝");
    check(why == rm::TargetQuadReject::kAspect, "target_filter：窄四边形 dot_matrix 拒绝理由不对");

    // (b2) 38×80（aspect=0.475）：green_tape 放行；dot_matrix（下限 0.50）拒绝
    float narrow47[8] = {100, 100, 100, 180, 138, 180, 138, 100};
    check(rm::target_filter_quad(narrow47, rg, tc, &m, &why, image_area),
          "target_filter：38×80（aspect=0.475）对 green_tape 应放行");
    check(!rm::target_filter_quad(narrow47, rd, tc, &m, &why, image_area),
          "target_filter：38×80（aspect=0.475 < 0.50）对 dot_matrix 应拒绝");

    // (b3) 220×100（aspect=2.2）：green_tape 放行；dot_matrix（上限 2.0）拒绝
    float wide22[8] = {100, 100, 100, 200, 320, 200, 320, 100};
    check(rm::target_filter_quad(wide22, rg, tc, &m, &why, image_area),
          "target_filter：220×100（aspect=2.2）对 green_tape 应放行");
    check(!rm::target_filter_quad(wide22, rd, tc, &m, &why, image_area),
          "target_filter：220×100（aspect=2.2 > 2.0）对 dot_matrix 应拒绝");

    // (c) 正方形 100×100（aspect=1）：三个目标都放行
    float square[8] = {100, 100, 100, 200, 200, 200, 200, 100};
    check(rm::target_filter_quad(square, ra, tc, &m, &why, image_area),
          "target_filter：正方形对 armor 应放行");
    check(rm::target_filter_quad(square, rg, tc, &m, &why, image_area),
          "target_filter：正方形对 green_tape 应放行");
    check(rm::target_filter_quad(square, rd, tc, &m, &why, image_area),
          "target_filter：正方形对 dot_matrix 应放行");

    // (d) armor 灯条特殊规则：左灯条 60px、右灯条 30px（len_diff=0.5 > 0.40），aspect≈1.838 在
    //     green_tape [0.45,2.60] / dot_matrix [0.50,2.0] 内 → armor 拒（kLenDiff），green_tape/dot_matrix 放行
    float trap[8] = {100, 100, 100, 160, 180, 160, 180, 130};
    check(!rm::target_filter_quad(trap, ra, tc, &m, &why, image_area),
          "target_filter：灯条长度差大对 armor 应拒绝");
    check(why == rm::TargetQuadReject::kLenDiff, "target_filter：armor 灯条长度差理由不对");
    check(std::fabs(m.aspect - 1.838f) < 0.02f, "target_filter：梯形 aspect 计算不对");
    check(rm::target_filter_quad(trap, rd, tc, &m, &why, image_area),
          "target_filter：灯条不等长的梯形对 dot_matrix 不应被 armor 灯条规则误杀");
    check(rm::target_filter_quad(trap, rg, tc, &m, &why, image_area),
          "target_filter：灯条不等长的梯形对 green_tape 不应被 armor 灯条规则误杀");

    // (e) armor 灯条不平行：右灯条斜 60.3°，aspect≈1.362 在 green_tape/dot_matrix 范围内 → armor 拒，另两个放行
    float skew[8] = {100, 100, 100, 160, 160, 160, 230, 120};
    check(!rm::target_filter_quad(skew, ra, tc, &m, &why, image_area),
          "target_filter：灯条夹角大对 armor 应拒绝");
    check(why == rm::TargetQuadReject::kNotParallel, "target_filter：armor 灯条夹角理由不对");
    check(rm::target_filter_quad(skew, rd, tc, &m, &why, image_area),
          "target_filter：斜灯条四边形对 dot_matrix 应放行");
    check(rm::target_filter_quad(skew, rg, tc, &m, &why, image_area),
          "target_filter：斜灯条四边形对 green_tape 应放行");

    // (f) 通用最短边：10×3 → 最短边 3 < 4
    float thin[8] = {100, 100, 100, 103, 110, 103, 110, 100};
    check(!rm::target_filter_quad(thin, rd, tc, &m, &why, image_area),
          "target_filter：最短边 3px 应被通用检查拒绝");
    check(why == rm::TargetQuadReject::kEdgeTooShort, "target_filter：最短边拒绝理由不对");

    // (g) 通用最小面积：8×8=64 < 80（最短边 8 ≥ 4，aspect=1 在范围内）
    float small[8] = {100, 100, 100, 108, 108, 108, 108, 100};
    check(!rm::target_filter_quad(small, rd, tc, &m, &why, image_area),
          "target_filter：面积 64px² 应被通用检查拒绝");
    check(why == rm::TargetQuadReject::kAreaTooSmall, "target_filter：最小面积拒绝理由不对");

    // (h) 通用面积占比：300×80=24000；image_area=20000 → 0.95×20000=19000 超限；
    //     帧尺寸未知（image_area<=0）时跳过占比检查
    check(!rm::target_filter_quad(wide, ra, tc, &m, &why, 20000.f),
          "target_filter：面积占整图 120% 应被拒绝");
    check(why == rm::TargetQuadReject::kAreaTooLarge, "target_filter：面积占比拒绝理由不对");
    check(rm::target_filter_quad(wide, ra, tc, &m, &why, 100000.f),
          "target_filter：面积占整图 24% 应放行");
    check(rm::target_filter_quad(wide, ra, tc, &m, &why, 0.f),
          "target_filter：帧尺寸未知时应跳过面积占比检查");

    // (i) 位姿限制每目标独立：depth=6.5m 仅 green_tape 拒绝（上限 6.0m）；armor（≤12）/dot_matrix（≤18）放行
    rm::ArmorPoseMetrics pm;
    pm.depth = 6.5f; pm.face_dot = 0.8f; pm.reproj_px = 1.f; pm.branch_ratio = 1.2f;
    rm::ArmorPoseReject pwhy;
    check(rm::target_filter_pose(pm, tc.armor, tc, &pwhy), "target_filter：6.5m 对 armor 应放行");
    check(!rm::target_filter_pose(pm, tc.green_tape, tc, &pwhy),
          "target_filter：6.5m 对 green_tape（上限 6.0m）应拒绝");
    check(pwhy == rm::ArmorPoseReject::kDepth, "target_filter：green_tape 深度拒绝理由不对");
    check(rm::target_filter_pose(pm, tc.dot_matrix, tc, &pwhy), "target_filter：6.5m 对 dot_matrix 应放行");

    // depth=0.18m：green_tape（≥0.15）放行；armor（<0.30）与 dot_matrix（<0.20）拒绝
    pm.depth = 0.18f;
    check(!rm::target_filter_pose(pm, tc.armor, tc, &pwhy), "target_filter：0.18m 对 armor 应拒绝");
    check(rm::target_filter_pose(pm, tc.green_tape, tc, &pwhy), "target_filter：0.18m 对 green_tape 应放行");
    check(!rm::target_filter_pose(pm, tc.dot_matrix, tc, &pwhy), "target_filter：0.18m 对 dot_matrix 应拒绝");
    pm.depth = 3.f;

    // 重投影上限：50px 时仅 green_tape（≤120px）放行；armor（≤8）/dot_matrix（≤20）拒绝；130px 时 green_tape 也拒绝
    pm.reproj_px = 50.f;
    check(!rm::target_filter_pose(pm, tc.armor, tc, &pwhy), "target_filter：reproj 50px 对 armor 应拒绝");
    check(rm::target_filter_pose(pm, tc.green_tape, tc, &pwhy), "target_filter：reproj 50px 对 green_tape 应放行");
    check(!rm::target_filter_pose(pm, tc.dot_matrix, tc, &pwhy), "target_filter：reproj 50px 对 dot_matrix 应拒绝");
    pm.reproj_px = 130.f;
    check(!rm::target_filter_pose(pm, tc.green_tape, tc, &pwhy),
          "target_filter：reproj 130px 对 green_tape（上限 120px）应拒绝");
    check(pwhy == rm::ArmorPoseReject::kReproj, "target_filter：green_tape 重投影拒绝理由不对");
    pm.reproj_px = 1.f;

    // 两支深度比：9 倍对三个目标都拒绝（branch_depth_ratio=3.0）
    pm.branch_ratio = 9.f;
    check(!rm::target_filter_pose(pm, tc.green_tape, tc, &pwhy),
          "target_filter：branch 9 对 green_tape 应拒绝");
    check(pwhy == rm::ArmorPoseReject::kBranch, "target_filter：green_tape 分支深度比拒绝理由不对");
    pm.branch_ratio = 1.2f;

    // (j) 正面朝向每目标独立：背面解 green_tape 放行（require_front_facing=false），
    //     armor/dot_matrix 要求发光面朝向相机，拒绝
    pm.face_dot = -0.9f;
    check(!rm::target_filter_pose(pm, tc.armor, tc, &pwhy), "target_filter：背面解对 armor 应拒绝");
    check(pwhy == rm::ArmorPoseReject::kBackFacing, "target_filter：armor 背面理由不对");
    check(rm::target_filter_pose(pm, tc.green_tape, tc, &pwhy),
          "target_filter：背面解对 green_tape 应放行");
    check(!rm::target_filter_pose(pm, tc.dot_matrix, tc, &pwhy),
          "target_filter：背面解对 dot_matrix 应拒绝");
    pm.face_dot = 0.8f;

    // (k) 总开关关掉：极扁/极小都放行
    rm::TargetFilterConfig off = tc;
    off.enabled = false;
    float crazy[8] = {10, 10, 10, 11, 1000, 11, 1000, 10};   // 高 1px、aspect≈990
    check(rm::target_filter_quad(crazy, off.dot_matrix, off, &m, &why, image_area),
          "target_filter：总开关关闭时应全部放行");
  }

  std::printf("\n通过 %d，失败 %d\n", g_pass, g_fail);
  return g_fail == 0 ? 0 : 1;
}
