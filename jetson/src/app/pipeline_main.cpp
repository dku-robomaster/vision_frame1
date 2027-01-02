// pipeline_main.cpp —— P4 收尾：基于 UMT 的多线程管线
//
// 线程划分（P4 先跑三线程，predict/io 留给 P5）：
//
//   [sensors]   相机取帧 → clone → publish "frames"
//                  ↓
//   [detection] 订阅 frames → 默认检测器（OWL-ViT 提案 + OpenCV 装甲板精修）→ publish "dets"
//                  ↓
//   [overlay]   订阅 dets → 画框 → 显示/存图 + 统计
//
// 为什么采集线程要 clone：相机（MVS）复用同一块 buf_，不 clone 的话检测线程
// 拿到的可能是被下一帧覆盖过的数据。cv::Mat 的 clone 是 4.6 MB 一次 memcpy，
// 1440×1080@30fps ≈ 140 MB/s，Orin Nano 完全吃得下。
//
// 用法：
//   ./rm_pipeline --camera --seconds 5
//   ./rm_pipeline --camera --seconds 10 --display --our-color red
//   ./rm_pipeline --source ~/owlvit/100.jpg --seconds 3 --mode bench
//   ./rm_pipeline --source ~/owlvit/ref_dot_matrix.jpg --seconds 1 --mode test --target dot_matrix
//   ./rm_pipeline --source ~/owlvit/100.jpg --seconds 1 --mode bench --target armor
//   ./rm_pipeline --camera --seconds 0            # 一直运行，Ctrl+C 退出
//   默认（YAML）：runtime.mode=test + model.prompt_mode=dot_matrix（点阵屏）；
//   --target armor|green_tape|dot_matrix 临时切换检测目标，--prompt-index N 固定提示词行（覆盖自动切行）；
//   green_tape（绿色电工胶带目标）只允许 --mode test，其他模式启动前报错并非零退出。
//
// 运行期阵营与配置：
//   电控 ec_to_vision.self_color（0=红 1=蓝）由 io 线程写入原子变量 g_our_color；
//   predict 线程每帧 aimer.set_ours(cur_ours)，并在送 Aimer 前只保留敌方检测
//   （同色/未知颜色不进 PnP/EKF/云台）；overlay 也只画敌方框。
//   armor 蓝 BS(6)/红 RS(13)，未知丢弃；dot_matrix 按 LED 颜色分类，蓝屏 BS(6)/红屏 RS(13)，
//   与 armor 一样按 class 颜色与所选阵营 is_enemy 过滤/映射板号（我方红打蓝 BS，我方蓝打红 RS；
//   Aimer::step 内同样执行 is_enemy）。只有 green_tape 不做颜色分类、固定 BS(6) 且颜色无关：
//   predict 全部送入 Aimer，overlay 画全部框/角点。
//   --our-color 显式指定时固定阵营（测试/bench 用），不再被电控改写。
//   dot_matrix 自动提示词：未显式给 --prompt-index / RM_OWL_PROMPT_INDEX 时，detection 线程
//   在提交每帧前读取 g_our_color，我方红→敌方蓝→row 0 (Blue prompt)，我方蓝→敌方红→row 1
//   (Red prompt)。换行前先收完在途帧（collect_async），同一帧不会用错文本 embedding；显式
//   指定索引时固定该行，不随阵营变化。armor/green_tape 只有 row 0，无切换。
//   当前 --config 路径经 RM_OWL_CONFIG 交给检测器（在 module->load 之前设置）。
#include <opencv2/opencv.hpp>

#include <atomic>
#include <csignal>
#include <cmath>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <filesystem>
#include <thread>
#include <vector>

#include "aimer.hpp"
#include "armor_filter.hpp"
#include "angle_solver.hpp"
#include "assist.hpp"
#include "config.hpp"
#include "gun_rate_estimator.hpp"
#include "messages.hpp"
#include "runtime.hpp"
#include "transport.hpp"
#include "camera.hpp"
#include "pipeline_msgs.hpp"
#include "detector.hpp"
#include "owl_detector.hpp"
#include "types.h"
#include "umt/umt.hpp"

namespace {

double now_ms() {
  using namespace std::chrono;
  return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

std::atomic<bool> g_running{true};
// Ctrl+C / SIGTERM：置 g_running=false，让各线程正常收尾（seconds<=0 常驻模式用）
void handle_stop_signal(int) { g_running.store(false); }
// 裁判系统弹速（由 C 板转发；0 = 没有有效值，用配置里的默认 22 m/s）
std::atomic<float> g_v0_override{0.0f};
std::atomic<int> g_ec_mode{2};       // C 板回传的档位（0=OFF 1=ASSIST 2=AUTO）；默认 2，没收到 C 板帧时保持原自瞄行为
// 我方阵营（TeamColor 整型值；运行期由电控 ec_to_vision.self_color 更新）。
// 初值在 main 里取 aimer.ours（或 --our-color）；predict/overlay 每帧 load。
std::atomic<int> g_our_color{static_cast<int>(rm::TeamColor::kRed)};
// --our-color 显式指定时 = 测试强制覆盖：io 线程不再用 ec self_color 改写阵营。
std::atomic<bool> g_our_color_forced{false};
// ec self_color 非 0/1 只告警一次，避免每帧刷屏。
std::atomic<bool> g_self_color_warned{false};
// C 板回传的相机自运动量（相机自运动补偿用）。
// 视觉只能测目标在**相机系**里的运动，相机自己动的那一份只能靠电控给：
//   瞄准方向 ∝ q(t_hit) + v_cam · t_flight
// 收到 ec_to_vision 就更新；解算线程每次解算时读。
std::atomic<float> g_cam_vx{0.f};   // 相机/枪口实际平动速度（相机系，m/s）
std::atomic<float> g_cam_vy{0.f};
std::atomic<float> g_cam_vz{0.f};
// 云台/相机角速度估计（rad/s，相机系：x=pitch 抬头正，y=yaw 右正）。
// 由 io 线程对 gun_yaw_deg/gun_pitch_deg 到达时刻差分 + 低通得到；预测线程读。
std::atomic<float> g_gun_rate_x{0.f};
std::atomic<float> g_gun_rate_y{0.f};
// 最近一次收到 ec_to_vision 的视觉时钟时刻（ms）；角速度新鲜度判断用。
std::atomic<double> g_ec_last_rx_ms{-1.0};
// 收到过有效的电控数据没有
std::atomic<bool> g_ec_data_valid{false};
// 辅助瞄准标记的像素坐标（overlay 线程算完写、io 线程读）
std::atomic<float> g_mark_aim[2] = {{0.f}, {0.f}};
std::atomic<float> g_mark_drop[2] = {{0.f}, {0.f}};
std::atomic<float> g_mark_tgt[2] = {{0.f}, {0.f}};
// 裁判/图传相机画面里的三个像素坐标（overlay 线程用裁判外参+内参投影后写，io 线程读，
// 填进 assist_to_ec 的 px_frame=1 那一版）。默认 -1 = 还没投过/投不到画面。
std::atomic<float> g_ref_aim[2] = {{-1.f}, {-1.f}};
std::atomic<float> g_ref_drop[2] = {{-1.f}, {-1.f}};
std::atomic<float> g_ref_tgt[2] = {{-1.f}, {-1.f}};
std::atomic<float> g_last_flight_ms{0.f};
// 视觉此刻的几何开火提示（1/0）：io 线程用最新 AssistMsg + 云台角算出的 geo_hit 与
// cmd.shoot_flag 取与，和 vision_to_ec.fire_ready 同一个值；debug_frame.fire_ready 读它，
// 保证 PC 复盘看到的值与发给 C 板的一致。mode 0 / 无目标 / cmd 过期时为 0。
std::atomic<uint8_t> g_fire_ready{0};
// 标记是否算出来了（没有目标/还没算过时为 false）。
// io 线程发 assist 帧时用它：valid=1 但坐标还是 0 的话，
// 操作手端会往画面左上角画一个假标记。
std::atomic<bool> g_marks_valid{false};
// 实际画面的宽高（assist 帧里要报"这些坐标是按多大的图算的"）。
// 注意用**实际帧**的尺寸，不是配置里的 camera.width——离线视频可能不是 1440×1080。
std::atomic<int> g_frame_w{0};
std::atomic<int> g_frame_h{0};

// 简单的延迟直方（只记 ms，取 p50/p95）
class Latency {
 public:
  void add(double v) {
    std::lock_guard<std::mutex> lk(m_);
    v_.push_back(v);
  }
  void summary(const char* name) const {
    std::vector<double> c;
    {
      std::lock_guard<std::mutex> lk(m_);
      c = v_;
    }
    if (c.empty()) {
      std::printf("  %-22s 无样本\n", name);
      return;
    }
    std::sort(c.begin(), c.end());
    const double p50 = c[c.size() / 2];
    const double p95 = c[static_cast<size_t>(c.size() * 0.95) < c.size()
                             ? static_cast<size_t>(c.size() * 0.95) : c.size() - 1];
    std::printf("  %-22s p50 %6.2f ms   p95 %6.2f ms   n=%zu\n", name, p50, p95, c.size());
  }

 private:
  mutable std::mutex m_;
  std::vector<double> v_;
};

}  // namespace

int main(int argc, char** argv) {
  std::string engine = "models/encoder_512_fp16.engine";
  std::string source;
  std::string our_color;            // 空 = 用配置文件里的 aimer.ours
  std::string config_path = "config/rm_config.yaml";   // 参数总源
  std::string protocol_path = "config/protocol.yaml";   // 帧格式定义
  std::string mode_override;  // 运行模式：test / stream / competition / bench（空 = 用配置里的）
  std::string target_override;  // 检测目标：armor / green_tape / dot_matrix（空 = 用环境变量或配置里的）
  int prompt_index = 0;         // --prompt-index N：覆盖 YAML model.prompt（未给 = 用配置）
  // 监看通道（transport.debug）的临时覆盖：PC 的 IP 会变，命令行给一次就行
  std::string dbg_host, dbg_port;
  bool use_camera = false;
  bool display = false;
  double display_scale = 0.5;
  double seconds = 5.0;
  float conf = 0.25f;
  int skip_overlay = 0;
  std::string save_dir;      // P8：合成画面输出目录（图传路线一的出口）
  int save_every = 1;
  // 命令行给过的选项记下来：没给的用配置文件里的值（配置是总源，命令行只是临时覆盖）
  bool cli_engine = false, cli_seconds = false, cli_conf = false;
  bool cli_target = false, cli_prompt_index = false;
  bool cli_display = false, cli_display_scale = false;
  bool cli_save_dir = false, cli_save_every = false;

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&](const char* what) -> std::string {
      if (i + 1 >= argc) { std::cerr << "[error] " << what << " 缺参数" << std::endl; std::exit(2); }
      return argv[++i];
    };
    if (a == "--engine") { engine = next("--engine"); cli_engine = true; }
    else if (a == "--source") source = next("--source");
    else if (a == "--our-color") our_color = next("--our-color");
    else if (a == "--config") config_path = next("--config");
    else if (a == "--protocol") protocol_path = next("--protocol");
    else if (a == "--mode") mode_override = next("--mode");
    else if (a == "--target") { target_override = next("--target"); cli_target = true; }
    else if (a == "--prompt-index") {
      try {
        prompt_index = std::stoi(next("--prompt-index"));
      } catch (const std::exception&) {
        std::cerr << "[error] --prompt-index 需要整数" << std::endl;
        return 2;
      }
      cli_prompt_index = true;
    }
    else if (a == "--pc-ip") dbg_host = next("--pc-ip");
    else if (a == "--pc-port") dbg_port = next("--pc-port");
    else if (a == "--seconds") { seconds = std::stod(next("--seconds")); cli_seconds = true; }
    else if (a == "--conf") { conf = std::stof(next("--conf")); cli_conf = true; }
    else if (a == "--display-scale") {
      display_scale = std::stod(next("--display-scale")); cli_display_scale = true;
    }
    else if (a == "--skip-overlay") skip_overlay = std::stoi(next("--skip-overlay"));
    else if (a == "--save-dir") { save_dir = next("--save-dir"); cli_save_dir = true; }
    else if (a == "--save-every") { save_every = std::stoi(next("--save-every")); cli_save_every = true; }
    else if (a == "--display") { display = true; cli_display = true; }
    else if (a == "--camera") use_camera = true;
    else { std::cerr << "[error] 未知参数 " << a << std::endl; return 2; }
  }
  if (!use_camera && source.empty()) {
    std::cerr << "用法: " << argv[0]
              << " [--engine <owl engine，默认读 config model.engine>] (--camera | --source <图|目录|视频>) [--seconds 5]"
                 " [--display] [--our-color red|blue]"
                 " [--config config/rm_config.yaml] [--protocol config/protocol.yaml]"
                 " [--mode test|stream|competition|bench]"
                 " [--target armor|green_tape|dot_matrix] [--prompt-index N]"
                 " [--pc-ip <PC 的 IP>] [--pc-port 5600]"
              << " [--seconds 0 表示一直运行到 Ctrl+C；>0 跑对应秒数]"
              << "\n        默认：检测目标 dot_matrix + 运行模式 test；green_tape（绿色电工胶带目标）只允许 --mode test"
              << std::endl;
    return 2;
  }
  std::signal(SIGINT, handle_stop_signal);
  std::signal(SIGTERM, handle_stop_signal);

  // ---- 参数总源：所有模块都从这一个文件读 ----
  rm::cfg::Config rcfg;
  if (!rcfg.load(config_path)) {
    std::cerr << "[error] 读不到配置 " << config_path << "：" << rcfg.error() << std::endl;
    return 1;
  }
  std::printf("[config] %s\n", config_path.c_str());

  // ---- 运行模式：决定"要不要往 PC 发、要不要存图" ----
  // 比赛模式只和 C 板通信；台架模式不往外发；test 模式全部按配置文件走。
  const rm::RuntimeSettings rt = rm::resolve_runtime(rcfg, mode_override);
  rt.print_banner(config_path);

  // ---- 命令行没给的选项，用配置文件里的值 ----
  // 参数总源是"约定的唯一入口"：命令行只是临时覆盖，不是主入口。
  // 注意这里**一律先读一遍**再决定用谁的 —— 只有读过的键才不会被
  // 下面的"没人读的键"诊断误报（哪怕命令行覆盖了它）。
  {
    const std::string v_engine = rcfg.get_string("model.engine", engine);
    const double v_conf = rcfg.get_double("model.conf_thres", conf);
    const double v_seconds = rcfg.get_double("pipeline.seconds", seconds);
    const bool v_display = rcfg.get_bool("pipeline.display", display);
    const double v_dscale = rcfg.get_double("pipeline.display_scale", display_scale);
    const std::string v_savedir = rcfg.get_string("pipeline.save_dir", save_dir);
    const int v_saveevery = rcfg.get_int("pipeline.save_every", save_every);
    if (!cli_engine) engine = v_engine;
    if (!cli_conf) conf = static_cast<float>(v_conf);
    if (!cli_seconds) seconds = v_seconds;
    if (!cli_display) display = v_display;
    if (!cli_display_scale) display_scale = v_dscale;
    if (!cli_save_dir) save_dir = v_savedir;
    if (!cli_save_every) save_every = v_saveevery;
  }

  // ---- 检测目标（--target > RM_OWL_TARGET > YAML model.prompt_mode）----
  // 在打开相机 / 加载 engine / 打开数据链路之前完成全部校验，尤其是 green_tape 只允许 test 模式的规则。
  // 这里把三个目标的提示词和阈值都读一遍，既做校验也保证启动诊断不把未选目标的键误报成冗余。
  const std::string y_prompt_mode = rcfg.get_string("model.prompt_mode", "dot_matrix");
  const int y_prompt_index = rcfg.get_int("model.prompt", 0);
  const double y_thr_armor = rcfg.get_double("model.thresholds.armor", 0.085);
  const double y_thr_green = rcfg.get_double("model.thresholds.green_tape", 0.020);
  const double y_thr_dot = rcfg.get_double("model.thresholds.dot_matrix", 0.045);
  const std::vector<std::string> y_prompts_armor = rcfg.get_strings("model.prompts.armor");
  const std::vector<std::string> y_prompts_green = rcfg.get_strings("model.prompts.green_tape");
  const std::vector<std::string> y_prompts_dot = rcfg.get_strings("model.prompts.dot_matrix");
  auto is_valid_target = [](const std::string& t) {
    return t == "armor" || t == "green_tape" || t == "dot_matrix";
  };
  const char* env_target = std::getenv("RM_OWL_TARGET");
  const std::string effective_target =
      cli_target ? target_override
                 : ((env_target && *env_target) ? std::string(env_target) : y_prompt_mode);
  if (!is_valid_target(effective_target)) {
    std::cerr << "[error] 未知检测目标 target=" << effective_target
              << "（有效值：armor / green_tape / dot_matrix）" << std::endl;
    return 2;
  }
  // 仅 green_tape 颜色无关：不做颜色分类，固定输出 BS(class 6)，不按 class 颜色过滤。
  // armor 与 dot_matrix 都按 class 颜色 + 所选阵营过滤（dot_matrix 蓝屏 BS(6)/红屏 RS(13)）。
  const bool color_agnostic_target = (effective_target == "green_tape");
  const size_t group_size = effective_target == "armor"
                                ? y_prompts_armor.size()
                                : (effective_target == "green_tape" ? y_prompts_green.size()
                                                                    : y_prompts_dot.size());
  const double target_thr = effective_target == "armor"
                                ? y_thr_armor
                                : (effective_target == "green_tape" ? y_thr_green : y_thr_dot);
  if (group_size == 0) {
    std::cerr << "[error] model.prompts." << effective_target << " 为空或缺失：" << config_path
              << std::endl;
    return 2;
  }
  const size_t expected_group_size = (effective_target == "dot_matrix") ? 2u : 1u;
  if (group_size != expected_group_size) {
    std::cerr << "[error] model.prompts." << effective_target << " 有 " << group_size
              << " 条，但 " << effective_target
              << (effective_target == "dot_matrix"
                      ? " 必须恰好 2 条（0=Blue LED，1=Red LED）"
                      : " 必须恰好 1 条")
              << "：" << config_path << std::endl;
    return 2;
  }
  const char* env_prompt_idx = std::getenv("RM_OWL_PROMPT_INDEX");
  const bool prompt_explicit = cli_prompt_index || (env_prompt_idx && *env_prompt_idx);
  int effective_prompt = y_prompt_index;
  if (cli_prompt_index) {
    effective_prompt = prompt_index;
  } else if (env_prompt_idx && *env_prompt_idx) {
    char* end = nullptr;
    const long v = std::strtol(env_prompt_idx, &end, 10);
    if (!end || *end != '\0' || v < -100000 || v > 100000) {
      std::cerr << "[error] RM_OWL_PROMPT_INDEX=" << env_prompt_idx << " 非法（需要整数）"
                << std::endl;
      return 2;
    }
    effective_prompt = static_cast<int>(v);
  }
  if (effective_prompt < 0 || static_cast<size_t>(effective_prompt) >= group_size) {
    std::cerr << "[error] 提示词索引 " << effective_prompt
              << "（--prompt-index / model.prompt）越界：" << effective_target << " 组有效范围 0.."
              << (group_size - 1) << "，共 " << group_size << " 条" << std::endl;
    return 2;
  }
  if (!std::isfinite(target_thr) || target_thr <= 0.0 || target_thr >= 1.0) {
    std::cerr << "[error] model.thresholds." << effective_target << "=" << target_thr
              << " 非法（必须在 (0,1) 内）" << std::endl;
    return 2;
  }
  // 规则：绿色电工胶带目标（green_tape）只允许 test 运行模式；其他模式禁止运行并立即报错退出。
  if (effective_target == "green_tape" && rt.mode != rm::RunMode::kTest) {
    std::cerr << "[error] 非法运行组合：检测目标 target=green_tape（绿色电工胶带目标）只允许 --mode test，"
              << "当前 --mode " << rm::run_mode_name(rt.mode) << "（运行模式 "
              << rm::run_mode_name(rt.mode)
              << "）禁止检测绿色电工胶带目标；请改用 --mode test，或换成 --target armor / dot_matrix"
              << std::endl;
    return 2;
  }
  const char* prompt_mode_note =
      prompt_explicit ? "fixed(--prompt-index/RM_OWL_PROMPT_INDEX)"
                      : ((effective_target == "dot_matrix") ? "auto(按我方阵营切敌方颜色)"
                                                             : "single-row");
  if (effective_target == "green_tape") {
    // green_tape：HSV 几何候选 → ROI → OWL prompt 评分确认（阈值 0.020），通过才亚像素精修输出 BS(6)。
    std::printf("[target] 检测目标=%s  提示词=%d（第 %d/%zu 条）  阈值=%.3f"
                "（green_tape HSV 候选→ROI→OWL prompt 评分确认，阈值 0.020，通过才亚像素精修输出 BS(6)）  运行模式=%s  提示词模式=%s\n",
                effective_target.c_str(), effective_prompt, effective_prompt + 1, group_size,
                target_thr, rm::run_mode_name(rt.mode), prompt_mode_note);
  } else {
    std::printf("[target] 检测目标=%s  提示词=%d（第 %d/%zu 条）  阈值=%.3f  "
                "实际阈值=max(%.3f, %.3f)=%.3f  运行模式=%s  提示词模式=%s\n",
                effective_target.c_str(), effective_prompt, effective_prompt + 1, group_size,
                target_thr, target_thr, conf, std::max(target_thr, static_cast<double>(conf)),
                rm::run_mode_name(rt.mode), prompt_mode_note);
  }
  if (effective_target == "dot_matrix") {
    if (prompt_explicit) {
      std::printf("[owl][camp] 显式固定 prompt row=%d（%s），不随阵营切换\n", effective_prompt,
                  effective_prompt == 0 ? "Blue" : "Red");
    } else {
      std::printf("[owl][camp] dot_matrix 自动切行：我方红→敌方蓝→row0(Blue)，"
                  "我方蓝→敌方红→row1(Red)\n");
    }
  }
  if (cli_target) setenv("RM_OWL_TARGET", effective_target.c_str(), 1);
  if (cli_prompt_index) {
    const std::string idx_s = std::to_string(effective_prompt);
    setenv("RM_OWL_PROMPT_INDEX", idx_s.c_str(), 1);
  }
  display = display && rt.display;
  // 比赛模式不落盘（SD 卡在赛场上写坏是常事）；其它模式按配置文件。
  // test 模式下显式给 --save-dir 也视作开启落盘（配置 pipeline.save_dir 为空时命令行覆盖仍生效）。
  const bool cli_test_save =
      (rt.mode == rm::RunMode::kTest) && cli_save_dir && !save_dir.empty();
  const bool do_save = (rt.save_images || cli_test_save) && !save_dir.empty();

  // 相机分辨率：assist 帧里要告诉操作手"这些坐标是按多大的图算的"
  const int cam_w = rcfg.get_int("camera.width", 1440);
  const int cam_h = rcfg.get_int("camera.height", 1080);
  // 标定时的图像尺寸：输入帧和它不一致时要按比例缩放内参
  const int calib_w = rcfg.get_int("intrinsics.image_width", cam_w);
  const int calib_h = rcfg.get_int("intrinsics.image_height", cam_h);

  // ---- 相机自运动补偿用的底盘数据 ----
  // 真值来自 **C 板回传**（ec_to_vision 帧），不是这份配置 ——
  // 相机自己的速度是运行时数据，配置里放的是"用不用它"的开关和兜底值。
  // io 线程收到电控的帧后更新 g_chassis_*，解算线程在这里读。
  // 电控还没回传时，就用配置里的兜底值（默认 0 = 当作"相机不动"）。
  const bool cam_motion_valid = rcfg.get_bool("camera_motion.valid", false);
  // 云台角速度估计/转动补偿参数（gun_yaw/pitch 差分见 io 线程）
  const bool angular_compensation = rcfg.get_bool("camera_motion.angular_compensation", false);
  const double gun_rate_alpha = rcfg.get_double("camera_motion.gun_rate_alpha", 0.5);
  const double gun_rate_max_deg_s = rcfg.get_double("camera_motion.gun_rate_max_deg_s", 720.0);
  const double gun_rate_ec_timeout_ms = rcfg.get_double("camera_motion.ec_timeout_ms", 250.0);
  const double gun_rate_angle_jump_deg = rcfg.get_double("camera_motion.angle_jump_deg", 45.0);
  // 操作手辅助显示的额外提前量（ms）：只加到操作手看到的绿环/预测目标点
  // （AssistMsg::tgt_react_cam），默认 0 = 与火控预测命中点相同；不改自动瞄准角，
  // 也不进 fire_ready / will_hit（那两个是机器按“此刻开火、出膛命中”算的几何判定）。
  const double operator_reaction_ms =
      std::max(0.0, rcfg.get_double("assist.operator_reaction_ms", 0.0));

  // ---- 共享资源（推理器只有一份，detection 线程独占使用）----
  // 检测器（OWL-ViT）也读统一配置：把当前 --config 路径经 RM_OWL_CONFIG 交给它，
  // 保证给了自定义配置时 model.prompt_mode/prompts.<target>/prompt/thresholds.<target>
  // 也从同一份参数总源里读，而不是退回默认的 config/rm_config.yaml。必须在 load() 之前设置。
  setenv("RM_OWL_CONFIG", config_path.c_str(), 1);
  std::shared_ptr<rm::Detector> module = rm::make_default_detector();
  if (!module || !module->load(engine)) return 1;

  rm::DetectOptions opt;
  opt.conf_thres = conf;
  opt.iou_thres = static_cast<float>(rcfg.get_double("model.nms_iou", opt.iou_thres));
  opt.input_w = rcfg.get_int("model.input_size", opt.input_w);
  opt.input_h = opt.input_w;
  opt.num_classes = rcfg.get_int("model.num_classes", opt.num_classes);

  rm::ThreadStats st_sens, st_det, st_ovl;
  Latency lat_grab, lat_infer, lat_e2e, lat_age, lat_pre, lat_post;

  // ★ publisher 必须在起线程之前建好。
  //   UMT 的 Subscriber 在绑定那一刻如果消息上没有 publisher，pop_for 会抛
  //   MessageError_Stopped（"no publisher on this message"）——如果像写普通队列那样
  //   在 catch(...) 里 break，检测线程会在第一帧之前就退出（实测踩到：采集 127 帧、
  //   检测 0 帧）。这里三个 publisher 都提前创建，subs 循环里再把 Stopped 当「还没就绪」重试。
  umt::Publisher<rm::FrameMsg> pub_frames("frames");
  umt::Publisher<rm::DetsMsg> pub_dets("dets");
  umt::Publisher<rm::TargetCmd> pub_cmd("cmd");     // 目标解算结果直接下发
  umt::Publisher<rm::AssistMsg> pub_assist("assist"); // P8：辅助瞄准标记数据
  // 合成画面：overlay 线程画完 → 图像线程编码成 JPEG 发给 PC（只在 test 模式）
  umt::Publisher<rm::CanvasMsg> pub_canvas("canvas");

  // ---- P5：目标状态估计与决策 ----
  rm::AimerConfig acfg = rm::load_aimer_config(rcfg);
  if (!our_color.empty()) acfg.ours = rm::parse_team_color(our_color);
  // 运行期我方阵营：初值取配置 aimer.ours（--our-color 给定时用命令行值）；
  // 之后 io 线程收到电控 ec_to_vision.self_color 就更新 g_our_color，
  // predict / overlay 每帧读它（不再有固定的 const ours）。
  const bool our_color_forced = !our_color.empty();
  g_our_color.store(static_cast<int>(acfg.ours));
  g_our_color_forced.store(our_color_forced);
  std::printf("我方阵营：%s → %s（%s）\n",
              rm::team_color_name(acfg.ours),
              color_agnostic_target
                  ? "颜色无关目标（green_tape）不做颜色分类，固定 BS(6)，全部送入解算"
                  : (acfg.ours == rm::TeamColor::kRed ? "只保留敌方（蓝）装甲板"
                                                      : "只保留敌方（红）装甲板"),
              our_color_forced ? "--our-color 固定，忽略电控 self_color"
                               : "初值来自配置，运行时跟随电控 self_color");
  rm::Aimer aimer(acfg);
  // 误检过滤规则跟着当前检测目标走（armor/green_tape/dot_matrix）；Aimer 默认 target=armor
  // 只是给旧单测用的默认值，主循环必须与已校验过的 effective_target 对齐。
  aimer.set_target(effective_target);

  // P6：弹道与枪口外参
  rm::AngleSolver solver;
  solver.load(rcfg);
  const rm::SolverConfig scfg = solver.config();
  // 相机→枪口外参：辅助投影（红十字/绿环）的弹道起点和枪管方向都用它。
  // 全 0（默认）= 旧版"枪口与相机同轴"；填了外参就生效，不看 gun_camera_coaxial。
  rm::MuzzleExtrinsics muzzle_extr;
  muzzle_extr.x = scfg.x_off;
  muzzle_extr.y = scfg.y_off;
  muzzle_extr.z = scfg.z_off;
  muzzle_extr.yaw_deg = scfg.yaw_off_deg;
  muzzle_extr.pitch_deg = scfg.pitch_off_deg;

  // 裁判/图传相机（C 板 assist_to_ec 那路）：内参 + 相机→裁判相机外参。
  // 没有标定数据时用配置里的占位值（单位旋转、零平移、1280×720 占位内参），
  // 仍然走裁判相机投影并 px_frame=1；calibrated 只用于日志提示，不改变投影路径。
  rm::RefereeCameraConfig refcfg;
  refcfg.calibrated = rcfg.get_bool("referee_camera.calibrated", refcfg.calibrated);
  refcfg.img_w = rcfg.get_int("referee_camera.img_w", refcfg.img_w);
  refcfg.img_h = rcfg.get_int("referee_camera.img_h", refcfg.img_h);
  refcfg.fx = rcfg.get_double("referee_camera.fx", refcfg.fx);
  refcfg.fy = rcfg.get_double("referee_camera.fy", refcfg.fy);
  refcfg.cx = rcfg.get_double("referee_camera.cx", refcfg.cx);
  refcfg.cy = rcfg.get_double("referee_camera.cy", refcfg.cy);
  refcfg.k1 = rcfg.get_double("referee_camera.k1", refcfg.k1);
  refcfg.k2 = rcfg.get_double("referee_camera.k2", refcfg.k2);
  refcfg.p1 = rcfg.get_double("referee_camera.p1", refcfg.p1);
  refcfg.p2 = rcfg.get_double("referee_camera.p2", refcfg.p2);
  refcfg.k3 = rcfg.get_double("referee_camera.k3", refcfg.k3);
  refcfg.x_off = rcfg.get_double("referee_camera.x_off", refcfg.x_off);
  refcfg.y_off = rcfg.get_double("referee_camera.y_off", refcfg.y_off);
  refcfg.z_off = rcfg.get_double("referee_camera.z_off", refcfg.z_off);
  refcfg.yaw_off_deg = rcfg.get_double("referee_camera.yaw_off_deg", refcfg.yaw_off_deg);
  refcfg.pitch_off_deg = rcfg.get_double("referee_camera.pitch_off_deg", refcfg.pitch_off_deg);
  refcfg.roll_off_deg = rcfg.get_double("referee_camera.roll_off_deg", refcfg.roll_off_deg);
  if (!refcfg.calibrated) {
    std::printf("[referee_cam] ⚠ calibrated=false：用占位外参（单位旋转/零平移）和占位内参"
                "（%dx%d fx=%.1f fy=%.1f cx=%.1f cy=%.1f）投影，assist_to_ec.px_frame=1；"
                "标定后填 referee_camera.* 再改 calibrated: true\n",
                refcfg.img_w, refcfg.img_h, refcfg.fx, refcfg.fy, refcfg.cx, refcfg.cy);
  } else {
    std::printf("[referee_cam] calibrated=true：%dx%d fx=%.1f fy=%.1f cx=%.1f cy=%.1f，"
                "C=(%.3f, %.3f, %.3f) m，yaw=%.2f° pitch=%.2f° roll=%.2f°，"
                "assist_to_ec.px_frame=1\n",
                refcfg.img_w, refcfg.img_h, refcfg.fx, refcfg.fy, refcfg.cx, refcfg.cy,
                refcfg.x_off, refcfg.y_off, refcfg.z_off, refcfg.yaw_off_deg,
                refcfg.pitch_off_deg, refcfg.roll_off_deg);
  }

  // 相机参数
  const rm::CameraConfig camcfg = rm::load_camera_config(rcfg);
  std::printf("[solver] v0=%.1f m/s  k1=%.2e /m  延迟 视觉%.0f+通信%.0f+发射%.0f ms\n",
              scfg.ball.v0, scfg.ball.k1, scfg.ball.vision_delay_ms,
              scfg.ball.comm_delay_ms, scfg.ball.shoot_delay_ms);
  std::printf("[assist] operator_reaction_ms=%.1f ms（只加到操作手绿环/预测点，fire_ready/will_hit 不加）\n",
              operator_reaction_ms);
  std::printf("[aimer] 物点 %.1f×%.1f mm，我方=%s，切板迟滞 %.0f°，外推 %d 帧\n",
              acfg.armor_half_w * 2000, acfg.armor_half_h * 2000,
              (acfg.ours == rm::TeamColor::kRed ? "红" : "蓝"),
              acfg.switch_deg, acfg.extrapolate_frames);

  // ---- 帧格式定义（protocol.yaml）----  
  std::map<std::string, rm::tx::Schema> schemas;
  {
    rm::cfg::Config pconf;
    if (pconf.load(protocol_path)) {
      schemas = rm::tx::load_schemas(pconf);
      std::printf("[protocol] %s：%zu 个定义（帧 + 变长记录）\n", protocol_path.c_str(), schemas.size());
    } else {
      std::cerr << "[error] 读不到协议文件 " << protocol_path << "：" << pconf.error() << std::endl;
      return 1;
    }
  }

  // ---- 数据链路 ----
  const rm::tx::LinkConfig ec_lc = rm::tx::load_link_config(rcfg, "ec");
  rm::tx::LinkConfig db_lc = rm::tx::load_link_config(rcfg, "debug");
  // 命令行临时覆盖监看通道的目标。PC 的 IP 由 DHCP 分、会变，每次改配置很烦；
  // 只要命令行指名了 PC，就理解为"这一轮要往 PC 发"，不用先去翻配置文件。
  if (!dbg_host.empty() || !dbg_port.empty()) {
    db_lc.enabled = true;
    db_lc.mode = "udp";
  }
  if (!dbg_host.empty()) db_lc.udp_host = dbg_host;
  if (!dbg_port.empty()) db_lc.udp_port = std::stoi(dbg_port);

  std::unique_ptr<rm::tx::Channel> ec_ch, db_ch;
  // C 板链路走 CAN（SocketCAN 0x310/0x311 分片）或旧串口；file 只用于离线复盘
  // （写字节流，不连硬件）。UDP 是**监看通道**专用的，别拿它冒充电控链路。
  const bool ec_mode_ok = (ec_lc.mode != "udp");
  if (ec_lc.enabled && rt.send_to_ec && !ec_mode_ok) {
    std::cerr << "[io] transport.ec.mode = udp：C 板链路不支持 UDP，本轮不发电控帧\n";
    std::cerr << "     C 板走 can（SocketCAN，如 can0）或 serial，离线复盘走 file。\n";
    std::cerr << "     要在 PC 上看画面请用 --mode stream，那条走 transport.debug。\n";
  }
  if (ec_lc.enabled && rt.send_to_ec && ec_mode_ok) {
    ec_ch = rm::tx::make_link("ec", ec_lc);
    if (!ec_ch) {
      std::cerr << "[io] transport.ec.mode = " << ec_lc.mode
                << " 在当前平台不可用，本轮只打印不发送\n";
    } else if (!ec_ch->open()) {
      std::cerr << "[io] 电控链路打不开（设备 " << ec_lc.device << "），本轮只打印不发送\n";
      std::cerr << "     （模式 " << rm::run_mode_name(rt.mode)
                << "：连不上 C 板就没有云台指令，自瞄不会生效）\n";
      ec_ch.reset();
    } else {
      std::printf("[io] 电控链路 → %s（%s）\n", ec_lc.device.c_str(), ec_lc.mode.c_str());
    }
  }
  if (db_lc.enabled && rt.send_to_pc) {
    db_ch = rm::tx::make_link("debug", db_lc);
    if (!db_ch->open()) {
      std::cerr << "[dbg] 调试链路打不开（" << db_lc.mode << "），本轮不发调试帧\n";
      db_ch.reset();
    }
  }

  // ---- 配置诊断：把"改了配置没反应"变成看得见的事 ----
  // 放在**所有模块都读过参数之后**：只有这时候才知道哪些键真的被读了。
  // （放在读参数之前查，所有键都会显示"没人读"，那是假报告。）
  {
    const auto missing = rcfg.missing_keys();
    const auto& other = rcfg.other_side_key_prefixes();
    std::vector<std::string> truly_unused;
    for (const auto& k : rcfg.unused_keys()) {
      bool skip = false;
      for (const auto& pre : other) {
        if (k.compare(0, pre.size(), pre) == 0) { skip = true; break; }
      }
      if (!skip) truly_unused.push_back(k);
    }
    if (!missing.empty()) {
      std::printf("[config] ⚠ 代码要用但文件里没有的键（已用默认值兜底）：\n");
      for (const auto& k : missing) std::printf("         %s\n", k.c_str());
    }
    if (!truly_unused.empty()) {
      std::printf("[config] ⚠ 文件里有、但没有任何程序会读的键（改了不会生效）：\n");
      for (const auto& k : truly_unused) std::printf("         %s\n", k.c_str());
      std::printf("         （其余未用键由 PC 端 Python 工具读取，属正常）\n");
    }
    if (missing.empty() && truly_unused.empty()) {
      std::printf("[config] 键全部对得上，无缺失、无冗余\n");
    }
  }

  // 是否把合成画面发给 PC：监看模式一定要发，test 模式按配置。
  // 比赛模式传不到这里（image_stream 被强制关），台架模式也不发。
  const bool send_images_now = rt.image_stream && db_lc.send_images;
  // 发给 PC 的监看画面是否用无叠加底图（PC viewer 按 debug_frame 数值坐标重画矢量）。
  // 本地 display / do_save 仍然用带 Jetson 叠加的 canvas，不受这个开关影响。
  const bool dbg_clean_base = db_lc.clean_base;
  // 监看模式是"我明确要看画面"，这时候没通道就得说出来，不能默默开着不发。
  // test 模式不抱怨：它本来就是"按配置走"，配置里没开调试通道是正常的。
  if (rt.mode == rm::RunMode::kStream && !db_ch) {
    std::cerr << "[dbg] 这个模式要往 PC 发画面，但监看通道没开：\n"
                 "       检查 rm_config.yaml 的 transport.debug 段（enabled: true、mode: udp），\n"
                 "       或者命令行直接给 PC 的地址：--pc-ip <PC 的 IP> --pc-port 5600\n";
  }
  if (send_images_now) {
    if (db_lc.mode == "udp") {
      std::printf("[dbg] 合成画面 → UDP %s:%d，%.1f fps，最长边缩到 %d 宽，"
                  "JPEG 质量 %d，单帧≤%d B（约 %.0f KB/s），底图=%s\n",
                  db_lc.udp_host.c_str(), db_lc.udp_port,
                  db_lc.image_fps, db_lc.image_max_width, db_lc.image_quality,
                  db_lc.image_max_bytes,
                  db_lc.image_fps * (db_lc.image_max_bytes > 0 ? db_lc.image_max_bytes : 40000) / 1024.0,
                  dbg_clean_base ? "无叠加以供PC矢量重画" : "Jetson已叠加");
    } else {
      std::printf("[dbg] 合成画面 → %s（不是 UDP）\n", db_lc.mode.c_str());
      std::printf("       画面请走 UDP：%s 带不动，image_fps 要降到 1 以下才能勉强看\n",
                  db_lc.mode == "serial" ? "串口" : "文件模式");
    }
  }

  rm::ThreadStats st_pred, st_io;
  // 电控帧实际发送统计（should_send 通过且 send 成功才计入；CAN/file/serial 通用）
  Latency lat_tx_gap;
  uint64_t tx_v2e_ok = 0, tx_assist_ok = 0;
  double tx_first_ms = 0.0, tx_last_ms = 0.0;
  Latency lat_predict, lat_target_age;
  std::atomic<int> n_valid_target{0};
  double total_hit_ms = 0.0;   // 命中时刻累计（predict 线程写）
  int n_solve = 0;
  double sum_distance = 0.0;   // 只有 predict 线程写，main 在 join 之后读，不必原子
  
  // ---- 线程 1：采集 ----
  std::thread th_sens([&]() {
    std::unique_ptr<rm::Camera> cam;
    if (use_camera) {
#ifdef RM_HAS_MVS
      cam = rm::make_mvs_camera(camcfg);
#else
      std::cerr << "[error] 没编入 MVS 支持" << std::endl;
      g_running = false;
      return;
#endif
    } else {
      cam = rm::make_file_camera(source);
    }
    if (!cam->open()) {
      g_running = false;
      return;
    }
    uint64_t seq = 0;
    int grab_fail = 0;
    while (g_running) {
      rm::Frame f;
      const double t0 = now_ms();
      if (!cam->grab(&f)) {
        ++st_sens.drop;
        // 相机线松/掉电后会一直 0x80000007；连续 5 次失败（约 5 s）就退出，
        // 交给 systemd Restart=always 重启，重新 open 相机并等 CAN 就绪。
        if (++grab_fail >= 5) {
          std::cerr << "[pipeline] 相机连续取帧失败 " << grab_fail
                    << " 次，退出等待服务重启重连" << std::endl;
          g_running = false;
          break;
        }
        continue;
      }
      grab_fail = 0;
      cv::Mat view(f.height, f.width, CV_8UC3, const_cast<uint8_t*>(f.data),
                   static_cast<size_t>(f.step));
      rm::FrameMsg msg;
      msg.img = view.clone();          // 相机缓冲会被覆盖，必须拷一份
      msg.ts_ms = static_cast<uint64_t>(now_ms());
      msg.seq = ++seq;
      if (st_sens.count == 0) st_sens.t_first_ms = now_ms();
      st_sens.t_last_ms = now_ms();
      ++st_sens.count;
      lat_grab.add(now_ms() - t0);
      pub_frames.push(msg);
    }
    cam->close();
  });

  // ---- 线程 2：检测 ----
  // 默认检测器是 OWL-ViT：TensorRT 推理 ~15.5 ms 是 GPU 硬上限，但 CPU 侧的预处理
  // (~2.4 ms) 和后处理 (~5-7 ms) 原本串行排在同一帧里，单线程同步 detect 只能到 ~49 fps。
  // 这里用 OwlDetector 的双槽异步流水：submit 一帧（预处理 + 入队 GPU）后立刻准备
  // 下一帧，GPU 忙的时候 CPU 做上一帧的后处理；单 worker 按提交顺序（FIFO）collect
  // 并发布 DetsMsg，seq/ts 严格保持帧顺序，不丢帧、不乱序。单帧仍是
  // 预处理 → 推理 → 后处理完整走完才发布，只是相邻帧的 GPU/CPU 工作重叠。
  // 其它检测器（非 OwlDetector）回退原来的同步路径。
  std::thread th_det([&]() {
    // 容量 1：UMT 队列满时新消息覆盖最旧。相机 ~79 fps、检测 ~60-65 fps，必然丢帧；
    // 容量 2 时 pop 取到的是"两帧里较旧的那帧"（帧龄 12.7~25 ms），容量 1 只保留最新帧
    // （帧龄 0~12.7 ms），处理吞吐不变、排队延迟少约一帧。
    umt::Subscriber<rm::FrameMsg> sub("frames", 1);
    // 第一帧：输入尺寸和标定尺寸不一致时，把内参按比例缩放一次。
    // 用离线视频跑管线时必然遇到（视频 640×480、标定 1440×1080）。
    // ⚠ 只有**同一颗镜头**换分辨率时这个缩放才对；换成别的相机（视角不同），
    //    缩放只能让几何自洽，绝对距离不可信 —— 会在日志里警告。
    bool intrinsics_scaled = false;
    auto scale_intrinsics_once = [&](const rm::FrameMsg& fm) {
      if (intrinsics_scaled) return;
      intrinsics_scaled = true;
      const double s = static_cast<double>(fm.img.cols) / std::max(1, calib_w);
      if (std::fabs(s - 1.0) > 1e-3) {
        aimer.scale_intrinsics(s);
        std::cerr << "[aimer] ⚠ 输入是 " << fm.img.cols << "×" << fm.img.rows
                  << "，标定是 " << calib_w << "×" << calib_h
                  << "。几何已按比例对齐，但如果这不是同一颗镜头，"
                     "绝对距离不可信（只适合功能验证）。\n";
      }
    };
    rm::OwlDetector* owl = dynamic_cast<rm::OwlDetector*>(module.get());
    if (!owl) {
      // ---- 同步回退路径（非 OWL 检测器）----
      while (g_running) {
        rm::FrameMsg fm;
        try {
          fm = sub.pop_for(200);
        } catch (const umt::MessageError_Stopped&) {
          std::this_thread::sleep_for(std::chrono::milliseconds(5));   // 还没就绪
          continue;
        } catch (const umt::MessageError_Timeout&) {
          continue;
        } catch (const umt::MessageError_Empty&) {
          continue;
        } catch (const std::exception& e) {
          std::cerr << "[det] 退出：" << e.what() << std::endl;
          break;
        }
        const double t0 = now_ms();
        rm::DetsMsg dm;
        dm.img = fm.img;
        dm.ts_ms = fm.ts_ms;
        dm.seq = fm.seq;
        scale_intrinsics_once(fm);
        dm.dets = module->detect(fm.img.data, fm.img.cols, fm.img.rows,
                                 static_cast<int>(fm.img.step), opt, &dm.timing);
        dm.t_detect_end_ms = static_cast<uint64_t>(now_ms());
        lat_infer.add(dm.timing.infer_ms);
        lat_pre.add(dm.timing.pre_ms);
        lat_post.add(dm.timing.post_ms);
        lat_age.add(now_ms() - static_cast<double>(fm.ts_ms));   // 取帧时间戳 → 检测完成
        if (st_det.count == 0) st_det.t_first_ms = now_ms();
        st_det.t_last_ms = now_ms();
        ++st_det.count;
        lat_e2e.add(now_ms() - t0);
        pub_dets.push(dm);
      }
      return;
    }
    // ---- OWL 双槽异步流水（深度 2，FIFO 发布）----
    struct Inflight {
      rm::FrameMsg fm;     // 直到 collect 完成都保持有效（后处理还要读原图）
      double t0_ms = 0.0;  // 交给检测器的时刻（原检测线程处理耗时的起点）
    };
    std::deque<Inflight> inflight;
    // 延迟感知调度：GPU 在跑最早一帧时，下一帧不立刻预处理入队（那会让它排在 GPU 队列前
    // 空等一个推理周期，端到端延迟多 ~14 ms），而是等到「预计 GPU 完成前 kPreReserveMs」
    // 的窗口才 pop + 预处理 + 入队：预处理刚好在 GPU 空出来时收尾，GPU 不饿，
    // 下一帧也几乎不排队。
    // next_done_ms 是当前在途帧的 GPU 预计完成时刻：collect 同步返回的壁钟时刻就是
    // 上一帧实际完成时刻，加上实测 GPU 区间 gpu_est_ms（H2D+推理+D2H，CUDA event 计时）
    // 就是下一帧的预期完成时刻；首次入队（GPU 当时空闲）时用入队返回时刻 + gpu_est_ms。
    // ⚠ 不能用"入队时刻 + gpu_est_ms"：那没算新帧在 GPU 队列里等前一帧的时间。
    double gpu_est_ms = 15.0;
    double last_enq_ms = -1.0;
    double next_done_ms = -1.0;
    // green_tape 的预处理约 12 ms（HSV 几何候选 + ROI 512 预处理；优化前 ~14.5 ms）≈
    // OWL GPU 推理 11.6 ms；若仍按 7.5 ms 窗口才预取下一帧，GPU 会等 CPU，实测整管线只有
    // 37 fps。对 green_tape 提前预取（窗口=完成前 25 ms，覆盖整段预处理），让下一帧预处理
    // 与当前帧推理重叠；
    // dot_matrix/armor 预处理仅 ~5 ms，保持原 7.5 ms 延迟优化不变。
    const double kPreReserveMs = (effective_target == "green_tape") ? 25.0 : 7.5;
    auto collect_and_publish = [&]() {
      Inflight cur = std::move(inflight.front());
      inflight.pop_front();
      rm::DetsMsg dm;
      dm.img = cur.fm.img;
      dm.ts_ms = cur.fm.ts_ms;
      dm.seq = cur.fm.seq;
      dm.dets = owl->collect_async(&dm.timing);
      dm.t_detect_end_ms = static_cast<uint64_t>(now_ms());
      // 首帧包含 TensorRT/CUDA 冷启动（可达 ~90 ms），不参与节拍估计
      if (dm.timing.infer_ms > 5.0f && dm.timing.infer_ms < 40.0f) {
        gpu_est_ms = static_cast<double>(dm.timing.infer_ms);
      }
      next_done_ms = now_ms() + gpu_est_ms;   // 下一帧（已在 GPU 队列里）的预计完成时刻
      lat_infer.add(dm.timing.infer_ms);
      lat_pre.add(dm.timing.pre_ms);
      lat_post.add(dm.timing.post_ms);
      lat_age.add(now_ms() - static_cast<double>(cur.fm.ts_ms));   // 取帧时间戳 → 检测完成
      if (st_det.count == 0) st_det.t_first_ms = now_ms();
      st_det.t_last_ms = now_ms();
      ++st_det.count;
      lat_e2e.add(now_ms() - cur.t0_ms);
      pub_dets.push(dm);
    };
    // dot_matrix 自动切 prompt：只看 g_our_color（io 线程写、detection 线程在提交前读）。
    // 换行前把在途帧全部 collect 完，保证旧帧用旧行解码、新帧用新行，不会半帧错位。
    // 显式 --prompt-index / RM_OWL_PROMPT_INDEX 时 auto_prompt_switch=false，固定所选行。
    const bool auto_prompt_switch = (effective_target == "dot_matrix") && !prompt_explicit;
    auto switch_prompt_for_camp = [&](bool force_log) -> bool {
      if (!auto_prompt_switch) return true;
      const rm::TeamColor ours = static_cast<rm::TeamColor>(g_our_color.load());
      const int row = (ours == rm::TeamColor::kRed) ? 0 : 1;   // 红方→打蓝→Blue(0)；蓝方→打红→Red(1)
      const int cur = owl->prompt_index();
      if (row == cur && !force_log) return true;
      while (!inflight.empty()) collect_and_publish();
      if (row != cur && !owl->set_active_prompt_row(row)) {
        std::cerr << "[owl][error] prompt 切行失败：row=" << row << " total=" << owl->prompt_count()
                  << std::endl;
        return false;
      }
      const auto active = owl->prompts();
      const char* enemy = (ours == rm::TeamColor::kRed) ? "蓝方" : "红方";
      std::printf("[owl][camp] 我方=%s → 敌方=%s → dot_matrix prompt row=%d (%s) \"%s\"\n",
                  rm::team_color_name(ours), enemy, owl->prompt_index(),
                  owl->prompt_index() == 0 ? "Blue" : "Red",
                  active.empty() ? "" : active[0].c_str());
      std::fflush(stdout);
      return true;
    };
    switch_prompt_for_camp(true);   // 启动先对齐一次（--our-color blue 也能直接切到 Red 行）
    while (g_running) {
      // 流水线满（2 帧在途）：先按顺序收最早一帧并发布
      if (inflight.size() >= 2) {
        collect_and_publish();
        continue;
      }
      if (inflight.size() == 1) {
        // GPU 已完成最早一帧 → 先收它发布
        if (owl->is_ready_async()) {
          collect_and_publish();
          continue;
        }
        // GPU 还在跑：没到「下一帧该准备」的窗口就再等等，不空占流水线
        const double now = now_ms();
        const double done_est = (next_done_ms > 0.0) ? next_done_ms : (last_enq_ms + gpu_est_ms);
        const double window_ms = done_est - kPreReserveMs;
        if (now < window_ms) {
          const double slack_ms = std::min(2.0, window_ms - now);
          std::this_thread::sleep_for(
              std::chrono::microseconds(static_cast<int>(slack_ms * 1000.0)));
          continue;
        }
      }
      // 有空槽：取下一帧；已有在途帧时只等很短，不耽误收集已完成的帧
      rm::FrameMsg fm;
      bool got = false;
      try {
        fm = sub.pop_for(inflight.empty() ? 200 : 1);
        got = true;
      } catch (const umt::MessageError_Stopped&) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        continue;
      } catch (const umt::MessageError_Timeout&) {
      } catch (const umt::MessageError_Empty&) {
      } catch (const std::exception& e) {
        std::cerr << "[det] 退出：" << e.what() << std::endl;
        break;
      }
      if (got) {
        scale_intrinsics_once(fm);
        if (auto_prompt_switch && !switch_prompt_for_camp(false)) {
          // 理论不可达（row 由 0/1 固定且已在 load 校验）；失败时保留当前行继续跑并记日志
          std::cerr << "[owl][warn] 本帧未切换提示词行，沿用 row=" << owl->prompt_index() << std::endl;
        }
        const double t0 = now_ms();
        if (owl->submit_async(fm.img.data, fm.img.cols, fm.img.rows,
                              static_cast<int>(fm.img.step), opt)) {
          last_enq_ms = now_ms();
          if (inflight.empty()) {   // GPU 当时空闲：这一帧从入队返回时刻起算
            next_done_ms = last_enq_ms + gpu_est_ms;
          }
          Inflight inf;
          inf.fm = std::move(fm);
          inf.t0_ms = t0;
          inflight.push_back(std::move(inf));
        }
        continue;
      }
      // 没取到新帧：最早一帧若已完成就先收集发布，不等下一帧到达
      if (!inflight.empty() && owl->is_ready_async()) {
        collect_and_publish();
      }
    }
  });

  // ---- 线程 3：叠加 + 显示/统计 ----
  std::thread th_ovl([&]() {
    umt::Subscriber<rm::DetsMsg> sub("dets", 2);
    umt::Subscriber<rm::AssistMsg> sub_assist("assist", 2);   // P8
    umt::Subscriber<rm::TargetCmd> sub_cmd("cmd", 2);         // P8：当前云台姿态
    const char* win = "rm_pipeline";
    int enemy_total = 0;
    // overlay 的 PnP 前几何过滤计数：raw=颜色/阵营筛后进入几何检查的检测数，
    // pass=通过 target_filter_quad 并画出，drop=被几何门限剔除（畸形/超范围）。
    long long ovl_filter_raw = 0, ovl_filter_pass = 0, ovl_filter_drop = 0;
    if (do_save) {
      std::error_code ec;
      std::filesystem::create_directories(save_dir, ec);
    }
    int save_idx = 0;
    rm::AssistMsg am;  bool have_assist = false;
    rm::TargetCmd cur_cmd; bool have_cmd = false;
    // 相机内参（投影回画面用）。
    // ⚠ 每帧都要从 aimer 现拿，**不能在建线程时缓存下来** ——
    //    第一帧发现输入尺寸和标定尺寸不一致时会调 aimer.scale_intrinsics()，
    //    缓存的那份还是缩放前的 fx（比如 2403），投影到 640 宽的图上就全飞出画面，
    //    表现就是"画面上只剩进度条，标记一个都看不见"。
    const rm::AimerConfig* ac = &aimer.config();
    // 投影统一走 rm::project_to_pixel（overlay 和调试通道算出来必须一致）
    auto project = [&](const double pc[3], cv::Point& out) {
      const rm::AimerConfig& c = aimer.config();
      const double kd[5] = {c.k1, c.k2, c.p1, c.p2, c.k3};
      double px = 0, py = 0;
      if (!rm::project_to_pixel(c.fx, c.fy, c.cx, c.cy, kd, pc, &px, &py)) {
        out = cv::Point(-1, -1);
        return;
      }
      out = cv::Point(static_cast<int>(px), static_cast<int>(py));
    };
    // 裁判/图传相机那一路的像素：同一个相机系 3D 点先经 referee_camera 外参
    // 变到裁判相机系，再用裁判内参投到裁判画面（与上面 project() 完全分开）。
    // 只写原子量给 io 线程组 assist_to_ec，不在这张工业相机画布上画。
    auto project_ref = [&](const double pc[3], std::atomic<float> (&dst)[2]) {
      double px = 0, py = 0;
      if (rm::project_to_referee_pixel(pc, refcfg, &px, &py)) {
        dst[0].store(static_cast<float>(px));
        dst[1].store(static_cast<float>(py));
      } else {
        dst[0].store(-1.f);   // 投不到裁判画面（在相机后方/失败）→ 负坐标，操作手端不画
        dst[1].store(-1.f);
      }
    };
    while (g_running) {
      rm::DetsMsg dm;
      try {
        dm = sub.pop_for(200);
      } catch (const umt::MessageError_Stopped&) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        continue;
      } catch (const umt::MessageError_Timeout&) {
        continue;
      } catch (const umt::MessageError_Empty&) {
        continue;
      } catch (const std::exception& e) {
        std::cerr << "[ovl] 退出：" << e.what() << std::endl;
        break;
      }
      if (st_ovl.count == 0) st_ovl.t_first_ms = now_ms();
      st_ovl.t_last_ms = now_ms();
      ++st_ovl.count;
      // 顺手刷新 P8 的两个输入（不阻塞，没消息就沿用上一帧的）
      try { am = sub_assist.pop_for(1); have_assist = true; } catch (const std::exception&) {}
      try { cur_cmd = sub_cmd.pop_for(1); have_cmd = true; } catch (const std::exception&) {}
      if (skip_overlay > 0 && (st_ovl.count % (skip_overlay + 1)) != 0) continue;

      cv::Mat canvas = dm.img.clone();
      g_frame_w.store(canvas.cols);
      g_frame_h.store(canvas.rows);
      // 当前我方阵营（每帧读一次原子量，本帧内保持一致）
      const rm::TeamColor cur_ours =
          static_cast<rm::TeamColor>(g_our_color.load());
      // overlay 只画通过 target_filter 检测级几何门限（与 Aimer::step 的 PnP 前过滤同一套
      // target_filter_quad / 当前目标 rule：凸性、最短边、面积、面积占比、aspect）的检测；
      // 不合格的畸形框不进 canvas / viewer / 保存帧。Aimer 内部自己的完整 PnP 过滤不变。
      const rm::TargetFilterConfig& ovl_tfc = aimer.config().target_filter;
      const rm::TargetFilterRule& ovl_rule = rm::target_filter_rule_for(ovl_tfc, effective_target);
      const float ovl_img_area = static_cast<float>(dm.img.cols) * static_cast<float>(dm.img.rows);
      size_t ovl_pass = 0;
      for (const auto& d : dm.dets) {
        // armor / dot_matrix 只画敌方（按 class 颜色与阵营）；只有 green_tape 颜色无关，全部画框 + 四红角点 + 类别名
        if (!color_agnostic_target && !d.is_enemy(cur_ours)) continue;
        ++ovl_filter_raw;
        const float qpts[8] = {d.pts[0].x, d.pts[0].y, d.pts[1].x, d.pts[1].y,
                               d.pts[2].x, d.pts[2].y, d.pts[3].x, d.pts[3].y};
        rm::ArmorQuadMetrics qm;
        rm::TargetQuadReject why = rm::TargetQuadReject::kOk;
        if (!rm::target_filter_quad(qpts, ovl_rule, ovl_tfc, &qm, &why, ovl_img_area)) {
          ++ovl_filter_drop;
          if (ovl_filter_drop <= 5 || (ovl_filter_drop % 500) == 0) {
            std::fprintf(stderr,
                         "[ovl][filter] drop target=%s why=%s aspect=%.3f min_side=%.1f area=%.1f convex=%d\n",
                         effective_target.c_str(), rm::target_quad_reject_name(why), qm.aspect,
                         qm.min_side, qm.area, qm.convex ? 1 : 0);
          }
          continue;
        }
        ++ovl_filter_pass;
        ++ovl_pass;
        ++enemy_total;
        cv::rectangle(canvas, cv::Point(static_cast<int>(d.bbox[0]), static_cast<int>(d.bbox[1])),
                      cv::Point(static_cast<int>(d.bbox[2]), static_cast<int>(d.bbox[3])),
                      cv::Scalar(0, 255, 255), 2);
        for (int k = 0; k < 4; ++k) {
          cv::circle(canvas, cv::Point(static_cast<int>(d.pts[k].x), static_cast<int>(d.pts[k].y)),
                     5, cv::Scalar(0, 0, 255), -1);
        }
        cv::putText(canvas, rm::kClassNames[d.class_id],
                    cv::Point(static_cast<int>(d.bbox[0]), static_cast<int>(d.bbox[1]) - 6),
                    cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0, 255, 255), 2);
      }
      // ---- P8 辅助瞄准标记 ----
      //  红十字：当前炮口方向的弹道落点（不抬枪会打到哪儿）
      //  绿环  ：建议发射方向的命中点（含延迟补偿与提前量）
      try {
      if (have_assist && have_cmd && am.valid) {
        const double cur_yaw = cur_cmd.yaw * 0.01745329;
        const double cur_pitch = cur_cmd.pitch * 0.01745329;
        // 给操作手看的标记用 tgt_react_cam（= 火控命中点 + operator_reaction_ms，
        // 默认 0 与 tgt_cam 相同）；io 的 fire_ready / will_hit 仍用 am.tgt_cam。
        const double* disp_tgt = am.tgt_react_cam;
        const auto marks = rm::compute_marks(cur_yaw, cur_pitch, am.sol_yaw,
                                             am.sol_pitch, disp_tgt, scfg.ball, muzzle_extr);
        cv::Point pc;
        // 目标（预测命中位置）投到画面的像素——给操作手提示用
        project(disp_tgt, pc);
        g_mark_tgt[0].store(static_cast<float>(pc.x));
        g_mark_tgt[1].store(static_cast<float>(pc.y));
        project_ref(disp_tgt, g_ref_tgt);   // 裁判相机画面里的目标像素
        g_last_flight_ms.store(static_cast<float>(marks.flight_s * 1000.0));
        // 三个标记算出来了（下面逐项投影，至少有一个能用）
        g_marks_valid.store(marks.has_cross || marks.has_ring);
        if (marks.has_cross) {
          project(marks.cross_p, pc);
          g_mark_drop[0].store(static_cast<float>(pc.x));
          g_mark_drop[1].store(static_cast<float>(pc.y));
          project_ref(marks.cross_p, g_ref_drop);   // 裁判相机画面里的红十字
          cv::line(canvas, cv::Point(pc.x - 10, pc.y), cv::Point(pc.x + 10, pc.y),
                   cv::Scalar(0, 0, 255), 2);
          cv::line(canvas, cv::Point(pc.x, pc.y - 10), cv::Point(pc.x, pc.y + 10),
                   cv::Scalar(0, 0, 255), 2);
          cv::putText(canvas, cv::format("drop %.2fm", marks.drop_m),
                      cv::Point(pc.x + 13, pc.y + 5), cv::FONT_HERSHEY_SIMPLEX, 0.5,
                      cv::Scalar(0, 0, 255), 1);
        }
        if (marks.has_ring) {
          project(marks.ring_p, pc);
          g_mark_aim[0].store(static_cast<float>(pc.x));
          g_mark_aim[1].store(static_cast<float>(pc.y));
          project_ref(marks.ring_p, g_ref_aim);   // 裁判相机画面里的绿环
          cv::circle(canvas, pc, 9, cv::Scalar(0, 255, 0), 2);
          cv::putText(canvas, "hit", cv::Point(pc.x + 12, pc.y - 8),
                      cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 0), 1);
        }
      } else {
        // 没有有效目标 → 标记作废，io 线程就不会发一个画不准的坐标出去
        g_marks_valid.store(false);
      }
      // P8 路线一：这张合成画面就是图传该发出去的东西（带标记的机器人画面）
      if (do_save && (st_ovl.count % save_every) == 0) {
        char fn[512];
        std::snprintf(fn, sizeof(fn), "%s/frame_%06d.jpg", save_dir.c_str(), save_idx++);
        cv::imwrite(fn, canvas);
      }
      } catch (const std::exception& e) {
        std::cerr << "[ovl] 标记绘制异常：" << e.what() << std::endl;
      }
      cv::putText(canvas, cv::format("%s  %.1f fps  %zu det", "pipeline", st_ovl.fps(),
                                     ovl_pass),
                  cv::Point(10, 30), cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0, 255, 0), 2);
      // 发布给图像线程（共享指针，不拷贝；只在需要发图时才发布）
      if (send_images_now) {
        auto msg = std::make_shared<rm::CanvasMsg>();
        if (dbg_clean_base) {
          // 无叠加底图：dm.img 在采集线程已 clone，overlay 只 clone 出 canvas 再画，
          // 从不修改 dm.img，所以这里浅拷贝 Mat（只增引用计数）即可，不再多拷 4.6 MB。
          msg->img = std::make_shared<cv::Mat>(dm.img);
        } else {
          msg->img = std::make_shared<cv::Mat>(canvas.clone());
        }
        msg->ts_ms = dm.ts_ms;
        pub_canvas.push(*msg);
      }
      if (display) {
        if (display_scale > 0 && display_scale < 1.0) {
          cv::Mat small;
          cv::resize(canvas, small, cv::Size(), display_scale, display_scale);
          cv::imshow(win, small);
        } else {
          cv::imshow(win, canvas);
        }
        if ((cv::waitKey(1) & 0xFF) == 27) g_running = false;   // ESC 退出
      }
    }
    if (display) cv::destroyWindow(win);
    if (ovl_filter_raw > 0 || ovl_filter_drop > 0) {
      std::fprintf(stderr, "[ovl][filter] target=%s raw=%lld pass=%lld drop=%lld\n",
                   effective_target.c_str(), ovl_filter_raw, ovl_filter_pass, ovl_filter_drop);
    }
    std::printf("  敌方装甲板累计检出 %d 次\n", enemy_total);
  });

  // ---- 线程 4（P5）：目标状态估计 → TargetCmd ----
  std::thread th_pred([&]() {
    umt::Subscriber<rm::DetsMsg> sub("dets", 1);
    const float default_v0 = static_cast<float>(solver.config().ball.v0);
    // 目标解算结果直接下发：云台目标角速度由相邻帧解算角差分 + 低通得到，
    // 和位置角一起填进 vision_to_ec（电控按位置环执行，速率字段作参考/前馈）。
    double prev_yaw = 0.0, prev_pitch = 0.0, prev_ts = 0.0;
    double rate_yaw = 0.0, rate_pitch = 0.0;
    bool have_prev = false;
    while (g_running) {
      rm::DetsMsg dm;
      try {
        dm = sub.pop_for(200);
      } catch (const umt::MessageError_Stopped&) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        continue;
      } catch (const umt::MessageError_Timeout&) {
        continue;
      } catch (const umt::MessageError_Empty&) {
        continue;
      } catch (const std::exception& e) {
        std::cerr << "[predict] 退出：" << e.what() << std::endl;
        break;
      }
      const double t0 = now_ms();
      // 当前我方阵营：初值来自配置/命令行，运行时由 io 线程按电控 self_color 更新。
      // 每帧取一次，本帧内 set_ours / 过滤 / 板号映射都用同一个 cur_ours。
      const rm::TeamColor cur_ours =
          static_cast<rm::TeamColor>(g_our_color.load());
      aimer.set_ours(cur_ours);
      // 当前输入帧尺寸（整图面积用于 target_filter.max_area_frac；离线图/视频分辨率可能不是 1440×1080）
      aimer.set_frame_size(dm.img.cols, dm.img.rows);
      // 弹速：用 C 板转发的裁判系统 0x0207 初速度；没有有效值（裁判系统离线/还没收到）
      // 就回到配置里的默认 22 m/s
      const float v0 = g_v0_override.load();
      solver.config().ball.v0 = (v0 > 1.0f) ? v0 : default_v0;
      // 相机自运动补偿：把电控回传的相机速度填进解算器（相机系 m/s）
      if (cam_motion_valid && g_ec_data_valid.load()) {
        solver.config().cam_vel_x = g_cam_vx.load();
        solver.config().cam_vel_y = g_cam_vy.load();
        solver.config().cam_vel_z = g_cam_vz.load();
      }
      // 云台转动 = 相机转动（相机与云台/枪口刚体安装）：只在 EC 帧新鲜时用，
      // 过期按 0 处理（不拿最后一份角速度继续外推转动）。
      {
        const double ec_age_ms = t0 - g_ec_last_rx_ms.load();
        const bool rate_fresh = g_ec_data_valid.load() && ec_age_ms >= 0.0 &&
                                ec_age_ms <= gun_rate_ec_timeout_ms;
        solver.config().angular_compensation = angular_compensation;
        if (angular_compensation && rate_fresh) {
          solver.config().cam_rate_x = g_gun_rate_x.load();
          solver.config().cam_rate_y = g_gun_rate_y.load();
        } else {
          solver.config().cam_rate_x = 0.0;
          solver.config().cam_rate_y = 0.0;
        }
      }
      // armor：只把敌方检测送进 Aimer（在 PnP/EKF 之前显式过滤）：
      // 我方同色与未知颜色的检测完全不进 PnP/EKF，也就不会产生云台/开火指令。
      // dot_matrix：蓝屏 BS(6)/红屏 RS(13)，与 armor 一样只把敌方检测送入（Aimer::step 内同样 is_enemy）。
      // 只有 green_tape 颜色无关（固定 BS(6)），不按 class 颜色过滤，全部送入。
      std::vector<rm::Detection> enemy_dets;
      enemy_dets.reserve(dm.dets.size());
      for (const auto& d : dm.dets) {
        if (color_agnostic_target || d.is_enemy(cur_ours)) enemy_dets.push_back(d);
      }
      auto dec = aimer.step(enemy_dets, dm.ts_ms);

      rm::TargetCmd cmd;
      cmd.ts = dm.ts_ms;
      if (dec.valid) {
        // P6：相机系目标 → 枪口系 → 弹道逆解 → 云台角（含延迟补偿）
        // P8：把「预测命中位置」记下来——绿环要落在预测点上，不是当前点
        double lead_pos[3] = {dec.armor[0], dec.armor[1], dec.armor[2]};
        const auto sol = solver.solve_with_lead(
            dec.armor, [&](double t_ms, float out[3]) {
              aimer.predict_armor_at(t_ms, out);
              lead_pos[0] = out[0]; lead_pos[1] = out[1]; lead_pos[2] = out[2];
            });
        if (!sol.ok) { pub_cmd.push(cmd); ++st_pred.count; continue; }
        cmd.yaw = static_cast<float>(sol.yaw_rad * 57.29578);
        cmd.pitch = static_cast<float>(sol.pitch_rad * 57.29578);
        cmd.distance = static_cast<float>(sol.dist);
        cmd.omega_deg = dec.omega_deg;          // 目标角速度（给电控判反陀螺）
        {
          const double dt = have_prev ? (static_cast<double>(cmd.ts) - prev_ts) / 1000.0 : 0.0;
          if (have_prev && dt > 1e-3 && dt < 0.5) {
            double ry = (cmd.yaw - prev_yaw) / dt;
            double rp = (cmd.pitch - prev_pitch) / dt;
            ry = std::max(-180.0, std::min(180.0, ry));
            rp = std::max(-180.0, std::min(180.0, rp));
            rate_yaw = 0.7 * rate_yaw + 0.3 * ry;
            rate_pitch = 0.7 * rate_pitch + 0.3 * rp;
          }
          prev_yaw = cmd.yaw; prev_pitch = cmd.pitch; prev_ts = cmd.ts; have_prev = true;
          cmd.yaw_rate_deg = static_cast<float>(rate_yaw);
          cmd.pitch_rate_deg = static_cast<float>(rate_pitch);
        }
        // 类别 → 板号：armor 模型类别是 B1..B5,BO,BS,R1..R5,RO,RS；
        // 敌方那一组的类别序号 +1 就是板号（BO/BS = 大装甲/英雄，算 6/7）。
        // green_tape 颜色无关、固定 BS(6)，与阵营无关 → 板号 7（小装甲）；
        // armor 与 dot_matrix 走下方敌方基址映射（我方红打蓝: BS 6 → 7；我方蓝打红: RS 13 → 13-7+1 = 7）。
        if (effective_target == "green_tape") {
          cmd.target_id = (dec.class_id >= 0 && dec.class_id < 7)
                              ? static_cast<uint8_t>(dec.class_id + 1)
                              : static_cast<uint8_t>(255);
        } else {
          const int enemy_base = (cur_ours == rm::TeamColor::kRed) ? 0 : 7;
          cmd.target_id = (dec.class_id >= enemy_base && dec.class_id < enemy_base + 7)
                              ? static_cast<uint8_t>(dec.class_id - enemy_base + 1)
                              : static_cast<uint8_t>(255);
        }
        total_hit_ms += sol.hit_time_ms;
        ++n_solve;
        // 开火许可：有目标 + 距离在合理区间 + 转速已收敛（不满足就只跟不打）
        const bool dist_ok = dec.distance > 1.2f && dec.distance < 7.0f;
        const bool spin_ok = std::fabs(dec.omega_deg) < 400.f;
        const bool hold_ok = dec.hold_frames == 0;   // 外推出来的帧不打
        cmd.shoot_flag = (dist_ok && spin_ok && hold_ok) ? 1 : 0;
        n_valid_target.fetch_add(1);
        sum_distance += dec.distance;
        rm::AssistMsg am;
        am.valid = true;
        am.sol_yaw = sol.yaw_rad;
        am.sol_pitch = sol.pitch_rad;
        am.tgt_cam[0] = lead_pos[0]; am.tgt_cam[1] = lead_pos[1]; am.tgt_cam[2] = lead_pos[2];
        // 操作手辅助显示点：在火控命中时刻（hit_time_ms）上再加 operator_reaction_ms 外推。
        // 默认 0 → 与 tgt_cam 逐位相同（旧行为）；>0 只影响操作手看到的绿环/预测目标点。
        float react_pos[3] = {static_cast<float>(lead_pos[0]),
                              static_cast<float>(lead_pos[1]),
                              static_cast<float>(lead_pos[2])};
        if (operator_reaction_ms > 0.0) {
          float tmp[3] = {react_pos[0], react_pos[1], react_pos[2]};
          if (aimer.predict_armor_at(sol.hit_time_ms + operator_reaction_ms, tmp)) {
            react_pos[0] = tmp[0];
            react_pos[1] = tmp[1];
            react_pos[2] = tmp[2];
          }
        }
        am.tgt_react_cam[0] = react_pos[0];
        am.tgt_react_cam[1] = react_pos[1];
        am.tgt_react_cam[2] = react_pos[2];
        am.ts_ms = dm.ts_ms;
        pub_assist.push(am);
      }
      lat_predict.add(now_ms() - t0);
      if (st_pred.count == 0) st_pred.t_first_ms = now_ms();
      st_pred.t_last_ms = now_ms();
      ++st_pred.count;
      pub_cmd.push(cmd);
    }
  });

  // ---- 线程 6（P9）：IO —— 跟电控说话 ----
  //   发：vision_to_ec（云台指令 + 目标信息），按 transport.ec.tx_hz 限速
  //   收：ec_to_vision（弹速/热量/拨弹状态），收到弹速就实时覆盖配置里的 v0
  //   模式门控：C 板是档位所有者，每帧 ec_to_vision.mode 回传当前档位
  //     （2=AUTO 1=ASSIST 0=OFF；上电默认 2）。
  //     2：视觉云台接管 + 检测 + 瞄准辅助，全部照常。
  //     1：只检测 + 瞄准辅助（vision_to_ec/assist_to_ec 照常发，云台角由 C 板忽略）。
  //     0：不输出目标、不发 assist_to_ec，只按 tx_hz 发 valid=0 的安全心跳，
  //        让 C 板 Manifold.Get_Status() 保持 ENABLE（X 键才能继续在 C 板切回 AUTO）。
  std::thread th_io([&]() {
    umt::Subscriber<rm::TargetCmd> sub("cmd", 1);   // 收目标解算结果（predict 直接发布）
    umt::Subscriber<rm::AssistMsg> sub_assist("assist", 1);  // 最近一次解算（will_hit 用）
    uint64_t last_print = 0;
    rm::tx::VisionToEc v;
    rm::AssistMsg am;
    bool have_am = false;
    // 电控回传的真实云台角（gun_yaw_deg / gun_pitch_deg），用来判“当前姿态开火会不会中”
    double last_ec_rx_ms = -1.0;
    float gun_yaw_deg = 0.f, gun_pitch_deg = 0.f;
    // 云台角速度估计（gun_yaw_deg/gun_pitch_deg 到达时刻差分 + 低通）
    rm::GunRateEstimator gun_rate({gun_rate_alpha, gun_rate_max_deg_s,
                                   gun_rate_ec_timeout_ms, gun_rate_angle_jump_deg});
    const rm::tx::Schema* v2e = schemas.count("vision_to_ec") ? &schemas["vision_to_ec"] : nullptr;
    const rm::tx::Schema* e2v = schemas.count("ec_to_vision") ? &schemas["ec_to_vision"] : nullptr;
    const rm::tx::Schema* ast = schemas.count("assist_to_ec") ? &schemas["assist_to_ec"] : nullptr;
    uint16_t seq = 0;
    uint16_t aseq = 0;
    double next_assist_ms = 0.0;   // 下次允许发提示帧的时刻（累加，保证频率准）
    // 无目标心跳：不给 C 板任何目标/云台指令，只让 C 板知道视觉在线。
    // 角速度/状态/有效位全 0；yaw/pitch 填最近一次电控回传的真实云台角，避免任何潜在跳变。
    // mode 由调用方指定：OFF 固定 0，非 OFF 目标过期时回显当前档位 cur_mode。
    auto fill_heartbeat = [&](uint16_t s, uint8_t mode) {
      v.yaw_deg = gun_yaw_deg;
      v.pitch_deg = gun_pitch_deg;
      v.yaw_rate_deg_s = 0.f;
      v.pitch_rate_deg_s = 0.f;
      v.distance = 0.f;
      v.omega_deg_s = 0.f;
      v.valid = 0;
      v.mode = mode;
      v.target_id = 255;
      v.flags = 0;
      v.seq = s;
      v.ts_ms = static_cast<uint32_t>(now_ms());
      v.fire_ready = 0;
    };
    // mode 0（OFF）安全心跳（保持原语义：mode=0、yaw/pitch=gun 角，其余全 0）
    auto fill_safe_heartbeat = [&](uint16_t s) { fill_heartbeat(s, 0); };
    // 实际发送成功的 vision_to_ec 帧计入统计（含 mode 0 心跳），用于核对 tx_hz 上限下
    // 的真实组帧/发送节奏（CAN/file/serial 都一样；should_send 拒绝或 send 失败不计）。
    auto record_v2e_tx = [&]() {
      const double t = now_ms();
      if (tx_v2e_ok > 0) lat_tx_gap.add(t - tx_last_ms);
      else tx_first_ms = t;
      tx_last_ms = t;
      ++tx_v2e_ok;
    };
    // CAN 发送失败只计数/日志、不退出：无帧/降级时 CanTransport 直接丢弃并返回成功，
    // 真遇到持续硬失败由链路守护自己降级、自动复位接口并重连，不拖垮相机/UDP。
    uint64_t can_fail_streak = 0;
    uint64_t can_send_fail_total = 0;
    auto note_can_send = [&](bool ok) {
      if (ok) { can_fail_streak = 0; return; }
      ++can_send_fail_total;
      if (++can_fail_streak == 50) {
        std::fprintf(stderr,
                     "[io] CAN 连续发送失败 50 次（继续运行，交给链路守护自动恢复；累计失败 %llu）\n",
                     (unsigned long long)can_send_fail_total);
      }
    };
    // 目标过期阈值：超过这么久没有新的 TargetCmd 就不再重发旧目标，改发 valid=0 心跳。
    // 取 min(100 ms, transport.ec.timeout_ms)：100 ms 约等于 30 fps 下 3 帧的解算间隔，
    // 足够跨过正常抖动，又不让陈旧目标保持太久；timeout_ms 配得更小时跟随配置。
    const double cmd_stale_ms = (ec_lc.timeout_ms > 0 && ec_lc.timeout_ms < 100)
                                    ? static_cast<double>(ec_lc.timeout_ms)
                                    : 100.0;
    rm::TargetCmd cmd;              // 最新一条 TargetCmd（无新解算时零阶保持重发）
    bool have_cmd = false;          // 是否收到过 cmd
    double cmd_rx_ms = 0.0;         // 最近一次收到新 cmd 的本机时刻
    bool cmd_sub_stopped = false;   // 发布线程已结束：不再等，按过期阈值发心跳
    while (g_running) {
      // 1) 先收电控的回复（不阻塞）
      while (ec_ch && e2v) {
        uint8_t c = 0;
        rm::tx::Payload p(e2v);
        if (!ec_ch->recv(&c, &p, 0)) break;
        if (c != e2v->cmd()) continue;
        rm::tx::EcToVision msg;
        rm::tx::decode_e2v(*e2v, p, &msg);
        // v0 ≤ 1.0（含 0）视为裁判系统没有可用弹速，清掉旧值并回到默认 22 m/s
        g_v0_override.store(msg.v0 > 1.0f ? msg.v0 : 0.0f);
        g_ec_mode.store(msg.mode);
        // 我方阵营：电控回传的 self_color（0=红 1=蓝）实时覆盖配置初值。
        // --our-color 显式指定 = 测试强制固定，不再被电控改写。
        // 非法值（非 0/1）忽略并保留旧阵营，只告警一次。
        if (!g_our_color_forced.load()) {
          if (msg.self_color <= 1) {
            const rm::TeamColor next = (msg.self_color == 0) ? rm::TeamColor::kRed
                                                             : rm::TeamColor::kBlue;
            const int prev = g_our_color.exchange(static_cast<int>(next));
            if (prev != static_cast<int>(next)) {
              std::printf("[vision] 我方阵营切换：%s（ec self_color=%u）\n",
                          rm::team_color_name(next),
                          static_cast<unsigned>(msg.self_color));
              std::fflush(stdout);
            }
          } else if (!g_self_color_warned.exchange(true)) {
            std::cerr << "[vision] ⚠ 电控 self_color=" << static_cast<int>(msg.self_color)
                      << " 非法（只接受 0=红方 1=蓝方），忽略并保留当前阵营" << std::endl;
          }
        }
        // 相机自运动量：电控给什么就用什么（相机系 m/s）
        g_cam_vx.store(msg.cam_vx);
        g_cam_vy.store(msg.cam_vy);
        g_cam_vz.store(msg.cam_vz);
        g_ec_data_valid.store(true);
        const double ec_rx_ms = now_ms();
        last_ec_rx_ms = ec_rx_ms;
        g_ec_last_rx_ms.store(ec_rx_ms);
        gun_yaw_deg = msg.gun_yaw_deg;
        gun_pitch_deg = msg.gun_pitch_deg;
        // 云台角速度：到达时刻差分 + 低通；断档/角度跳变时本次及低通状态都按 0。
        gun_rate.update(msg.gun_yaw_deg, msg.gun_pitch_deg, ec_rx_ms);
        g_gun_rate_x.store(static_cast<float>(gun_rate.pitch_rate_dps() * 0.017453292519943295));
        g_gun_rate_y.store(static_cast<float>(gun_rate.yaw_rate_dps() * 0.017453292519943295));
      }
      // 本拍生效的档位：收完 ec 帧后取 C 板回传的实际值（0=OFF 1=ASSIST 2=AUTO）
      const int cur_mode = g_ec_mode.load();
      // 2) 短等云台指令：只等 1 ms（远小于 100 Hz 的 10 ms 节拍），有新 cmd 立即更新
      //    “最新 cmd”；等不到不跳过本拍，后面的发送/统计/提示帧照常走。
      if (!cmd_sub_stopped) {
        try {
          cmd = sub.pop_for(1);
          have_cmd = true;
          cmd_rx_ms = now_ms();
        } catch (const umt::MessageError_Stopped&) {
          cmd_sub_stopped = true;   // 发布线程停了：保留最后 cmd 直到过期，然后心跳
        } catch (const umt::MessageError_Timeout&) {
          // 没有新解算结果：沿用最新 cmd，是否重发由下面的过期检查决定
        } catch (const rm::TargetCmd&) {
          // 队列里混入的不是 TargetCmd，忽略
        } catch (const std::exception& e) {
          std::cerr << "[io] 退出：" << e.what() << std::endl;
          break;
        }
      } else {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
      const double io_now = now_ms();
      // 过期判定：从未收到 cmd，或距上次新 cmd 超过阈值 → 归零最新 cmd。
      // 归零后控制帧走 valid=0 心跳，assist_to_ec 的 valid/will_hit 也随之变 0，
      // 不把陈旧目标/辅助标记继续发出去。
      const bool cmd_stale = !have_cmd || (io_now - cmd_rx_ms > cmd_stale_ms);
      if (cmd_stale) cmd = rm::TargetCmd();
      // io 统计的是循环次数（短轮询节拍）；真实发送频率看 tx_v2e_ok / lat_tx_gap
      if (st_io.count == 0) st_io.t_first_ms = io_now;
      st_io.t_last_ms = io_now;
      ++st_io.count;
      // 刷新最近一次解算结果（不阻塞；没有新结果就沿用上一帧）
      try { am = sub_assist.pop_for(1); have_am = true; } catch (const std::exception&) {}
      // ---- 几何命中判定：vision_to_ec.fire_ready 与 assist_to_ec.will_hit 共用同一份结果 ----
      // 条件：AssistMsg 新鲜（≤300 ms）且有效 + cmd.shoot_flag（非外推帧、距离带、转速收敛）
      //       + will_hit_now 几何命中（按当前实际云台角、枪口外参算出的红十字落点，落在
      //         tgt_cam 的装甲板半宽/半高内；云台角速度按 shoot_delay 外推到出膛时刻）。
      // 当前姿态优先用电控回传的真实云台角（300 ms 内新鲜），没有就退回视觉下发的指令角。
      // 目标提前量（vision+solve+comm+shoot+flight）已在 predict 线程写进 am.tgt_cam。
      const double t_geo = now_ms();
      bool geo_hit = false;
      {
        const bool assist_fresh =
            have_am && am.valid && (t_geo - static_cast<double>(am.ts_ms) <= 300.0);
        if (assist_fresh && (cmd.distance > 0.1f) && (cmd.shoot_flag != 0)) {
          const bool gun_fresh = (last_ec_rx_ms >= 0.0) && (t_geo - last_ec_rx_ms <= 300.0);
          const double cur_yaw =
              (gun_fresh ? gun_yaw_deg : cmd.yaw) * 0.017453292519943295;
          const double cur_pitch =
              (gun_fresh ? gun_pitch_deg : cmd.pitch) * 0.017453292519943295;
          rm::BallisticsConfig ball_now = scfg.ball;
          const float v0_now = g_v0_override.load();
          if (v0_now > 1.0f) ball_now.v0 = v0_now;
          // 出膛前云台转动：角速度只在 EC 角新鲜且估计器未断档/跳变时使用；
          // 否则按 0（普通“当前姿态立即发射”判定）。
          rm::GimbalLead lead;
          if (gun_fresh && gun_rate.fresh(t_geo)) {
            lead.pitch_rate_rad_s = g_gun_rate_x.load();
            lead.yaw_rate_rad_s = g_gun_rate_y.load();
            lead.delay_s = std::max(0.0, ball_now.shoot_delay_ms) * 0.001;
          }
          geo_hit = rm::will_hit_now(cur_yaw, cur_pitch, am.sol_yaw, am.sol_pitch,
                                     am.tgt_cam, ball_now,
                                     acfg.armor_half_w, acfg.armor_half_h,
                                     muzzle_extr, lead);
        }
      }
      // debug_frame 读同一个值（与 vision_to_ec.fire_ready 同源）；mode 0 / 无目标 / cmd 过期 → 0
      g_fire_ready.store((cur_mode != 0 && cmd.shoot_flag != 0 && geo_hit) ? 1 : 0);
      // 3) 组帧发送：每个循环都按 tx_hz 节拍尝试发一次，不再只在收到新 cmd 时发。
      //    有新 cmd 用最新值；没有新 cmd（pop 超时）零阶保持重发最新 cmd；
      //    OFF 发原安全心跳；非 OFF 且 cmd 已过期发 valid=0 心跳（回显当前档位、
      //    yaw/pitch 用最近电控回传的 gun 角，避免云台跳回 0°）。
      if (ec_ch && v2e && ec_ch->should_send(static_cast<uint64_t>(io_now))) {
        if (cur_mode == 0) {
          // mode 0（OFF）：不向 C 板输出目标、不发云台指令，只发安全心跳。
          // 检测/解算线程仍在跑，但结果在这里被门控掉（suppressed）。
          fill_safe_heartbeat(++seq);
        } else if (cmd_stale) {
          // 非 OFF 但没有新鲜 cmd：不重发陈旧目标，发 valid=0 心跳
          fill_heartbeat(++seq, static_cast<uint8_t>(cur_mode));
        } else {
          // 视觉始终按位置控下发：yaw/pitch 是解算出来的绝对目标角（电控自己闭环）；
          // 同时把同一解的目标角速度填进 rate 字段，供电控参考/前馈，不再置 0。
          // 字段按最新 cmd 填（无新 cmd 时即零阶保持重发）；ts_ms 刷新为本次发送时刻。
          v.yaw_deg = cmd.yaw;
          v.pitch_deg = cmd.pitch;
          v.yaw_rate_deg_s = cmd.yaw_rate_deg;
          v.pitch_rate_deg_s = cmd.pitch_rate_deg;
          v.distance = cmd.distance;
          v.omega_deg_s = cmd.omega_deg;
          v.valid = (cmd.distance > 0.1f) ? 1 : 0;
          // fire_ready = 此刻几何上能不能打：距离带/转速收敛/非外推帧（cmd.shoot_flag）
          //   AND geo_hit（will_hit_now：当前实际云台角→出膛时刻的枪管方向，弹道落点与
          //   目标预测点 tgt_cam 的 |dx|≤半宽、|dy|≤半高；与 assist_to_ec.will_hit 同一份）。
          //   不是“红十字与绿环两个点相不相等”，是红十字落点与目标预测点比。
          // ⚠ 只是视觉几何提示（协议注释：C 板不拿它裁决开火）：最终开火由 C 板裁决
          //   （扳机、热量、拨弹等电控状态视觉不知道），别替人扣扳机。
          v.fire_ready = (cmd.shoot_flag && geo_hit) ? 1 : 0;
          v.mode = static_cast<uint8_t>(cur_mode);   // 回显 C 板当前实际档位（0=OFF 1=ASSIST 2=AUTO）
          v.target_id = cmd.target_id;
          v.flags = cmd.gray_flag ? 1 : 0;
          v.seq = ++seq;
          v.ts_ms = static_cast<uint32_t>(io_now);
        }
        const bool ok = ec_ch->send(v2e->cmd(), rm::tx::encode_v2e(*v2e, v));
        if (ok) record_v2e_tx();
        note_can_send(ok);
      }

      // 4) 操作手提示帧（cmd 3）：给 C 板转发到图传链路，让操作手看到标记
      //    官方 0x0310 上限 50 Hz，这里按 transport.ec.assist_hz 限速
      //    mode 0（OFF）完全跳过：不发 assist_to_ec，也不推进 next_assist_ms，
      //    切回非 0 时不会补发或突发一堆陈旧标记。
      if (ec_ch && ast && ec_lc.assist_hz > 0 && cur_mode != 0) {
        const double tnow = now_ms();
        // 和 Channel::should_send 一样用**累加**：生产者 86 fps、要求 25 Hz 时，
        // "距上次 ≥40 ms"只能落在 4~5 拍上，实际变成 21.6 Hz。
        const double step = 1000.0 / ec_lc.assist_hz;
        if (next_assist_ms == 0.0) next_assist_ms = tnow;
        if (tnow >= next_assist_ms) {
          next_assist_ms += step;
          if (tnow > next_assist_ms + step) next_assist_ms = tnow + step;
          rm::tx::AssistToEc a;
          a.seq = ++aseq;
          a.ts_ms = static_cast<uint32_t>(cmd.ts);
          // valid 要求"有目标"且"标记算出来了" —— 否则坐标是上次的残留或 0
          a.valid = (cmd.distance > 0.1f && g_marks_valid.load()) ? 1 : 0;
          a.target_id = cmd.target_id;
          a.dist_m = cmd.distance;
          a.flight_ms = g_last_flight_ms.load();
          a.yaw_deg = cmd.yaw;
          a.pitch_deg = cmd.pitch;
          // ── 裁判/图传相机画面坐标（px_frame=1）──
          // overlay 线程把三个相机系 3D 点（目标预测命中点 / 绿环 / 红十字）经
          // referee_camera 段的「相机→裁判相机」外参 + 裁判相机内参投影后写 g_ref_*。
          // img_w/h 是裁判相机分辨率（默认占位 1280×720），不是我们工业相机的帧尺寸。
          // PC 叠加那条路（g_mark_*，工业相机内参）与这里无关。
          a.img_w = static_cast<uint16_t>(refcfg.img_w);
          a.img_h = static_cast<uint16_t>(refcfg.img_h);
          a.aim_px[0] = g_ref_aim[0].load();
          a.aim_px[1] = g_ref_aim[1].load();
          a.drop_px[0] = g_ref_drop[0].load();
          a.drop_px[1] = g_ref_drop[1].load();
          a.target_px[0] = g_ref_tgt[0].load();
          a.target_px[1] = g_ref_tgt[1].load();
          // 1 = 坐标在裁判/图传相机画面坐标系里（按 referee_camera.* 投影）。
          // 未标定时也是 1：发的是占位外参/内参算出来的坐标，标定后只换数值。
          a.px_frame = 1;
          // will_hit：与 vision_to_ec.fire_ready 同一个几何判据（本轮循环开头算的 geo_hit）。
          //   1 = 最近一次解算新鲜有效、cmd.shoot_flag=1，并且按当前实际云台角（EC 角过期
          //   时退回 cmd 角）、带枪口外参与 shoot_delay 内云台转动补偿算出的红十字落点，
          //   落在 am.tgt_cam（已含 vision+solve+comm+shoot+flight 提前量）的
          //   装甲板半宽/半高内。0 = 其它。不含操作手反应时间。
          a.will_hit = geo_hit ? 1 : 0;
          const bool ok = ec_ch->send(ast->cmd(), rm::tx::encode_assist(*ast, a));
          if (ok) ++tx_assist_ok;
          note_can_send(ok);
        }
      }
      // 打印节流按实际发送成功帧数（io 循环现在是 ~2 ms 的短轮询，不能按循环数节流）
      if (tx_v2e_ok - last_print >= 30) {
        last_print = tx_v2e_ok;
        if (cur_mode != 0 && cmd.shoot_flag) {   // mode 0 不输出目标，本地也别报"开火"
          std::printf("[io] TargetCmd  yaw %+7.2f°  pitch %+6.2f°  dist %.2f m  开火\n",
                      cmd.yaw, cmd.pitch, cmd.distance);
        }
      }
    }
  });

  // ---- 线程 7（P9）：调试通道 → PC ----
  //   只发数据不发图像：云台角、目标距离、预测点像素、逐个检测框。
  std::thread th_dbg([&]() {
    if (!db_ch) return;
    const rm::tx::Schema* dbs = schemas.count("debug_frame") ? &schemas["debug_frame"] : nullptr;
    const rm::tx::Schema* rec = schemas.count("det") ? &schemas["det"] : nullptr;
    if (!dbs || !rec) return;
    umt::Subscriber<rm::DetsMsg> sub("dets", 1);
    umt::Subscriber<rm::AssistMsg> sub_assist("assist", 1);
    umt::Subscriber<rm::TargetCmd> sub_cmd("cmd", 1);
    rm::AssistMsg am;
    rm::TargetCmd cur;
    bool have_assist = false, have_cmd = false;
    uint16_t seq = 0;
    // cmd16 det 记录同样只发通过 target_filter 检测级几何门限的检测（与 overlay/Aimer 同口径）。
    long long dbg_filter_raw = 0, dbg_filter_pass = 0, dbg_filter_drop = 0;
    long long dbg_filter_logged = 0;
    // ⚠ 内参每帧现拿（第一帧可能因为输入尺寸不一致被缩放，见 overlay 线程的注释）
    // 投影用的小工具：内参每帧现拿（见上面的注释）
    auto dbg_proj = [&](const double pc[3], double* px, double* py) {
      const rm::AimerConfig& c = aimer.config();
      const double kd[5] = {c.k1, c.k2, c.p1, c.p2, c.k3};
      return rm::project_to_pixel(c.fx, c.fy, c.cx, c.cy, kd, pc, px, py);
    };
    while (g_running) {
      rm::DetsMsg dm;
      try {
        dm = sub.pop_for(200);
      } catch (const std::exception&) {
        continue;
      }
      try { am = sub_assist.pop_for(5); have_assist = true; } catch (const std::exception&) {}
      try { cur = sub_cmd.pop_for(5); have_cmd = true; } catch (const std::exception&) {}
      if (!db_ch->should_send(static_cast<uint64_t>(now_ms()))) continue;

      rm::tx::DebugFrame f;
      f.seq = ++seq;
      f.ts_ms = static_cast<uint32_t>(dm.ts_ms);
      // VER 5：四角点与标记坐标所在的原始画面尺寸（不是压缩后的 JPEG 尺寸）。
      f.img_w = static_cast<uint16_t>(dm.img.cols);
      f.img_h = static_cast<uint16_t>(dm.img.rows);
      // bit3：图像帧确实是无叠加底图时置位（send_images 关着时不算）。
      if (dbg_clean_base && send_images_now) f.marks_valid |= 0x08;
      const int dbg_mode = g_ec_mode.load();
      f.mode = static_cast<uint8_t>(dbg_mode);
      if (dbg_mode == 0) {
        // mode 0（OFF）：调试帧不显示假目标/假开火提示，valid/fire_ready 置 0
        f.valid = 0;
        f.fire_ready = 0;
      } else {
        f.valid = (cur.distance > 0.1f) ? 1 : 0;
        // 和 vision_to_ec.fire_ready 同一个值（io 线程算好的 geo_hit gate，g_fire_ready）。
        // ⚠ 只是给操作手/PC 看的视觉几何提示，C 板不拿它裁决开火。
        f.fire_ready = g_fire_ready.load();
        f.yaw_deg = cur.yaw;
        f.pitch_deg = cur.pitch;
        f.distance = cur.distance;
        f.omega_deg_s = cur.omega_deg;
      }
      if (dbg_mode != 0 && have_assist && have_cmd && am.valid) {
        // armor_cam 是火控预测命中点（tgt_cam）；像素标记跟 PC 叠加一致，用操作手显示点
        // tgt_react_cam（默认 0 时与 tgt_cam 相同）。
        f.armor_cam[0] = am.tgt_cam[0];
        f.armor_cam[1] = am.tgt_cam[1];
        f.armor_cam[2] = am.tgt_cam[2];
        const double* disp_tgt = am.tgt_react_cam;
        const auto marks = rm::compute_marks(cur.yaw * 0.01745329, cur.pitch * 0.01745329,
                                             am.sol_yaw, am.sol_pitch, disp_tgt, scfg.ball,
                                             muzzle_extr);
        double px = 0, py = 0;
        if (marks.has_cross &&
            dbg_proj(marks.cross_p, &px, &py)) {
          f.drop_px[0] = static_cast<float>(px);
          f.drop_px[1] = static_cast<float>(py);
          f.drop_m = static_cast<float>(marks.drop_m);
          f.marks_valid |= 0x01;
        }
        if (marks.has_ring &&
            dbg_proj(marks.ring_p, &px, &py)) {
          f.aim_px[0] = static_cast<float>(px);
          f.aim_px[1] = static_cast<float>(py);
          f.marks_valid |= 0x02;
        }
        f.flight_ms = static_cast<float>(marks.flight_s * 1000.0);
        if (dbg_proj(disp_tgt, &px, &py)) {
          f.target_px[0] = static_cast<float>(px);
          f.target_px[1] = static_cast<float>(py);
          f.marks_valid |= 0x04;
        }
      }
      if (db_lc.send_detections) {
        const rm::TargetFilterConfig& dbg_tfc = aimer.config().target_filter;
        const rm::TargetFilterRule& dbg_rule = rm::target_filter_rule_for(dbg_tfc, effective_target);
        const float dbg_img_area = static_cast<float>(dm.img.cols) * static_cast<float>(dm.img.rows);
        for (const auto& d : dm.dets) {
          ++dbg_filter_raw;
          const float qpts[8] = {d.pts[0].x, d.pts[0].y, d.pts[1].x, d.pts[1].y,
                                 d.pts[2].x, d.pts[2].y, d.pts[3].x, d.pts[3].y};
          rm::ArmorQuadMetrics qm;
          rm::TargetQuadReject why = rm::TargetQuadReject::kOk;
          if (!rm::target_filter_quad(qpts, dbg_rule, dbg_tfc, &qm, &why, dbg_img_area)) {
            ++dbg_filter_drop;
            if (dbg_filter_drop <= 5 || (dbg_filter_drop % 500) == 0) {
              std::fprintf(stderr,
                           "[dbg][filter] drop target=%s why=%s aspect=%.3f min_side=%.1f area=%.1f convex=%d\n",
                           effective_target.c_str(), rm::target_quad_reject_name(why), qm.aspect,
                           qm.min_side, qm.area, qm.convex ? 1 : 0);
            }
            continue;
          }
          ++dbg_filter_pass;
          rm::tx::DebugDet det;
          det.x1 = d.pts[0].x; det.y1 = d.pts[0].y;
          det.x2 = d.pts[1].x; det.y2 = d.pts[1].y;
          det.x3 = d.pts[2].x; det.y3 = d.pts[2].y;
          det.x4 = d.pts[3].x; det.y4 = d.pts[3].y;
          det.conf = d.conf;
          det.class_id = d.class_id;
          f.dets.push_back(det);
        }
        f.n_det = static_cast<uint16_t>(f.dets.size());
        if (dbg_filter_raw - dbg_filter_logged >= 150) {
          dbg_filter_logged = dbg_filter_raw;
          std::fprintf(stderr, "[dbg][filter] target=%s raw=%lld pass=%lld drop=%lld\n",
                       effective_target.c_str(), dbg_filter_raw, dbg_filter_pass, dbg_filter_drop);
        }
      }
      db_ch->send(dbs->cmd(), rm::tx::encode_debug(*dbs, *rec, f));
    }
  });

  // ---- 线程 8（监看/调试模式）：合成画面 → PC ----
  //   把 overlay 画好的整幅图编码成 JPEG 发出去，PC 端直接看图。
  //   ★ 只在 stream/test 模式、且 transport.debug.send_images 打开时才有意义；
  //     比赛模式强制关（官方图传是另一台相机，画面对不上）。
  //   这条链路和给 C 板发帧那条**各走各的**：C 板那条一个字都没改，
  //   所以开着监看不影响自瞄。带宽走网口，别挂在串口上。
  std::thread th_img([&]() {
    if (!db_ch || !send_images_now) return;
    const rm::tx::Schema* dbi = schemas.count("debug_image") ? &schemas["debug_image"] : nullptr;
    if (!dbi) return;
    // 队列容量 1 = latest-only：新 canvas 会顶掉还没取走的旧帧。
    // 取到的最新帧先放进 pending，到发送节拍才编码发送；节拍没到就留着，
    // 绝不再像旧实现那样 pop 出来又整帧丢掉（30fps 源 / 10fps 节拍只剩 ~7.6fps）。
    umt::Subscriber<rm::CanvasMsg> sub("canvas", 1);
    const double period_ms = (db_lc.image_fps > 0.1) ? 1000.0 / db_lc.image_fps : 200.0;
    double next_send_ms = 0.0;
    bool have_pending = false;
    rm::CanvasMsg pending;
    uint16_t seq = 0;
    uint64_t n_sent = 0, n_superseded = 0, n_skipped = 0;
    while (g_running) {
      // 等到新帧或下一个发送节拍，取小值，避免到点后还睡过头。
      double wait_ms = 20.0;
      if (have_pending) {
        const double tnow = now_ms();
        wait_ms = std::min(20.0, std::max(1.0, next_send_ms - tnow));
      }
      try {
        rm::CanvasMsg cm = sub.pop_for(static_cast<size_t>(wait_ms));
        if (cm.img && !cm.img->empty()) {
          if (have_pending) ++n_superseded;   // 被更新的一帧顶掉，不是白取后丢弃
          pending = std::move(cm);
          have_pending = true;
        }
      } catch (const umt::MessageError_Stopped&) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        continue;
      } catch (const std::exception&) {
        // 超时是正常的：到点后检查 pending 是否该发。
      }
      if (!have_pending) continue;
      const double tnow = now_ms();
      if (tnow < next_send_ms) continue;    // 节拍未到，新帧留在 pending 里等下一次
      rm::CanvasMsg cm = std::move(pending);
      have_pending = false;
      if (!cm.img || cm.img->empty()) continue;
      // 累加节拍（长期平均 = image_fps）；落后超过一个周期就重排，不连续补发一串。
      next_send_ms += period_ms;
      if (next_send_ms <= tnow) next_send_ms = tnow + period_ms;

      cv::Mat out = *cm.img;
      // 太宽就等比缩，省带宽（1440 → 720 刚好一半）
      if (db_lc.image_max_width > 0 && out.cols > db_lc.image_max_width) {
        const double s = static_cast<double>(db_lc.image_max_width) / out.cols;
        cv::Mat small;
        cv::resize(out, small, cv::Size(), s, s, cv::INTER_AREA);
        out = small;
      }
      // UDP 单帧上限：WiFi/Windows 上 36 KB 以上的 IP 分片包会整包丢，
      // 超限先降 JPEG 质量（最低 35），还大再每次缩 0.8；始终超限就跳过该帧。
      const int max_bytes = db_lc.image_max_bytes;
      int quality = db_lc.image_quality;
      std::vector<uchar> buf;
      rm::tx::DebugImage di;
      di.seq = ++seq;
      di.ts_ms = static_cast<uint32_t>(cm.ts_ms);
      bool fits = false;
      for (int attempt = 0; attempt < 16; ++attempt) {
        const std::vector<int> prm = {cv::IMWRITE_JPEG_QUALITY, quality};
        if (!cv::imencode(".jpg", out, buf, prm)) break;
        di.width = static_cast<uint16_t>(out.cols);
        di.height = static_cast<uint16_t>(out.rows);
        di.jpeg = buf;
        const size_t frame_bytes = dbi->size() + buf.size() + 7;  // 5 头 + 2 CRC
        if (max_bytes <= 0 || frame_bytes <= static_cast<size_t>(max_bytes)) {
          fits = true;
          break;
        }
        if (quality > 35) {
          quality = std::max(35, quality - 10);
        } else if (out.cols > 320) {
          cv::Mat smaller;
          cv::resize(out, smaller, cv::Size(), 0.8, 0.8, cv::INTER_AREA);
          out = smaller;
        } else {
          break;
        }
      }
      if (!fits) {
        if (n_skipped++ % 30 == 0) {
          std::fprintf(stderr, "[img] 合成画面压缩后仍超过 image_max_bytes=%d，跳过该帧\n",
                       max_bytes);
        }
        continue;
      }
      if (db_ch->send(dbi->cmd(), rm::tx::encode_image(*dbi, di))) ++n_sent;
    }
    std::printf("[img] 合成画面发送 %llu 帧；未到节拍被新帧顶掉 %llu 帧；超限/编码失败跳过 %llu 帧\n",
                (unsigned long long)n_sent, (unsigned long long)n_superseded,
                (unsigned long long)n_skipped);
  });

  if (seconds > 0.0) {
    std::printf("[pipeline] 跑 %.1f 秒...\n", seconds);
    std::this_thread::sleep_for(std::chrono::milliseconds(static_cast<int>(seconds * 1000)));
    g_running = false;
  } else {
    // seconds <= 0：常驻运行，直到 Ctrl+C（SIGINT/SIGTERM）或其它线程把 g_running 置 false。
    std::printf("[pipeline] 一直运行，Ctrl+C 退出...\n");
    while (g_running.load()) {
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
  }
  th_sens.join();
  th_det.join();
  th_ovl.join();
  th_pred.join();
  th_io.join();
  th_dbg.join();
  th_img.join();

  if (ec_ch) {
    const auto& st = ec_ch->stats();
    std::printf("\n===== 电控链路 =====\n");
    std::printf("  发 %llu 帧 / %llu 字节   收 %llu 帧 / %llu 字节\n",
                (unsigned long long)st.tx_frames, (unsigned long long)st.tx_bytes,
                (unsigned long long)st.rx_frames, (unsigned long long)st.rx_bytes);
    std::printf("  CRC 错 %llu   重同步 %llu   发送失败 %llu\n",
                (unsigned long long)st.crc_errors, (unsigned long long)st.resyncs,
                (unsigned long long)st.tx_fail);
    if (tx_v2e_ok > 0) {
      const double span_s = (tx_last_ms - tx_first_ms) / 1000.0;
      const double tx_fps = (span_s > 0.0) ? (static_cast<double>(tx_v2e_ok - 1) / span_s) : 0.0;
      std::printf("  vision_to_ec 实发 %llu 帧（首末跨度 %.2f s → %.1f fps），assist_to_ec 实发 %llu 帧\n",
                  (unsigned long long)tx_v2e_ok, span_s, tx_fps,
                  (unsigned long long)tx_assist_ok);
      lat_tx_gap.summary("vision_to_ec 发送间隔");
    }
  }
  if (db_ch) {
    const auto& st = db_ch->stats();
    std::printf("\n===== 调试链路 =====\n  发 %llu 帧 / %llu 字节\n",
                (unsigned long long)st.tx_frames, (unsigned long long)st.tx_bytes);
  }

  std::printf("\n===== 线程统计 =====\n");
  std::printf("  sensors    帧 %6llu   %.1f fps   丢 %llu\n",
              (unsigned long long)st_sens.count, st_sens.fps(),
              (unsigned long long)st_sens.drop);
  std::printf("  detection  帧 %6llu   %.1f fps\n",
              (unsigned long long)st_det.count, st_det.fps());
  std::printf("  overlay    帧 %6llu   %.1f fps\n",
              (unsigned long long)st_ovl.count, st_ovl.fps());
  std::printf("  predict    帧 %6llu   %.1f fps   有效目标 %d 帧\n",
              (unsigned long long)st_pred.count, st_pred.fps(), n_valid_target.load());
  std::printf("  io         帧 %6llu   %.1f fps\n",
              (unsigned long long)st_io.count, st_io.fps());
  if (n_valid_target.load() > 0) {
    std::printf("  平均目标距离 %.2f m\n", sum_distance / n_valid_target.load());
  }
  std::printf("  端到端（采集→检测完成）：\n");
  lat_grab.summary("取帧耗时");
  lat_infer.summary("推理耗时");
  lat_pre.summary("检测-预处理");
  lat_post.summary("检测-后处理");
  lat_e2e.summary("检测线程处理耗时");
  lat_age.summary("取帧→检测完成");
  lat_predict.summary("预测线程处理耗时");
  return 0;
}
