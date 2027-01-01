// main.cpp —— 单线程检测入口：取帧 → 默认检测器（OWL-ViT + OpenCV 三目标精修）→ 按阵营过滤 → 打印/画图
//
// 支持的输入源：
//   --source <图|目录|视频>    离线相机（没相机也能验链路）
//   --camera                  海康 MVS 相机（需要装 MVS SDK 且编译时打开 RM_HAS_MVS）
//
// 阵营（比赛前不知道自己是哪一方，必须可切）：
//   --our-color red|blue       默认 red；只会保留**敌方颜色**的装甲板
//
// 检测目标（不传用 YAML model.prompt_mode，默认 dot_matrix）：
//   --target armor|green_tape|dot_matrix
//   --prompt-index N           覆盖 YAML model.prompt（该目标组内第 N 条，0 起）
//
// 用法：
//   ./rm_infer --source ~/owlvit/100.jpg --our-color red --frames 10
//   ./rm_infer --source ~/owlvit/ref_dot_matrix.jpg --target dot_matrix --frames 3
//   ./rm_infer --engine ... --camera --our-color blue --frames 300 --draw /tmp/last.jpg
#include <opencv2/opencv.hpp>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "camera.hpp"
#include "config.hpp"
#include "detector.hpp"
#include "owl_detector.hpp"
#include "types.h"

namespace {

double now_ms() {
  using namespace std::chrono;
  return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

}  // namespace

int main(int argc, char** argv) {
  std::string engine = "models/encoder_512_fp16.engine";
  std::string source;
  std::string draw;
  std::string our_color = "red";
  bool use_camera = false;
  int camera_index = 0;
  int exposure_us = 0;
  float conf = 0.085f;
  int frames = 1;
  std::string config_path = "config/rm_config.yaml";   // 参数总源
  bool cli_conf = false;
  std::string target_override;
  int prompt_index = 0;
  bool cli_prompt_index = false;

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&](const char* what) -> std::string {
      if (i + 1 >= argc) { std::cerr << "[error] " << what << " 缺参数" << std::endl; std::exit(2); }
      return argv[++i];
    };
    if (a == "--engine") engine = next("--engine");
    else if (a == "--source") source = next("--source");
    else if (a == "--draw") draw = next("--draw");
    else if (a == "--our-color") our_color = next("--our-color");
    else if (a == "--conf") { conf = std::stof(next("--conf")); cli_conf = true; }
    else if (a == "--frames") frames = std::stoi(next("--frames"));
    else if (a == "--camera") use_camera = true;
    else if (a == "--camera-index") camera_index = std::stoi(next("--camera-index"));
    else if (a == "--exposure") exposure_us = std::stoi(next("--exposure"));
    else if (a == "--config") config_path = next("--config");
    else if (a == "--target") target_override = next("--target");
    else if (a == "--prompt-index") {
      try {
        prompt_index = std::stoi(next("--prompt-index"));
      } catch (const std::exception&) {
        std::cerr << "[error] --prompt-index 需要整数" << std::endl;
        return 2;
      }
      cli_prompt_index = true;
    }
    else { std::cerr << "[error] 未知参数 " << a << std::endl; return 2; }
  }
  if (!use_camera && source.empty()) {
    std::cerr << "用法: " << argv[0]
              << " --engine <engine> (--source <图|目录|视频> | --camera)"
                 " [--our-color red|blue] [--conf 0.085] [--frames N] [--draw out.jpg]"
                 " [--config config/rm_config.yaml] [--target armor|green_tape|dot_matrix]"
                 " [--prompt-index N]"
              << std::endl;
    return 2;
  }
  if (!target_override.empty() && target_override != "armor" &&
      target_override != "green_tape" && target_override != "dot_matrix") {
    std::cerr << "[error] 未知检测目标 --target " << target_override
              << "（有效值：armor / green_tape / dot_matrix）" << std::endl;
    return 2;
  }

  // 参数总源
  rm::cfg::Config rcfg;
  if (!rcfg.load(config_path)) {
    std::cerr << "[error] 读不到配置 " << config_path << "：" << rcfg.error() << std::endl;
    return 1;
  }
  // 检测器（OwlDetector::load）按 RM_OWL_CONFIG 找提示词配置；与 --config 保持一致。
  setenv("RM_OWL_CONFIG", config_path.c_str(), 1);
  if (!target_override.empty()) setenv("RM_OWL_TARGET", target_override.c_str(), 1);
  if (cli_prompt_index) {
    const std::string idx_s = std::to_string(prompt_index);
    setenv("RM_OWL_PROMPT_INDEX", idx_s.c_str(), 1);
  }
  if (!cli_conf) conf = static_cast<float>(rcfg.get_double("model.conf_thres", conf));

  const rm::TeamColor ours = rm::parse_team_color(our_color);
  // armor：蓝 BS(6)/红 RS(13)/未知丢弃；dot_matrix：按 LED 颜色分类，蓝屏 BS(6)/红屏 RS(13)，
  // 两者都按 class 颜色与所选阵营 is_enemy 过滤（我方红打蓝 BS，我方蓝打红 RS）。
  // 只有 green_tape 不做颜色分类，固定输出 BS(6)，颜色无关、不按 class 颜色过滤。
  const char* env_target = std::getenv("RM_OWL_TARGET");
  const std::string y_prompt_mode = rcfg.get_string("model.prompt_mode", "dot_matrix");
  const std::string effective_target =
      !target_override.empty() ? target_override
                               : ((env_target && *env_target) ? std::string(env_target)
                                                              : y_prompt_mode);
  const bool color_agnostic = (effective_target == "green_tape");
  std::printf("我方阵营：%s → %s\n", rm::team_color_name(ours),
              color_agnostic
                  ? "颜色无关目标（green_tape），不做颜色分类、固定 BS(6)，不按 class 颜色过滤"
                  : (ours == rm::TeamColor::kRed ? "只保留敌方（蓝）装甲板/蓝屏 BS"
                                                 : "只保留敌方（红）装甲板/红屏 RS"));

  std::cout << "[1/3] 加载 engine: " << engine << std::endl;
  auto module = rm::make_default_detector();
  if (!module || !module->load(engine)) return 1;
  // 单线程入口没有运行期 g_our_color：未显式固定 prompt 时，按 --our-color 直接选 dot_matrix
  // 敌方颜色行（我方红→敌方蓝→row0 Blue；我方蓝→敌方红→row1 Red）。
  {
    auto* owl = dynamic_cast<rm::OwlDetector*>(module.get());
    const char* env_idx = std::getenv("RM_OWL_PROMPT_INDEX");
    const bool prompt_explicit = cli_prompt_index || (env_idx && *env_idx);
    if (owl && !prompt_explicit && owl->prompt_mode() == "dot_matrix") {
      const int row = (ours == rm::TeamColor::kRed) ? 0 : 1;
      if (!owl->set_active_prompt_row(row)) {
        std::cerr << "[error] 按 --our-color 切 dot_matrix prompt row=" << row << " 失败"
                  << std::endl;
        return 1;
      }
      std::printf("dot_matrix 自动 prompt：我方=%s → 敌方=%s → row %d (%s)\n",
                  rm::team_color_name(ours),
                  ours == rm::TeamColor::kRed ? "蓝方" : "红方", row,
                  row == 0 ? "Blue" : "Red");
    }
  }
  std::cout << "      检测器: " << module->name() << std::endl;

  std::cout << "[2/3] 打开输入源" << std::endl;
  std::unique_ptr<rm::Camera> cam;
  if (use_camera) {
#ifdef RM_HAS_MVS
    rm::CameraConfig ccfg = rm::load_camera_config(rcfg);
    ccfg.device_index = camera_index;
    if (exposure_us > 0) ccfg.exposure_us = exposure_us;
    cam = rm::make_mvs_camera(ccfg);
    std::printf("      海康 MVS 相机 index=%d\n", camera_index);
#else
    std::cerr << "[error] 这次编译没打开 MVS 支持（缺 MVS SDK 头文件）。\n"
                 "        要么装 MVS Linux ARM64 SDK，要么用 --source 指定图片/视频。"
              << std::endl;
    return 1;
#endif
  } else {
    cam = rm::make_file_camera(source);
    std::printf("      离线输入：%s\n", source.c_str());
  }
  if (!cam->open()) return 1;

  std::cout << "[3/3] 推理循环" << std::endl;
  rm::DetectOptions opt;
  opt.conf_thres = conf;

  int idx = 0, shown = 0;
  double t_start = now_ms();
  double sum_pre = 0, sum_inf = 0, sum_post = 0;
  cv::Mat last_view;

  while (idx < frames) {
    rm::Frame f;
    if (!cam->grab(&f)) {
      std::cerr << "  取帧失败，退出" << std::endl;
      break;
    }
    cv::Mat view(f.height, f.width, CV_8UC3, const_cast<uint8_t*>(f.data),
                 static_cast<size_t>(f.step));

    rm::DetectTiming tm;
    auto dets = module->detect(f.data, f.width, f.height, f.step, opt, &tm);
    sum_pre += tm.pre_ms;
    sum_inf += tm.infer_ms;
    sum_post += tm.post_ms;
    ++idx;

    int enemy = 0;
    for (auto& d : dets) {
      // armor / dot_matrix：按 class 颜色只保留敌方（打自己人是要出事的）；仅 green_tape 颜色无关不过滤
      if (!color_agnostic && !d.is_enemy(ours)) continue;
      ++enemy;
      if (shown < 10) {
        std::printf("  帧%4d  %-3s conf %.3f  框 [%.1f, %.1f, %.1f, %.1f]\n",
                    idx, rm::kClassNames[d.class_id], d.conf,
                    d.bbox[0], d.bbox[1], d.bbox[2], d.bbox[3]);
        std::printf("        角点 1(%.1f,%.1f) 2(%.1f,%.1f) 3(%.1f,%.1f) 4(%.1f,%.1f)\n",
                    d.pts[0].x, d.pts[0].y, d.pts[1].x, d.pts[1].y,
                    d.pts[2].x, d.pts[2].y, d.pts[3].x, d.pts[3].y);
        ++shown;
      }
      if (!draw.empty()) {
        cv::rectangle(view, cv::Point(static_cast<int>(d.bbox[0]), static_cast<int>(d.bbox[1])),
                      cv::Point(static_cast<int>(d.bbox[2]), static_cast<int>(d.bbox[3])),
                      cv::Scalar(0, 255, 255), 2);
        for (int k = 0; k < 4; ++k) {
          cv::circle(view, cv::Point(static_cast<int>(d.pts[k].x), static_cast<int>(d.pts[k].y)),
                     5, cv::Scalar(0, 0, 255), -1);
        }
        cv::putText(view, rm::kClassNames[d.class_id],
                    cv::Point(static_cast<int>(d.bbox[0]), static_cast<int>(d.bbox[1]) - 6),
                    cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0, 255, 255), 2);
      }
    }
    if (!draw.empty()) last_view = view.clone();
  }

  const double dt = now_ms() - t_start;
  std::printf("\n  共处理 %d 帧，用时 %.1f ms\n", idx, dt);
  if (idx > 0) {
    std::printf("  平均：预处理 %.2f ms  推理 %.2f ms  后处理 %.2f ms\n",
                sum_pre / idx, sum_inf / idx, sum_post / idx);
    std::printf("  **整链 %.1f fps（%.2f ms/帧，含取帧）**\n", idx * 1000.0 / dt, dt / idx);
  }
  if (!draw.empty() && !last_view.empty()) {
    cv::imwrite(draw, last_view);
    std::cout << "  最后一帧可视化已存: " << draw << std::endl;
  }
  cam->close();
  return 0;
}
