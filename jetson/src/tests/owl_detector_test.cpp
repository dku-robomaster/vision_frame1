// owl_detector_test.cpp —— OWL+OpenCV 检测器单图 / 帧率验证工具
//
// 用法：
//   ./rm_owl_detector_test --engine models/encoder_512_fp16.engine --image ~/owlvit/100.jpg
//                          [--iters 30] [--conf 0.085] [--config config/rm_config.yaml]
//                          [--target armor|green_tape|dot_matrix] [--prompt-index N]
//                          [--our-color red|blue]
//                          [--subpixel] [--draw /tmp/owl_draw.jpg]
//   ./rm_owl_detector_test --image-dir <帧目录> [...]   # 批量逐帧一次推理，每帧输出一行 JSON
//
// 输出每条检测的 class_id / 名称 / conf / 四角点 / bbox，以及平均 pre/infer/post 耗时与 FPS。
// 不带敌方颜色过滤，方便核对蓝/红两块板；下游 aimer 才会按 aimer.ours 过滤。
// 检测目标/提示词/索引/阈值来自 --config（默认 config/rm_config.yaml，也认 RM_OWL_CONFIG；
// --config 会覆盖环境变量）：--target 覆盖 model.prompt_mode，--prompt-index 覆盖 model.prompt；
// --our-color 且未显式固定 prompt 时，dot_matrix 自动选敌方颜色行（红方→row0 Blue，蓝方→row1 Red）；
// 不传 --conf 时全局最低分下限取 YAML model.conf_thres（实际阈值 = max(thresholds[target], conf_thres)）。
// 改 YAML 后重新运行本程序即可看到所选目标/提示词的效果。
#include <opencv2/opencv.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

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
  std::string image_path;
  std::string image_dir;
  std::string draw_path;
  int iters = 30;
  float conf = 0.085f;
  bool cli_conf = false;
  bool subpixel = false;
  std::string config_path;
  std::string target_override;
  std::string our_color;
  int prompt_index = 0;
  bool cli_prompt_index = false;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&](const char* what) -> std::string {
      if (i + 1 >= argc) { std::cerr << "[error] " << what << " 缺参数" << std::endl; std::exit(2); }
      return argv[++i];
    };
    if (a == "--engine") engine = next("--engine");
    else if (a == "--image") image_path = next("--image");
    else if (a == "--image-dir") image_dir = next("--image-dir");
    else if (a == "--iters") iters = std::stoi(next("--iters"));
    else if (a == "--conf") { conf = std::stof(next("--conf")); cli_conf = true; }
    else if (a == "--draw") draw_path = next("--draw");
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
    else if (a == "--our-color") our_color = next("--our-color");
    else if (a == "--subpixel") subpixel = true;
    else if (a == "--help" || a == "-h") {
      std::cerr << "用法: " << argv[0] << " --engine <engine> --image <图> [--iters 30]"
                   " [--conf 0.085] [--config config/rm_config.yaml]"
                   " [--target armor|green_tape|dot_matrix] [--prompt-index N] [--our-color red|blue]"
                   " [--subpixel] [--draw out.jpg]"
                << std::endl;
      return 0;
    } else {
      std::cerr << "[error] 未知参数 " << a << std::endl;
      return 2;
    }
  }
  if (image_path.empty() && image_dir.empty()) {
    std::cerr << "用法: " << argv[0] << " --engine <engine> --image <图> [--iters 30]"
                 " [--conf 0.085] [--config config/rm_config.yaml]"
                 " [--target armor|green_tape|dot_matrix] [--prompt-index N] [--our-color red|blue]"
                 " [--subpixel] [--draw out.jpg]"
                 "\n      或 --image-dir <目录> 批量逐帧推理"
              << std::endl;
    return 2;
  }
  if (!target_override.empty() && target_override != "armor" &&
      target_override != "green_tape" && target_override != "dot_matrix") {
    std::cerr << "[error] 未知检测目标 --target " << target_override
              << "（有效值：armor / green_tape / dot_matrix）" << std::endl;
    return 2;
  }
  if (!config_path.empty()) setenv("RM_OWL_CONFIG", config_path.c_str(), 1);
  if (subpixel) setenv("RM_OWL_SUBPIXEL", "1", 1);
  if (!target_override.empty()) setenv("RM_OWL_TARGET", target_override.c_str(), 1);
  if (cli_prompt_index) {
    const std::string idx_s = std::to_string(prompt_index);
    setenv("RM_OWL_PROMPT_INDEX", idx_s.c_str(), 1);
  }
  if (!cli_conf) {
    // 全局最低分下限默认取 YAML model.conf_thres（0.04），让 thresholds[target] 生效；
    // 显式 --conf 时作为额外的 hard floor（实际阈值 = max(thresholds[target], conf)）。
    const char* env_cfg = std::getenv("RM_OWL_CONFIG");
    const std::string cfg_path =
        (env_cfg && *env_cfg) ? std::string(env_cfg) : std::string("config/rm_config.yaml");
    rm::cfg::Config rcfg;
    if (rcfg.load(cfg_path)) {
      conf = static_cast<float>(rcfg.get_double("model.conf_thres", conf));
    }
  }

  auto detector = rm::make_default_detector();
  if (!detector) {
    std::cerr << "[error] make_default_detector() 返回空" << std::endl;
    return 1;
  }
  std::cout << "[test] 加载检测器 " << detector->name() << " engine=" << engine << std::endl;
  if (!detector->load(engine) || !detector->ok()) {
    std::cerr << "[error] 检测器 load 失败" << std::endl;
    return 1;
  }
  auto* owl = dynamic_cast<rm::OwlDetector*>(detector.get());
  if (owl) {
    const char* env_idx_now = std::getenv("RM_OWL_PROMPT_INDEX");
    const bool prompt_explicit = cli_prompt_index || (env_idx_now && *env_idx_now);
    if (!our_color.empty() && !prompt_explicit && owl->prompt_mode() == "dot_matrix") {
      const rm::TeamColor ours = rm::parse_team_color(our_color);
      const int row = (ours == rm::TeamColor::kRed) ? 0 : 1;
      if (!owl->set_active_prompt_row(row)) {
        std::cerr << "[error] --our-color=" << our_color << " 切 prompt row=" << row << " 失败"
                  << std::endl;
        return 1;
      }
      std::printf("[test] --our-color=%s → 敌方=%s → dot_matrix prompt row=%d (%s)\n",
                  our_color.c_str(), ours == rm::TeamColor::kRed ? "蓝方" : "红方", row,
                  row == 0 ? "Blue" : "Red");
    }
    const auto active = owl->prompts();
    std::cout << "[test] config=" << owl->config_path() << " target=" << owl->prompt_mode()
              << " prompt_mode=" << owl->prompt_mode()
              << " prompt_index=" << owl->prompt_index() << " prompt_total=" << owl->prompt_count()
              << " prompt_threshold=" << owl->prompt_threshold() << " conf_floor=" << conf << " prompt=\""
              << (active.empty() ? "" : active[0]) << "\"" << std::endl;
    std::cout << "[test] text_meta=" << owl->text_meta_path() << " text_embed=" << owl->text_embed_path()
              << " active_prompts=" << active.size() << " thresholds=" << owl->thresholds().size() << std::endl;
  }

  rm::DetectOptions opt;
  opt.conf_thres = conf;

  if (!image_dir.empty()) {
    namespace fs = std::filesystem;
    std::vector<std::string> files;
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(image_dir, ec)) {
      if (!e.is_regular_file()) continue;
      const auto ext = e.path().extension().string();
      if (ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp") {
        files.push_back(e.path().string());
      }
    }
    std::sort(files.begin(), files.end());
    if (files.empty()) {
      std::cerr << "[error] 目录里没有图片：" << image_dir << std::endl;
      return 1;
    }
    int hit_frames = 0;
    for (const auto& path : files) {
      cv::Mat img = cv::imread(path, cv::IMREAD_COLOR);
      if (img.empty()) continue;
      // 逐图评测口径：每个文件都是独立场景，检测前清零 dot_matrix 时序状态，
      // 避免把上一张不相关图片的板假设/环模型带进来经 ROI 恢复虚增命中。
      if (owl) owl->reset_tracking();
      rm::DetectTiming tm;
      std::vector<rm::Detection> dets =
          detector->detect(img.data, img.cols, img.rows, static_cast<int>(img.step), opt, &tm);
      if (!dets.empty()) ++hit_frames;
      const std::string base = fs::path(path).filename().string();
      std::printf("BATCH %s dets=%zu", base.c_str(), dets.size());
      for (size_t i = 0; i < dets.size() && i < 2; ++i) {
        const auto& d = dets[i];
        std::printf(" det%zu=class%d/conf%.3f/bbox[%.1f,%.1f,%.1f,%.1f]"
                    " pts=[%.2f,%.2f;%.2f,%.2f;%.2f,%.2f;%.2f,%.2f]",
                    i, d.class_id, d.conf, d.bbox[0], d.bbox[1], d.bbox[2], d.bbox[3],
                    d.pts[0].x, d.pts[0].y, d.pts[1].x, d.pts[1].y, d.pts[2].x, d.pts[2].y,
                    d.pts[3].x, d.pts[3].y);
      }
      std::printf("\n");
      std::fflush(stdout);
    }
    std::printf("BATCH_SUMMARY total=%zu hit=%d\n", files.size(), hit_frames);
    return 0;
  }

  cv::Mat img = cv::imread(image_path, cv::IMREAD_COLOR);
  if (img.empty()) {
    std::cerr << "[error] 读不到图片：" << image_path << std::endl;
    return 1;
  }
  rm::DetectTiming tm;
  std::vector<rm::Detection> dets;
  for (int i = 0; i < 3; ++i) {
    if (owl) owl->reset_tracking();
    dets = detector->detect(img.data, img.cols, img.rows, static_cast<int>(img.step), opt, &tm);
  }
  double sum_pre = 0, sum_inf = 0, sum_post = 0;
  const int n = std::max(1, iters);
  const double t_wall0 = now_ms();
  for (int i = 0; i < n; ++i) {
    // 单图重复计时：每轮从空跟踪状态开始（评测的是该帧 OWL 实测 + tracker 首帧行为）。
    if (owl) owl->reset_tracking();
    dets = detector->detect(img.data, img.cols, img.rows, static_cast<int>(img.step), opt, &tm);
    sum_pre += tm.pre_ms; sum_inf += tm.infer_ms; sum_post += tm.post_ms;
  }
  const double wall = now_ms() - t_wall0;
  const double avg_total = (sum_pre + sum_inf + sum_post) / n;

  std::printf("\n== image %s  %dx%d  detector=%s\n", image_path.c_str(), img.cols, img.rows,
              detector->name());
  std::printf("== iterations=%d  avg pre %.2f ms  infer %.2f ms  post %.2f ms  sum %.2f ms  -> %.1f fps"
              "  (wall %.1f fps)\n",
              n, sum_pre / n, sum_inf / n, sum_post / n, avg_total,
              avg_total > 0 ? 1000.0 / avg_total : 0.0, n * 1000.0 / wall);
  std::printf("== detections=%zu\n", dets.size());
  for (size_t i = 0; i < dets.size(); ++i) {
    const auto& d = dets[i];
    const char* name = (d.class_id >= 0 && d.class_id < rm::kNumClasses) ? rm::kClassNames[d.class_id] : "?";
    std::printf("  det[%zu] class=%d(%s) conf=%.3f bbox=[%.1f, %.1f, %.1f, %.1f]\n", i,
                d.class_id, name, d.conf, d.bbox[0], d.bbox[1], d.bbox[2], d.bbox[3]);
    std::printf("         pts=[(%.2f,%.2f), (%.2f,%.2f), (%.2f,%.2f), (%.2f,%.2f)]\n",
                d.pts[0].x, d.pts[0].y, d.pts[1].x, d.pts[1].y, d.pts[2].x, d.pts[2].y,
                d.pts[3].x, d.pts[3].y);
  }
  // 便于脚本比对的单行 JSON
  std::printf("JSON {\"image\":\"%s\",\"width\":%d,\"height\":%d,\"detector\":\"%s\",\"dets\":[",
              image_path.c_str(), img.cols, img.rows, detector->name());
  for (size_t i = 0; i < dets.size(); ++i) {
    const auto& d = dets[i];
    std::printf("%s{\"class_id\":%d,\"name\":\"%s\",\"conf\":%.4f,\"pts\":[[%.2f,%.2f],[%.2f,%.2f],"
                "[%.2f,%.2f],[%.2f,%.2f]],\"bbox\":[%.1f,%.1f,%.1f,%.1f]}",
                i ? "," : "", d.class_id,
                (d.class_id >= 0 && d.class_id < rm::kNumClasses) ? rm::kClassNames[d.class_id] : "?",
                d.conf, d.pts[0].x, d.pts[0].y, d.pts[1].x, d.pts[1].y, d.pts[2].x, d.pts[2].y,
                d.pts[3].x, d.pts[3].y, d.bbox[0], d.bbox[1], d.bbox[2], d.bbox[3]);
  }
  std::printf("]}\n");

  if (!draw_path.empty()) {
    cv::Mat vis = img.clone();
    for (const auto& d : dets) {
      cv::rectangle(vis, cv::Point(static_cast<int>(d.bbox[0]), static_cast<int>(d.bbox[1])),
                    cv::Point(static_cast<int>(d.bbox[2]), static_cast<int>(d.bbox[3])),
                    cv::Scalar(0, 255, 255), 2);
      for (int k = 0; k < 4; ++k) {
        cv::circle(vis, cv::Point(static_cast<int>(d.pts[k].x), static_cast<int>(d.pts[k].y)), 5,
                   k == 0 ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 0, 255), -1);
        cv::putText(vis, std::to_string(k), cv::Point(static_cast<int>(d.pts[k].x) + 5,
                    static_cast<int>(d.pts[k].y) - 3), cv::FONT_HERSHEY_SIMPLEX, 0.5,
                    cv::Scalar(0, 255, 0), 1);
      }
      const char* name = (d.class_id >= 0 && d.class_id < rm::kNumClasses) ? rm::kClassNames[d.class_id] : "?";
      cv::putText(vis, cv::format("%s %.3f", name, d.conf),
                  cv::Point(static_cast<int>(d.bbox[0]), std::max(16, static_cast<int>(d.bbox[1]) - 6)),
                  cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0, 255, 255), 2);
    }
    if (!cv::imwrite(draw_path, vis)) {
      std::cerr << "[warn] 写图失败：" << draw_path << std::endl;
    } else {
      std::cout << "[test] 可视化已存: " << draw_path << std::endl;
    }
  }
  return 0;
}
