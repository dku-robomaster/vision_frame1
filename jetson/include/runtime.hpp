// runtime.hpp —— 运行模式
//
// 为什么要有模式：
//   同一个程序要干四件事，行为却不一样：
//     · 比赛时：只和 C 板说话，绝不往 PC 发东西（带宽、隐私、还有"别在比赛时
//                突然往调试口灌数据"），也不该往硬盘存图（SD 卡会写坏、也占空间）
//     · 开发时：全开，往 PC 发调试帧、存合成画面，方便看
//     · 台架时：只跑相机+推理+存图，不对外发任何帧（标定、测帧率时用，
//                不然会打扰连着的电控板）
//     · 监看时：**照常跟 C 板说话**，同时把叠加画面推给 PC 看一眼。
//                这是唯一"边比赛边看画面"的模式 —— 调枪、调弹道时用。
//
// 所以有四种模式。模式是"一组开关的快捷方式"，配置文件里的逐项开关仍然有效
// （test 模式就是完全按配置文件走）。
//
// 模式只决定"要不要做"，不决定"怎么做"—— 帧格式、算法、参数一概不变。
#pragma once

#include <string>

#include "config.hpp"

namespace rm {

enum class RunMode {
  kTest = 0,        // 开发调试：全开
  kCompetition = 1, // 比赛：只和 C 板通信
  kBench = 2,       // 台架：只采集+推理+存图，不对外发
  kStream = 3,      // 监看：跟 C 板照常通信 + 把叠加画面推给 PC
};

// 字符串 ↔ 模式。"competition" 也可以写 "official" / "match" / "正式"
// "stream" 也可以写 "debug" / "watch" / "monitor" / "监看" / "看图"
RunMode parse_run_mode(const std::string& s);
const char* run_mode_name(RunMode m);

// 模式生效后的实际行为
struct RuntimeSettings {
  RunMode mode = RunMode::kTest;
  bool send_to_ec = true;   // 往 C 板发帧
  bool send_to_pc = true;   // 往 PC 发调试帧
  bool save_images = true;  // 存合成画面到磁盘
  bool display = false;     // 开窗口显示
  // 这个模式是否要把叠加画面推给 PC。注意它只管"要不要发图"，
  // 真正发不发还要看 transport.debug.send_images 那个开关。
  bool image_stream = false;
  // 起始提示横幅（一行行打出来，让人一眼看清现在是什么状态）
  void print_banner(const std::string& config_path) const;
};


// 从配置算出生效设置。
//   mode_override 非空时用它（命令行优先），否则用配置里的 runtime.mode。
RuntimeSettings resolve_runtime(const cfg::Config& c, const std::string& mode_override);

}  // namespace rm
