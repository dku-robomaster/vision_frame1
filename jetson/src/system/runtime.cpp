// runtime.cpp —— 运行模式的实现
#include "runtime.hpp"

#include <cstdio>

namespace rm {

RunMode parse_run_mode(const std::string& s) {
  if (s == "competition" || s == "official" || s == "match" || s == "正式" || s == "比赛") {
    return RunMode::kCompetition;
  }
  if (s == "bench" || s == "台架" || s == "offline") {
    return RunMode::kBench;
  }
  if (s == "stream" || s == "debug" || s == "watch" || s == "monitor" ||
      s == "监看" || s == "看图") {
    return RunMode::kStream;
  }
  return RunMode::kTest;   // test / 开发 / 其它一律当 test
}

const char* run_mode_name(RunMode m) {
  switch (m) {
    case RunMode::kCompetition: return "competition";
    case RunMode::kBench: return "bench";
    case RunMode::kStream: return "stream";
    default: return "test";
  }
}

void RuntimeSettings::print_banner(const std::string& config_path) const {
  auto yn = [](bool b) { return b ? "是" : "否"; };
  std::printf("[mode] %s", run_mode_name(mode));
  switch (mode) {
    case RunMode::kCompetition:
      std::printf("（比赛模式：只和 C 板通信）\n");
      break;
    case RunMode::kBench:
      std::printf("（台架模式：不往外发任何帧）\n");
      break;
    case RunMode::kStream:
      std::printf("（监看模式：C 板照常收帧 + 叠加画面推给 PC）\n");
      break;
    default:
      std::printf("（开发调试模式：全开）\n");
      break;
  }
  std::printf("        往 C 板发帧：%s    往 PC 发调试帧：%s    发合成画面：%s    "
              "存合成画面：%s    开窗口显示：%s\n",
              yn(send_to_ec), yn(send_to_pc), yn(image_stream),
              yn(save_images), yn(display));
  std::printf("        参数来自 %s（模式在 runtime.mode，命令行 --mode 可临时覆盖）\n",
              config_path.c_str());
}

RuntimeSettings resolve_runtime(const cfg::Config& c, const std::string& mode_override) {
  RuntimeSettings r;

  // 模式：命令行 > 配置文件 > 默认 test
  // ⚠ 配置里的值要**无条件先读一遍**：只有读过，启动时的"多余键"诊断才不会
  //   把 runtime.mode 误报成"没人读、改了不生效"（命令行覆盖时最容易撞上）。
  const std::string cfg_mode = c.get_string("runtime.mode", "test");
  const std::string mode_str = mode_override.empty() ? cfg_mode : mode_override;
  r.mode = parse_run_mode(mode_str);

  // 逐项开关先按配置文件读（test 模式就完全用它们）
  r.send_to_ec = c.get_bool("transport.ec.enabled", true);
  // 调试通道默认**关**：配置里没写 transport.debug 整段就是不带调试通道。
  // ⚠ 先 has() 再读：不然每次启动都会在"缺键"告警里刷一行
  //   （get_* 在键不存在时会把路径记进 missing_）。
  r.send_to_pc = c.has("transport.debug.enabled") &&
                 c.get_bool("transport.debug.enabled", false);
  r.save_images = !c.get_string("pipeline.save_dir", "").empty();
  r.display = c.get_bool("pipeline.display", false);

  // 再按模式覆盖
  switch (r.mode) {
    case RunMode::kCompetition:
      // 比赛：只和 C 板说话，其余一律关掉。
      // 注意这里用"强制关"，不是"读配置"—— 配置文件里留着 debug.enabled: true
      // 是为了平时调试方便，比赛模式不该被它带偏。
      r.send_to_ec = true;
      r.send_to_pc = false;
      r.save_images = false;
      r.display = false;
      r.image_stream = false;
      break;
    case RunMode::kBench:
      // 台架：不打扰电控，图像留着慢慢看
      r.send_to_ec = false;
      r.send_to_pc = false;
      r.display = false;
      r.image_stream = false;
      break;
    case RunMode::kStream:
      // 监看：给 C 板的帧一个字都不改（send_to_ec 保持配置值），
      // 另外把调试通道打开、画面推过去。不落盘、不开板子上的窗口 ——
      // 这个模式是给 SSH 无头场景用的，PC 上有窗口就够了。
      r.send_to_pc = true;
      r.save_images = false;
      r.display = false;
      r.image_stream = true;
      break;
    case RunMode::kTest:
    default:
      // test 本来就在发合成画面（只要有调试通道），保持老行为
      r.image_stream = true;
      break;
  }
  return r;
}


}  // namespace rm
