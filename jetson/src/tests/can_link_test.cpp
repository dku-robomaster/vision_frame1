// can_link_test.cpp —— 无 CAN 总线时的链路降级自测（不需要真实 CAN 硬件）
//
// 跑法（Linux, 在 jetson 目录下）：
//   g++ -std=c++17 -O2 -I include src/tests/can_link_test.cpp src/comm/transport.cpp
//       src/system/config.cpp -o /tmp/rm_can_link_test -lpthread
//   /tmp/rm_can_link_test
//
// 检的东西：
//   ① 接口不存在时 CanTransport::open() 也返回 true（不阻塞/不丢链路对象）
//   ② 降级态：write() 不返回失败（返回 len，内部丢弃并计数），上层不会触发连续失败退出
//   ③ 降级态：read() 立即返回 0，不阻塞 io 线程
//   ④ close() 能及时停掉监听线程（不会卡住退出/重启）
// 真实的“总线上有帧 → 自动恢复发送”“总线静默 → 自动复位 can0”需要在 Jetson 的 can0 上
// 用 candump 观察验证（见 README 第 6 节）。
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>

#include "transport.hpp"

namespace {
int g_pass = 0, g_fail = 0;
void check(bool ok, const char* what) {
  if (ok) {
    ++g_pass;
    std::printf("  [PASS] %s\n", what);
  } else {
    ++g_fail;
    std::printf("  [FAIL] %s\n", what);
  }
}
}  // namespace

int main() {
  std::printf("===== CAN 无总线降级自测 =====\n");
#if defined(__linux__)
  const std::string dev = "rmtest_nocan0";   // 故意用一个不存在的接口名，绝不碰 can0
  rm::tx::CanTransport can(dev);
  const auto t0 = std::chrono::steady_clock::now();
  const bool opened = can.open();
  check(opened, "接口不存在时 open() 仍返回 true（不阻塞视觉启动）");
  check(can.is_open(), "is_open() 为逻辑打开状态");
  check(can.degraded(), "启动即降级（先只监听，不向空总线发送）");

  // 写几帧：应当被安全丢弃，返回 len（不算发送失败），不进入内核发送队列
  int sent_ok = 0;
  for (int i = 0; i < 5; ++i) {
    uint8_t frame[42];
    std::memset(frame, 0xA5, sizeof(frame));
    const int n = can.write(frame, sizeof(frame));
    if (n == static_cast<int>(sizeof(frame))) ++sent_ok;
  }
  check(sent_ok == 5, "降级态 write() 返回 len（上层不会计为发送失败）");
  check(can.tx_dropped() == 5, "降级态丢弃帧计数 +5");
  check(can.rx_any_frames() == 0, "无总线时收不到任何帧");

  uint8_t buf[64];
  const auto r0 = std::chrono::steady_clock::now();
  const int rn = can.read(buf, sizeof(buf), 0);
  const auto r1 = std::chrono::steady_clock::now();
  check(rn == 0, "降级态 read(timeout=0) 返回 0");
  check(std::chrono::duration_cast<std::chrono::milliseconds>(r1 - r0).count() < 50,
        "read 不阻塞 io 线程（<50 ms）");

  can.close();
  const auto t1 = std::chrono::steady_clock::now();
  const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
  check(!can.is_open(), "close() 后 is_open() 为 false");
  check(ms < 2000, "open→write/read→close 全程 <2 s（监听线程可及时退出）");
  std::printf("  耗时 %lld ms\n", static_cast<long long>(ms));
#else
  std::printf("  [SKIP] 非 Linux 平台没有 SocketCAN\n");
#endif
  std::printf("\n%d 通过，%d 失败\n", g_pass, g_fail);
  return g_fail == 0 ? 0 : 1;
}
