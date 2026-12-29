// transport_test.cpp —— P9 验收：配置解析 + 传输层
//
// 跑法（在 Jetson 上）：
//   cd ~/rm_vision/jetson/build && ./rm_transport_test
//
// 检的东西：
//   ① CRC16-CCITT-FALSE 的标准校验值
//   ② YAML 子集解析（嵌套 map、行内列表、注释、多键列表项）
//   ③ protocol.yaml → schema（字段表驱动）
//   ④ 组帧/拆帧往返，字段值不丢
//   ⑤ CRC 错能被发现
//   ⑥ 前面有垃圾字节时能重新同步
//   ⑦ 变长区（检测框数组）往返
//   ⑧ 通道层收帧
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "config.hpp"
#include "messages.hpp"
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

bool near(double a, double b, double eps = 1e-4) { return std::fabs(a - b) <= eps; }

}  // namespace

int main(int argc, char** argv) {
  const std::string cfg_path = (argc > 1) ? argv[1] : "config/rm_config.yaml";
  const std::string proto_path = (argc > 2) ? argv[2] : "config/protocol.yaml";

  std::printf("===== 传输层验收 =====\n");

  // ① CRC 标准校验值：CRC16-CCITT-FALSE("123456789") = 0x29B1
  {
    const char* s = "123456789";
    const uint16_t c = rm::tx::crc16(reinterpret_cast<const uint8_t*>(s), 9);
    std::printf("  CRC16(\"123456789\") = 0x%04X\n", c);
    check(c == 0x29B1, "CRC16-CCITT-FALSE 标准校验值 0x29B1");
  }

  // ② YAML 解析
  rm::cfg::Config conf;
  {
    const bool ok = conf.load(cfg_path);
    check(ok, ("读配置 " + cfg_path).c_str());
    if (!ok) {
      std::printf("  错误：%s\n", conf.error().c_str());
      return 1;
    }
    // fx 是标定出来的，会随重标变化 —— 这里只验证"读出来是个合理的焦距"，
  // 不写死具体数值（写死过一次，重标之后测试就红了）
  check(conf.get_double("intrinsics.fx", 0) > 500.0 && conf.get_double("intrinsics.fx", 0) < 8000.0,
        "intrinsics.fx 读出来是合理焦距");
    check(near(conf.get_double("ballistics.k1", 0), 3.0e-4, 1e-9), "ballistics.k1 读对");
    check(conf.get_string("aimer.ours", "") == "red", "aimer.ours 读对");
    check(conf.get_bool("camera.exposure.auto_bright", false), "嵌套 bool 读对");
    const std::vector<double> band = conf.get_doubles("camera.exposure.target_bright");
    check(band.size() == 2 && near(band[0], 45.0) && near(band[1], 70.0), "行内列表读对");
    // 这一条测的是"嵌套 int 能不能正确解析"，具体数值只是抽样。
    // ⚠ 改 rm_config.yaml 里的 transport.ec.baud 时，这里要跟着改。
    check(conf.get_int("transport.ec.baud", 0) == 115200, "嵌套 int 读对");
    check(near(conf.get_double("mpc.q_rate", 0), 0.01, 1e-9), "多层缩进读对");
  }

  // ③ 协议 schema
  rm::cfg::Config pconf;
  std::map<std::string, rm::tx::Schema> schemas;
  {
    const bool ok = pconf.load(proto_path);
    check(ok, ("读协议 " + proto_path).c_str());
    if (!ok) {
      std::printf("  错误：%s\n", pconf.error().c_str());
      return 1;
    }
    schemas = rm::tx::load_schemas(pconf);
    // C 板相关的三条帧是必须的。debug_frame / debug_image / det 属于监看通道
    // （Jetson → PC），2026-11-20 接回来了：有就顺带测（见后面的变长区测试），
    // 没有也不该让这个程序失败。所以**只按名字查，不按数量卡**。
    check(schemas.count("vision_to_ec") && schemas.count("ec_to_vision") &&
              schemas.count("assist_to_ec"),
          "三条 C 板帧名齐全");
    check(schemas.size() >= 3, "protocol.yaml 读出的定义数 ≥ 3");
    if (schemas.count("vision_to_ec")) {
      const auto& s = schemas["vision_to_ec"];
      check(s.cmd() == 1, "vision_to_ec cmd=1");
      check(s.index_of("yaw_deg") >= 0 && s.index_of("ts_ms") >= 0, "字段名查得到");
      // 固定区长度 = 各字段宽度之和
      size_t sum = 0;
      for (const auto& f : s.fields()) sum += rm::tx::field_width(f.type);
      check(s.size() == sum, "固定区长度 = 字段宽度之和");
    }
  }

  if (!schemas.count("vision_to_ec") || !schemas.count("ec_to_vision") ||
      !schemas.count("assist_to_ec")) {
    std::printf("  协议定义不全，后面没法测\n");
    return 1;
  }

  // ④ 组帧 → 拆帧往返
  {
    const auto& s = schemas["vision_to_ec"];
    rm::tx::VisionToEc v;
    v.yaw_deg = 12.5f;
    v.pitch_deg = -3.25f;
    v.distance = 4.75f;
    v.omega_deg_s = 120.f;
    v.valid = 1;
    v.mode = 1;
    v.target_id = 3;
    v.flags = 2;
    v.seq = 4242;
    v.ts_ms = 123456;
    const rm::tx::Payload p = rm::tx::encode_v2e(s, v);
    const std::vector<uint8_t> frame = rm::tx::encode_frame(s.cmd(), p);
    check(frame.size() == 5 + s.size() + 2, "帧长 = 头5 + 载荷 + CRC2");

    rm::tx::Payload out(&s);
    uint8_t cmd = 0;
    size_t pos = 0;
    bool crc_ok = false;
    const bool got = rm::tx::decode_frame(frame, &pos, &cmd, &s, &out, &crc_ok);
    check(got && crc_ok && cmd == s.cmd(), "拆帧成功且 CRC 正确");

    rm::tx::VisionToEc v2;
    rm::tx::decode_v2e(s, out, &v2);
    check(near(v2.yaw_deg, v.yaw_deg) && near(v2.pitch_deg, v.pitch_deg) &&
              near(v2.distance, v.distance) && near(v2.omega_deg_s, v.omega_deg_s),
          "浮点字段往返一致");
    check(v2.valid == v.valid && v2.mode == v.mode && v2.target_id == v.target_id &&
              v2.flags == v.flags && v2.seq == v.seq && v2.ts_ms == v.ts_ms,
          "整数字段往返一致");
  }

  // ⑤ CRC 错要能被发现
  {
    const auto& s = schemas["vision_to_ec"];
    rm::tx::Payload p(&s);
    p.set("yaw_deg", 1.0);
    std::vector<uint8_t> frame = rm::tx::encode_frame(s.cmd(), p);
    frame[8] ^= 0xFF;                      // 改一个载荷字节
    rm::tx::Payload out(&s);
    size_t pos = 0;
    bool crc_ok = true;
    uint8_t cmd = 0;
    const bool got = rm::tx::decode_frame(frame, &pos, &cmd, &s, &out, &crc_ok);
    check(!got && !crc_ok, "载荷被改 → CRC 报错");
  }

  // ⑥ 垃圾字节后重新同步
  {
    const auto& s = schemas["vision_to_ec"];
    rm::tx::Payload p(&s);
    p.set("yaw_deg", 7.0);
    std::vector<uint8_t> frame = rm::tx::encode_frame(s.cmd(), p);
    std::vector<uint8_t> dirty;
    const uint8_t junk[] = {0x00, 0xA5, 0x13, 0x37, 0xA5};
    dirty.insert(dirty.end(), junk, junk + sizeof(junk));
    dirty.insert(dirty.end(), frame.begin(), frame.end());
    rm::tx::Payload out(&s);
    uint8_t cmd = 0;
    size_t pos = 0;
    bool crc_ok = false;
    const bool got = rm::tx::decode_frame(dirty, &pos, &cmd, &s, &out, &crc_ok);
    check(got && crc_ok, "前面有垃圾也能找到帧");
    double yaw = 0;
    out.get("yaw_deg", &yaw);
    check(near(yaw, 7.0), "重同步后拿到的值是对的");
  }

  // ⑦ 变长区（检测框）
  //    debug_frame/det 属于监看通道（Jetson → PC），2026-11-20 接回来了，
  //    所以正常情况下这一段会跑；定义不在时跳过，不算失败。
  if (schemas.count("debug_frame") == 0 || schemas.count("det") == 0) {
    std::printf("  [SKIP] 没有 debug_frame/det 定义，跳过变长区测试\n");
  } else {
    const auto& s = schemas["debug_frame"];
    const auto& rec = schemas["det"];
    rm::tx::DebugFrame f;
    f.seq = 9;
    f.ts_ms = 777;
    f.valid = 1;
    f.yaw_deg = 3.5f;
    f.pitch_deg = -1.5f;
    f.distance = 2.25f;
    f.target_px[0] = 100.5f;
    f.target_px[1] = 200.25f;
    for (int i = 0; i < 3; ++i) {
      rm::tx::DebugDet d;
      d.x1 = static_cast<float>(i) * 10.f;
      d.y1 = 1.f;
      d.x2 = 2.f;
      d.y2 = 3.f;
      d.x3 = 4.f;
      d.y3 = 5.f;
      d.x4 = 6.f;
      d.y4 = 7.f;
      d.conf = 0.5f + static_cast<float>(i) * 0.1f;
      d.class_id = i;
      f.dets.push_back(d);
    }
    f.n_det = 3;
    const rm::tx::Payload p = rm::tx::encode_debug(s, rec, f);
    check(p.size() == s.size() + 3 * rec.size(), "变长区长度 = 3 条记录");

    rm::tx::Payload out(&s);
    uint8_t cmd = 0;
    size_t pos = 0;
    bool crc_ok = false;
    const std::vector<uint8_t> frame = rm::tx::encode_frame(s.cmd(), p);
    const bool got = rm::tx::decode_frame(frame, &pos, &cmd, &s, &out, &crc_ok);
    check(got && crc_ok, "调试帧往返");

    rm::tx::DebugFrame f2;
    rm::tx::decode_debug(s, rec, out, &f2);
    check(f2.dets.size() == 3, "解出 3 条检测");
    bool same = f2.dets.size() == 3;
    for (size_t i = 0; i < f2.dets.size() && i < f.dets.size(); ++i) {
      same = same && near(f2.dets[i].x1, f.dets[i].x1) && near(f2.dets[i].conf, f.dets[i].conf) &&
             f2.dets[i].class_id == f.dets[i].class_id;
    }
    check(same, "检测框内容往返一致");
    check(near(f2.target_px[0], 100.5) && near(f2.target_px[1], 200.25), "像素坐标往返一致");
  }  // 变长区测试（protocol.yaml 里有 debug_frame/det 才跑）

  // ⑧ 通道层收帧（用 feed 模拟串口收到的东西）
  {
    const auto& s = schemas["ec_to_vision"];
    rm::tx::EcToVision e;
    e.v0 = 15.5f;
    e.dial_ready = 1;
    e.mode = 2;
    e.shoot_count = 88;
    e.gun_yaw_deg = 11.f;
    e.gun_pitch_deg = -5.f;
    e.ts_ms = 999999;
    const std::vector<uint8_t> frame = rm::tx::encode_frame(s.cmd(), rm::tx::encode_e2v(s, e));

    auto tr = std::make_unique<rm::tx::FileTransport>("/tmp/rm_transport_test.bin");
    rm::tx::Channel ch("test", std::move(tr));
    // 不 open（文件后端会真的建文件，这里只想测解析）→ 直接用 feed
    ch.feed(frame.data(), frame.size());
    uint8_t cmd = 0;
    rm::tx::Payload out(&s);
    const bool got = ch.recv(&cmd, &out, 0);
    check(got && cmd == s.cmd(), "通道收帧");
    rm::tx::EcToVision e2;
    rm::tx::decode_e2v(s, out, &e2);
    check(near(e2.v0, 15.5) && e2.mode == 2 && e2.shoot_count == 88,
          "通道解出的字段正确");
  }

  std::printf("\n%d 通过，%d 失败\n", g_pass, g_fail);
  return g_fail == 0 ? 0 : 1;
}
