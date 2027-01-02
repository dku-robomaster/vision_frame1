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
    check(!conf.get_bool("camera.exposure.auto_bright", true), "嵌套 bool 读对（auto_bright=false）");
    const std::vector<double> band = conf.get_doubles("camera.exposure.target_bright");
    check(band.size() == 2 && near(band[0], 45.0) && near(band[1], 70.0), "行内列表读对");
    // 这一条测的是"嵌套 int 能不能正确解析"，具体数值只是抽样。
    // ⚠ 改 rm_config.yaml 里的 transport.ec.baud 时，这里要跟着改。
    check(conf.get_int("transport.ec.baud", 0) == 115200, "嵌套 int 读对");
    check(near(conf.get_double("camera.exposure.min_fps", 0), 30.0, 1e-9), "多层缩进读对");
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
    if (schemas.count("ec_to_vision")) {
      const auto& s = schemas["ec_to_vision"];
      check(s.cmd() == 2, "ec_to_vision cmd=2");
      check(s.ver() == 8, "ec_to_vision VER 8");
      check(s.size() == 33, "ec_to_vision 固定区 33 字节");
      const int idx = s.index_of("self_color");
      check(idx >= 0 && idx == static_cast<int>(s.fields().size()) - 1 &&
                s.offset_of(idx) == 32,
            "self_color 在字段末尾（偏移 32）");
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
    // VER 5：PC 矢量重画用的原图尺寸 / 标记有效位 / 红十字下沉量
    f.img_w = 1440;
    f.img_h = 1080;
    f.marks_valid = 0x0D;   // drop + target + clean_base
    f.drop_m = 0.17f;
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
    check(s.ver() == 5 && s.size() == 84, "debug_frame VER 5 固定区 84 字节");
    check(f2.img_w == 1440 && f2.img_h == 1080 && f2.marks_valid == 0x0D &&
              near(f2.drop_m, 0.17f),
          "VER 5 img_w/img_h/marks_valid/drop_m 往返一致");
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
    e.self_color = 1;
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
    check(near(e2.v0, 15.5) && e2.mode == 2 && e2.shoot_count == 88 && e2.self_color == 1,
          "通道解出的字段正确");

    // VER 8 新增 self_color：0=红方 1=蓝方，位于固定区最后一个字节（偏移 32）
    for (int color = 0; color <= 1; ++color) {
      rm::tx::EcToVision c;
      c.self_color = static_cast<uint8_t>(color);
      const rm::tx::Payload pc = rm::tx::encode_e2v(s, c);
      check(pc.size() == 33 && pc.data()[32] == static_cast<uint8_t>(color),
            color == 0 ? "self_color=0 写在载荷偏移 32" : "self_color=1 写在载荷偏移 32");
      rm::tx::EcToVision c2;
      c2.self_color = static_cast<uint8_t>(1 - color);
      rm::tx::decode_e2v(s, pc, &c2);
      check(c2.self_color == static_cast<uint8_t>(color),
            color == 0 ? "self_color=0 编解码往返一致" : "self_color=1 编解码往返一致");
    }
    {
      rm::tx::EcToVision d;
      const rm::tx::Payload pd = rm::tx::encode_e2v(s, d);
      check(d.self_color == 0 && pd.data()[32] == 0, "self_color 默认 0（红方）");
    }
    {
      // 旧 C 板 VER 7 的 32 B 载荷（没有 self_color 这一字节）：
      // 解码必须降级为 0（红方），不能被前一个字段 cam_vz 的残值污染。
      rm::tx::Payload old(&s);
      old.resize(32);
      old.set("cam_vz", 3.0);
      rm::tx::EcToVision legacy;
      legacy.self_color = 1;
      rm::tx::decode_e2v(s, old, &legacy);
      check(legacy.self_color == 0, "旧 32 B 载荷缺 self_color → 默认 0（红方）");
    }
  }

  // ⑨ CAN 分片层（与 C 板 dvc_manifold.cpp 同一套规则）
  {
    // 配置走 SocketCAN
    const rm::tx::LinkConfig lc = rm::tx::load_link_config(conf, "ec");
    check(lc.mode == "can" && lc.device == "can0", "transport.ec 配置为 can / can0");
    check(lc.output_mode == rm::tx::OutputMode::kPosition, "transport.ec 配置为位置环");

    const auto& s_v2e = schemas["vision_to_ec"];
    const auto& s_e2v = schemas["ec_to_vision"];
    const auto& s_ast = schemas["assist_to_ec"];
    rm::tx::Payload p_v2e(&s_v2e);
    p_v2e.set("yaw_deg", 12.5);
    p_v2e.set("seq", 7);
    const std::vector<uint8_t> f_v2e = rm::tx::encode_frame(s_v2e.cmd(), p_v2e);
    rm::tx::Payload p_e2v(&s_e2v);
    p_e2v.set("v0", 15.5);
    p_e2v.set("gun_yaw_deg", -3.25);
    p_e2v.set("self_color", 1);
    const std::vector<uint8_t> f_e2v = rm::tx::encode_frame(s_e2v.cmd(), p_e2v);
    rm::tx::Payload p_ast(&s_ast);
    p_ast.set("seq", 9);
    p_ast.set("will_hit", 1);
    const std::vector<uint8_t> f_ast = rm::tx::encode_frame(s_ast.cmd(), p_ast);

    const auto frags_v2e = rm::tx::can_fragment_frame(f_v2e.data(), f_v2e.size());
    const auto frags_e2v = rm::tx::can_fragment_frame(f_e2v.data(), f_e2v.size());
    const auto frags_ast = rm::tx::can_fragment_frame(f_ast.data(), f_ast.size());
    check(f_v2e.size() == 42 && frags_v2e.size() == 6, "vision_to_ec 42 B → 6 片");
    check(f_e2v.size() == 40 && frags_e2v.size() == 6, "ec_to_vision(VER8) 40 B → 6 片");
    check(f_ast.size() == 61 && frags_ast.size() == 9, "assist_to_ec(VER3) 61 B → 9 片");
    check(frags_v2e[0][0] == 0 && frags_v2e[0][1] == 0xA5 && frags_v2e[0][2] == s_v2e.cmd() &&
              frags_v2e[0][4] == static_cast<uint8_t>(s_v2e.size()),
          "首片 = idx0 + A5/CMD/VER/LEN");
    bool frag_ok = true;
    for (size_t i = 0; i < frags_v2e.size(); ++i) {
      if (frags_v2e[i][0] != static_cast<uint8_t>(i)) frag_ok = false;
    }
    check(frag_ok, "分片序号从 0 连续递增");
    check(frags_e2v.back()[0] == 5 && frags_e2v.back()[3] == 1 &&
              frags_e2v.back()[6] == 0 && frags_e2v.back()[7] == 0,
          "ec_to_vision 最后一帧 idx=5、self_color=1 在 Data[3]、补 2 字节 0");
    check(frags_ast.back()[0] == 8 &&
              frags_ast.back()[3] == 1 && frags_ast.back()[6] == 0 && frags_ast.back()[7] == 0,
          "assist_to_ec 最后一帧 idx=8、will_hit=1、补 2 字节 0");

    // 完整重组：逐字节还原
    rm::tx::CanReassembler r;
    int completed = 0;
    for (const auto& f : frags_v2e) completed += r.push(f.data()) ? 1 : 0;
    check(completed == 1 && r.has_frame() && r.take_frame() == f_v2e,
          "vision_to_ec 分片重组逐字节一致");
    rm::tx::CanReassembler r2;
    int completed2 = 0;
    for (const auto& f : frags_ast) completed2 += r2.push(f.data()) ? 1 : 0;
    check(completed2 == 1 && r2.has_frame() && r2.take_frame() == f_ast,
          "assist_to_ec 分片重组逐字节一致");
    rm::tx::CanReassembler r3;
    int completed3 = 0;
    for (const auto& f : frags_e2v) completed3 += r3.push(f.data()) ? 1 : 0;
    check(completed3 == 1 && r3.has_frame() && r3.take_frame() == f_e2v,
          "ec_to_vision 分片重组逐字节一致");

    // 丢中间片：整帧丢弃，不产出半帧；下一个 idx==0 自动恢复
    rm::tx::CanReassembler rl;
    rl.push(frags_v2e[0].data());
    rl.push(frags_v2e[1].data());
    rl.push(frags_v2e[3].data());   // 丢了 idx=2
    check(!rl.has_frame() && rl.dropped_frames() == 1, "丢片 → 丢弃残帧并计数");
    int completed_after_drop = 0;
    for (const auto& f : frags_v2e) completed_after_drop += rl.push(f.data()) ? 1 : 0;
    check(completed_after_drop == 1 && rl.take_frame() == f_v2e, "丢片后下一个 idx=0 恢复整帧");

    // 乱序：idx=2 先到（没有在拼的帧）被忽略，后面 idx=1.. 也进不来，直到下个 idx=0
    rm::tx::CanReassembler ro;
    ro.push(frags_v2e[0].data());
    ro.push(frags_v2e[2].data());
    check(!ro.has_frame() && ro.dropped_frames() == 1, "乱序 → 丢弃当前残帧");
    ro.push(frags_v2e[1].data());
    check(!ro.has_frame(), "残帧丢弃后的续片不产出数据");

    // 假帧头 / 非法 LEN：首片直接丢
    rm::tx::CanReassembler rb;
    uint8_t bad[8] = {0, 0x00, 1, 2, 3, 0x2B, 0, 0};   // SOF 不是 0xA5
    check(!rb.push(bad) && rb.dropped_frames() == 1, "首片 SOF 非法 → 丢弃");
    uint8_t too_long[8] = {0, 0xA5, 1, 2, 0x2C, 0x01, 0, 0};  // LEN=300 > 256
    check(!rb.push(too_long) && rb.dropped_frames() == 2, "首片 LEN 超限 → 丢弃");

    // 连续两帧背靠背：两帧都取出，不串帧
    rm::tx::CanReassembler rm2;
    for (const auto& f : frags_v2e) rm2.push(f.data());
    for (const auto& f : frags_ast) rm2.push(f.data());
    check(rm2.has_frame() && rm2.take_frame() == f_v2e &&
              rm2.has_frame() && rm2.take_frame() == f_ast && !rm2.has_frame(),
          "两帧背靠背连续分片不串帧");
  }

  std::printf("\n%d 通过，%d 失败\n", g_pass, g_fail);
  return g_fail == 0 ? 0 : 1;
}
