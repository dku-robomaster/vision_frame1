// messages.cpp —— 应用层消息的编解码 + 链路配置
#include "messages.hpp"

#include <algorithm>
#include <cstdio>

namespace rm {
namespace tx {

// ---------------------------------------------------------------- 视觉 → 电控
Payload encode_v2e(const Schema& s, const VisionToEc& v) {
  Payload p(&s);
  p.set("yaw_deg", v.yaw_deg);
  p.set("pitch_deg", v.pitch_deg);
  p.set("yaw_rate_deg_s", v.yaw_rate_deg_s);
  p.set("pitch_rate_deg_s", v.pitch_rate_deg_s);
  p.set("distance", v.distance);
  p.set("omega_deg_s", v.omega_deg_s);
  p.set("valid", v.valid);
  p.set("mode", v.mode);
  p.set("target_id", v.target_id);
  p.set("flags", v.flags);
  p.set("seq", v.seq);
  p.set("ts_ms", v.ts_ms);
  p.set("fire_ready", v.fire_ready);
  return p;
}

bool decode_v2e(const Schema& s, const Payload& p, VisionToEc* v) {
  if (!v) return false;
  double d = 0;
  p.get("yaw_deg", &d); v->yaw_deg = static_cast<float>(d);
  p.get("pitch_deg", &d); v->pitch_deg = static_cast<float>(d);
  p.get("yaw_rate_deg_s", &d); v->yaw_rate_deg_s = static_cast<float>(d);
  p.get("pitch_rate_deg_s", &d); v->pitch_rate_deg_s = static_cast<float>(d);
  p.get("distance", &d); v->distance = static_cast<float>(d);
  p.get("omega_deg_s", &d); v->omega_deg_s = static_cast<float>(d);
  p.get("valid", &d); v->valid = static_cast<uint8_t>(d);
  p.get("mode", &d); v->mode = static_cast<uint8_t>(d);
  p.get("target_id", &d); v->target_id = static_cast<uint8_t>(d);
  p.get("flags", &d); v->flags = static_cast<uint8_t>(d);
  p.get("seq", &d); v->seq = static_cast<uint16_t>(d);
  p.get("ts_ms", &d); v->ts_ms = static_cast<uint32_t>(d);
  // VER 2 新增：开火许可。老版本帧里没有这一位，get 失败时 d 保持 0
  // → fire_ready = 0（不允许开火），是安全的降级。
  p.get("fire_ready", &d); v->fire_ready = static_cast<uint8_t>(d);
  (void)s;
  return true;
}

// ---------------------------------------------------------------- 电控 → 视觉
// ⚠ VER 4 起没有 heat / enemy_hp：血量和热量由 C 板直接发给操作手端，
// 视觉既不用它们做决策也不转手，留着只是白占带宽。别再加回来。
Payload encode_e2v(const Schema& s, const EcToVision& v) {
  Payload p(&s);
  p.set("v0", v.v0);
  p.set("dial_ready", v.dial_ready);
  p.set("mode", v.mode);
  p.set("shoot_count", v.shoot_count);
  p.set("gun_yaw_deg", v.gun_yaw_deg);
  p.set("gun_pitch_deg", v.gun_pitch_deg);
  p.set("ts_ms", v.ts_ms);
  p.set("cam_vx", v.cam_vx);
  p.set("cam_vy", v.cam_vy);
  p.set("cam_vz", v.cam_vz);
  // VER 8 新增：我方阵营（0=红 1=蓝）
  p.set("self_color", v.self_color);
  return p;
}

bool decode_e2v(const Schema& s, const Payload& p, EcToVision* v) {
  if (!v) return false;
  double d = 0;
  p.get("v0", &d); v->v0 = static_cast<float>(d);
  p.get("dial_ready", &d); v->dial_ready = static_cast<uint8_t>(d);
  p.get("mode", &d); v->mode = static_cast<uint8_t>(d);
  p.get("shoot_count", &d); v->shoot_count = static_cast<uint16_t>(d);
  p.get("gun_yaw_deg", &d); v->gun_yaw_deg = static_cast<float>(d);
  p.get("gun_pitch_deg", &d); v->gun_pitch_deg = static_cast<float>(d);
  p.get("ts_ms", &d); v->ts_ms = static_cast<uint32_t>(d);
  // 相机自运动补偿（VER 3 新增）。老版本 C 板发的帧里没有这些字段，
  // p.get 失败时 d 保持 0 → 等于"相机不动"，是安全的降级。
  p.get("cam_vx", &d); v->cam_vx = static_cast<float>(d);
  p.get("cam_vy", &d); v->cam_vy = static_cast<float>(d);
  p.get("cam_vz", &d); v->cam_vz = static_cast<float>(d);
  // 我方阵营（VER 8 新增）。⚠ 先置 0（红方）再读：老版本 C 板发的 32 B 帧里
  // 没有这一位，p.get 失败时 d 还留着上一个字段 cam_vz 的值，不能直接拿来用。
  v->self_color = 0;
  if (p.get("self_color", &d)) {
    v->self_color = static_cast<uint8_t>(d);
  }
  (void)s;
  return true;
}

// ---------------------------------------------------------------- 调试帧
Payload encode_debug(const Schema& s, const Schema& det_rec, const DebugFrame& v) {
  Payload p(&s);
  p.set("seq", v.seq);
  p.set("ts_ms", v.ts_ms);
  p.set("mode", v.mode);
  p.set("valid", v.valid);
  p.set("n_det", v.n_det);
  p.set("yaw_deg", v.yaw_deg);
  p.set("pitch_deg", v.pitch_deg);
  p.set("distance", v.distance);
  p.set("flight_ms", v.flight_ms);
  p.set("yaw_rate_deg_s", v.yaw_rate_deg_s);
  p.set("pitch_rate_deg_s", v.pitch_rate_deg_s);
  p.set("omega_deg_s", v.omega_deg_s);
  p.set("target_px_x", v.target_px[0]);
  p.set("target_px_y", v.target_px[1]);
  p.set("drop_px_x", v.drop_px[0]);
  p.set("drop_px_y", v.drop_px[1]);
  p.set("aim_px_x", v.aim_px[0]);
  p.set("aim_px_y", v.aim_px[1]);
  p.set("armor_cam_x", v.armor_cam[0]);
  p.set("armor_cam_y", v.armor_cam[1]);
  p.set("armor_cam_z", v.armor_cam[2]);
  // VER 4 追加：视觉认为现在能不能打（给 PC 复盘用，不是开火命令）
  p.set("fire_ready", v.fire_ready);
  // VER 5 追加：原图尺寸、逐项标记有效位、红十字下沉量
  p.set("img_w", v.img_w);
  p.set("img_h", v.img_h);
  p.set("marks_valid", v.marks_valid);
  p.set("drop_m", v.drop_m);
  // 变长区：每条检测一条记录
  for (const DebugDet& d : v.dets) {
    Payload rec(&det_rec);
    rec.set("x1", d.x1);
    rec.set("y1", d.y1);
    rec.set("x2", d.x2);
    rec.set("y2", d.y2);
    rec.set("x3", d.x3);
    rec.set("y3", d.y3);
    rec.set("x4", d.x4);
    rec.set("y4", d.y4);
    rec.set("conf", d.conf);
    rec.set("class_id", d.class_id);
    p.append_record(det_rec, rec);
  }
  return p;
}

bool decode_debug(const Schema& s, const Schema& det_rec, const Payload& p, DebugFrame* v) {
  if (!v) return false;
  double d = 0;
  p.get("seq", &d); v->seq = static_cast<uint16_t>(d);
  p.get("ts_ms", &d); v->ts_ms = static_cast<uint32_t>(d);
  p.get("mode", &d); v->mode = static_cast<uint8_t>(d);
  p.get("valid", &d); v->valid = static_cast<uint8_t>(d);
  p.get("n_det", &d); v->n_det = static_cast<uint16_t>(d);
  p.get("yaw_deg", &d); v->yaw_deg = static_cast<float>(d);
  p.get("pitch_deg", &d); v->pitch_deg = static_cast<float>(d);
  p.get("distance", &d); v->distance = static_cast<float>(d);
  p.get("flight_ms", &d); v->flight_ms = static_cast<float>(d);
  p.get("yaw_rate_deg_s", &d); v->yaw_rate_deg_s = static_cast<float>(d);
  p.get("pitch_rate_deg_s", &d); v->pitch_rate_deg_s = static_cast<float>(d);
  p.get("omega_deg_s", &d); v->omega_deg_s = static_cast<float>(d);
  p.get("target_px_x", &d); v->target_px[0] = static_cast<float>(d);
  p.get("target_px_y", &d); v->target_px[1] = static_cast<float>(d);
  p.get("drop_px_x", &d); v->drop_px[0] = static_cast<float>(d);
  p.get("drop_px_y", &d); v->drop_px[1] = static_cast<float>(d);
  p.get("aim_px_x", &d); v->aim_px[0] = static_cast<float>(d);
  p.get("aim_px_y", &d); v->aim_px[1] = static_cast<float>(d);
  p.get("armor_cam_x", &d); v->armor_cam[0] = static_cast<float>(d);
  p.get("armor_cam_y", &d); v->armor_cam[1] = static_cast<float>(d);
  p.get("armor_cam_z", &d); v->armor_cam[2] = static_cast<float>(d);
  // VER 4 追加
  p.get("fire_ready", &d); v->fire_ready = static_cast<uint8_t>(d);
  // VER 5 追加（旧帧没有这些字段时保持默认 0）
  v->img_w = 0; v->img_h = 0; v->marks_valid = 0; v->drop_m = 0.f;
  if (p.get("img_w", &d)) v->img_w = static_cast<uint16_t>(d);
  if (p.get("img_h", &d)) v->img_h = static_cast<uint16_t>(d);
  if (p.get("marks_valid", &d)) v->marks_valid = static_cast<uint8_t>(d);
  if (p.get("drop_m", &d)) v->drop_m = static_cast<float>(d);
  // 变长区
  v->dets.clear();
  const size_t rec_size = det_rec.size();
  if (rec_size > 0 && p.size() > s.size()) {
    const size_t n = (p.size() - s.size()) / rec_size;
    for (size_t i = 0; i < n; ++i) {
      Payload rec(&det_rec);
      rec.resize(rec_size);
      std::copy(p.data() + s.size() + i * rec_size,
                p.data() + s.size() + (i + 1) * rec_size, rec.mutable_data());
      DebugDet det;
      double dd = 0;
      rec.get("x1", &dd); det.x1 = static_cast<float>(dd);
      rec.get("y1", &dd); det.y1 = static_cast<float>(dd);
      rec.get("x2", &dd); det.x2 = static_cast<float>(dd);
      rec.get("y2", &dd); det.y2 = static_cast<float>(dd);
      rec.get("x3", &dd); det.x3 = static_cast<float>(dd);
      rec.get("y3", &dd); det.y3 = static_cast<float>(dd);
      rec.get("x4", &dd); det.x4 = static_cast<float>(dd);
      rec.get("y4", &dd); det.y4 = static_cast<float>(dd);
      rec.get("conf", &dd); det.conf = static_cast<float>(dd);
      rec.get("class_id", &dd); det.class_id = static_cast<int32_t>(dd);
      v->dets.push_back(det);
    }
  }
  return true;
}

// ---------------------------------------------------------------- 操作手提示
Payload encode_assist(const Schema& s, const AssistToEc& v) {
  Payload p(&s);
  p.set("seq", v.seq);
  p.set("ts_ms", v.ts_ms);
  p.set("valid", v.valid);
  p.set("target_id", v.target_id);
  p.set("dist_m", v.dist_m);
  p.set("aim_px_x", v.aim_px[0]);
  p.set("aim_px_y", v.aim_px[1]);
  p.set("drop_px_x", v.drop_px[0]);
  p.set("drop_px_y", v.drop_px[1]);
  p.set("target_px_x", v.target_px[0]);
  p.set("target_px_y", v.target_px[1]);
  p.set("img_w", v.img_w);
  p.set("img_h", v.img_h);
  p.set("flight_ms", v.flight_ms);
  p.set("yaw_deg", v.yaw_deg);
  p.set("pitch_deg", v.pitch_deg);
  p.set("px_frame", v.px_frame);
  p.set("will_hit", v.will_hit);
  return p;
}

bool decode_assist(const Schema& s, const Payload& p, AssistToEc* v) {
  if (!v) return false;
  double d = 0;
  p.get("seq", &d); v->seq = static_cast<uint16_t>(d);
  p.get("ts_ms", &d); v->ts_ms = static_cast<uint32_t>(d);
  p.get("valid", &d); v->valid = static_cast<uint8_t>(d);
  p.get("target_id", &d); v->target_id = static_cast<uint8_t>(d);
  p.get("dist_m", &d); v->dist_m = static_cast<float>(d);
  p.get("aim_px_x", &d); v->aim_px[0] = static_cast<float>(d);
  p.get("aim_px_y", &d); v->aim_px[1] = static_cast<float>(d);
  p.get("drop_px_x", &d); v->drop_px[0] = static_cast<float>(d);
  p.get("drop_px_y", &d); v->drop_px[1] = static_cast<float>(d);
  p.get("target_px_x", &d); v->target_px[0] = static_cast<float>(d);
  p.get("target_px_y", &d); v->target_px[1] = static_cast<float>(d);
  p.get("img_w", &d); v->img_w = static_cast<uint16_t>(d);
  p.get("img_h", &d); v->img_h = static_cast<uint16_t>(d);
  p.get("flight_ms", &d); v->flight_ms = static_cast<float>(d);
  p.get("yaw_deg", &d); v->yaw_deg = static_cast<float>(d);
  p.get("pitch_deg", &d); v->pitch_deg = static_cast<float>(d);
  p.get("px_frame", &d); v->px_frame = static_cast<uint8_t>(d);
  p.get("will_hit", &d); v->will_hit = static_cast<uint8_t>(d);
  (void)s;
  return true;
}

// ---------------------------------------------------------------- 合成画面
Payload encode_image(const Schema& s, const DebugImage& v) {
  Payload p(&s);
  p.set("seq", v.seq);
  p.set("ts_ms", v.ts_ms);
  p.set("width", v.width);
  p.set("height", v.height);
  p.set("jpeg_len", static_cast<double>(v.jpeg.size()));
  // 变长区：JPEG 原样追在固定区后面
  p.append_bytes(v.jpeg.data(), v.jpeg.size());
  return p;
}

bool decode_image(const Schema& s, const Payload& p, DebugImage* v) {
  if (!v) return false;
  double d = 0;
  p.get("seq", &d); v->seq = static_cast<uint16_t>(d);
  p.get("ts_ms", &d); v->ts_ms = static_cast<uint32_t>(d);
  p.get("width", &d); v->width = static_cast<uint16_t>(d);
  p.get("height", &d); v->height = static_cast<uint16_t>(d);
  double n = 0;
  p.get("jpeg_len", &n);
  v->jpeg = p.tail(s.size());
  // 用 jpeg_len 兜底：万一载荷长度和字段对不上，以实际尾巴为准但记下来
  if (n > 0 && static_cast<size_t>(n) < v->jpeg.size()) {
    v->jpeg.resize(static_cast<size_t>(n));
  }
  return true;
}

// ---------------------------------------------------------------- 链路配置
LinkConfig load_link_config(const cfg::Config& c, const std::string& section) {
  LinkConfig lc;
  const std::string p = "transport." + section;

  // 整段没写 = 这条链路不启用，而且**一个键都不去读**。
  // 为什么要提前返回：配置体检会把"代码读但文件里没有"的键列出来告警，
  // 而 transport.debug 那一段已经整段删掉了（调试改走 C 板 serial plot /
  // Jetson 本机显示器），不提前返回的话每次启动都会刷一屏"缺键"，
  // 看着像配置坏了。
  if (!c.has(p + ".enabled")) {
    lc.enabled = false;
    return lc;
  }

  const bool is_ec = (section == "ec");   // 两条链路的键不完全一样

  // 两条链路都有的：后端、设备、波特率、发送频率、文件落地路径
  lc.enabled = c.get_bool(p + ".enabled", lc.enabled);
  lc.mode = c.get_string(p + ".mode", lc.mode);
  lc.device = c.get_string(p + ".device", lc.device);
  lc.baud = c.get_int(p + ".baud", lc.baud);
  lc.tx_hz = c.get_double(p + ".tx_hz", lc.tx_hz);
  lc.file_path = c.get_string(p + ".file_path", lc.file_path);

  if (is_ec) {
    // 只有电控链路才有的：心跳/超时、位置环还是速度环、操作手提示频率
    // ⚠ 电控链路**没有** udp 后端（C 板走 CAN1，旧 UART 保留为 serial 后端），
    //   所以这里也不读 udp_host/udp_port —— 配置里那两个键已经删了。
    lc.heartbeat_ms = c.get_int(p + ".heartbeat_ms", lc.heartbeat_ms);
    lc.timeout_ms = c.get_int(p + ".timeout_ms", lc.timeout_ms);
    lc.assist_hz = c.get_double(p + ".assist_hz", lc.assist_hz);
    // 输出语义：position（位置环，发角度）/ velocity（速度环，发角速度）
    // 兼容旧键 send_angles（true=position，false=velocity），两边都写了以 output_mode 为准
    if (c.has(p + ".output_mode")) {
      const std::string om = c.get_string(p + ".output_mode", "position");
      if (om == "velocity" || om == "speed" || om == "rate") {
        lc.output_mode = OutputMode::kVelocity;
      } else {
        lc.output_mode = OutputMode::kPosition;
      }
    } else if (c.has(p + ".send_angles")) {
      lc.output_mode = c.get_bool(p + ".send_angles", true) ? OutputMode::kPosition
                                                            : OutputMode::kVelocity;
    }
  } else {
    // 只有调试链路才有的：UDP 目标、检测框、合成画面
    lc.udp_host = c.get_string(p + ".udp_host", lc.udp_host);
    lc.udp_port = c.get_int(p + ".udp_port", lc.udp_port);
    lc.send_detections = c.get_bool(p + ".send_detections", lc.send_detections);
    lc.send_images = c.get_bool(p + ".send_images", lc.send_images);
    lc.image_fps = c.get_double(p + ".image_fps", lc.image_fps);
    lc.image_max_width = c.get_int(p + ".image_max_width", lc.image_max_width);
    lc.image_quality = c.get_int(p + ".image_quality", lc.image_quality);
    lc.image_max_bytes = c.get_int(p + ".image_max_bytes", lc.image_max_bytes);
    lc.clean_base = c.get_bool(p + ".clean_base", lc.clean_base);
  }
  return lc;
}

std::unique_ptr<Channel> make_link(const std::string& name, const LinkConfig& lc) {
  std::unique_ptr<Transport> t;
  if (lc.mode == "udp") {
    t = std::make_unique<UdpTransport>(lc.udp_host, lc.udp_port);
  } else if (lc.mode == "file") {
    t = std::make_unique<FileTransport>(lc.file_path);
  } else if (lc.mode == "can") {
#if defined(__linux__)
    t = std::make_unique<CanTransport>(lc.device);
#else
    std::fprintf(stderr, "[can] 当前平台不支持 SocketCAN（仅 Linux/Jetson），mode: can 不可用\n");
    return nullptr;
#endif
  } else {
    t = std::make_unique<SerialTransport>(lc.device, lc.baud);
  }
  auto ch = std::make_unique<Channel>(name, std::move(t));
  ch->set_tx_hz(lc.tx_hz);
  return ch;
}

}  // namespace tx
}  // namespace rm
