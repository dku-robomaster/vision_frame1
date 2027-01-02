// messages.hpp —— 应用层消息（帧格式之外的"这条帧在讲什么"）
//
// 分层：
//   transport 层：只管字节怎么排、CRC 怎么算、串口怎么读写（不认识任何业务）
//   messages 层：认识"云台要转到多少度""电控回了什么弹速"这些具体语义
//   帧格式本身在 config/protocol.yaml 里定义，编码器按字段名写，**加字段不改这里**
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "config.hpp"
#include "transport.hpp"

namespace rm {
namespace tx {

// ---------------------------------------------------------------- 视觉 → 电控
struct VisionToEc {
  float yaw_deg = 0.f;            // 云台偏航指令
  float pitch_deg = 0.f;          // 云台俯仰指令
  float yaw_rate_deg_s = 0.f;     // 偏航角速度指令（send_angles=false 时用）
  float pitch_rate_deg_s = 0.f;
  float distance = 0.f;           // 目标距离 m
  float omega_deg_s = 0.f;        // 目标角速度
  uint8_t valid = 0;              // 1 = 有有效目标
  uint8_t mode = 0;               // 回显当前档位（取自 ec_to_vision.mode）：2=AUTO 1=ASSIST 0=OFF
  uint8_t target_id = 255;        // 目标板号
  uint8_t flags = 0;              // bit0 灰板 / bit1 自旋 / bit2 未补偿自运动
  uint16_t seq = 0;
  uint32_t ts_ms = 0;
  // 开火许可（VER 2 新增）：1 = 几何上现在可以打。
  // ⚠ 只是许可不是命令：最终开火由 C 板裁决（扳机 + 热量 + 拨弹 + 瞄准误差）。
  uint8_t fire_ready = 0;
};

// ---------------------------------------------------------------- 电控 → 视觉
// ⚠ VER 4（2026-11-20）起没有 heat / enemy_hp：这两个量是给操作手看的，
// 由 C 板直接经裁判系统/图传送过去，不经过视觉。视觉也不拿它们做决策
// （开火权在 C 板），所以留着只是白占带宽。别再加回来。
struct EcToVision {
  float v0 = 0.f;                 // 实测弹速 m/s
  uint8_t dial_ready = 0;
  uint8_t mode = 0;               // C 板当前实际档位：2=AUTO 1=ASSIST 0=OFF（X 键循环，上电默认 2）
  uint16_t shoot_count = 0;
  float gun_yaw_deg = 0.f;        // 云台真实角度（标外参用）
  float gun_pitch_deg = 0.f;
  uint32_t ts_ms = 0;
  // ── 相机自运动补偿（VER 3 新增）─────────────────────────────────────
  // 相机（云台）自己的平动速度，单位 m/s，**相机系**（x右 y下 z前）。
  // 用途：瞄准方向 ∝ q(t_hit) + v_cam · t_flight
  //   —— 子弹从发射时刻的枪口出发，目标在命中时刻的位置却相对命中时刻的相机，
  //   差的就是相机在弹丸飞行时间内的位移。视觉算不出这个量，只能电控给。
  float cam_vx = 0.f;
  float cam_vy = 0.f;
  float cam_vz = 0.f;
  // VER 8 新增：C 板当前我方阵营，0=红方（上电默认），1=蓝方（Y 键切换）。
  // 视觉只处理敌方 = 与 self_color 相反颜色的目标。
  uint8_t self_color = 0;
};

// ---------------------------------------------------------------- 操作手提示 → C 板
// 这组数据是"给操作手看的"，C 板拿到后包成官方的 0x0310 帧，经裁判系统转发到
// 图传链路，操作手端的自定义终端程序在屏幕上画标记。
// 官方链路见《RoboMaster 2027 通信协议》§1.4：图传链路 0x0310，300 字节，≤50 Hz。
struct AssistToEc {
  uint16_t seq = 0;
  uint32_t ts_ms = 0;
  uint8_t valid = 0;              // 1 = 有目标
  uint8_t target_id = 255;        // 目标板编号
  float dist_m = 0.f;             // 目标距离
  float aim_px[2] = {0.f, 0.f};   // 绿环（建议命中点）
  float drop_px[2] = {0.f, 0.f};  // 十字（当前炮口落点）
  float target_px[2] = {0.f, 0.f};// 预测命中点
  uint16_t img_w = 0;             // 坐标对应的图像宽高
  uint16_t img_h = 0;
  float flight_ms = 0.f;
  float yaw_deg = 0.f;
  float pitch_deg = 0.f;
  // 上面三个像素坐标在哪个坐标系里：
  //   0 = 视觉相机（我们的工业相机，1440×1080）
  //   1 = 裁判/图传相机（按 referee_camera 的内参与我们相机→裁判相机外参投影）
  // pipeline_main 现在固定发 1：用 referee_camera.* 投影（未标定时是占位默认值，
  // 标定后替换即可；img_w/img_h 也取裁判相机分辨率）。
  uint8_t px_frame = 0;
  // VER 3 新增：1 = Jetson 判定“按当前实际云台姿态，此刻开火会命中”。
  // 由 pipeline_main 的 io 线程结合电控回传的 gun_yaw/gun_pitch 与辅助标记算出来；
  // 0 = 不会命中 / 无目标 / 数据过期。只是提示，不代替电控的开火裁决。
  uint8_t will_hit = 0;
};

// ---------------------------------------------------------------- 调试帧
struct DebugDet {
  float x1 = 0, y1 = 0, x2 = 0, y2 = 0, x3 = 0, y3 = 0, x4 = 0, y4 = 0;
  float conf = 0.f;
  int32_t class_id = 0;
};

struct DebugFrame {
  uint16_t seq = 0;
  uint32_t ts_ms = 0;
  uint8_t mode = 0;               // C 板当前档位；0（OFF）时本帧 valid/fire_ready 置 0、不投影目标标记
  uint8_t valid = 0;
  uint16_t n_det = 0;
  float yaw_deg = 0.f;
  float pitch_deg = 0.f;
  float distance = 0.f;
  float flight_ms = 0.f;
  float yaw_rate_deg_s = 0.f;
  float pitch_rate_deg_s = 0.f;
  float omega_deg_s = 0.f;
  float target_px[2] = {0.f, 0.f};
  float drop_px[2] = {0.f, 0.f};
  float aim_px[2] = {0.f, 0.f};
  float armor_cam[3] = {0.f, 0.f, 0.f};
  // VER 4 追加：视觉认为现在能不能打（1/0）。给 PC 复盘用，不是开火命令。
  uint8_t fire_ready = 0;
  // VER 5 追加：给 PC 端按原图尺寸重画清晰矢量叠加用。
  uint16_t img_w = 0;             // 四角点/标记坐标所在的原始画面宽
  uint16_t img_h = 0;             // 原始画面高
  uint8_t marks_valid = 0;        // bit0 drop / bit1 aim / bit2 target 有效；bit3 图像是无叠加底图
  float drop_m = 0.f;             // 红十字落点下沉量 m（对应画布上的 "drop xx m"）
  std::vector<DebugDet> dets;
};

// 合成画面（叠加后的整幅图），只在 test 模式下发给 PC
// JPEG 放在载荷的变长区里，固定区只有 14 字节的头。
struct DebugImage {
  uint16_t seq = 0;
  uint32_t ts_ms = 0;
  uint16_t width = 0;
  uint16_t height = 0;
  std::vector<uint8_t> jpeg;
};

// ---------------------------------------------------------------- 编解码
// 都是"按字段名读写"，字段表在 protocol.yaml —— 加字段只改那边。
Payload encode_v2e(const Schema& s, const VisionToEc& v);
bool decode_v2e(const Schema& s, const Payload& p, VisionToEc* v);

Payload encode_e2v(const Schema& s, const EcToVision& v);
bool decode_e2v(const Schema& s, const Payload& p, EcToVision* v);

Payload encode_debug(const Schema& s, const Schema& det_rec, const DebugFrame& v);
bool decode_debug(const Schema& s, const Schema& det_rec, const Payload& p, DebugFrame* v);

Payload encode_assist(const Schema& s, const AssistToEc& v);
bool decode_assist(const Schema& s, const Payload& p, AssistToEc* v);

Payload encode_image(const Schema& s, const DebugImage& v);
bool decode_image(const Schema& s, const Payload& p, DebugImage* v);

// ---------------------------------------------------------------- 链路配置

// 视觉输出的物理含义：交给电控的是**云台角**还是**云台角速度**
//
// 这是唯一需要跟电控对齐的"语义开关"，改它不用改任何算法：
//   position（位置环）：电控把 yaw_deg / pitch_deg 当作目标角，自己的 PID 转到位
//   velocity（速度环）：电控把 yaw_rate_deg_s / pitch_rate_deg_s 当作目标角速度，自己积分
// 帧里两组字段是**同时存在**的，所以切换只影响填哪一组、另一组置 0。
enum class OutputMode { kPosition = 0, kVelocity = 1 };

struct LinkConfig {
  bool enabled = false;
  std::string device;        // 串口设备（serial）或 SocketCAN 接口名（can，如 can0）
  int baud = 460800;
  double tx_hz = 100.0;      // 缺省发送频率上限 100 Hz（YAML transport.ec.tx_hz / debug.tx_hz 覆盖）
  int heartbeat_ms = 100;
  int timeout_ms = 200;
  OutputMode output_mode = OutputMode::kPosition;   // 位置环 / 速度环
  double assist_hz = 20.0;   // 操作手提示帧的频率 20 Hz（0 = 不发）
  // debug 专用
  std::string mode = "serial";   // serial | udp | file
  std::string udp_host = "127.0.0.1";
  int udp_port = 5600;
  std::string file_path;
  bool send_detections = true;
  // 合成画面（只在 test 模式有意义；比赛模式会被强制关掉）
  bool send_images = false;
  double image_fps = 5.0;      // 画面帧率
  int image_max_width = 720;   // 超过就等比缩小再编码
  int image_quality = 80;      // JPEG 质量 1-100
  int image_max_bytes = 30000; // UDP 单帧（含帧头+CRC）字节上限；<=0 不限
  // true：发给 PC 的 debug_image 用无叠加底图（本地显示/存图仍保留 Jetson 旧叠加）。
  // PC viewer 用 debug_frame 的数值坐标重画清晰矢量；默认 false 保持旧消费者行为。
  bool clean_base = false;
};

LinkConfig load_link_config(const cfg::Config& c, const std::string& section);

// 按配置造一条通道（后端 can/serial/udp/file）；当前平台不支持 can 时返回 nullptr
std::unique_ptr<Channel> make_link(const std::string& name, const LinkConfig& lc);

}  // namespace tx
}  // namespace rm
