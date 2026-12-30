// transport.hpp —— 数据传输层（视觉 ↔ C 板、视觉 ↔ PC）
//
// # 为什么单独抽一层
//   以前"往电控发数据"这件事散在 io 线程里，一句 TODO 顶着。
//   现在它是一个**通用通道**：帧格式、CRC、编解码、串口/UDP/文件后端
//   全部与具体消息无关 —— 加一条新协议只要在 protocol.yaml 里加一段字段定义。
//
// # 帧格式（所有通道通用，见 config/protocol.yaml）
//   +------+--------+------+--------+-------------------+--------+
//   | SOF  |  CMD   | VER  |  LEN   |      PAYLOAD       | CRC16  |
//   | 0xA5 | 1 byte | 1 B  | 2 (LE) |      LEN 字节      | 2 (LE) |
//   +------+--------+------+--------+-------------------+--------+
//   CRC16 : CCITT-FALSE（poly 0x1021, init 0xFFFF, 不反射, xorout 0x0000）
//   覆盖  : SOF 到 PAYLOAD 末尾，**不含 CRC 自身**
//   字节序: 全小端
//
// # 为什么这么设计（为了"好改"）
//   ① **字段表驱动**：protocol.yaml 里的字段定义是格式的**唯一真相**，
//      编码器、解码器、PC 端工具、接口文档全都从它生成 ——
//      改一处，三边同时生效，不会出现"文档说 A、代码发 B"。
//   ② **VER + LEN**：加字段、删字段、改宽度都不破坏分帧。
//      接收端按 LEN 取载荷，VER 不同就只解析自己认识的字段，其余忽略。
//   ③ **通道与消息解耦**：串口/UDP/文件只是后端，换传输方式不改编码器。
//   ④ **CRC 只有一处实现**：全项目只有一个 crc16() 函数。
//
// # 通道
//   ec    : 视觉 ↔ C 板（SocketCAN 分片 / 串口，50 Hz 视觉→电控，心跳 100 ms）
//   debug : 视觉 → PC（UART / UDP / 文件，只发数据不发图像）
#pragma once

#include <atomic>
#include <array>
#include <cstdint>
#include <cstddef>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "config.hpp"

namespace rm {
namespace tx {

// ---------------------------------------------------------------- CRC

// CRC16-CCITT-FALSE：poly 0x1021, init 0xFFFF, 不反射, xorout 0x0000
uint16_t crc16(const uint8_t* data, size_t len);

// ---------------------------------------------------------------- 字段表

enum class FieldType { kU8, kI8, kU16, kI16, kU32, kI32, kF32, kF64 };

size_t field_width(FieldType t);
bool field_type_from_string(const std::string& s, FieldType* out);

struct FieldSpec {
  std::string name;
  FieldType type = FieldType::kF32;
  std::string unit;
  std::string desc;
};

// 一段载荷的格式定义
class Schema {
 public:
  Schema() = default;
  Schema(std::string name, uint8_t cmd, uint8_t ver, std::vector<FieldSpec> fields);

  const std::string& name() const { return name_; }
  uint8_t cmd() const { return cmd_; }
  uint8_t ver() const { return ver_; }
  const std::vector<FieldSpec>& fields() const { return fields_; }
  size_t size() const { return size_; }              // 固定区字节数
  int index_of(const std::string& name) const;
  size_t offset_of(int idx) const;                  // 第 idx 个字段在固定区里的偏移
  size_t width_of(int idx) const;

 private:
  std::string name_;
  uint8_t cmd_ = 0;
  uint8_t ver_ = 0;
  std::vector<FieldSpec> fields_;
  std::vector<size_t> offsets_;
  size_t size_ = 0;
};

// 从 protocol.yaml 建出所有 schema：key = 帧名
std::map<std::string, Schema> load_schemas(const cfg::Config& c);

// ---------------------------------------------------------------- 载荷

// 载荷 = 固定区（按 schema 排布）+ 可选变长区（检测框这种数量不定的）
class Payload {
 public:
  Payload() = default;
  explicit Payload(const Schema* s) : schema_(s), buf_(s ? s->size() : 0, 0) {}

  const Schema* schema() const { return schema_; }

  // 按字段名写数值（自动按 schema 里的类型做窄化转换）
  bool set(const std::string& field, double v);
  // 按字段名读数值
  bool get(const std::string& field, double* v) const;
  bool get_i(const std::string& field, int* v) const;

  // 变长区：按 f32 追加
  void append_f32(float v);
  // 变长区：按固定记录（schema）追加一条
  void append_record(const Schema& rec, const Payload& values);
  // 变长区：追加原始字节（比如 JPEG 图像）
  void append_bytes(const uint8_t* data, size_t n);
  // 取变长区（固定区 fixed_len 之后的字节）
  std::vector<uint8_t> tail(size_t fixed_len) const;

  const uint8_t* data() const { return buf_.data(); }
  uint8_t* mutable_data() { return buf_.data(); }
  size_t size() const { return buf_.size(); }
  void resize(size_t n) { buf_.resize(n, 0); }
  const std::vector<uint8_t>& bytes() const { return buf_; }

 private:
  const Schema* schema_ = nullptr;
  std::vector<uint8_t> buf_;
};

// ---------------------------------------------------------------- 传输后端

class Transport {
 public:
  virtual ~Transport() = default;
  virtual bool open() = 0;
  virtual void close() = 0;
  virtual bool is_open() const = 0;
  // 写。返回写入字节数，<0 表示失败
  virtual int write(const uint8_t* buf, size_t len) = 0;
  // 读。返回读到的字节数；0 = 超时；<0 = 错误
  virtual int read(uint8_t* buf, size_t len, int timeout_ms) = 0;
  virtual const char* kind() const = 0;
};

// 串口（termios 原始模式）
class SerialTransport : public Transport {
 public:
  SerialTransport(std::string dev, int baud);
  ~SerialTransport() override;
  bool open() override;
  void close() override;
  bool is_open() const override { return fd_ >= 0; }
  int write(const uint8_t* buf, size_t len) override;
  int read(uint8_t* buf, size_t len, int timeout_ms) override;
  const char* kind() const override { return "serial"; }
  const std::string& device() const { return dev_; }

 private:
  std::string dev_;
  int baud_;
  int fd_ = -1;
};

// 文件（写文件；调试/回放用，读不支持）
class FileTransport : public Transport {
 public:
  explicit FileTransport(std::string path);
  ~FileTransport() override;
  bool open() override;
  void close() override;
  bool is_open() const override { return f_ != nullptr; }
  int write(const uint8_t* buf, size_t len) override;
  int read(uint8_t*, size_t, int) override { return -1; }
  const char* kind() const override { return "file"; }

 private:
  std::string path_;
  void* f_ = nullptr;
};

// UDP（调试通道走 WiFi 时用）
class UdpTransport : public Transport {
 public:
  UdpTransport(std::string host, int port);
  ~UdpTransport() override;
  bool open() override;
  void close() override;
  bool is_open() const override { return fd_ >= 0; }
  int write(const uint8_t* buf, size_t len) override;
  int read(uint8_t* buf, size_t len, int timeout_ms) override;
  const char* kind() const override { return "udp"; }

 private:
  std::string host_;
  int port_;
  int fd_ = -1;
};

// ---------------------------------------------------------------- 通道

struct ChannelStats {
  uint64_t tx_frames = 0;
  uint64_t rx_frames = 0;
  uint64_t crc_errors = 0;
  uint64_t resyncs = 0;
  uint64_t tx_bytes = 0;
  uint64_t rx_bytes = 0;
  uint64_t tx_fail = 0;
  uint64_t last_tx_ms = 0;
};

class Channel {
 public:
  Channel(std::string name, std::unique_ptr<Transport> t) : name_(std::move(name)), t_(std::move(t)) {}
  ~Channel() { close(); }

  bool open();
  void close();
  bool is_open() const { return t_ && t_->is_open(); }

  // 发一帧：cmd + payload（payload 的 schema 要和 cmd 对得上）
  bool send(uint8_t cmd, const Payload& p);
  // 收一帧：超时返回 false。*cmd 给出命令字，p 按 schema 填好
  bool recv(uint8_t* cmd, Payload* p, int timeout_ms);

  // 发送节流：按 tx_hz 判断现在该不该发
  bool should_send(uint64_t now_ms);   // 非 const：返回 true 时会记下发送时刻
  void set_tx_hz(double hz) { tx_hz_ = hz; }
  double tx_hz() const { return tx_hz_; }

  const ChannelStats& stats() const { return st_; }
  const std::string& name() const { return name_; }
  Transport* transport() { return t_.get(); }

  // 手动注入接收缓冲（测试用）
  void feed(const uint8_t* buf, size_t len);

 private:
  bool fill(int timeout_ms);

  std::string name_;
  std::unique_ptr<Transport> t_;
  ChannelStats st_;
  std::vector<uint8_t> rx_;
  double tx_hz_ = 0.0;
  uint64_t next_send_ms_ = 0;   // 下次允许发送的时刻（累加，保证长期频率准）
};

// 组帧 / 拆帧（暴露出来方便单测与工具复用）
std::vector<uint8_t> encode_frame(uint8_t cmd, const Payload& p);
// 从 buf[pos..] 解析一帧。成功返回 true 并推进 pos；crc_ok 给出这一帧的 CRC 状态。
// crc_errors（可选）累加扫描过程中遇到的 CRC 错帧数 —— 用来做链路统计。
bool decode_frame(const std::vector<uint8_t>& buf, size_t* pos, uint8_t* cmd,
                  const Schema* schema, Payload* out, bool* crc_ok,
                  int* crc_errors = nullptr);

// ---------------------------------------------------------------- CAN 分片
//
// Jetson ↔ C 板走 CAN1 时，A5 整帧按 7 字节分片装进经典 CAN 标准数据帧
// （与 C 板 dvc_manifold.cpp 的收发规则逐条对应）：
//   11 位标准 ID，DLC = 8
//   0x310  Jetson → C 板   vision_to_ec / assist_to_ec
//   0x311  C 板 → Jetson   ec_to_vision
//   Data[0]    = 分片序号 idx（每帧从 0 开始，逐片 +1）
//   Data[1..7] = A5 整帧字节流第 7*idx .. 7*idx+6 字节，最后一帧不足的补 0
// 发送端一帧必须发完再发下一帧；接收端丢片/乱序就丢掉当前残帧，等下个 idx==0。
constexpr uint32_t kCanIdVisionToEc = 0x310U;
constexpr uint32_t kCanIdEcToVision = 0x311U;
constexpr size_t kCanFrameBytes = 8;
constexpr size_t kCanFragBytes = 7;
constexpr size_t kCanMaxPayload = 256;

// 把一整帧 A5 字节流切成若干片 8 字节 CAN 数据（idx + 7 字节数据，末尾补 0）。
std::vector<std::array<uint8_t, kCanFrameBytes>> can_fragment_frame(const uint8_t* frame, size_t len);

// 接收端分片重组：按首片 A5 帧头里的 LEN 只收有效字节，拼满一帧才算完成。
class CanReassembler {
 public:
  // 喂入一片 CAN 数据（Data[0]=idx，Data[1..7]=数据）。返回 true 表示这一片拼出了完整帧。
  bool push(const uint8_t data[kCanFrameBytes]);
  bool has_frame() const { return !frames_.empty(); }
  // 取出一整帧 A5 字节流（没有则返回空）
  std::vector<uint8_t> take_frame();
  // 因丢片/乱序/首片帧头或长度非法而丢弃的帧数
  uint64_t dropped_frames() const { return dropped_frames_; }

 private:
  void reset_partial();

  std::vector<uint8_t> buffer_;
  size_t expected_ = 0;
  uint8_t next_frag_ = 0;
  bool active_ = false;
  uint64_t dropped_frames_ = 0;
  std::vector<std::vector<uint8_t>> frames_;
};

#if defined(__linux__)
// SocketCAN 传输（Jetson ↔ C 板 CAN1）：
//   write(): 把 A5 整帧分片写到 0x310（标准帧，DLC=8）
//   read() : 收 0x311 分片并重组成 A5 字节流交给上层，拆帧/CRC 仍由 Channel 做
//
// 无 C 板/云台时的安全降级（2026-12-30）：
//   独立监听线程用 RX-only socket 盯总线上**任意** CAN 帧（C 板/电调都会周期性广播）。
//   · 只有最近 400 ms 内总线上出现过帧（说明有别的节点在、能 ACK）才允许写 0x310；
//      否则进入降级态：write() 不碰内核发送队列，直接丢弃并返回成功（len），
//      绝不触发无 ACK → mttcan echo_skb occupied / bus-off 循环，也不让上层 50 次失败退出。
//   · 降级态下若总线持续无帧，监听线程每 3 s 自动 `ip link set can0 down/up` 复位一次
//     控制器（带节流，避免 bus-off 循环，也修复 mttcan 接收被拖坏的情况）。
//   · 一旦总线上重新出现帧（C 板/云台接回），下一个监听周期自动恢复发送，无需重启服务。
class CanTransport : public Transport {
 public:
  explicit CanTransport(std::string iface);
  ~CanTransport() override;
  bool open() override;
  void close() override;
  // 逻辑打开：即使 can0 暂时不存在/没 up 也返回 true（接口由后台守护持续重试），
  // 这样上层不会因为开不了 CAN 就丢掉整个链路对象、失去自动重连能力。
  bool is_open() const override { return open_; }
  int write(const uint8_t* buf, size_t len) override;
  int read(uint8_t* buf, size_t len, int timeout_ms) override;
  const char* kind() const override { return "can"; }
  const std::string& device() const { return iface_; }
  // 诊断/测试用
  bool degraded() const { return degraded_.load(); }
  uint64_t tx_dropped() const { return tx_dropped_.load(); }
  uint64_t rx_any_frames() const { return rx_any_frames_.load(); }
  uint64_t iface_resets() const { return reset_count_.load(); }

 private:
  int make_tx_fd();
  int make_mon_fd();
  void ensure_tx_fd(long long now_ms);
  void monitor_loop();
  void reset_interface(long long now_ms);

  std::string iface_;
  bool open_ = false;
  int fd_ = -1;
  int mon_fd_ = -1;
  std::atomic<unsigned> ifindex_{0};
  CanReassembler reassembler_;
  std::vector<uint8_t> rx_bytes_;
  size_t rx_off_ = 0;
  // 跨线程共享（监听线程写、io 线程读）
  std::atomic<bool> stop_{false};
  std::atomic<bool> degraded_{true};
  std::atomic<long long> last_rx_ms_{0};     // 最近一次在总线上看到任意 CAN 帧的时刻
  std::atomic<uint64_t> tx_dropped_{0};      // 降级期间丢弃的整帧数
  std::atomic<uint64_t> rx_any_frames_{0};   // 监听 socket 收到的任意 CAN 帧数
  std::atomic<uint64_t> reset_count_{0};     // 自动复位 can0 的次数
  // 仅 io 线程访问
  long long last_tx_open_ms_ = 0;
  long long last_tx_error_ms_ = 0;
  uint64_t tx_sent_ = 0;
  std::thread mon_;
};
#endif

}  // namespace tx
}  // namespace rm
