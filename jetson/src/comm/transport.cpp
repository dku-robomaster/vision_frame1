// transport.cpp —— 数据传输层实现
#include "transport.hpp"

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <string.h>
#include <sys/socket.h>
#include <termios.h>
#include <unistd.h>

#if defined(__linux__)
#include <linux/can.h>
#include <linux/can/raw.h>
#include <net/if.h>
#include <sys/ioctl.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>

namespace rm {
namespace tx {

// ---------------------------------------------------------------- CRC

uint16_t crc16(const uint8_t* data, size_t len) {
  uint16_t crc = 0xFFFF;                 // CCITT-FALSE
  for (size_t i = 0; i < len; ++i) {
    crc ^= static_cast<uint16_t>(data[i]) << 8;
    for (int b = 0; b < 8; ++b) {
      if (crc & 0x8000) crc = static_cast<uint16_t>((crc << 1) ^ 0x1021);
      else crc = static_cast<uint16_t>(crc << 1);
    }
  }
  return crc;
}

// ---------------------------------------------------------------- 字段表

size_t field_width(FieldType t) {
  switch (t) {
    case FieldType::kU8:
    case FieldType::kI8: return 1;
    case FieldType::kU16:
    case FieldType::kI16: return 2;
    case FieldType::kU32:
    case FieldType::kI32:
    case FieldType::kF32: return 4;
    case FieldType::kF64: return 8;
  }
  return 4;
}

bool field_type_from_string(const std::string& s, FieldType* out) {
  if (s == "u8") { *out = FieldType::kU8; return true; }
  if (s == "i8") { *out = FieldType::kI8; return true; }
  if (s == "u16") { *out = FieldType::kU16; return true; }
  if (s == "i16") { *out = FieldType::kI16; return true; }
  if (s == "u32") { *out = FieldType::kU32; return true; }
  if (s == "i32") { *out = FieldType::kI32; return true; }
  if (s == "f32") { *out = FieldType::kF32; return true; }
  if (s == "f64") { *out = FieldType::kF64; return true; }
  return false;
}

Schema::Schema(std::string name, uint8_t cmd, uint8_t ver, std::vector<FieldSpec> fields)
    : name_(std::move(name)), cmd_(cmd), ver_(ver), fields_(std::move(fields)) {
  size_t off = 0;
  for (const auto& f : fields_) {
    offsets_.push_back(off);
    off += field_width(f.type);
  }
  size_ = off;
}

int Schema::index_of(const std::string& name) const {
  for (size_t i = 0; i < fields_.size(); ++i) {
    if (fields_[i].name == name) return static_cast<int>(i);
  }
  return -1;
}

size_t Schema::offset_of(int idx) const {
  if (idx < 0 || idx >= static_cast<int>(offsets_.size())) return 0;
  return offsets_[static_cast<size_t>(idx)];
}

size_t Schema::width_of(int idx) const {
  if (idx < 0 || idx >= static_cast<int>(fields_.size())) return 0;
  return field_width(fields_[static_cast<size_t>(idx)].type);
}

// 从 protocol.yaml 建 schema。
//   frames  → 有 cmd 的帧定义
//   records → 变长记录（没有 cmd，只有字段表）
std::map<std::string, Schema> load_schemas(const cfg::Config& c) {
  std::map<std::string, Schema> out;
  auto load_list = [&](const char* key, bool is_frame) {
    const cfg::Node* list = c.get(key);
    if (!list || !list->is_list()) {
      if (is_frame) std::fprintf(stderr, "[transport] protocol.yaml 里没有 %s 列表\n", key);
      return;
    }
    for (const cfg::Node& fr : list->list) {
      if (!fr.is_map()) continue;
      const cfg::Node* nm = fr.find("name");
      if (!nm) continue;
      const cfg::Node* cm = fr.find("cmd");
      const cfg::Node* vr = fr.find("ver");
      std::vector<FieldSpec> fields;
      const cfg::Node* fl = fr.find("fields");
      if (fl && fl->is_list()) {
        for (const cfg::Node& f : fl->list) {
          if (!f.is_map()) continue;
          const cfg::Node* fn = f.find("name");
          const cfg::Node* ft = f.find("type");
          if (!fn || !ft) continue;
          FieldSpec fs;
          fs.name = fn->scalar;
          if (!field_type_from_string(ft->scalar, &fs.type)) {
            std::fprintf(stderr, "[transport] 字段 %s 的类型 '%s' 不认识，跳过\n",
                         fs.name.c_str(), ft->scalar.c_str());
            continue;
          }
          if (const cfg::Node* u = f.find("unit")) fs.unit = u->scalar;
          if (const cfg::Node* d = f.find("desc")) fs.desc = d->scalar;
          fields.push_back(std::move(fs));
        }
      }
      Schema sch(nm->scalar,
                  static_cast<uint8_t>(cm && !cm->scalar.empty() ? std::stoi(cm->scalar) : 0),
                  static_cast<uint8_t>(vr && !vr->scalar.empty() ? std::stoi(vr->scalar) : 1),
                  std::move(fields));
      out[sch.name()] = std::move(sch);
    }
  };
  load_list("frames", true);
  load_list("records", false);
  return out;
}

// ---------------------------------------------------------------- 载荷

namespace {

void put_raw(uint8_t* dst, FieldType t, double v) {
  switch (t) {
    case FieldType::kU8: { uint8_t x = static_cast<uint8_t>(v); std::memcpy(dst, &x, 1); break; }
    case FieldType::kI8: { int8_t x = static_cast<int8_t>(v); std::memcpy(dst, &x, 1); break; }
    case FieldType::kU16: { uint16_t x = static_cast<uint16_t>(v); std::memcpy(dst, &x, 2); break; }
    case FieldType::kI16: { int16_t x = static_cast<int16_t>(v); std::memcpy(dst, &x, 2); break; }
    case FieldType::kU32: { uint32_t x = static_cast<uint32_t>(v); std::memcpy(dst, &x, 4); break; }
    case FieldType::kI32: { int32_t x = static_cast<int32_t>(v); std::memcpy(dst, &x, 4); break; }
    case FieldType::kF32: { float x = static_cast<float>(v); std::memcpy(dst, &x, 4); break; }
    case FieldType::kF64: { double x = v; std::memcpy(dst, &x, 8); break; }
  }
}

double get_raw(const uint8_t* src, FieldType t) {
  switch (t) {
    case FieldType::kU8: { uint8_t x; std::memcpy(&x, src, 1); return x; }
    case FieldType::kI8: { int8_t x; std::memcpy(&x, src, 1); return x; }
    case FieldType::kU16: { uint16_t x; std::memcpy(&x, src, 2); return x; }
    case FieldType::kI16: { int16_t x; std::memcpy(&x, src, 2); return x; }
    case FieldType::kU32: { uint32_t x; std::memcpy(&x, src, 4); return x; }
    case FieldType::kI32: { int32_t x; std::memcpy(&x, src, 4); return x; }
    case FieldType::kF32: { float x; std::memcpy(&x, src, 4); return x; }
    case FieldType::kF64: { double x; std::memcpy(&x, src, 8); return x; }
  }
  return 0.0;
}

}  // namespace

bool Payload::set(const std::string& field, double v) {
  if (!schema_) return false;
  const int idx = schema_->index_of(field);
  if (idx < 0) return false;
  const size_t off = schema_->offset_of(idx);
  const size_t w = schema_->width_of(idx);
  if (off + w > buf_.size()) return false;
  put_raw(buf_.data() + off, schema_->fields()[static_cast<size_t>(idx)].type, v);
  return true;
}

bool Payload::get(const std::string& field, double* v) const {
  if (!schema_) return false;
  const int idx = schema_->index_of(field);
  if (idx < 0) return false;
  const size_t off = schema_->offset_of(idx);
  const size_t w = schema_->width_of(idx);
  if (off + w > buf_.size()) return false;
  *v = get_raw(buf_.data() + off, schema_->fields()[static_cast<size_t>(idx)].type);
  return true;
}

bool Payload::get_i(const std::string& field, int* v) const {
  double d = 0;
  if (!get(field, &d)) return false;
  *v = static_cast<int>(d);
  return true;
}

void Payload::append_f32(float v) {
  const size_t old = buf_.size();
  buf_.resize(old + 4, 0);
  std::memcpy(buf_.data() + old, &v, 4);
}

void Payload::append_record(const Schema& rec, const Payload& values) {
  const size_t old = buf_.size();
  buf_.resize(old + rec.size(), 0);
  for (const auto& f : rec.fields()) {
    double v = 0;
    if (values.get(f.name, &v)) {
      put_raw(buf_.data() + old + rec.offset_of(rec.index_of(f.name)), f.type, v);
    }
  }
}

void Payload::append_bytes(const uint8_t* data, size_t n) {
  if (!data || n == 0) return;
  const size_t old = buf_.size();
  buf_.resize(old + n, 0);
  std::memcpy(buf_.data() + old, data, n);
}

std::vector<uint8_t> Payload::tail(size_t fixed_len) const {
  if (buf_.size() <= fixed_len) return {};
  return std::vector<uint8_t>(buf_.begin() + static_cast<long>(fixed_len), buf_.end());
}

// ---------------------------------------------------------------- 串口

SerialTransport::SerialTransport(std::string dev, int baud) : dev_(std::move(dev)), baud_(baud) {}
SerialTransport::~SerialTransport() { close(); }

bool SerialTransport::open() {
  close();
  fd_ = ::open(dev_.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK);
  if (fd_ < 0) {
    std::fprintf(stderr, "[serial] 打不开 %s：%s\n", dev_.c_str(), strerror(errno));
    return false;
  }
  termios tio{};
  if (tcgetattr(fd_, &tio) != 0) {
    std::fprintf(stderr, "[serial] 取 %s 的参数失败：%s\n", dev_.c_str(), strerror(errno));
    close();
    return false;
  }
  cfmakeraw(&tio);
  speed_t sp = B460800;
  switch (baud_) {
    case 115200: sp = B115200; break;
    case 230400: sp = B230400; break;
    case 460800: sp = B460800; break;
    case 921600: sp = B921600; break;
    default: sp = B460800; break;
  }
  cfsetispeed(&tio, sp);
  cfsetospeed(&tio, sp);
  tio.c_cflag |= CLOCAL | CREAD;
  tio.c_cflag &= ~static_cast<tcflag_t>(CSTOPB);   // 8N1
  tio.c_cflag &= ~static_cast<tcflag_t>(PARENB);
  tio.c_cflag &= ~static_cast<tcflag_t>(CSIZE);
  tio.c_cflag |= CS8;
  tio.c_cc[VMIN] = 0;
  tio.c_cc[VTIME] = 0;
  tcsetattr(fd_, TCSANOW, &tio);
  tcflush(fd_, TCIOFLUSH);
  std::printf("[serial] %s 已打开，%d bps 8N1\n", dev_.c_str(), baud_);
  return true;
}

void SerialTransport::close() {
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
}

int SerialTransport::write(const uint8_t* buf, size_t len) {
  if (fd_ < 0) return -1;
  size_t done = 0;
  while (done < len) {
    const ssize_t n = ::write(fd_, buf + done, len - done);
    if (n > 0) {
      done += static_cast<size_t>(n);
      continue;
    }
    if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
      pollfd pfd{fd_, POLLOUT, 0};
      if (poll(&pfd, 1, 50) <= 0) break;
      continue;
    }
    break;
  }
  return static_cast<int>(done);
}

int SerialTransport::read(uint8_t* buf, size_t len, int timeout_ms) {
  if (fd_ < 0) return -1;
  pollfd pfd{fd_, POLLIN, 0};
  const int pr = poll(&pfd, 1, timeout_ms);
  if (pr <= 0) return 0;
  const ssize_t n = ::read(fd_, buf, len);
  return n < 0 ? 0 : static_cast<int>(n);
}

// ---------------------------------------------------------------- 文件

FileTransport::FileTransport(std::string path) : path_(std::move(path)) {}
FileTransport::~FileTransport() { close(); }

bool FileTransport::open() {
  close();
  FILE* f = std::fopen(path_.c_str(), "ab");
  if (!f) {
    std::fprintf(stderr, "[file] 打不开 %s：%s\n", path_.c_str(), strerror(errno));
    return false;
  }
  f_ = f;
  std::printf("[file] 输出到 %s\n", path_.c_str());
  return true;
}

void FileTransport::close() {
  if (f_) {
    std::fclose(static_cast<FILE*>(f_));
    f_ = nullptr;
  }
}

int FileTransport::write(const uint8_t* buf, size_t len) {
  if (!f_) return -1;
  const size_t n = std::fwrite(buf, 1, len, static_cast<FILE*>(f_));
  std::fflush(static_cast<FILE*>(f_));
  return static_cast<int>(n);
}

// ---------------------------------------------------------------- UDP

UdpTransport::UdpTransport(std::string host, int port) : host_(std::move(host)), port_(port) {}
UdpTransport::~UdpTransport() { close(); }

bool UdpTransport::open() {
  close();
  fd_ = ::socket(AF_INET, SOCK_DGRAM, 0);
  if (fd_ < 0) {
    std::fprintf(stderr, "[udp] socket 失败：%s\n", strerror(errno));
    return false;
  }
  // 允许发广播。监看通道经常不知道 PC 的 IP（DHCP 会给它换），
  // 这时候 udp_host 填 255.255.255.255，缺了这一句 sendto 会直接 EACCES。
  {
    int on = 1;
    ::setsockopt(fd_, SOL_SOCKET, SO_BROADCAST, &on, sizeof(on));
  }
  std::printf("[udp] 目标 %s:%d\n", host_.c_str(), port_);
  return true;
}

void UdpTransport::close() {
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
}

int UdpTransport::write(const uint8_t* buf, size_t len) {
  if (fd_ < 0) return -1;
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<uint16_t>(port_));
  if (inet_pton(AF_INET, host_.c_str(), &addr.sin_addr) != 1) return -1;
  const ssize_t n = ::sendto(fd_, buf, len, 0, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
  return static_cast<int>(n);
}

int UdpTransport::read(uint8_t* buf, size_t len, int timeout_ms) {
  if (fd_ < 0) return -1;
  pollfd pfd{fd_, POLLIN, 0};
  if (poll(&pfd, 1, timeout_ms) <= 0) return 0;
  const ssize_t n = ::recv(fd_, buf, len, 0);
  return n < 0 ? 0 : static_cast<int>(n);
}

// ---------------------------------------------------------------- 组帧拆帧

namespace {
constexpr uint8_t kSof = 0xA5;
constexpr size_t kHeaderSize = 5;      // SOF + CMD + VER + LEN(2)
constexpr size_t kCrcSize = 2;

// 从 from 开始，找下一个能解出**完整且 CRC 通过**的帧的位置。
// 找不到返回 npos。
//
// ⚠ 为什么不能只看"后面还有没有 SOF"：
//   载荷里本来就会出现 0xA5 字节（f32 的一个字节就是 0xA5），所以
//   "后面还有 SOF" 根本不能证明前面那段是垃圾 —— 用它判断会误杀正在收的半帧。
//   串口是有序字节流：真帧没收全时，它后面不可能先出现一个**完整**的帧。
//   所以判据必须是"后面有没有一个完整且 CRC 正确的帧"。
size_t find_next_valid_frame(const std::vector<uint8_t>& buf, size_t from) {
  for (size_t k = from; k < buf.size(); ++k) {
    if (buf[k] != kSof) continue;
    if (buf.size() - k < kHeaderSize) return std::string::npos;
    const uint16_t len = static_cast<uint16_t>(buf[k + 3] | (buf[k + 4] << 8));
    const size_t total = kHeaderSize + len + kCrcSize;
    if (buf.size() - k < total) continue;        // 这个也不完整，继续找下一个候选
    const uint16_t want = static_cast<uint16_t>(buf[k + kHeaderSize + len] |
                                                (buf[k + kHeaderSize + len + 1] << 8));
    const uint16_t got = crc16(buf.data() + k, kHeaderSize + len);
    if (want != got) continue;                    // CRC 不对 → 也是垃圾
    return k;
  }
  return std::string::npos;
}
}  // namespace

std::vector<uint8_t> encode_frame(uint8_t cmd, const Payload& p) {
  std::vector<uint8_t> out;
  out.reserve(kHeaderSize + p.size() + kCrcSize);
  out.push_back(kSof);
  out.push_back(cmd);
  out.push_back(p.schema() ? p.schema()->ver() : 1);
  const uint16_t len = static_cast<uint16_t>(p.size());
  out.push_back(static_cast<uint8_t>(len & 0xFF));
  out.push_back(static_cast<uint8_t>((len >> 8) & 0xFF));
  out.insert(out.end(), p.bytes().begin(), p.bytes().end());
  const uint16_t c = crc16(out.data(), out.size());
  out.push_back(static_cast<uint8_t>(c & 0xFF));
  out.push_back(static_cast<uint8_t>((c >> 8) & 0xFF));
  return out;
}

bool decode_frame(const std::vector<uint8_t>& buf, size_t* pos, uint8_t* cmd,
                  const Schema* schema, Payload* out, bool* crc_ok, int* crc_errors) {
  if (crc_ok) *crc_ok = false;
  // 在缓冲里扫 SOF：前面的垃圾、上一帧的尾巴都不该影响这一帧。
  size_t i = *pos;
  while (true) {
    while (i < buf.size() && buf[i] != kSof) ++i;
    if (i >= buf.size()) {
      *pos = buf.size();
      return false;
    }
    if (buf.size() - i < kHeaderSize) {
      *pos = i;                 // 头还没收全，等下一批
      return false;
    }
    const uint16_t len = static_cast<uint16_t>(buf[i + 3] | (buf[i + 4] << 8));
    const size_t total = kHeaderSize + len + kCrcSize;
    if (buf.size() - i < total) {
      // 载荷还没收全。
      // 后面如果能找到**一个完整且 CRC 正确的帧**，说明当前这个帧头是噪声
      // （多半是干扰打出来的 0xA5），跳过它继续找；
      // 找不到就说明真的还没收全，等下一批。
      // ⚠ 早先这里用的是"后面还有别的 SOF 就是垃圾"这种土办法，会误杀正在收的半帧 ——
      //   载荷里本来就有 0xA5 字节（f32 的一个字节就是 0xA5）。
      //   代价：cmd1/cmd3 各含好几个 f32，一帧里出现 0xA5 的概率约 2%，
      //   一旦这一帧被串口读切成两半，就必丢。C 板侧已经改成同样的判据了。
      const size_t next = find_next_valid_frame(buf, i + 1);
      if (next == std::string::npos) {
        *pos = i;               // 等更多字节
        return false;
      }
      i = next;
      continue;
    }
    const uint16_t want = static_cast<uint16_t>(buf[i + kHeaderSize + len] |
                                                (buf[i + kHeaderSize + len + 1] << 8));
    const uint16_t got = crc16(buf.data() + i, kHeaderSize + len);
    if (want != got) {
      if (crc_errors) ++(*crc_errors);
      if (crc_ok) *crc_ok = false;
      ++i;                       // CRC 不对 → 挪一位重新找
      continue;
    }
    if (cmd) *cmd = buf[i + 1];
    if (out) {
      out->resize(len);
      if (len) std::memcpy(out->mutable_data(), buf.data() + i + kHeaderSize, len);
    }
    if (crc_ok) *crc_ok = true;
    *pos = i + total;
    return true;
  }
}

// ---------------------------------------------------------------- 通道

bool Channel::open() {
  if (!t_) return false;
  return t_->open();
}

void Channel::close() {
  if (t_) t_->close();
}

bool Channel::send(uint8_t cmd, const Payload& p) {
  if (!t_ || !t_->is_open()) {
    ++st_.tx_fail;
    return false;
  }
  const std::vector<uint8_t> frame = encode_frame(cmd, p);
  const int n = t_->write(frame.data(), frame.size());
  if (n != static_cast<int>(frame.size())) {
    ++st_.tx_fail;
    return false;
  }
  ++st_.tx_frames;
  st_.tx_bytes += frame.size();
  return true;
}

bool Channel::should_send(uint64_t now_ms) {
  if (tx_hz_ <= 0.0) return true;
  const uint64_t period = static_cast<uint64_t>(1000.0 / tx_hz_ + 0.5);
  if (period == 0) return true;
  if (next_send_ms_ == 0) {
    next_send_ms_ = now_ms;              // 第一次调用，立刻可以发
  }
  if (now_ms < next_send_ms_) return false;
  // ⚠ 用**累加下次时刻**而不是"距上次过了多久"，否则实际频率会被生产者的
  //    节拍钉死：生产者 86 fps（11.6 ms 一拍）、要求 20 ms 一拍时，
  //    只能在 2 拍之后发 → 23 ms → 43 Hz，比配置的 50 Hz 少 14%。
  //    累加的话长期平均正好是 50 Hz，单次间隔在 1~2 拍之间抖。
  next_send_ms_ += period;
  if (now_ms > next_send_ms_ + period) {   // 落后太多（卡过）就重排，别补发一串
    next_send_ms_ = now_ms + period;
  }
  return true;
}

void Channel::feed(const uint8_t* buf, size_t len) {
  rx_.insert(rx_.end(), buf, buf + len);
  st_.rx_bytes += len;
}

bool Channel::fill(int timeout_ms) {
  if (!t_ || !t_->is_open()) return false;
  uint8_t tmp[2048];
  const int n = t_->read(tmp, sizeof(tmp), timeout_ms);
  if (n > 0) {
    rx_.insert(rx_.end(), tmp, tmp + n);
    st_.rx_bytes += static_cast<uint64_t>(n);
    return true;
  }
  return false;
}

bool Channel::recv(uint8_t* cmd, Payload* p, int timeout_ms) {
  if (rx_.empty()) {
    if (!fill(timeout_ms)) return false;
  }
  size_t pos = 0;
  bool crc_ok = false;
  int crc_err = 0;
  // 一次可能有多帧，也可能前面粘着垃圾 —— decode_frame 自己会往后扫。
  if (decode_frame(rx_, &pos, cmd, p ? p->schema() : nullptr, p, &crc_ok, &crc_err)) {
    ++st_.rx_frames;
    rx_.erase(rx_.begin(), rx_.begin() + static_cast<long>(pos));
    if (crc_err > 0) {
      st_.crc_errors += static_cast<uint64_t>(crc_err);
      st_.resyncs += static_cast<uint64_t>(crc_err);
    }
    return true;
  }
  if (crc_err > 0) {
    st_.crc_errors += static_cast<uint64_t>(crc_err);
    st_.resyncs += static_cast<uint64_t>(crc_err);
  }
  // 没解出完整帧：把确定是垃圾的部分丢掉，剩下的留着等下一批
  if (pos > 0) {
    rx_.erase(rx_.begin(), rx_.begin() + static_cast<long>(pos));
  }
  return false;
}

// ---------------------------------------------------------------- CAN 分片

std::vector<std::array<uint8_t, kCanFrameBytes>> can_fragment_frame(const uint8_t* frame, size_t len) {
  std::vector<std::array<uint8_t, kCanFrameBytes>> out;
  if (!frame || len == 0) return out;
  const size_t n = (len + kCanFragBytes - 1) / kCanFragBytes;
  if (n > 256) return out;   // Data[0] 序号只有 1 字节
  out.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    std::array<uint8_t, kCanFrameBytes> d{};   // 最后一帧不足 7 字节的部分补 0
    d[0] = static_cast<uint8_t>(i);
    const size_t off = i * kCanFragBytes;
    const size_t chunk = std::min(kCanFragBytes, len - off);
    std::memcpy(d.data() + 1, frame + off, chunk);
    out.push_back(d);
  }
  return out;
}

void CanReassembler::reset_partial() {
  buffer_.clear();
  expected_ = 0;
  next_frag_ = 0;
  active_ = false;
}

bool CanReassembler::push(const uint8_t data[kCanFrameBytes]) {
  if (!data) return false;
  const uint8_t idx = data[0];
  const uint8_t* frag = data + 1;

  if (idx == 0) {
    // 上来就是新帧：上一帧没拼完的残片丢掉（和 C 板一样，只计丢弃，不产出半帧）
    if (active_) ++dropped_frames_;
    reset_partial();

    // 首片 7 字节已经覆盖 A5 帧头（SOF/CMD/VER/LEN 2 字节）
    if (frag[0] != 0xA5) {
      ++dropped_frames_;
      return false;
    }
    const uint16_t payload_len = static_cast<uint16_t>(frag[3] | (frag[4] << 8));
    if (payload_len > kCanMaxPayload) {
      ++dropped_frames_;
      return false;
    }
    expected_ = 5 + static_cast<size_t>(payload_len) + 2;
    active_ = true;
    next_frag_ = 0;
  } else {
    // 分片必须严格按序到达；没有在拼的帧、序号不对都丢掉，等下一个 idx==0
    if (!active_ || idx != next_frag_) {
      if (active_) {
        ++dropped_frames_;
        reset_partial();
      }
      return false;
    }
  }

  next_frag_ = static_cast<uint8_t>(idx + 1);
  const size_t remaining = expected_ - buffer_.size();
  const size_t chunk = std::min(kCanFragBytes, remaining);
  buffer_.insert(buffer_.end(), frag, frag + chunk);
  if (buffer_.size() < expected_) return false;

  frames_.push_back(std::move(buffer_));
  reset_partial();
  return true;
}

std::vector<uint8_t> CanReassembler::take_frame() {
  if (frames_.empty()) return {};
  std::vector<uint8_t> f = std::move(frames_.front());
  frames_.erase(frames_.begin());
  return f;
}

#if defined(__linux__)

CanTransport::CanTransport(std::string iface) : iface_(std::move(iface)) {}
CanTransport::~CanTransport() { close(); }

bool CanTransport::open() {
  close();
  fd_ = ::socket(PF_CAN, SOCK_RAW | SOCK_CLOEXEC, CAN_RAW);
  if (fd_ < 0) {
    std::fprintf(stderr, "[can] 创建 SocketCAN 失败：%s\n", strerror(errno));
    return false;
  }
  if (iface_.empty() || iface_.size() >= IFNAMSIZ) {
    std::fprintf(stderr, "[can] 接口名不合法：%s\n", iface_.c_str());
    close();
    return false;
  }

  struct ifreq ifr{};
  std::strncpy(ifr.ifr_name, iface_.c_str(), IFNAMSIZ - 1);
  if (ioctl(fd_, SIOCGIFINDEX, &ifr) < 0) {
    std::fprintf(stderr, "[can] 找不到接口 %s：%s\n", iface_.c_str(), strerror(errno));
    std::fprintf(stderr, "      先配置 CAN：ip link set %s up type can bitrate 1000000\n", iface_.c_str());
    close();
    return false;
  }

  struct ifreq flags_ifr{};
  std::strncpy(flags_ifr.ifr_name, iface_.c_str(), IFNAMSIZ - 1);
  if (ioctl(fd_, SIOCGIFFLAGS, &flags_ifr) == 0 && (flags_ifr.ifr_flags & IFF_UP) == 0) {
    std::fprintf(stderr, "[can] %s 还没有 up：ip link set %s up type can bitrate 1000000\n",
                 iface_.c_str(), iface_.c_str());
    close();
    return false;
  }

  struct sockaddr_can addr{};
  addr.can_family = AF_CAN;
  addr.can_ifindex = ifr.ifr_ifindex;
  if (bind(fd_, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) < 0) {
    std::fprintf(stderr, "[can] bind %s 失败：%s\n", iface_.c_str(), strerror(errno));
    close();
    return false;
  }

  // 只收 C 板发来的 0x311 标准数据帧，总线上电机的反馈帧不占接收队列。
  struct can_filter filter{};
  filter.can_id = kCanIdEcToVision;
  filter.can_mask = CAN_SFF_MASK | CAN_EFF_FLAG | CAN_RTR_FLAG;
  if (setsockopt(fd_, SOL_CAN_RAW, CAN_RAW_FILTER, &filter, sizeof(filter)) < 0) {
    std::fprintf(stderr, "[can] 设置接收滤波器失败：%s\n", strerror(errno));
    close();
    return false;
  }
  can_err_mask_t err_mask = 0;
  setsockopt(fd_, SOL_CAN_RAW, CAN_RAW_ERR_FILTER, &err_mask, sizeof(err_mask));

  const int fl = fcntl(fd_, F_GETFL, 0);
  if (fl >= 0) fcntl(fd_, F_SETFL, fl | O_NONBLOCK);
  std::printf("[can] %s 已打开（A5 分片：0x310 发，0x311 收，1 Mbps）\n", iface_.c_str());
  return true;
}

void CanTransport::close() {
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
  rx_bytes_.clear();
  rx_off_ = 0;
  reassembler_ = CanReassembler();
}

int CanTransport::write(const uint8_t* buf, size_t len) {
  if (fd_ < 0 || !buf || len == 0) return -1;
  const auto frags = can_fragment_frame(buf, len);
  if (frags.empty()) return -1;
  for (const auto& frag : frags) {
    struct can_frame cf{};
    cf.can_id = kCanIdVisionToEc;
    cf.can_dlc = static_cast<uint8_t>(kCanFrameBytes);
    std::memcpy(cf.data, frag.data(), kCanFrameBytes);
    bool sent = false;
    for (int attempt = 0; attempt < 50 && !sent; ++attempt) {
      const ssize_t n = ::write(fd_, &cf, sizeof(cf));
      if (n == static_cast<ssize_t>(sizeof(cf))) {
        sent = true;
      } else if (n < 0 && errno == EINTR) {
        continue;
      } else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
        ::usleep(200);          // 发送队列满：最多等 50×200us = 10 ms
      } else {
        // 没接 C 板时 SocketCAN 会持续返回 ENOBUFS/ENETDOWN；限频 2 s 一条，
        // 避免每帧 6 个分片把 journal 刷屏（反馈/日志不阻塞控制循环）。
        static auto last_log = std::chrono::steady_clock::time_point{};
        const auto now = std::chrono::steady_clock::now();
        if (now - last_log >= std::chrono::seconds(2)) {
          last_log = now;
          std::fprintf(stderr, "[can] 发送失败：%s（C 板未接入/总线无应答时属正常，限频打印）\n",
                       n < 0 ? strerror(errno) : "short write");
        }
        return -1;
      }
    }
    if (!sent) {
      static auto last_full_log = std::chrono::steady_clock::time_point{};
      const auto now = std::chrono::steady_clock::now();
      if (now - last_full_log >= std::chrono::seconds(2)) {
        last_full_log = now;
        std::fprintf(stderr, "[can] 发送队列持续满，分片未发出（限频打印）\n");
      }
      return -1;
    }
  }
  return static_cast<int>(len);
}

int CanTransport::read(uint8_t* buf, size_t len, int timeout_ms) {
  if (fd_ < 0 || !buf || len == 0) return fd_ < 0 ? -1 : 0;

  auto deliver = [&]() -> int {
    if (rx_off_ >= rx_bytes_.size()) {
      rx_bytes_.clear();
      rx_off_ = 0;
      return 0;
    }
    const size_t n = std::min(len, rx_bytes_.size() - rx_off_);
    std::memcpy(buf, rx_bytes_.data() + rx_off_, n);
    rx_off_ += n;
    if (rx_off_ >= rx_bytes_.size()) {
      rx_bytes_.clear();
      rx_off_ = 0;
    }
    return static_cast<int>(n);
  };
  if (rx_off_ < rx_bytes_.size()) return deliver();

  const auto now_ms = []() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
  };
  const long long deadline = now_ms() + (timeout_ms > 0 ? timeout_ms : 0);
  while (true) {
    int wait_ms = 0;
    if (timeout_ms > 0) {
      const long long left = deadline - now_ms();
      if (left <= 0) return 0;
      wait_ms = static_cast<int>(std::min<long long>(left, 1000));
    }
    struct pollfd pfd{fd_, POLLIN, 0};
    const int pr = poll(&pfd, 1, wait_ms);
    if (pr < 0) {
      if (errno == EINTR) continue;
      return -1;
    }
    if (pr == 0) return 0;

    // 把内核里此刻已经排队的帧全部取出来，一次可能拼出多帧
    while (true) {
      struct can_frame cf{};
      const ssize_t n = ::read(fd_, &cf, sizeof(cf));
      if (n < 0) {
        if (errno == EINTR) continue;
        if (errno == EAGAIN || errno == EWOULDBLOCK) break;
        return -1;
      }
      if (n != static_cast<ssize_t>(sizeof(cf))) continue;
      if ((cf.can_id & (CAN_EFF_FLAG | CAN_RTR_FLAG | CAN_ERR_FLAG)) != 0) continue;
      if (cf.can_id != kCanIdEcToVision) continue;
      if (cf.can_dlc != kCanFrameBytes) continue;
      if (reassembler_.push(cf.data)) {
        std::vector<uint8_t> frame = reassembler_.take_frame();
        rx_bytes_.insert(rx_bytes_.end(), frame.begin(), frame.end());
      }
    }
    if (rx_off_ < rx_bytes_.size()) return deliver();
    if (timeout_ms == 0) return 0;
  }
}

#endif  // __linux__

}  // namespace tx
}  // namespace rm
