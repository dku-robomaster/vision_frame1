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

}  // namespace tx
}  // namespace rm
