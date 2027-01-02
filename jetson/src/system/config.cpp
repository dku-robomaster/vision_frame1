// config.cpp —— YAML 子集解析实现
#include "config.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <sstream>

namespace rm {
namespace cfg {
namespace {

std::string trim(const std::string& s) {
  size_t b = 0, e = s.size();
  while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
  return s.substr(b, e - b);
}

// 去掉行尾注释：'#' 不在引号里才算注释
std::string strip_comment(const std::string& in) {
  bool in_s = false, in_d = false;
  for (size_t i = 0; i < in.size(); ++i) {
    const char c = in[i];
    if (c == '\'' && !in_d) in_s = !in_s;
    else if (c == '"' && !in_s) in_d = !in_d;
    else if (c == '#' && !in_s && !in_d) {
      // '#' 前必须是行首或空白才算注释（a#b 视作普通字符串）
      if (i == 0 || std::isspace(static_cast<unsigned char>(in[i - 1]))) return in.substr(0, i);
    }
  }
  return in;
}

std::string unquote(const std::string& in) {
  std::string s = trim(in);
  if (s.size() >= 2 && s.front() == '"' && s.back() == '"') {
    // 双引号字符串：支持 YAML 常见的转义（\" \\ \n \t \r）
    std::string out;
    for (size_t i = 1; i + 1 < s.size(); ++i) {
      if (s[i] == '\\' && i + 2 < s.size()) {
        const char e = s[++i];
        if (e == 'n') out += '\n';
        else if (e == 't') out += '\t';
        else if (e == 'r') out += '\r';
        else out += e;
      } else {
        out += s[i];
      }
    }
    return out;
  }
  if (s.size() >= 2 && s.front() == '\'' && s.back() == '\'') {
    // 单引号字符串：'' 表示一个 '
    std::string out;
    for (size_t i = 1; i + 1 < s.size(); ++i) {
      out += s[i];
      if (s[i] == '\'' && i + 2 < s.size() && s[i + 1] == '\'') ++i;
    }
    return out;
  }
  return s;
}

// 按顶层逗号切分（引号内的逗号不算）
std::vector<std::string> split_top(const std::string& s, char sep) {
  std::vector<std::string> out;
  bool in_s = false, in_d = false;
  int depth = 0;
  std::string cur;
  for (char c : s) {
    if (c == '\'' && !in_d) in_s = !in_s;
    else if (c == '"' && !in_s) in_d = !in_d;
    if (!in_s && !in_d) {
      if (c == '[' || c == '{') ++depth;
      else if (c == ']' || c == '}') --depth;
      else if (c == sep && depth == 0) {
        out.push_back(trim(cur));
        cur.clear();
        continue;
      }
    }
    cur += c;
  }
  const std::string t = trim(cur);
  if (!t.empty() || !out.empty()) out.push_back(t);
  return out;
}

struct Line {
  int indent = 0;
  std::string text;
  int lineno = 0;
};

// 解析器：递归下降
class Parser {
 public:
  explicit Parser(std::vector<Line> lines) : lines_(std::move(lines)) {}

  Node parse() {
    size_t i = 0;
    Node n = parse_node(&i, 0);
    if (i < lines_.size()) {
      error_ = "第 " + std::to_string(lines_[i].lineno) + " 行缩进异常";
    }
    return n;
  }
  const std::string& error() const { return error_; }

 private:
  Node parse_node(size_t* i, int indent) {
    Node n;
    if (*i >= lines_.size() || lines_[*i].indent < indent) return n;
    if (lines_[*i].text.rfind("- ", 0) == 0 || lines_[*i].text == "-") {
      return parse_list(i, lines_[*i].indent);
    }
    return parse_map(i, lines_[*i].indent);
  }

  Node parse_map(size_t* i, int indent) {
    Node n;
    n.type = Node::Type::kMap;
    while (*i < lines_.size() && lines_[*i].indent == indent) {
      const Line& ln = lines_[*i];
      if (ln.text.rfind("- ", 0) == 0 || ln.text == "-") break;   // 列表来了
      const size_t colon = find_colon(ln.text);
      if (colon == std::string::npos) {
        error_ = "第 " + std::to_string(ln.lineno) + " 行没有冒号：" + ln.text;
        ++(*i);
        continue;
      }
      const std::string key = trim(ln.text.substr(0, colon));
      const std::string val = trim(ln.text.substr(colon + 1));
      ++(*i);
      Node child;
      if (val.empty()) {
        if (*i < lines_.size() && lines_[*i].indent > indent) {
          child = parse_node(i, lines_[*i].indent);
        } else {
          child.type = Node::Type::kNull;
        }
      } else if (val.front() == '[') {
        child = parse_inline_list(val);
      } else if (val == "|" || val == ">") {
        // 块标量：这里当普通字符串处理（本项目不需要）
        child.type = Node::Type::kScalar;
        child.scalar = val;
      } else {
        child.type = Node::Type::kScalar;
        child.scalar = unquote(val);
      }
      n.map.emplace_back(key, std::move(child));
    }
    return n;
  }

  Node parse_list(size_t* i, int indent) {
    Node n;
    n.type = Node::Type::kList;
    while (*i < lines_.size() && lines_[*i].indent == indent &&
           (lines_[*i].text.rfind("- ", 0) == 0 || lines_[*i].text == "-")) {
      const int item_indent = lines_[*i].indent;
      std::string item = lines_[*i].text == "-" ? "" : trim(lines_[*i].text.substr(2));
      Node child;
      if (item.empty()) {
        ++(*i);
        if (*i < lines_.size() && lines_[*i].indent > indent) {
          child = parse_node(i, lines_[*i].indent);
        }
      } else if (item.front() == '[') {
        ++(*i);
        child = parse_inline_list(item);
      } else if (find_colon(item) != std::string::npos) {
        // "- key: value" / "- key: value" 后跟更深缩进的其他键：
        //   把这一行改写成 map 的第一行（缩进对齐到 "- " 之后），再按 map 解析。
        //   这样 "- name: yaw" + "  type: f32" 这种多键列表项也能吃下。
        lines_[*i].indent = item_indent + 2;
        lines_[*i].text = item;
        child = parse_node(i, item_indent + 2);
      } else {
        ++(*i);
        child.type = Node::Type::kScalar;
        child.scalar = unquote(item);
      }
      n.list.push_back(std::move(child));
    }
    return n;
  }

  Node parse_inline_list(const std::string& raw) {
    Node n;
    n.type = Node::Type::kList;
    std::string s = trim(raw);
    if (s.size() >= 2 && s.front() == '[' && s.back() == ']') {
      s = s.substr(1, s.size() - 2);
    }
    for (const std::string& part : split_top(s, ',')) {
      if (part.empty()) continue;
      Node item;
      item.type = Node::Type::kScalar;
      item.scalar = unquote(part);
      n.list.push_back(std::move(item));
    }
    return n;
  }

  // 找第一个不在引号里的冒号
  static size_t find_colon(const std::string& s) {
    bool in_s = false, in_d = false;
    for (size_t i = 0; i < s.size(); ++i) {
      const char c = s[i];
      if (c == '\'' && !in_d) in_s = !in_s;
      else if (c == '"' && !in_s) in_d = !in_d;
      else if (c == ':' && !in_s && !in_d) return i;
    }
    return std::string::npos;
  }

  std::vector<Line> lines_;
  std::string error_;
};

}  // namespace

const Node* Node::find(const std::string& key) const {
  for (const auto& kv : map) {
    if (kv.first == key) return &kv.second;
  }
  return nullptr;
}

// ---------------------------------------------------------------- Config

bool Config::load(const std::string& path) {
  std::ifstream f(path);
  if (!f) {
    ok_ = false;
    error_ = "打不开配置文件：" + path;
    return false;
  }
  std::ostringstream ss;
  ss << f.rdbuf();
  origin_ = path;
  return load_text(ss.str(), path);
}

bool Config::load_text(const std::string& text, const std::string& origin) {
  used_.clear();
  missing_.clear();
  error_.clear();
  origin_ = origin;

  std::vector<Line> lines;
  std::istringstream is(text);
  std::string raw;
  int lineno = 0;
  while (std::getline(is, raw)) {
    ++lineno;
    if (!raw.empty() && raw.back() == '\r') raw.pop_back();
    std::string t = strip_comment(raw);
    const std::string tt = trim(t);
    if (tt.empty()) continue;
    if (tt == "---" || tt == "...") continue;   // 文档分隔符，忽略
    int indent = 0;
    while (indent < static_cast<int>(t.size()) && t[indent] == ' ') ++indent;
    if (indent < static_cast<int>(t.size()) && t[indent] == '\t') {
      error_ = "第 " + std::to_string(lineno) + " 行用了 tab 缩进（YAML 不允许）";
      ok_ = false;
      return false;
    }
    Line ln;
    ln.indent = indent;
    ln.text = tt;
    ln.lineno = lineno;
    lines.push_back(std::move(ln));
  }

  Parser p(std::move(lines));
  root_ = p.parse();
  if (!p.error().empty()) {
    error_ = p.error();
    ok_ = false;
    return false;
  }
  if (root_.type == Node::Type::kNull) {
    root_.type = Node::Type::kMap;
  }
  ok_ = true;
  return true;
}

const Node* Config::get(const std::string& path) const {
  const Node* cur = &root_;
  size_t pos = 0;
  while (pos <= path.size()) {
    const size_t dot = path.find('.', pos);
    const std::string part =
        (dot == std::string::npos) ? path.substr(pos) : path.substr(pos, dot - pos);
    if (part.empty()) return nullptr;
    if (cur->is_map()) {
      cur = cur->find(part);
      if (!cur) return nullptr;
    } else if (cur->is_list()) {
      char* end = nullptr;
      const long idx = std::strtol(part.c_str(), &end, 10);
      if (!end || *end != '\0' || idx < 0 || idx >= static_cast<long>(cur->list.size())) {
        return nullptr;
      }
      cur = &cur->list[static_cast<size_t>(idx)];
    } else {
      return nullptr;
    }
    if (dot == std::string::npos) break;
    pos = dot + 1;
  }
  return cur;
}

bool Config::has(const std::string& path) const {
  const Node* n = get(path);
  return n && !n->is_null();
}

void Config::mark_used(const std::string& path) const { used_.insert(path); }

double Config::get_double(const std::string& path, double def) const {
  const Node* n = get(path);
  if (!n || !n->is_scalar()) {
    missing_.insert(path);
    return def;
  }
  mark_used(path);
  const std::string& s = n->scalar;
  if (s == "true" || s == "True") return 1.0;
  if (s == "false" || s == "False") return 0.0;
  try {
    size_t pos = 0;
    const double v = std::stod(s, &pos);
    if (pos == s.size()) return v;
  } catch (...) {
  }
  std::fprintf(stderr, "[config] %s 的值 '%s' 不是数字，用默认值 %g\n", path.c_str(), s.c_str(), def);
  return def;
}

int Config::get_int(const std::string& path, int def) const {
  const Node* n = get(path);
  if (!n || !n->is_scalar()) {
    missing_.insert(path);
    return def;
  }
  mark_used(path);
  const std::string& s = n->scalar;
  if (s == "true" || s == "True") return 1;
  if (s == "false" || s == "False") return 0;
  try {
    size_t pos = 0;
    const long v = std::stol(s, &pos);
    if (pos == s.size()) return static_cast<int>(v);
  } catch (...) {
  }
  std::fprintf(stderr, "[config] %s 的值 '%s' 不是整数，用默认值 %d\n", path.c_str(), s.c_str(), def);
  return def;
}

bool Config::get_bool(const std::string& path, bool def) const {
  const Node* n = get(path);
  if (!n || !n->is_scalar()) {
    missing_.insert(path);
    return def;
  }
  mark_used(path);
  std::string s = n->scalar;
  std::transform(s.begin(), s.end(), s.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  if (s == "true" || s == "yes" || s == "on" || s == "1") return true;
  if (s == "false" || s == "no" || s == "off" || s == "0") return false;
  return def;
}

std::string Config::get_string(const std::string& path, const std::string& def) const {
  const Node* n = get(path);
  if (!n || !n->is_scalar()) {
    missing_.insert(path);
    return def;
  }
  mark_used(path);
  return n->scalar;
}

std::vector<double> Config::get_doubles(const std::string& path) const {
  std::vector<double> out;
  const Node* n = get(path);
  if (!n) {
    missing_.insert(path);
    return out;
  }
  mark_used(path);
  if (n->is_list()) {
    for (const Node& item : n->list) {
      if (!item.is_scalar()) continue;
      try {
        out.push_back(std::stod(item.scalar));
      } catch (...) {
      }
    }
  } else if (n->is_scalar()) {
    try {
      out.push_back(std::stod(n->scalar));
    } catch (...) {
    }
  }
  return out;
}

std::vector<std::string> Config::get_strings(const std::string& path) const {
  std::vector<std::string> out;
  const Node* n = get(path);
  if (!n) {
    missing_.insert(path);
    return out;
  }
  mark_used(path);
  if (n->is_list()) {
    for (const Node& item : n->list) {
      if (item.is_scalar()) out.push_back(item.scalar);
    }
  } else if (n->is_scalar()) {
    out.push_back(n->scalar);
  }
  return out;
}

void Config::collect_leaves(const std::string& prefix, const Node& n,
                            std::vector<std::string>* out) const {
  if (n.is_map()) {
    for (const auto& kv : n.map) {
      const std::string p = prefix.empty() ? kv.first : prefix + "." + kv.first;
      collect_leaves(p, kv.second, out);
    }
  } else if (n.is_list()) {
    for (size_t i = 0; i < n.list.size(); ++i) {
      collect_leaves(prefix + "." + std::to_string(i), n.list[i], out);
    }
  } else {
    if (!prefix.empty()) out->push_back(prefix);
  }
}

std::vector<std::string> Config::unused_keys() const {
  std::vector<std::string> leaves;
  collect_leaves("", root_, &leaves);
  std::vector<std::string> out;
  for (const std::string& k : leaves) {
    if (used_.count(k)) continue;
    // 父路径被读过也算"用过"：读 camera.exposure.target_bright 这个**列表**时，
    // 叶子会展开成 target_bright.0 / .1，不能因为名字对不上就报成没人读。
    bool covered = false;
    for (size_t pos = k.rfind('.'); pos != std::string::npos; pos = k.rfind('.', pos - 1)) {
      if (used_.count(k.substr(0, pos))) { covered = true; break; }
      if (pos == 0) break;
    }
    if (!covered) out.push_back(k);
  }
  return out;
}

std::vector<std::string> Config::missing_keys() const {
  return std::vector<std::string>(missing_.begin(), missing_.end());
}

// C++ 侧不读、但 PC 端 Python 工具会读（或只是记录给人看）的键。
// 报告"未用键"时排除掉这些，剩下的才是真正"改了不生效"的键。
const std::vector<std::string>& Config::other_side_key_prefixes() {
  static const std::vector<std::string> kPrefixes = {
      "meta.",
      "camera.model", "camera.vendor", "camera.interface", "camera.serial",
      "camera.pixel_format", "camera.fps", "camera.chessboard",
      "intrinsics.image_width", "intrinsics.image_height", "intrinsics.calib_date",
      "intrinsics.calib_images", "intrinsics.reprojection_rms_px",
      "intrinsics.model", "intrinsics.calibrated",
      "armor.width_mm", "armor.height_mm",
      "extrinsics.camera_height_m", "extrinsics.gun_camera_coaxial",
      "extrinsics.calibrated",
  };
  return kPrefixes;
}

// 系统需要的全部键。改代码新增了参数，记得往这里加一条 ——
// rm_config_check 工具靠它检查"配置写全了没有"。
const std::vector<Config::RequiredKey>& Config::required_keys() {
  static const std::vector<RequiredKey> kKeys = {
      // ---- 相机 ----
      {"camera.device_index", "枚举到的第几台相机", true},
      {"camera.width", "采集宽度 px", true},
      {"camera.height", "采集高度 px", true},
      {"camera.trigger_mode", "外触发（必须 false）", true},
      {"camera.exposure.exposure_time_us", "起始曝光 µs", true},
      {"camera.exposure.gain_db", "起始增益 dB", true},
      {"camera.exposure.exposure_auto", "相机自动曝光（必须 false）", true},
      {"camera.exposure.gain_auto", "相机自动增益（必须 false）", true},
      {"camera.exposure.white_balance_auto", "相机自动白平衡（必须 false）", true},
      {"camera.exposure.auto_bright", "自动调亮开关", true},
      {"camera.exposure.target_bright", "目标亮度带", true},
      {"camera.exposure.min_fps", "曝光上限由此定", true},
      {"camera.exposure.max_gain", "增益上限 dB", true},
      {"camera.exposure.max_iter", "调亮迭代上限", true},
      {"camera.exposure.gamma_enable", "Gamma 提亮开关（MVS GammaEnable）", true},
      {"camera.exposure.gamma", "Gamma 值（0.5~0.8 提亮暗部）", true},
      {"camera.exposure.white_balance_manual", "手动写三通道 BalanceRatio（MV-CS016 int 节点）", true},
      {"camera.exposure.wb_red", "手动白平衡 Red BalanceRatio（1..16376）", true},
      {"camera.exposure.wb_green", "手动白平衡 Green BalanceRatio（1..16376）", true},
      {"camera.exposure.wb_blue", "手动白平衡 Blue BalanceRatio（1..16376）", true},
      // ---- 内参 ----
      {"intrinsics.fx", "焦距 x px", true},
      {"intrinsics.fy", "焦距 y px", true},
      {"intrinsics.cx", "主点 x px（应≈720）", true},
      {"intrinsics.cy", "主点 y px（应≈540）", true},
      {"intrinsics.k1", "径向畸变 1", true},
      {"intrinsics.k2", "径向畸变 2", true},
      {"intrinsics.p1", "切向畸变 1", true},
      {"intrinsics.p2", "切向畸变 2", true},
      {"intrinsics.k3", "径向畸变 3", true},
      // ---- 物点 ----
      {"armor.half_w", "物点半宽 m", true},
      {"armor.half_h", "物点半高 m", true},
      // ---- 三目标误检过滤（target_filter：通用几何检查 + 每目标独立规则）----
      {"target_filter.enabled", "误检过滤总开关", true},
      {"target_filter.min_side_px", "四条边最短边下限 px（三目标通用）", true},
      {"target_filter.min_area_px", "四边形面积下限 px²（三目标通用）", true},
      {"target_filter.max_area_frac", "四边形面积/整图面积 上限（三目标通用）", true},
{"target_filter.targets.armor.aspect_min", "armor 长宽比（宽/高）下限", true},
{"target_filter.targets.armor.aspect_max", "armor 长宽比（宽/高）上限", true},
{"target_filter.targets.armor.width_mm", "armor PnP 物点宽 mm", true},
{"target_filter.targets.armor.height_mm", "armor PnP 物点高 mm", true},
{"target_filter.targets.armor.allow_swap_wh", "armor 自动交换宽高", true},
{"target_filter.targets.armor.strip_len_diff_tol", "armor 两条灯条长度差容差", true},
      {"target_filter.targets.armor.strip_parallel_tol_deg", "armor 两条灯条夹角容差 deg", true},
      {"target_filter.targets.armor.min_depth_m", "armor 深度下限 m", true},
      {"target_filter.targets.armor.max_depth_m", "armor 深度上限 m", true},
{"target_filter.targets.armor.require_front_facing", "armor 必须正面朝相机", true},
{"target_filter.targets.armor.branch_depth_ratio", "armor PnP 两支深度比上限", true},
{"target_filter.targets.armor.max_reproj_px", "armor 重投影误差上限 px", true},
{"target_filter.targets.armor.led_square", "armor 启用 2027 方形 LED 屏候选/聚焦裁剪/精修", true},
      {"target_filter.targets.green_tape.aspect_min", "green_tape 长宽比下限", true},
      {"target_filter.targets.green_tape.aspect_max", "green_tape 长宽比上限", true},
      {"target_filter.targets.green_tape.width_mm", "green_tape PnP 物点宽 mm", true},
      {"target_filter.targets.green_tape.height_mm", "green_tape PnP 物点高 mm", true},
      {"target_filter.targets.green_tape.allow_swap_wh", "green_tape 自动交换宽高", true},
      {"target_filter.targets.green_tape.min_depth_m", "green_tape 深度下限 m", true},
      {"target_filter.targets.green_tape.max_depth_m", "green_tape 深度上限 m", true},
      {"target_filter.targets.green_tape.require_front_facing", "green_tape 是否要求正面朝相机", true},
      {"target_filter.targets.green_tape.branch_depth_ratio", "green_tape PnP 两支深度比上限", true},
      {"target_filter.targets.green_tape.max_reproj_px", "green_tape 重投影误差上限 px", true},
{"target_filter.targets.dot_matrix.aspect_min", "dot_matrix 长宽比下限", true},
{"target_filter.targets.dot_matrix.aspect_max", "dot_matrix 长宽比上限", true},
{"target_filter.targets.dot_matrix.width_mm", "dot_matrix PnP 物点宽 mm", true},
{"target_filter.targets.dot_matrix.height_mm", "dot_matrix PnP 物点高 mm", true},
{"target_filter.targets.dot_matrix.allow_swap_wh", "dot_matrix 自动交换宽高", true},
{"target_filter.targets.dot_matrix.min_depth_m", "dot_matrix 深度下限 m", true},
      {"target_filter.targets.dot_matrix.max_depth_m", "dot_matrix 深度上限 m", true},
{"target_filter.targets.dot_matrix.require_front_facing", "dot_matrix 是否要求正面朝相机", true},
{"target_filter.targets.dot_matrix.branch_depth_ratio", "dot_matrix PnP 两支深度比上限", true},
{"target_filter.targets.dot_matrix.max_reproj_px", "dot_matrix 重投影误差上限 px", true},
{"target_filter.targets.dot_matrix.led_square", "dot_matrix 启用 2027 方形 LED 屏候选/聚焦裁剪/精修", true},
      // ---- 外参 ----
      {"extrinsics.x_off", "枪口偏移 x m", true},
      {"extrinsics.y_off", "枪口偏移 y m", true},
      {"extrinsics.z_off", "枪口偏移 z m", true},
      {"extrinsics.pitch_off_deg", "枪口俯仰偏置 deg", true},
      {"extrinsics.yaw_off_deg", "枪口偏航偏置 deg", true},
      // ---- 裁判/图传相机（C 板 assist_to_ec 那路的内参 + 相机→裁判相机外参）----
      // 全部是占位默认值：外参单位旋转/零平移，内参 1280×720、fx=fy=700、cx=640、cy=360、畸变 0。
      {"referee_camera.calibrated", "裁判相机内参+外参标定过没有（只作记录，不改投影路径；默认 false）", true},
      {"referee_camera.img_w", "裁判/图传画面宽 px（默认占位 1280）", true},
      {"referee_camera.img_h", "裁判/图传画面高 px（默认占位 720）", true},
      {"referee_camera.fx", "裁判相机焦距 x px（默认占位 700）", true},
      {"referee_camera.fy", "裁判相机焦距 y px（默认占位 700）", true},
      {"referee_camera.cx", "裁判相机主点 x px（默认占位 640）", true},
      {"referee_camera.cy", "裁判相机主点 y px（默认占位 360）", true},
      {"referee_camera.k1", "裁判相机径向畸变 k1（默认占位 0）", true},
      {"referee_camera.k2", "裁判相机径向畸变 k2（默认占位 0）", true},
      {"referee_camera.p1", "裁判相机切向畸变 p1（默认占位 0）", true},
      {"referee_camera.p2", "裁判相机切向畸变 p2（默认占位 0）", true},
      {"referee_camera.k3", "裁判相机径向畸变 k3（默认占位 0）", true},
      {"referee_camera.x_off", "裁判相机光心在我们相机系 x 的偏移 m（x 右；默认占位 0）", true},
      {"referee_camera.y_off", "裁判相机光心在我们相机系 y 的偏移 m（y 下；默认占位 0）", true},
      {"referee_camera.z_off", "裁判相机光心在我们相机系 z 的偏移 m（z 前；默认占位 0）", true},
      {"referee_camera.yaw_off_deg", "裁判相机相对我们相机向右偏航 deg（默认占位 0）", true},
      {"referee_camera.pitch_off_deg", "裁判相机相对我们相机向上抬 deg（默认占位 0）", true},
      {"referee_camera.roll_off_deg", "裁判相机相对我们相机绕光轴顺时针滚 deg（默认占位 0）", true},
      // ---- 弹道 ----
      {"ballistics.v0", "初速 m/s（裁判系统没给弹速时的默认值 22）", true},
      {"ballistics.k1", "阻力系数 1/m", true},
      {"ballistics.gravity", "重力 m/s²", true},
      {"ballistics.min_pitch_deg", "俯仰下限 deg", true},
      {"ballistics.max_pitch_deg", "俯仰上限 deg", true},
      {"ballistics.delays_ms.vision", "视觉延迟 ms", true},
      {"ballistics.delays_ms.comm", "通信延迟 ms", true},
      {"ballistics.delays_ms.shoot", "发射延迟 ms", true},
      {"ballistics.delays_ms.solve", "解算延迟 ms", true},
      // ---- 选板 ----
      {"aimer.ours", "我方阵营 red/blue", true},
      {"aimer.switch_deg", "换板阈值 deg", true},
      {"aimer.confirm_frames", "确认帧数", true},
      {"aimer.min_dwell_frames", "最小驻留帧数", true},
      {"aimer.extrapolate_frames", "外推帧数", true},
      {"aimer.lead_ms", "提前量 ms", true},
      // ---- 操作手辅助提示 ----
      {"assist.operator_reaction_ms", "操作手辅助显示额外提前量 ms（只加绿环/预测点；默认 150）", true},
      // ---- EKF ----
      {"ekf.q_pos", "位置过程噪声", true},
      {"ekf.q_vel", "速度过程噪声", true},
      {"ekf.q_w", "角速度过程噪声", true},
      {"ekf.q_phi", "相位过程噪声", true},
      {"ekf.r_pos", "位置观测噪声", true},
      {"ekf.r_yaw", "朝向观测噪声", true},
      {"ekf.max_dt", "断档重置阈值 s", true},
      {"ekf.plate_radius", "板半径 m", true},
      // ---- 模型 ----
      {"model.engine", "TensorRT engine 文件名", true},
      {"model.input_size", "网络输入边长", true},
      {"model.conf_thres", "OWL 全局最低分下限（与目标阈值取 max）", true},
      {"model.nms_iou", "NMS IoU", true},
      {"model.num_classes", "类别数", true},
      {"model.prompt_mode", "默认检测目标（armor/green_tape/dot_matrix）", true},
      {"model.prompt", "当前目标挂载第几条提示词（0 起）", true},
      {"model.thresholds.armor", "armor 目标阈值 (0,1)", true},
      {"model.thresholds.green_tape", "green_tape 目标阈值 (0,1，仅 test 模式；几何路径仅作配置校验)", true},
      {"model.thresholds.dot_matrix", "dot_matrix 目标阈值 (0,1)", true},
      {"model.prompts.armor", "armor 提示词列表（对应 owl_text_armor.bin 行）", true},
      {"model.prompts.green_tape", "green_tape 提示词列表（对应 owl_text_green_tape.bin 行）", true},
      {"model.prompts.dot_matrix", "dot_matrix 提示词列表（对应 owl_text_dot_matrix.bin 行）", true},
      // ---- 底盘 / 相机自运动补偿 ----
      {"camera_motion.valid", "有没有可信的相机运动速度（真值从 C 板回传）", true},
      {"camera_motion.self_motion_compensation", "要不要做相机自运动补偿", true},
      {"camera_motion.vel_x", "兜底：相机平动速度 x（相机系 m/s）", true},
      {"camera_motion.vel_y", "兜底：相机平动速度 y（相机系 m/s）", true},
      {"camera_motion.vel_z", "兜底：相机平动速度 z（相机系 m/s）", true},
      {"camera_motion.angular_compensation", "云台转动（相机角速度）补偿子开关", true},
      {"camera_motion.gun_rate_alpha", "云台角速度差分低通系数 (0,1]", true},
      {"camera_motion.gun_rate_max_deg_s", "云台角速度估计限幅 deg/s", true},
      {"camera_motion.ec_timeout_ms", "电控帧超过此时长 ms 角速度按 0", true},
      {"camera_motion.angle_jump_deg", "gun 角相邻帧跳变阈值 deg，超过按 0", true},
      // ---- 运行模式 ----
      {"runtime.mode", "test/competition/bench", true},
      // ---- 管线 ----
      {"pipeline.seconds", "跑几秒", true},
      {"pipeline.display", "开窗口显示", true},
      {"pipeline.display_scale", "显示缩放", true},
      {"pipeline.save_dir", "合成画面输出目录", true},
      {"pipeline.save_every", "每几帧存一张", true},
      // ---- 传输 ----
      {"transport.ec.enabled", "电控链路开关", true},
      {"transport.ec.device", "电控设备（can 模式为 SocketCAN 接口名如 can0；serial 模式为串口设备）", true},
      {"transport.ec.baud", "电控串口波特率（仅 serial 模式）", true},
      {"transport.ec.tx_hz", "电控发送频率 Hz", true},
      {"transport.ec.heartbeat_ms", "心跳间隔 ms", true},
      {"transport.ec.timeout_ms", "看门狗阈值 ms", true},
      {"transport.ec.output_mode", "位置环/速度环", true},
      {"transport.ec.assist_hz", "操作手提示帧频率 Hz", true},
      {"transport.ec.mode", "后端 can/serial/file（不支持 udp）", true},
      {"transport.ec.file_path", "文件模式路径", true},
      // ---- 传输：监看通道（Jetson → PC，2026-11-20 接回）----
      // 这条链路和 C 板那条互不相干；写全了才能在 PC 上看叠加画面（--mode stream）。
      {"transport.debug.enabled", "监看通道开关", false},
      {"transport.debug.mode", "监看通道后端（推荐 udp）", false},
      {"transport.debug.udp_host", "PC 的地址（可用广播地址）", true},
      {"transport.debug.udp_port", "PC 端监听端口", true},
      {"transport.debug.tx_hz", "数值帧频率 Hz", true},
      {"transport.debug.send_detections", "数值帧带不带检测框", false},
      {"transport.debug.send_images", "要不要发画面", true},
      {"transport.debug.image_fps", "画面帧率 Hz", true},
      {"transport.debug.image_max_width", "画面最长边 px", true},
      {"transport.debug.image_quality", "JPEG 质量 1-100", true},
      {"transport.debug.image_max_bytes", "UDP 调试画面单帧字节上限", true},
      {"transport.debug.clean_base", "发给 PC 的监看画面用无叠加底图（PC 端重画矢量叠加）", false},
      {"transport.debug.device", "serial 后端设备（不推荐）", false},
      {"transport.debug.baud", "serial 后端波特率", false},
      {"transport.debug.file_path", "file 后端落地路径", false},
  };
  return kKeys;
}

void Config::dump(std::FILE* f) const {
  if (!f) f = stdout;
  std::fprintf(f, "===== 配置 %s =====\n", origin_.c_str());
  std::function<void(const Node&, const std::string&)> walk =
      [&](const Node& n, const std::string& prefix) {
        if (n.is_map()) {
          for (const auto& kv : n.map) {
            const std::string p = prefix.empty() ? kv.first : prefix + "." + kv.first;
            if (kv.second.is_map() || kv.second.is_list()) {
              std::fprintf(f, "%s:\n", p.c_str());
              walk(kv.second, p);
            } else {
              std::fprintf(f, "%s: %s\n", p.c_str(), kv.second.scalar.c_str());
            }
          }
        } else if (n.is_list()) {
          std::string s = "[";
          for (size_t i = 0; i < n.list.size(); ++i) {
            if (i) s += ", ";
            s += n.list[i].scalar;
          }
          s += "]";
          std::fprintf(f, "%s: %s\n", prefix.c_str(), s.c_str());
        }
      };
  walk(root_, "");
}

}  // namespace cfg
}  // namespace rm
