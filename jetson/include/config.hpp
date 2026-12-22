// config.hpp —— 统一配置中枢（YAML 子集解析 + 按路径取值）
//
// 为什么自己写而不是用 yaml-cpp：
//   Jetson 上没装 yaml-cpp，也不打算为了读几个标量去装依赖。
//   但配置要能**分节 + 嵌套**（相机/内参/外参/弹道/…），不能像现在这样
//   每个模块各写一遍 `key: value` 的 if-else（aimer.cpp / angle_solver.cpp / mpc.cpp 各一份）。
//   所以这里实现一个**够用就好的 YAML 子集**：
//     · 缩进嵌套 map        camera:  →  exposure:  →  target_bright: [...]
//     · 标量 int/float/bool/字符串（含引号）
//     · 行内列表 [a, b, c] 与块列表 - a
//     · # 注释（引号里的 # 不算注释）
//   不支持：锚点、别名、多文档、复杂键、流式块标量 —— 本项目用不到，
//   将来真要用 yaml-cpp，把 Config 的接口换成 yaml-cpp 的实现即可，调用方不用改。
//
// 路径寻址："camera.exposure.target_bright.0"
//
// 设计要点：**谁读了哪个键是可追踪的**。
//   读过的键记进 used_，文件里有但没人读的键列在 unused_keys() ——
//   改配置时能立刻看出"这条参数到底有没有生效"；
//   代码要了但文件里没有的键记进 missing_keys()，避免"改了配置没反应"却查不出原因。
#pragma once

#include <cstdio>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace rm {
namespace cfg {

// YAML 节点
class Node {
 public:
  enum class Type { kNull, kScalar, kMap, kList };

  Type type = Type::kNull;
  std::string scalar;
  std::vector<std::pair<std::string, Node>> map;
  std::vector<Node> list;

  bool is_null() const { return type == Type::kNull; }
  bool is_scalar() const { return type == Type::kScalar; }
  bool is_map() const { return type == Type::kMap; }
  bool is_list() const { return type == Type::kList; }
  const Node* find(const std::string& key) const;
};

class Config {
 public:
  // 从文件读。失败返回 false，错误信息在 error()。
  bool load(const std::string& path);
  // 从字符串读（测试用）
  bool load_text(const std::string& text, const std::string& origin = "<text>");

  // 取节点（路径不存在返回 nullptr）
  const Node* get(const std::string& path) const;
  bool has(const std::string& path) const;

  // 取标量。def 是文件里没有 / 解析失败时的返回值，同时把路径记进 missing_。
  double get_double(const std::string& path, double def) const;
  int get_int(const std::string& path, int def) const;
  bool get_bool(const std::string& path, bool def) const;
  std::string get_string(const std::string& path, const std::string& def) const;
  std::vector<double> get_doubles(const std::string& path) const;
  std::vector<std::string> get_strings(const std::string& path) const;

  // ---- 诊断 ----
  // 文件里有、但没有任何代码读过的叶子键（改了不生效的那些）
  std::vector<std::string> unused_keys() const;
  // 代码要了、但文件里没有的键
  std::vector<std::string> missing_keys() const;
  // 把整棵树打出来（--dump-config 用）
  void dump(std::FILE* f = nullptr) const;

  // 这些键 C++ 侧不读，但 PC 端 Python 工具会读、或者只是留给人看的记录。
  // 报告"未用键"时把它们排除掉，否则报告全是噪声、看不出真正的问题。
  const std::vector<std::string>& other_side_key_prefixes();

  // ---- 必需的键清单（路径 + 说明）----
  // 整个系统（管线 + PC 工具）需要哪些键，写在这里。
  //   · rm_config_check 工具用它检查"配置写全了没有"，并逐键对账
  //   · 改代码时新增了一个键，记得往这里加一条
  //   · 它同时是"哪些键没人读"的对照表：既不在清单里、又没人读 = 真正多余的键
  struct RequiredKey {
    std::string path;
    std::string note;
    bool cxx_only = false;   // true = 只有 C++ 侧读；false = 两边都可能读
  };
  static const std::vector<RequiredKey>& required_keys();

  const std::string& origin() const { return origin_; }
  const std::string& error() const { return error_; }
  bool ok() const { return ok_; }

 private:
  void mark_used(const std::string& path) const;
  void collect_leaves(const std::string& prefix, const Node& n,
                      std::vector<std::string>* out) const;

  Node root_;
  std::string origin_;
  std::string error_;
  bool ok_ = false;
  mutable std::set<std::string> used_;
  mutable std::set<std::string> missing_;
};

}  // namespace cfg
}  // namespace rm
