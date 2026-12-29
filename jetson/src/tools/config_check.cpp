// config_check.cpp —— 配置体检工具
//
// 回答一个问题：**这份配置和现在的代码对得上吗？**
//
//   ./rm_config_check [配置文件路径]
//
// 三类输出：
//   ① 缺键   —— 系统需要、但文件里没有的键（列在 config.cpp 的 required_keys 里）
//   ② 多余键 —— 文件里有、但系统里没有任何程序会读的键（改了不会生效）
//   ③ 逐键对账 —— 把关键参数打出来，核对手上这份文件是不是你以为的那份
//
// 退出码：0 = 对得上；1 = 有缺键或多余键；2 = 文件读不了
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "config.hpp"

namespace {

bool starts_with(const std::string& s, const std::string& pre) {
  return s.size() >= pre.size() && s.compare(0, pre.size(), pre) == 0;
}

std::string leaf_value(rm::cfg::Config& c, const std::string& path) {
  const rm::cfg::Node* n = c.get(path);
  if (!n) return "<缺失>";
  if (n->is_scalar()) return n->scalar;
  if (n->is_list()) {
    std::string s = "[";
    for (size_t i = 0; i < n->list.size(); ++i) {
      if (i) s += ", ";
      s += n->list[i].scalar;
    }
    return s + "]";
  }
  return "<段>";
}

}  // namespace

int main(int argc, char** argv) {
  const std::string path = (argc > 1) ? argv[1] : "config/rm_config.yaml";

  rm::cfg::Config c;
  if (!c.load(path)) {
    std::fprintf(stderr, "[error] 读不到 %s：%s\n", path.c_str(), c.error().c_str());
    return 2;
  }
  std::printf("配置文件：%s\n", c.origin().c_str());

  // ---- ① 缺键：拿必需清单逐个问一遍 ----
  // 问过但读不到 = 缺（get_* 会把路径记进 missing_）
  const auto& req = rm::cfg::Config::required_keys();
  std::vector<std::string> missing;
  for (const auto& k : req) {
    const rm::cfg::Node* n = c.get(k.path);
    if (!n) missing.push_back(k.path);
  }

  // ---- ② 多余键：文件里有、但既不在必需清单、也不是"另一侧拥有" ----
  const auto& other = c.other_side_key_prefixes();
  std::vector<std::string> unused;
  for (const auto& leaf : c.unused_keys()) {
    bool skip = false;
    for (const auto& pre : other) {
      if (starts_with(leaf, pre)) { skip = true; break; }
    }
    if (!skip) {
      for (const auto& k : req) {
        if (starts_with(leaf, k.path) || leaf == k.path) { skip = true; break; }
      }
    }
    if (!skip) unused.push_back(leaf);
  }

  if (!missing.empty()) {
    std::printf("\n[缺键] 系统需要、但文件里没有（会用默认值兜底，但说明配置没写全）：\n");
    for (const auto& k : missing) {
      for (const auto& r : req) {
        if (r.path == k) { std::printf("  %-34s %s\n", k.c_str(), r.note.c_str()); break; }
      }
    }
  }
  if (!unused.empty()) {
    std::printf("\n[多余键] 文件里有、但没有任何程序会读（改了不生效）：\n");
    for (const auto& k : unused) std::printf("  %s\n", k.c_str());
  }
  if (missing.empty() && unused.empty()) {
    std::printf("\n[结论] 配置与代码完全对得上：无缺键、无多余键。\n");
  } else {
    std::printf("\n[结论] %zu 个缺键、%zu 个多余键。"
                "（其余未用键由 PC 端 Python 工具读取，属正常）\n",
                missing.size(), unused.size());
  }

  // ---- ③ 逐键对账 ----
  std::printf("\n[逐键对账]\n");
  for (const auto& k : req) {
    std::printf("  %-34s %-22s %s\n", k.path.c_str(), leaf_value(c, k.path).c_str(),
                k.note.c_str());
  }

  return (missing.empty() && unused.empty()) ? 0 : 1;
}
