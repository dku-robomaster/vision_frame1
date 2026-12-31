#!/usr/bin/env python3
"""改 rm_config.yaml 的 OWL 三目标提示词/阈值并重新生成对应 embedding（改完 yaml 需重启主循环生效）。

三个检测目标（各自独立 prompts / thresholds / models/owl_text_<target>.{bin,json}）：
  armor（装甲板） / black_rect（复写纸，仅 --mode test 允许） / dot_matrix（点阵屏）

用法（在 Jetson 的 ~/rm_vision/jetson 下）：
  python3 tools/owl_prompt.py --show                                   # 看当前 mode/prompt/文本 + 三目标 json/bin 一致性
  python3 tools/owl_prompt.py --target armor --show                    # 额外显示指定目标的提示词组
  python3 tools/owl_prompt.py --target armor "p1" "p2" [--threshold 0.060]
  python3 tools/owl_prompt.py --target dot_matrix --prompt "Blue ..." --prompt "Red ..."  # 恰好 2 条（0=Blue,1=Red）
  python3 tools/owl_prompt.py --target black_rect --file prompts.txt [--threshold 0.080]   # 恰好 1 条
  python3 tools/owl_prompt.py --target armor --select 1                # 改 model.prompt（当前目标索引），不重生成 bin
  python3 tools/owl_prompt.py --target armor --threshold 0.09          # 只改 thresholds.armor + json thresholds，bin 不变
  python3 tools/owl_prompt.py --from-owl-targets                       # 旧流程：按 owl_targets.py（默认 armor）生成并写回 yaml
  ./set_prompt.sh ...                                                  # 等价包装

--target 省略时写当前目标（model.prompt_mode）；--from-owl-targets 省略 --target 时按旧行为默认 armor。
入口是 config/rm_config.yaml 的 model.prompt_mode / model.prompt / model.thresholds.<target> /
model.prompts.<target>（--config 可指定别的路径）。改 prompts 或阈值会同步生成
models/owl_text_<target>.{bin,json}（先原子替换 bin，再 json）并写回 YAML；只改 model.prompt 数字不重生成模型文件。
检测器只在启动 load() 时读取 YAML 与模型文件，运行中不热加载，改完需重启 rm_pipeline / rm_infer
（重新运行 rm_owl_detector_test --target <target> 即可验证所选提示词）。
每个目标对应固定条数：armor / black_rect 恰好 1 条，dot_matrix 恰好 2 条（0=Blue 我方红时用，
1=Red 我方蓝时用）。提示词含首尾特殊 token 超过 16（如指定的点阵屏句为 17 token）时，
YAML/JSON 保留原文，生成 embedding 时按官方 tokenizer 标准截断到前 16 token；阈值必须在 (0, 1)。
"""
import argparse
import ast
import copy
import datetime
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import gen_owl_text_embed as gen  # noqa: E402

TARGETS = gen.TARGETS


# --------------------------------------------------------------------- YAML 精确编辑（只动 model 段指定键）
def _comment_index(s):
    """返回不在引号内的行尾注释 '#' 下标；没有返回 -1。"""
    in_s = False
    in_d = False
    for i, c in enumerate(s):
        if c == "'" and not in_d:
            in_s = not in_s
        elif c == '"' and not in_s:
            in_d = not in_d
        elif c == '#' and not in_s and not in_d and (i == 0 or s[i - 1].isspace()):
            return i
    return -1


def _indent_of(body):
    return len(body) - len(body.lstrip(" "))


def _is_noise(body):
    return (not body.strip()) or body.lstrip().startswith("#")


def _find_model_bounds(lines):
    model_idx = None
    for i, raw in enumerate(lines):
        body = raw.rstrip("\r\n")
        if re.match(r"^model\s*:", body):
            model_idx = i
            break
    if model_idx is None:
        raise ValueError("rm_config.yaml 里找不到顶层 model: 段")
    end = len(lines)
    for j in range(model_idx + 1, len(lines)):
        body = lines[j].rstrip("\r\n")
        if _is_noise(body):
            continue
        if not body[0].isspace():
            end = j
            break
    return model_idx, end


def _find_key_line(lines, start, end, key):
    pat = re.compile(r"^([ ]+)" + re.escape(key) + r"\s*:")
    for i in range(start + 1, end):
        body = lines[i].rstrip("\r\n")
        if _is_noise(body):
            continue
        m = pat.match(body)
        if m:
            return i, len(m.group(1))
    return None, None


def _find_child_key_line(lines, parent_idx, parent_end, key):
    """在 parent 的缩进块内找第一个键为 key 的子行（缩进比父行深）。"""
    parent_ind = _indent_of(lines[parent_idx].rstrip("\r\n"))
    pat = re.compile(r"^([ ]+)" + re.escape(key) + r"\s*:")
    for i in range(parent_idx + 1, parent_end):
        body = lines[i].rstrip("\r\n")
        if _is_noise(body):
            continue
        ind = _indent_of(body)
        if ind <= parent_ind:
            break
        m = pat.match(body)
        if m:
            return i, len(m.group(1))
    return None, None


def _replace_scalar_line(raw, value_str):
    body = raw.rstrip("\r\n")
    nl = raw[len(body):]
    colon = body.find(":")
    after = body[colon + 1:]
    ci = _comment_index(after)
    if ci >= 0:
        val_part = after[:ci]
        comment_part = after[ci:]
    else:
        val_part = after
        comment_part = ""
    stripped = val_part.rstrip()
    trail_ws = val_part[len(stripped):]
    return body[:colon + 1] + " " + value_str + trail_ws + comment_part + nl


def _set_scalar_in_model(lines, key, value_str):
    model_idx, end = _find_model_bounds(lines)
    idx, _indent = _find_key_line(lines, model_idx, end, key)
    if idx is None:
        nl = "\r\n" if "\r\n" in lines[model_idx] else "\n"
        lines.insert(model_idx + 1, "  %s: %s%s" % (key, value_str, nl))
        return
    lines[idx] = _replace_scalar_line(lines[idx], value_str)


def _set_nested_scalar_in_model(lines, section, target, value_str):
    """设置 model.<section>.<target> 标量（例如 model.thresholds.armor）。"""
    model_idx, end = _find_model_bounds(lines)
    nl = "\r\n" if "\r\n" in lines[model_idx] else "\n"
    sec_idx, sec_ind = _find_key_line(lines, model_idx, end, section)
    if sec_idx is None:
        # 兼容旧格式：没有 thresholds 段时在 model 段末尾补一个
        ind = 2
        items = ["  %s:%s" % (section, nl)]
        for t in TARGETS:
            val = value_str if t == target else _format_number(gen.DEFAULT_THRESH[t])
            items.append("    %s: %s%s" % (t, val, nl))
        lines[end:end] = items
        return
    key_idx, key_ind = _find_child_key_line(lines, sec_idx, end, target)
    if key_idx is None:
        # 插到 section 块最后一个内容行之后
        last = sec_idx
        for j in range(sec_idx + 1, end):
            body = lines[j].rstrip("\r\n")
            if _is_noise(body):
                continue
            if _indent_of(body) <= sec_ind:
                break
            last = j
        lines.insert(last + 1, " " * (sec_ind + 2) + "%s: %s%s" % (target, value_str, nl))
        return
    lines[key_idx] = _replace_scalar_line(lines[key_idx], value_str)


def _set_group_prompts_in_model(lines, target, prompts):
    """替换 model.prompts.<target> 的块列表（保留 prompts 段及其他目标的注释和内容）。"""
    model_idx, end = _find_model_bounds(lines)
    nl = "\r\n" if "\r\n" in lines[model_idx] else "\n"
    prompts_idx, prompts_ind = _find_key_line(lines, model_idx, end, "prompts")
    base_ind = prompts_ind if prompts_idx is not None else 2
    if prompts_idx is None:
        block = ["  prompts:" + nl]
        for t in TARGETS:
            block.append("    %s:%s" % (t, nl))
            for p in prompts:
                block.append("      - " + json.dumps(str(p), ensure_ascii=False) + nl)
        lines[end:end] = block
        return
    # prompts 段的范围：下一个缩进 <= prompts_ind 的内容行
    block_end = end
    for j in range(prompts_idx + 1, end):
        body = lines[j].rstrip("\r\n")
        if _is_noise(body):
            continue
        if _indent_of(body) <= prompts_ind:
            block_end = j
            break
    t_idx, t_ind = _find_child_key_line(lines, prompts_idx, block_end, target)
    item_ind = (t_ind if t_ind is not None else base_ind + 2) + 2
    item_lines = [" " * item_ind + "- " + json.dumps(str(p), ensure_ascii=False) + nl for p in prompts]
    if t_idx is None:
        # 在 prompts 块最后一个内容行之后插入新的目标组
        last = prompts_idx
        for j in range(prompts_idx + 1, block_end):
            body = lines[j].rstrip("\r\n")
            if not _is_noise(body):
                last = j
        ind = base_ind + 2
        new_lines = [" " * ind + "%s:%s" % (target, nl)] + item_lines
        lines[last + 1:last + 1] = new_lines
        return
    # 目标块范围
    tblock_end = block_end
    for j in range(t_idx + 1, block_end):
        body = lines[j].rstrip("\r\n")
        if _is_noise(body):
            continue
        if _indent_of(body) <= t_ind:
            tblock_end = j
            break
    last = t_idx
    for j in range(t_idx + 1, tblock_end):
        body = lines[j].rstrip("\r\n")
        if not _is_noise(body):
            last = j
    lines[t_idx:last + 1] = [lines[t_idx]] + item_lines


def _format_number(v):
    s = ("%.10f" % float(v)).rstrip("0").rstrip(".")
    return s if s else "0"


def compute_yaml_update(config_path, target, prompts=None, threshold=None, prompt_index=None):
    """返回修改后的 YAML 文本并校验只改了 model 段指定键（不写盘）。"""
    if target not in TARGETS:
        raise ValueError("target=%r 非法（只支持 %s）" % (target, " / ".join(TARGETS)))
    if not os.path.isfile(config_path):
        raise ValueError("读不到 rm_config.yaml：%s" % config_path)
    yaml = gen.load_yaml_module()
    with open(config_path, "r", encoding="utf-8", newline="") as f:
        old_text = f.read()
    try:
        old_obj = yaml.safe_load(old_text)
    except Exception as e:
        raise ValueError("解析 %s 失败：%s" % (config_path, e))
    if not isinstance(old_obj, dict) or not isinstance(old_obj.get("model"), dict):
        raise ValueError("%s 缺少 model 段" % config_path)
    expected = copy.deepcopy(old_obj)
    new_text = old_text
    if prompts is not None:
        ps = [str(p) for p in prompts]
        lines = new_text.splitlines(keepends=True)
        _set_group_prompts_in_model(lines, target, ps)
        new_text = "".join(lines)
        expected["model"].setdefault("prompts", {})
        if not isinstance(expected["model"]["prompts"], dict):
            raise ValueError("model.prompts 不是按目标分组的映射，无法写回 %s" % target)
        expected["model"]["prompts"][target] = ps
    if threshold is not None:
        lines = new_text.splitlines(keepends=True)
        _set_nested_scalar_in_model(lines, "thresholds", target, _format_number(threshold))
        new_text = "".join(lines)
        expected["model"].setdefault("thresholds", {})
        if not isinstance(expected["model"]["thresholds"], dict):
            raise ValueError("model.thresholds 不是按目标分组的映射")
        expected["model"]["thresholds"][target] = float(threshold)
    if prompt_index is not None:
        lines = new_text.splitlines(keepends=True)
        _set_scalar_in_model(lines, "prompt", str(int(prompt_index)))
        new_text = "".join(lines)
        expected["model"]["prompt"] = int(prompt_index)
    try:
        new_obj = yaml.safe_load(new_text)
    except Exception as e:
        raise ValueError("写回后的 YAML 校验失败：%s" % e)
    if new_obj != expected:
        raise ValueError("写回 rm_config.yaml 校验失败（只应修改 model 段指定键，源文件格式可能已变化）")
    if new_obj.get("model", {}).get("prompt_mode") not in TARGETS:
        raise ValueError("model.prompt_mode 必须是 %s 之一" % " / ".join(TARGETS))
    return old_text, new_text


def write_yaml_if_unchanged(config_path, old_text, new_text):
    with open(config_path, "r", encoding="utf-8", newline="") as f:
        now_text = f.read()
    if now_text != old_text:
        raise RuntimeError("rm_config.yaml 在计算期间被修改，本次未写回，请重试")
    gen.write_text_atomic(config_path, new_text)


# --------------------------------------------------------------------- 旧流程可选同步 owl_targets.py
def _node_span_bytes(data, node):
    lines = data.splitlines(keepends=True)
    starts = [0]
    for line in lines:
        starts.append(starts[-1] + len(line))
    start = starts[node.lineno - 1] + node.col_offset
    end = starts[node.end_lineno - 1] + node.end_col_offset
    return start, end


def _find_dict_value_node(tree, assign_name, key):
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == assign_name for t in node.targets):
            if isinstance(node.value, ast.Dict):
                for k, v in zip(node.value.keys, node.value.values):
                    if isinstance(k, ast.Constant) and k.value == key:
                        return v
    raise ValueError("在 owl_targets.py 里找不到 %s[%r]" % (assign_name, key))


def _format_py_list(data, node, items):
    lines = data.decode("utf-8").splitlines()
    line = lines[node.lineno - 1]
    lead = line[:len(line) - len(line.lstrip())]
    inner = lead + "    "
    body = "[\n" + "".join(inner + json.dumps(str(x), ensure_ascii=False) + ",\n" for x in items) + lead + "]"
    return body


def sync_owl_targets(path, prompts, threshold, target="armor"):
    if not os.path.isfile(path):
        raise FileNotFoundError("找不到 owl_targets.py：%s" % path)
    with open(path, "rb") as f:
        data = f.read()
    text = data.decode("utf-8")
    tree = ast.parse(text)
    list_node = _find_dict_value_node(tree, "TARGET_PROMPTS", target)
    thr_node = _find_dict_value_node(tree, "THRESH_BY_MODE", target)
    reps = [
        (_node_span_bytes(data, list_node), _format_py_list(data, list_node, prompts).encode("utf-8")),
        (_node_span_bytes(data, thr_node), repr(float(threshold)).encode("utf-8")),
    ]
    for (start, end), new in sorted(reps, key=lambda r: r[0][0], reverse=True):
        data = data[:start] + new + data[end:]
    new_text = data.decode("utf-8")
    new_tree = ast.parse(new_text)
    tp = None
    th = None
    for node in new_tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == "TARGET_PROMPTS":
                    tp = ast.literal_eval(node.value)
                if isinstance(t, ast.Name) and t.id == "THRESH_BY_MODE":
                    th = ast.literal_eval(node.value)
    if (tp is None or th is None or list(tp.get(target, [])) != list(prompts) or
            float(th.get(target, -1)) != float(threshold)):
        raise ValueError("写回 owl_targets.py 后校验失败（源码格式可能已变化）")
    gen.write_text_atomic(path, new_text)


def sync_final_prompts(path, prompts, threshold, target="armor"):
    if not os.path.isfile(path):
        return False
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    if not isinstance(obj, dict):
        raise ValueError("final_prompts.json 顶层不是对象：%s" % path)
    obj[target] = [str(x) for x in prompts]
    th = obj.get("thresholds")
    if not isinstance(th, dict):
        th = {}
        obj["thresholds"] = th
    th[target] = float(threshold)
    if isinstance(obj.get("TARGET_PROMPTS"), dict):
        obj["TARGET_PROMPTS"][target] = [str(x) for x in prompts]
    if isinstance(obj.get("prompts"), dict) and target in obj["prompts"]:
        obj["prompts"][target] = [str(x) for x in prompts]
    gen.write_text_atomic(path, json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
    return True


def preflight_sync(owl_targets_path, final_prompts_path):
    if not os.path.isfile(owl_targets_path):
        raise RuntimeError("要写回的 owl_targets.py 不存在：%s" % owl_targets_path)
    try:
        ast.parse(open(owl_targets_path, "r", encoding="utf-8").read())
    except SyntaxError as e:
        raise RuntimeError("owl_targets.py 当前语法就不对，先修好再写回：%s" % e)
    if not os.access(owl_targets_path, os.W_OK):
        raise RuntimeError("owl_targets.py 没有写权限：%s" % owl_targets_path)
    d = os.path.dirname(os.path.abspath(owl_targets_path)) or "."
    if not os.access(d, os.W_OK):
        raise RuntimeError("owl_targets.py 所在目录不可写：%s" % d)
    if os.path.isfile(final_prompts_path):
        if not os.access(final_prompts_path, os.W_OK):
            raise RuntimeError("final_prompts.json 没有写权限：%s" % final_prompts_path)
        d2 = os.path.dirname(os.path.abspath(final_prompts_path)) or "."
        if not os.access(d2, os.W_OK):
            raise RuntimeError("final_prompts.json 所在目录不可写：%s" % d2)


# --------------------------------------------------------------------- --show
def _resolve_bin(meta, out_dir, name):
    bin_path = os.path.join(out_dir, name + ".bin")
    embed_file = meta.get("embed_file") if isinstance(meta, dict) else None
    if isinstance(embed_file, str) and embed_file:
        cand = embed_file if os.path.isabs(embed_file) else os.path.join(out_dir, embed_file)
        if os.path.isfile(cand):
            return cand
    return bin_path


def _target_show_status(out_dir, target, prompts, thr):
    name = "owl_text_" + target
    json_path = os.path.join(out_dir, name + ".json")
    bin_path = os.path.join(out_dir, name + ".bin")
    if not os.path.isfile(json_path):
        return ("json 缺失", "缺失", "缺失", "prompts=?", "缺失")
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
    except Exception as e:
        return ("json 无法解析: %s" % e, "缺失", "缺失", "?", "?")
    meta_prompts = meta.get("prompts") if isinstance(meta.get("prompts"), list) else []
    meta_thr = meta.get("thresholds") if isinstance(meta.get("thresholds"), list) else []
    prompts_match = [str(x) for x in meta_prompts] == [str(x) for x in prompts]
    mode_ok = meta.get("mode") == target
    try:
        thr_match = len(meta_thr) == len(prompts) and all(
            abs(float(t) - float(thr)) < 1e-9 for t in meta_thr)
    except (TypeError, ValueError):
        thr_match = False
    md5_json = str(meta.get("embed_md5", ""))
    actual_md5 = gen.file_md5(bin_path) if os.path.isfile(bin_path) else "缺失"
    md5_ok = bool(md5_json) and actual_md5 == md5_json.lower()
    status = "OK" if (mode_ok and prompts_match and thr_match and md5_ok) else "不一致!"
    detail = "prompts=%s mode=%s thr=%s" % (
        "一致" if prompts_match else "不一致", "一致" if mode_ok else "不一致",
        "一致" if thr_match else "不一致")
    return (status, name + ".json", actual_md5, detail, md5_json or "缺失")


def cmd_show(config_path, out_dir, target_opt=None):
    print("[show] config       : %s" % config_path)
    if not os.path.isfile(config_path):
        print("[show] rm_config.yaml 不存在")
        return 1
    try:
        yaml = gen.load_yaml_module()
        with open(config_path, "r", encoding="utf-8") as f:
            obj = yaml.safe_load(f)
        m = obj.get("model") if isinstance(obj, dict) else None
        if not isinstance(m, dict):
            raise ValueError("缺少 model 段")
    except Exception as e:
        print("[show] 读取 yaml 失败：%s" % e)
        return 1
    try:
        allc = gen.read_config_all(config_path)
    except ValueError as e:
        print("[show] 读取配置失败：%s" % e)
        return 1
    mode = allc["prompt_mode"]
    prompts_by_target = allc["prompts"]
    thresholds = allc["thresholds"]
    conf_thres = allc["conf_thres"]
    idx = allc["prompt"]
    prompts = prompts_by_target.get(mode, [])
    thr = thresholds.get(mode)
    print("[show] prompt_mode  : %s  (当前检测目标；model.prompt_mode)" % mode)
    if isinstance(idx, int) and not isinstance(idx, bool) and 0 <= idx < len(prompts):
        print("[show] prompt       : %d / %d（%s 组）" % (idx, len(prompts), mode))
        print("[show] 当前挂载     : \"%s\"" % prompts[idx])
    else:
        print("[show] prompt       : %r / %d  (%s 组，无效或越界)" % (idx, len(prompts), mode))
        print("[show] 当前挂载     : <无效>")
    if thr is not None:
        print("[show] threshold    : model.thresholds.%s=%s（实际阈值取 max(它, model.conf_thres=%s)=%s）" % (
            mode, thr, conf_thres, max(float(thr), float(conf_thres))))
    else:
        print("[show] threshold    : model.thresholds.%s 缺失" % mode)
    print("[show] prompts %s (%d):" % (mode, len(prompts)))
    for i, p in enumerate(prompts):
        print("  [%d]%s %s" % (i, "*" if i == idx else " ", p))
    if mode == "dot_matrix":
        print("[show] dot_matrix 行约定：row 0 = Blue（我方红→敌方蓝），row 1 = Red（我方蓝→敌方红）；"
              "rm_pipeline 未显式 --prompt-index 时按阵营自动切行，model.prompt 为启动初始行")

    if target_opt and target_opt != mode:
        tp = prompts_by_target.get(target_opt, [])
        tt = thresholds.get(target_opt)
        print("[show] --target %s（非当前目标；model.prompt 只作用于当前目标 %s）:" % (target_opt, mode))
        print("[show]   threshold  : model.thresholds.%s=%s" % (target_opt, tt))
        print("[show]   prompts (%d):" % len(tp))
        for i, p in enumerate(tp):
            print("    [%d] %s" % (i, p))

    print("[show] 三目标 bin/json 一致性（out_dir=%s；yaml 阈值与 conf_thres 来自当前配置）:" % out_dir)
    for t in TARGETS:
        if t not in prompts_by_target or t not in thresholds:
            print("[show]   %-10s 缺失 prompts 或 thresholds" % t)
            continue
        status, jname, actual_md5, detail, exp_md5 = _target_show_status(
            out_dir, t, prompts_by_target[t], thresholds[t])
        print("[show]   %-10s %-18s prompts=%d threshold=%s  bin_md5=%s  json_md5=%s  [%s] (%s)" % (
            t, jname, len(prompts_by_target[t]), thresholds[t], actual_md5, exp_md5, status, detail))
        if status != "OK":
            print("[show]     提示：%s 与 YAML 不一致；运行 python3 tools/gen_owl_text_embed.py --target %s "
                  "或 ./set_prompt.sh --target %s ... 重新生成" % (t, t, t))
    return 0


# --------------------------------------------------------------------- main
def _read_prompt_file(path):
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            s = raw.split("#", 1)[0].strip()
            if s:
                out.append(s)
    return out


def main():
    ap = argparse.ArgumentParser(
        description="改 rm_config.yaml 的 OWL 三目标（armor/black_rect/dot_matrix）提示词/阈值并生成 embedding；"
                    "改完 yaml 需重启主循环生效")
    ap.add_argument("prompts", nargs="*", help="提示词（每个位置参数一条；替换目标组全部 prompts）")
    ap.add_argument("--target", choices=list(TARGETS), default=None,
                    help="目标：armor / black_rect / dot_matrix（写操作默认当前 prompt_mode；"
                         "--from-owl-targets 默认 armor）")
    ap.add_argument("--prompt", action="append", default=[], help="提示词（可重复）")
    ap.add_argument("--file", default=None, help="从文件读提示词：每行一条，# 后为注释")
    ap.add_argument("--threshold", type=float, default=None,
                    help="目标阈值 (0,1)；默认沿用 yaml 的 model.thresholds.<target>")
    ap.add_argument("--select", type=int, default=None, metavar="N",
                    help="改 yaml model.prompt 为第 N 条（0 开始，作用于当前目标）；只选索引不重生成 bin")
    ap.add_argument("--config", default=gen.DEFAULT_CONFIG,
                    help="rm_config.yaml 路径（默认脚本相对 ../config/rm_config.yaml）")
    ap.add_argument("--out-dir", default=os.path.normpath(os.path.join(HERE, "..", "models")),
                    help="模型目录（默认脚本相对 ../models）")
    ap.add_argument("--name", default=None,
                    help="文件名前缀（默认 owl_text_<target>）")
    ap.add_argument("--owl-targets", default=os.path.expanduser("~/owlvit/owl_targets.py"))
    ap.add_argument("--final-prompts", default=os.path.expanduser("~/owlvit/final_prompts.json"))
    ap.add_argument("--sync-owl-targets", action="store_true",
                    help="旧流程：同时写回 owl_targets.py / final_prompts.json（默认不写，YAML 是唯一入口）")
    ap.add_argument("--no-sync-owl-targets", action="store_true", help="兼容旧参数（默认已不写回）")
    ap.add_argument("--from-owl-targets", action="store_true",
                    help="旧流程：从 owl_targets.py 的 TARGET_PROMPTS[target]/THRESH_BY_MODE[target] 读入并写回 yaml")
    ap.add_argument("--show", action="store_true", help="只读显示当前 mode/prompt/文本与三目标 bin/json 一致性")
    args = ap.parse_args()

    if args.show:
        sys.exit(cmd_show(args.config, args.out_dir, args.target))

    try:
        yaml_mod = gen.load_yaml_module()
    except ValueError as e:
        print("[error] " + str(e), file=sys.stderr)
        sys.exit(2)
    del yaml_mod

    has_prompt_args = bool(args.prompts or args.prompt or args.file)
    if args.from_owl_targets and has_prompt_args:
        print("[error] --from-owl-targets 不能同时给提示词/--file", file=sys.stderr)
        sys.exit(2)
    if args.select is not None and args.select < 0:
        print("[error] --select 必须 >= 0", file=sys.stderr)
        sys.exit(2)
    if not has_prompt_args and not args.from_owl_targets and args.threshold is None and args.select is None:
        print("[error] 没有给提示词/--threshold/--select；用 --show 查看当前配置", file=sys.stderr)
        sys.exit(2)

    try:
        allc = gen.read_config_all(args.config)
    except ValueError as e:
        print("[error] " + str(e), file=sys.stderr)
        sys.exit(2)
    mode = allc["prompt_mode"]
    old_idx = allc["prompt"]
    target = args.target
    if target is None:
        target = "armor" if args.from_owl_targets else mode
    if target not in allc["prompts"]:
        print("[error] model.prompts.%s 缺失：%s" % (target, args.config), file=sys.stderr)
        sys.exit(2)
    if target not in allc["thresholds"]:
        print("[error] model.thresholds.%s 缺失：%s" % (target, args.config), file=sys.stderr)
        sys.exit(2)
    cur_prompts = allc["prompts"][target]
    cur_threshold = allc["thresholds"][target]
    name = args.name or ("owl_text_" + target)

    need_regen = has_prompt_args or args.from_owl_targets or args.threshold is not None
    try:
        if args.from_owl_targets:
            if not os.path.isfile(args.owl_targets):
                raise ValueError("找不到 owl_targets.py：%s" % args.owl_targets)
            tp = gen.read_literal_assign(args.owl_targets, "TARGET_PROMPTS")
            thm = gen.read_literal_assign(args.owl_targets, "THRESH_BY_MODE")
            if not isinstance(tp, dict) or target not in tp:
                raise ValueError("读不到 TARGET_PROMPTS[%r]：%s" % (target, args.owl_targets))
            prompts = [str(x).strip() for x in tp[target]]
            default_thr = (thm or {}).get(target, gen.DEFAULT_THRESH[target])
            thr_raw = args.threshold if args.threshold is not None else default_thr
            source = "TARGET_PROMPTS[%r] in %s" % (target, args.owl_targets)
        elif has_prompt_args:
            prompts = [p.strip() for p in args.prompts] + [p.strip() for p in args.prompt]
            if args.file:
                try:
                    prompts += _read_prompt_file(args.file)
                except OSError as e:
                    raise ValueError("读不到提示词文件 %s：%s" % (args.file, e))
            if not prompts:
                raise ValueError("没有提示词")
            if any(not p for p in prompts):
                raise ValueError("提示词不能为空字符串")
            thr_raw = args.threshold if args.threshold is not None else cur_threshold
            source = ("owl_prompt.py --file %s" % os.path.abspath(args.file)) if args.file \
                else "owl_prompt.py CLI (--target %s)" % target
        else:
            prompts = list(cur_prompts)
            thr_raw = args.threshold if args.threshold is not None else cur_threshold
            source = "owl_prompt.py --threshold (--target %s)" % target if args.threshold is not None else ""
        threshold = gen.validate_threshold(thr_raw)
    except ValueError as e:
        print("[error] " + str(e), file=sys.stderr)
        sys.exit(2)
    if len(prompts) > 64:
        print("[error] 提示词太多（%d 条），上限 64 条" % len(prompts), file=sys.stderr)
        sys.exit(2)
    want_count = gen.EXPECTED_PROMPT_COUNTS[target]
    if len(prompts) != want_count:
        print("[error] %s 组必须恰好 %d 条%s，当前给 %d 条" % (
            target, want_count,
            "（row 0=Blue，row 1=Red）" if target == "dot_matrix" else "",
            len(prompts)), file=sys.stderr)
        sys.exit(2)

    do_sync = args.sync_owl_targets and not args.no_sync_owl_targets
    if do_sync:
        try:
            preflight_sync(args.owl_targets, args.final_prompts)
        except Exception as e:
            print("[error] " + str(e), file=sys.stderr)
            sys.exit(2)

    # ---------------- 只选索引（或只改阈值）时不需要重算 embedding ----------------
    if not need_regen:
        selected = args.select
        if selected is None:
            print("[error] 没有要改的内容", file=sys.stderr)
            sys.exit(2)
        if selected >= len(cur_prompts):
            print("[error] --select %d 越界（%s 组共 %d 条，有效范围 0..%d）" % (
                selected, target, len(cur_prompts), len(cur_prompts) - 1), file=sys.stderr)
            sys.exit(2)
        if target != mode:
            print("[warn] --select 写入的是全局 model.prompt，当前检测目标是 %s，该选择会同时影响 %s 的挂载索引" % (
                mode, mode), file=sys.stderr)
        try:
            old_text, new_text = compute_yaml_update(args.config, target, prompt_index=selected)
            write_yaml_if_unchanged(args.config, old_text, new_text)
        except Exception as e:
            print("[error] " + str(e), file=sys.stderr)
            sys.exit(2)
        print("[select] %s  model.prompt: %s -> %d（当前目标 %s；--target %s）" % (
            args.config, old_idx, selected, mode, target))
        print("[select] 挂载文本: \"%s\"  (model.thresholds.%s=%s, 共 %d 条)" % (
            prompts[selected], target, gen.validate_threshold(cur_threshold), len(prompts)))
        print("[select] 已写入 YAML；改这里/重启 rm_pipeline 或 rm_infer 后生效（不热加载）")
        return 0

    # 确定新的 prompt 索引（换 prompts 时保留原索引，越界则回 0；--select 显式越界报错）
    chosen_idx = None
    if args.select is not None:
        if args.select >= len(prompts):
            print("[error] --select %d 越界（新的 %s prompts 共 %d 条，有效范围 0..%d）" % (
                args.select, target, len(prompts), len(prompts) - 1), file=sys.stderr)
            sys.exit(2)
        chosen_idx = args.select
        if target != mode:
            print("[warn] --select 写入的是全局 model.prompt，当前检测目标是 %s，该选择会同时影响 %s 的挂载索引" % (
                mode, mode), file=sys.stderr)
    elif target == mode:
        chosen_idx = old_idx if isinstance(old_idx, int) and 0 <= old_idx < len(prompts) else 0
        if isinstance(old_idx, int) and old_idx != chosen_idx:
            print("[warn] 原 model.prompt=%d 超出新的 %s prompts 范围，已重置为 0" % (old_idx, target))

    json_path = os.path.join(args.out_dir, name + ".json")
    bin_path = os.path.join(args.out_dir, name + ".bin")

    # ---------------- 只改阈值（提示词不变）：不重算 embedding，bin 保持不变 ----------------
    if not has_prompt_args and not args.from_owl_targets and args.threshold is not None:
        try:
            if not os.path.isfile(json_path):
                raise ValueError("已有 json 不存在，无法只改阈值：%s（请给定提示词重新生成）" % json_path)
            with open(json_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            if meta.get("mode") != target:
                raise ValueError("json mode=%r 与目标 %s 不一致，请先重写提示词或运行 gen_owl_text_embed.py 重新生成" % (
                    meta.get("mode"), target))
            if [str(x) for x in meta.get("prompts", [])] != [str(x) for x in prompts]:
                raise ValueError("json prompts 与 yaml 不一致，请先重写提示词或运行 gen_owl_text_embed.py 重新生成")
            if not os.path.isfile(bin_path):
                raise ValueError("已有 bin 不存在：%s" % bin_path)
            actual_md5 = gen.file_md5(bin_path)
            if str(meta.get("embed_md5", "")).lower() != actual_md5:
                raise ValueError("bin md5 与 json embed_md5 不一致，请先重新生成 bin/json")
            old_text, new_text = compute_yaml_update(
                args.config, target, threshold=threshold,
                prompt_index=(args.select if args.select is not None else None))
            with open(args.config, "r", encoding="utf-8", newline="") as f:
                if f.read() != old_text:
                    raise RuntimeError("rm_config.yaml 在计算期间被修改，本次未写任何文件，请重试")
            meta["mode"] = target
            meta["prompts"] = list(prompts)
            meta["thresholds"] = [threshold] * len(prompts)
            meta.pop("prompt_threshold", None)
            meta["source"] = source or "owl_prompt.py --threshold"
            meta["created"] = datetime.datetime.now().isoformat(timespec="seconds")
            gen.write_text_atomic(json_path, json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
            gen.write_text_atomic(args.config, new_text)
        except Exception as e:
            print("[error] " + str(e), file=sys.stderr)
            sys.exit(2)
        print("[prompt] target=%s threshold 已更新: %.3f（prompts 未变，bin 保持不变 md5=%s）" % (
            target, threshold, actual_md5))
        if args.select is not None:
            print("[select] model.prompt=%d 挂载文本: \"%s\"" % (chosen_idx, prompts[chosen_idx]))
        print("[prompt] 已写入 %s 与 %s；重启主循环后生效（不热加载）" % (args.config, json_path))
        return 0

    # ---------------- 重写 prompts（按需同时改 threshold / select）并重新生成 bin+json ----------------
    try:
        old_text, new_yaml_text = compute_yaml_update(
            args.config, target, prompts=prompts, threshold=threshold, prompt_index=chosen_idx)
    except ValueError as e:
        print("[error] " + str(e), file=sys.stderr)
        sys.exit(2)
    if not os.access(args.config, os.W_OK):
        print("[error] rm_config.yaml 没有写权限：%s" % args.config, file=sys.stderr)
        sys.exit(2)

    try:
        proc = gen.load_processor()
        lens = gen.validate_prompt_tokens(proc, prompts, allow_truncation=True)
    except ValueError as e:
        print("[error] " + str(e), file=sys.stderr)
        sys.exit(2)
    except Exception as e:
        print("[error] 加载 OWL 分词器/processor 失败：%s" % e, file=sys.stderr)
        sys.exit(1)
    print("[prompt] target=%s 共 %d 条，source=%s，threshold=%.3f，model.prompt=%s" % (
        target, len(prompts), source, threshold, chosen_idx if chosen_idx is not None else old_idx),
        flush=True)
    for p, n in zip(prompts, lens):
        print("  [token %2d] %s" % (n, p), flush=True)
        if n > gen.MAX_PROMPT_TOKENS:
            print("  [warn] 超过 OWL-ViT 16-token 上下文，embedding 按 tokenizer 标准截断到前 %d token"
                  "（YAML/JSON 保留原文）" % gen.MAX_PROMPT_TOKENS, flush=True)

    try:
        model = gen.load_detection_model()
        emb = gen.compute_embeddings(model, proc, prompts, verbose=False)
    except Exception as e:
        print("[error] 计算文本 embedding 失败（yaml/bin/json 均未改动）：%s" % e, file=sys.stderr)
        sys.exit(1)

    extra = gen.existing_meta_overrides(json_path)
    max_area_frac = extra.pop("max_area_frac", gen.DEFAULT_MAX_AREA_FRAC[target])
    meta = gen.build_meta(emb, prompts, [threshold] * len(prompts), name + ".bin", source,
                          max_area_frac=max_area_frac, extra=extra, target=target)
    try:
        # 写前再确认 yaml 没被并发修改，避免 bin/json 已换而 yaml 还是旧的
        with open(args.config, "r", encoding="utf-8", newline="") as f:
            if f.read() != old_text:
                raise RuntimeError("rm_config.yaml 在计算期间被修改，本次未写任何文件，请重试")
        gen.write_embedding_atomic(args.out_dir, name, emb, meta, verbose=True)
        gen.write_text_atomic(args.config, new_yaml_text)
    except Exception as e:
        print("[error] 写文件失败：%s" % e, file=sys.stderr)
        sys.exit(1)
    print("[prompt] 已更新 %s：target=%s prompts=%d  threshold=%.3f  md5=%s" % (
        args.config, target, len(prompts), threshold, meta["embed_md5"]), flush=True)
    if chosen_idx is not None:
        print("[prompt] model.prompt=%d 挂载文本: \"%s\"" % (chosen_idx, prompts[chosen_idx]), flush=True)
    else:
        print("[prompt] model.prompt 保持 %r（当前目标 %s 的索引未改动）" % (old_idx, mode), flush=True)
    print("[prompt] 已写入 bin+json；改 yaml 后需重启主循环（重启 rm_pipeline / rm_infer 生效，不热加载）", flush=True)

    if do_sync:
        try:
            sync_owl_targets(args.owl_targets, prompts, threshold, target)
            print("[sync] updated %s (TARGET_PROMPTS[%r], THRESH_BY_MODE[%r]=%.3f)" % (
                args.owl_targets, target, target, threshold))
            if sync_final_prompts(args.final_prompts, prompts, threshold, target):
                print("[sync] updated %s (%s, thresholds.%s=%.3f)" % (
                    args.final_prompts, target, target, threshold))
            else:
                print("[sync] skip %s（不存在，只更新了 owl_targets.py）" % args.final_prompts)
        except Exception as e:
            print("[error] yaml 与模型文件已更新，但写回 owl_targets.py/final_prompts.json 失败：%s" % e,
                  file=sys.stderr)
            sys.exit(2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
