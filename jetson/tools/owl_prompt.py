#!/usr/bin/env python3
"""改 rm_config.yaml 的 OWL armor 提示词/阈值，并重新生成 embedding（改完 yaml 需重启主循环生效）。

用法（在 Jetson 的 ~/rm_vision/jetson 下）：
  python3 tools/owl_prompt.py "prompt 1" "prompt 2" ... [--threshold 0.085]
  python3 tools/owl_prompt.py --prompt "p1" --prompt "p2" [--threshold 0.085]
  python3 tools/owl_prompt.py --file prompts.txt [--threshold 0.085]   # 每行一条，# 注释
  python3 tools/owl_prompt.py --select 1                              # 只改 yaml model.prompt，不重生成 bin
  python3 tools/owl_prompt.py --threshold 0.09                        # 只改阈值/yaml+json thresholds，bin 不变
  python3 tools/owl_prompt.py --show                                  # 看 yaml 选择 + bin/json md5 与一致性
  python3 tools/owl_prompt.py --from-owl-targets                      # 旧流程：按 owl_targets.py 生成并写回 yaml
  ./set_prompt.sh ...                                                 # 等价包装

入口是 config/rm_config.yaml 的 model.prompt_mode/prompts/prompt/prompt_threshold（--config 可指定别的路径）。
改 prompts 文本或阈值会同步生成 models/owl_text_armor.{bin,json}（先原子替换 bin，再 json）并写回 YAML；
只改 model.prompt 数字不重生成模型文件。检测器只在启动 load() 时读取 YAML 与模型文件，运行中不热加载，
改完需重启 rm_pipeline / rm_infer（重新运行 rm_owl_detector_test 即可验证所选提示词）。
提示词每条含首尾特殊 token 不得超过 16（OWL-ViT 文本上下文 16 token）；阈值必须在 (0, 1) 之间。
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


def _line_nl(raw):
    return raw[len(raw.rstrip("\r\n")):]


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
        if not body.strip() or body.lstrip().startswith("#"):
            continue
        if not body[0].isspace():
            end = j
            break
    return model_idx, end


def _find_key_line(lines, start, end, key):
    pat = re.compile(r"^([ ]+)" + re.escape(key) + r"\s*:")
    for i in range(start + 1, end):
        body = lines[i].rstrip("\r\n")
        if not body.strip() or body.lstrip().startswith("#"):
            continue
        m = pat.match(body)
        if m:
            return i, len(m.group(1))
    return None, None


def _set_scalar_in_model(lines, key, value_str):
    model_idx, end = _find_model_bounds(lines)
    idx, _indent = _find_key_line(lines, model_idx, end, key)
    if idx is None:
        nl = "\r\n" if "\r\n" in lines[model_idx] else "\n"
        lines.insert(model_idx + 1, "  %s: %s%s" % (key, value_str, nl))
        return
    raw = lines[idx]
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
    lines[idx] = body[:colon + 1] + " " + value_str + trail_ws + comment_part + nl


def _set_prompts_in_model(lines, prompts):
    model_idx, end = _find_model_bounds(lines)
    idx, indent = _find_key_line(lines, model_idx, end, "prompts")
    nl = "\r\n" if "\r\n" in lines[model_idx] else "\n"
    item_lines = [" " * ((indent if indent is not None else 2) + 2) + "- " +
                  json.dumps(str(p), ensure_ascii=False) + nl for p in prompts]
    if idx is None:
        indent = 2
        item_lines = ["    - " + json.dumps(str(p), ensure_ascii=False) + nl for p in prompts]
        lines[model_idx + 1:model_idx + 1] = ["  prompts:" + nl] + item_lines
        return
    last_content = idx
    j = idx + 1
    while j < end:
        body = lines[j].rstrip("\r\n")
        if not body.strip() or body.lstrip().startswith("#"):
            j += 1
            continue
        ind = len(body) - len(body.lstrip(" "))
        if ind > indent:
            last_content = j
            j += 1
            continue
        break
    orig = lines[idx].rstrip("\r\n")
    ci = _comment_index(orig)
    comment = ("  " + orig[ci:]) if ci >= 0 else ""
    key_line = " " * indent + "prompts:" + comment + nl
    lines[idx:last_content + 1] = [key_line] + item_lines


def _format_number(v):
    s = ("%.10f" % float(v)).rstrip("0").rstrip(".")
    return s if s else "0"


def compute_yaml_update(config_path, prompts=None, threshold=None, prompt_index=None):
    """返回修改后的 YAML 文本并校验只改了 model 段指定键（不写盘）。"""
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
        new_text = "".join(_lines_after_prompts(new_text, [str(p) for p in prompts]))
        expected["model"]["prompts"] = [str(p) for p in prompts]
    if threshold is not None:
        new_text = "".join(_lines_after_scalar(new_text, "prompt_threshold", _format_number(threshold)))
        expected["model"]["prompt_threshold"] = float(threshold)
    if prompt_index is not None:
        new_text = "".join(_lines_after_scalar(new_text, "prompt", str(int(prompt_index))))
        expected["model"]["prompt"] = int(prompt_index)
    try:
        new_obj = yaml.safe_load(new_text)
    except Exception as e:
        raise ValueError("写回后的 YAML 校验失败：%s" % e)
    if new_obj != expected:
        raise ValueError("写回 rm_config.yaml 校验失败（只应修改 model 段指定键，源文件格式可能已变化）")
    if new_obj.get("model", {}).get("prompt_mode") != "armor":
        raise ValueError("model.prompt_mode 必须是 armor")
    return old_text, new_text


def _lines_after_scalar(text, key, value_str):
    lines = text.splitlines(keepends=True)
    _set_scalar_in_model(lines, key, value_str)
    return lines


def _lines_after_prompts(text, prompts):
    lines = text.splitlines(keepends=True)
    _set_prompts_in_model(lines, prompts)
    return lines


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


def sync_owl_targets(path, prompts, threshold):
    if not os.path.isfile(path):
        raise FileNotFoundError("找不到 owl_targets.py：%s" % path)
    with open(path, "rb") as f:
        data = f.read()
    text = data.decode("utf-8")
    tree = ast.parse(text)
    list_node = _find_dict_value_node(tree, "TARGET_PROMPTS", "armor")
    thr_node = _find_dict_value_node(tree, "THRESH_BY_MODE", "armor")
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
    if tp is None or th is None or list(tp.get("armor", [])) != list(prompts) or float(th.get("armor", -1)) != float(threshold):
        raise ValueError("写回 owl_targets.py 后校验失败（源码格式可能已变化）")
    gen.write_text_atomic(path, new_text)


def sync_final_prompts(path, prompts, threshold):
    if not os.path.isfile(path):
        return False
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    if not isinstance(obj, dict):
        raise ValueError("final_prompts.json 顶层不是对象：%s" % path)
    obj["armor"] = [str(x) for x in prompts]
    th = obj.get("thresholds")
    if not isinstance(th, dict):
        th = {}
        obj["thresholds"] = th
    th["armor"] = float(threshold)
    if isinstance(obj.get("TARGET_PROMPTS"), dict):
        obj["TARGET_PROMPTS"]["armor"] = [str(x) for x in prompts]
    if isinstance(obj.get("prompts"), dict) and "armor" in obj["prompts"]:
        obj["prompts"]["armor"] = [str(x) for x in prompts]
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


def cmd_show(config_path, out_dir, name):
    yaml = gen.load_yaml_module()
    print("[show] config     : %s" % config_path)
    if not os.path.isfile(config_path):
        print("[show] rm_config.yaml 不存在")
        return 1
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            obj = yaml.safe_load(f)
        m = obj.get("model") if isinstance(obj, dict) else None
        if not isinstance(m, dict):
            raise ValueError("缺少 model 段")
    except Exception as e:
        print("[show] 读取 yaml 失败：%s" % e)
        return 1
    mode = m.get("prompt_mode")
    prompts = m.get("prompts")
    if not isinstance(prompts, list):
        prompts = []
    idx = m.get("prompt")
    thr = m.get("prompt_threshold", gen.DEFAULT_THRESH_ARMOR)
    print("[show] prompt_mode: %s%s" % (mode, "" if mode == "armor" else "  (非法：必须是 armor)"))
    if isinstance(idx, int) and not isinstance(idx, bool) and 0 <= idx < len(prompts):
        active = prompts[idx]
        print("[show] prompt     : %d / %d" % (idx, len(prompts)))
        print("[show] 当前挂载   : \"%s\"" % active)
    else:
        active = None
        print("[show] prompt     : %r / %d  (无效或越界)" % (idx, len(prompts)))
        print("[show] 当前挂载   : <无效>")
    print("[show] threshold  : yaml model.prompt_threshold=%s（实际阈值取 max(它, model.conf_thres)）" % thr)
    print("[show] prompts (%d):" % len(prompts))
    for i, p in enumerate(prompts):
        print("  [%d]%s %s" % (i, "*" if i == idx else " ", p))

    json_path = os.path.join(out_dir, name + ".json")
    if not os.path.isfile(json_path):
        print("[show] json       : 缺失 %s" % json_path)
        return 0
    with open(json_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    meta_prompts = meta.get("prompts") if isinstance(meta.get("prompts"), list) else []
    meta_thr = meta.get("thresholds") if isinstance(meta.get("thresholds"), list) else []
    bin_path = _resolve_bin(meta, out_dir, name)
    print("[show] meta       : %s  (mode=%s format=%s created=%s)" % (
        json_path, meta.get("mode"), meta.get("format"), meta.get("created")))
    print("[show] source     : %s" % meta.get("source"))
    print("[show] nms_iou=%s max_area_frac=%s min_box_px=%s max_props=%s max_targets=%s subpixel=%s embed_dim=%s" % (
        meta.get("nms_iou"), meta.get("max_area_frac"), meta.get("min_box_px"),
        meta.get("max_props"), meta.get("max_targets"), meta.get("subpixel"), meta.get("embed_dim")))
    json_md5 = meta.get("embed_md5")
    if os.path.isfile(bin_path):
        st_bin = os.stat(bin_path)
        actual_md5 = gen.file_md5(bin_path)
        ok = bool(json_md5) and actual_md5 == str(json_md5).lower()
        print("[show] embed      : %s  (size=%d  mtime=%s)" % (
            bin_path, st_bin.st_size,
            datetime.datetime.fromtimestamp(st_bin.st_mtime).isoformat(timespec="seconds")))
        print("[show] md5        : bin=%s  json=%s  %s" % (
            actual_md5, json_md5, "MATCH" if ok else "MISMATCH!"))
    else:
        actual_md5 = None
        print("[show] embed      : 缺失 %s" % bin_path)
        print("[show] md5        : json=%s  (bin 缺失)" % json_md5)
    prompts_match = [str(x) for x in meta_prompts] == [str(x) for x in prompts]
    print("[show] yaml/json prompts : %s (yaml %d 条 / json %d 条)" % (
        "一致" if prompts_match else "不一致!", len(prompts), len(meta_prompts)))
    try:
        thr_f = float(thr)
        thr_match = len(meta_thr) == len(prompts) and all(abs(float(t) - thr_f) < 1e-9 for t in meta_thr)
    except (TypeError, ValueError):
        thr_match = False
    print("[show] yaml/json threshold: %s (yaml=%s / json=%s)" % (
        "一致" if thr_match else "不一致", thr, meta_thr))
    if not prompts_match:
        print("[show] 提示：yaml 与 json prompts 不一致，检测器会拒绝加载；请运行 owl_prompt.py（重写提示词）或 gen_owl_text_embed.py 重新生成")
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
        description="改 rm_config.yaml 的 OWL armor 提示词/阈值并生成 embedding；改完 yaml 需重启主循环生效")
    ap.add_argument("prompts", nargs="*", help="提示词（每个位置参数一条；替换全部 prompts）")
    ap.add_argument("--prompt", action="append", default=[], help="提示词（可重复）")
    ap.add_argument("--file", default=None, help="从文件读提示词：每行一条，# 后为注释")
    ap.add_argument("--threshold", type=float, default=None,
                    help="当前提示词阈值 (0,1)；默认沿用 yaml 的 prompt_threshold")
    ap.add_argument("--select", type=int, default=None, metavar="N",
                    help="只改/同时改 yaml model.prompt 为第 N 条（0 开始）；只选索引不重生成 bin")
    ap.add_argument("--config", default=gen.DEFAULT_CONFIG,
                    help="rm_config.yaml 路径（默认脚本相对 ../config/rm_config.yaml）")
    ap.add_argument("--out-dir", default=os.path.normpath(os.path.join(HERE, "..", "models")),
                    help="模型目录（默认脚本相对 ../models）")
    ap.add_argument("--name", default="owl_text_armor", help="文件名前缀（默认 owl_text_armor）")
    ap.add_argument("--owl-targets", default=os.path.expanduser("~/owlvit/owl_targets.py"))
    ap.add_argument("--final-prompts", default=os.path.expanduser("~/owlvit/final_prompts.json"))
    ap.add_argument("--sync-owl-targets", action="store_true",
                    help="旧流程：同时写回 owl_targets.py / final_prompts.json（默认不写，YAML 是唯一入口）")
    ap.add_argument("--no-sync-owl-targets", action="store_true", help="兼容旧参数（默认已不写回）")
    ap.add_argument("--from-owl-targets", action="store_true",
                    help="旧流程：从 owl_targets.py 的 TARGET_PROMPTS['armor']/THRESH_BY_MODE['armor'] 读入并写回 yaml")
    ap.add_argument("--show", action="store_true", help="只读显示 yaml 选择/提示词与 bin/json md5 及一致性")
    args = ap.parse_args()

    if args.show:
        sys.exit(cmd_show(args.config, args.out_dir, args.name))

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
        cur = gen.read_config_model(args.config)
    except ValueError as e:
        print("[error] " + str(e), file=sys.stderr)
        sys.exit(2)

    need_regen = has_prompt_args or args.from_owl_targets or args.threshold is not None
    try:
        if args.from_owl_targets:
            if not os.path.isfile(args.owl_targets):
                raise ValueError("找不到 owl_targets.py：%s" % args.owl_targets)
            tp = gen.read_literal_assign(args.owl_targets, "TARGET_PROMPTS")
            thm = gen.read_literal_assign(args.owl_targets, "THRESH_BY_MODE")
            if not isinstance(tp, dict) or "armor" not in tp:
                raise ValueError("读不到 TARGET_PROMPTS['armor']：%s" % args.owl_targets)
            prompts = [str(x).strip() for x in tp["armor"]]
            thr_raw = args.threshold if args.threshold is not None else (thm or {}).get("armor", gen.DEFAULT_THRESH_ARMOR)
            source = "TARGET_PROMPTS['armor'] in %s" % args.owl_targets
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
            thr_raw = args.threshold if args.threshold is not None else cur["prompt_threshold"]
            source = ("owl_prompt.py --file %s" % os.path.abspath(args.file)) if args.file else "owl_prompt.py CLI"
        else:
            prompts = list(cur["prompts"])
            thr_raw = args.threshold if args.threshold is not None else cur["prompt_threshold"]
            source = "owl_prompt.py --threshold" if args.threshold is not None else ""
        threshold = gen.validate_threshold(thr_raw)
    except ValueError as e:
        print("[error] " + str(e), file=sys.stderr)
        sys.exit(2)
    if len(prompts) > 64:
        print("[error] 提示词太多（%d 条），上限 64 条" % len(prompts), file=sys.stderr)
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
        if selected >= len(prompts):
            print("[error] --select %d 越界（yaml 共 %d 条，有效范围 0..%d）" % (
                selected, len(prompts), len(prompts) - 1), file=sys.stderr)
            sys.exit(2)
        try:
            old_text, new_text = compute_yaml_update(args.config, prompt_index=selected)
            old_idx = cur.get("prompt")
            write_yaml_if_unchanged(args.config, old_text, new_text)
        except Exception as e:
            print("[error] " + str(e), file=sys.stderr)
            sys.exit(2)
        print("[select] %s  model.prompt: %s -> %d" % (args.config, old_idx, selected))
        print("[select] 当前挂载: \"%s\"  (prompt_threshold=%s, 共 %d 条)" % (
            prompts[selected], gen.validate_threshold(cur["prompt_threshold"]), len(prompts)))
        print("[select] 已写入 YAML；改这里/重启 rm_pipeline 或 rm_infer 后生效（不热加载）")
        return 0

    # 确定新的 prompt 索引（换 prompts 时保留原索引，越界则回 0；--select 显式越界报错）
    old_idx = cur.get("prompt")
    if args.select is not None:
        if args.select >= len(prompts):
            print("[error] --select %d 越界（新的 prompts 共 %d 条，有效范围 0..%d）" % (
                args.select, len(prompts), len(prompts) - 1), file=sys.stderr)
            sys.exit(2)
        chosen_idx = args.select
    else:
        chosen_idx = old_idx if isinstance(old_idx, int) and 0 <= old_idx < len(prompts) else 0
        if isinstance(old_idx, int) and old_idx != chosen_idx:
            print("[warn] 原 model.prompt=%d 超出新 prompts 范围，已重置为 0" % old_idx)

    json_path = os.path.join(args.out_dir, args.name + ".json")
    bin_path = os.path.join(args.out_dir, args.name + ".bin")

    # ---------------- 只改阈值（提示词不变）：不重算 embedding，bin 保持不变 ----------------
    if not has_prompt_args and not args.from_owl_targets and args.threshold is not None:
        try:
            if not os.path.isfile(json_path):
                raise ValueError("已有 json 不存在，无法只改阈值：%s（请给定提示词重新生成）" % json_path)
            with open(json_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            if [str(x) for x in meta.get("prompts", [])] != [str(x) for x in prompts]:
                raise ValueError("json prompts 与 yaml 不一致，请先重写提示词或运行 gen_owl_text_embed.py 重新生成")
            if not os.path.isfile(bin_path):
                raise ValueError("已有 bin 不存在：%s" % bin_path)
            actual_md5 = gen.file_md5(bin_path)
            if str(meta.get("embed_md5", "")).lower() != actual_md5:
                raise ValueError("bin md5 与 json embed_md5 不一致，请先重新生成 bin/json")
            old_text, new_text = compute_yaml_update(
                args.config, threshold=threshold, prompt_index=(args.select if args.select is not None else None))
            write_yaml_if_unchanged(args.config, old_text, new_text)
            meta["thresholds"] = [threshold] * len(prompts)
            meta["prompt_threshold"] = threshold
            meta["source"] = source or "owl_prompt.py --threshold"
            meta["created"] = datetime.datetime.now().isoformat(timespec="seconds")
            gen.write_text_atomic(json_path, json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
        except Exception as e:
            print("[error] " + str(e), file=sys.stderr)
            sys.exit(2)
        print("[prompt] threshold 已更新: %.3f（prompts 未变，bin 保持不变 md5=%s）" % (threshold, actual_md5))
        if args.select is not None:
            print("[select] model.prompt=%d 当前挂载: \"%s\"" % (chosen_idx, prompts[chosen_idx]))
        print("[prompt] 已写入 %s 与 %s；重启主循环后生效（不热加载）" % (args.config, json_path))
        return 0

    # ---------------- 重写 prompts（按需同时改 threshold / select）并重新生成 bin+json ----------------
    # 先准备并校验新 YAML 文本（不写盘），失败不碰旧文件和模型
    try:
        old_text, new_yaml_text = compute_yaml_update(
            args.config, prompts=prompts, threshold=threshold, prompt_index=chosen_idx)
    except ValueError as e:
        print("[error] " + str(e), file=sys.stderr)
        sys.exit(2)
    if not os.access(args.config, os.W_OK):
        print("[error] rm_config.yaml 没有写权限：%s" % args.config, file=sys.stderr)
        sys.exit(2)

    try:
        proc = gen.load_processor()
        lens = gen.validate_prompt_tokens(proc, prompts)
    except ValueError as e:
        print("[error] " + str(e), file=sys.stderr)
        sys.exit(2)
    except Exception as e:
        print("[error] 加载 OWL 分词器/processor 失败：%s" % e, file=sys.stderr)
        sys.exit(1)
    print("[prompt] 共 %d 条，source=%s，threshold=%.3f，model.prompt=%d" % (
        len(prompts), source, threshold, chosen_idx), flush=True)
    for p, n in zip(prompts, lens):
        print("  [token %2d] %s" % (n, p), flush=True)

    try:
        model = gen.load_detection_model()
        emb = gen.compute_embeddings(model, proc, prompts, verbose=False)
    except Exception as e:
        print("[error] 计算文本 embedding 失败（yaml/bin/json 均未改动）：%s" % e, file=sys.stderr)
        sys.exit(1)

    extra = gen.existing_meta_overrides(json_path)
    max_area_frac = 0.62
    try:
        ma = gen.read_literal_assign(args.owl_targets, "MAX_AREA_FRAC") if os.path.isfile(args.owl_targets) else None
        if isinstance(ma, dict) and "armor" in ma:
            max_area_frac = float(ma["armor"])
    except Exception:
        pass
    meta = gen.build_meta(emb, prompts, [threshold] * len(prompts), args.name + ".bin", source,
                          max_area_frac=max_area_frac, extra=extra)
    try:
        # 写前再确认 yaml 没被并发修改，避免 bin/json 已换而 yaml 还是旧的
        with open(args.config, "r", encoding="utf-8", newline="") as f:
            if f.read() != old_text:
                raise RuntimeError("rm_config.yaml 在计算期间被修改，本次未写任何文件，请重试")
        gen.write_embedding_atomic(args.out_dir, args.name, emb, meta, verbose=True)
        gen.write_text_atomic(args.config, new_yaml_text)
    except Exception as e:
        print("[error] 写文件失败：%s" % e, file=sys.stderr)
        sys.exit(1)
    print("[prompt] 已更新 %s：prompts=%d  model.prompt=%d  threshold=%.3f  md5=%s" % (
        args.config, len(prompts), chosen_idx, threshold, meta["embed_md5"]), flush=True)
    print("[prompt] 当前挂载: \"%s\"" % prompts[chosen_idx], flush=True)
    print("[prompt] 已写入 bin+json；改 yaml 后需重启主循环（重启 rm_pipeline / rm_infer 生效，不热加载）", flush=True)

    if do_sync:
        try:
            sync_owl_targets(args.owl_targets, prompts, threshold)
            print("[sync] updated %s (TARGET_PROMPTS['armor'], THRESH_BY_MODE['armor']=%.3f)" % (
                args.owl_targets, threshold))
            if sync_final_prompts(args.final_prompts, prompts, threshold):
                print("[sync] updated %s (armor, thresholds.armor=%.3f)" % (args.final_prompts, threshold))
            else:
                print("[sync] skip %s（不存在，只更新了 owl_targets.py）" % args.final_prompts)
        except Exception as e:
            print("[error] yaml 与模型文件已更新，但写回 owl_targets.py/final_prompts.json 失败：%s" % e,
                  file=sys.stderr)
            sys.exit(2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
