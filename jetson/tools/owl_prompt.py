#!/usr/bin/env python3
"""一条命令更换主循环挂载的 OWL armor 提示词（生成 embedding + 写回源文件；主循环自动热加载）。

用法（在 Jetson 的 ~/rm_vision/jetson 下）：
  python3 tools/owl_prompt.py "prompt 1" "prompt 2" ... [--threshold 0.085]
  python3 tools/owl_prompt.py --prompt "p1" --prompt "p2" [--threshold 0.085]
  python3 tools/owl_prompt.py --file prompts.txt [--threshold 0.085]   # 每行一条，# 注释
  python3 tools/owl_prompt.py --show                                  # 看当前挂载配置
  python3 tools/owl_prompt.py --from-owl-targets                      # 按 owl_targets.py 重新生成
  ./set_prompt.sh ...                                                 # 等价包装

默认输出目录：脚本相对 ../models（即 ~/rm_vision/jetson/models）。
写入顺序：先原子替换 owl_text_armor.bin，再原子替换 owl_text_armor.json；正在运行的 rm_pipeline /
rm_infer 检测线程按 json/bin 的 mtime+size 检测变化、校验 md5 后热加载，不需要重启。
默认还会同步写回 ~/owlvit/owl_targets.py 的 TARGET_PROMPTS["armor"] / THRESH_BY_MODE["armor"]
以及 ~/owlvit/final_prompts.json（存在时）的 armor / thresholds.armor，避免 gen_owl_text_embed.py
下次运行又覆盖回旧词；用 --no-sync-owl-targets 关闭。

提示词每条含首尾特殊 token 不得超过 16（OWL-ViT 文本上下文 16 token）；阈值必须在 (0, 1) 之间。
embedding 计算复用 tools/gen_owl_text_embed.py 的函数，与 owl_rt.load_text_embeds 同一路径。
"""
import argparse
import ast
import datetime
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import gen_owl_text_embed as gen  # noqa: E402


def _node_span_bytes(data, node):
    """AST 节点在 UTF-8 字节串里的 [start, end)。Python 的 col_offset 是 UTF-8 字节偏移。"""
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
    """只替换 owl_targets.py 里 TARGET_PROMPTS['armor'] 与 THRESH_BY_MODE['armor'] 的源码片段，保留其余内容/注释。"""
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
    # 校验语法与值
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
        raise RuntimeError("要写回的 owl_targets.py 不存在：%s（可用 --owl-targets 指定，或加 --no-sync-owl-targets）" % owl_targets_path)
    try:
        ast.parse(open(owl_targets_path, "r", encoding="utf-8").read())
    except SyntaxError as e:
        raise RuntimeError("owl_targets.py 当前语法就不对，先修好再写回：%s" % e)
    if not os.access(owl_targets_path, os.W_OK):
        raise RuntimeError("owl_targets.py 没有写权限：%s（可用 --no-sync-owl-targets 只更新模型文件）" % owl_targets_path)
    d = os.path.dirname(os.path.abspath(owl_targets_path)) or "."
    if not os.access(d, os.W_OK):
        raise RuntimeError("owl_targets.py 所在目录不可写：%s" % d)
    if os.path.isfile(final_prompts_path):
        if not os.access(final_prompts_path, os.W_OK):
            raise RuntimeError("final_prompts.json 没有写权限：%s（可用 --no-sync-owl-targets）" % final_prompts_path)
        d2 = os.path.dirname(os.path.abspath(final_prompts_path)) or "."
        if not os.access(d2, os.W_OK):
            raise RuntimeError("final_prompts.json 所在目录不可写：%s" % d2)


def cmd_show(out_dir, name, owl_targets_path, final_prompts_path):
    json_path = os.path.join(out_dir, name + ".json")
    bin_path = os.path.join(out_dir, name + ".bin")
    if not os.path.isfile(json_path):
        print("[show] 没有挂载元数据：%s" % json_path)
        return 1
    meta = json.load(open(json_path, "r", encoding="utf-8"))
    embed_file = meta.get("embed_file", name + ".bin")
    if os.path.isabs(embed_file):
        cand_bin = embed_file
    else:
        cand_bin = os.path.join(out_dir, embed_file)
    if os.path.isfile(cand_bin):
        bin_path = cand_bin
    elif os.path.isfile(bin_path):
        pass
    st_json = os.stat(json_path)
    print("[show] meta       : %s  (size=%d  mtime=%s)" % (
        json_path, st_json.st_size, datetime.datetime.fromtimestamp(st_json.st_mtime).isoformat(timespec="seconds")))
    print("[show] mode       : %s  format=%s  created=%s" % (
        meta.get("mode"), meta.get("format"), meta.get("created")))
    print("[show] source     : %s" % meta.get("source"))
    prompts = meta.get("prompts") or []
    thresholds = meta.get("thresholds") or []
    print("[show] prompts (%d):" % len(prompts))
    for i, p in enumerate(prompts):
        th = thresholds[i] if i < len(thresholds) else "?"
        print("  [%d] @%s  %s" % (i, th, p))
    print("[show] nms_iou=%s max_area_frac=%s min_box_px=%s max_props=%s max_targets=%s subpixel=%s" % (
        meta.get("nms_iou"), meta.get("max_area_frac"), meta.get("min_box_px"),
        meta.get("max_props"), meta.get("max_targets"), meta.get("subpixel")))
    json_md5 = meta.get("embed_md5")
    if os.path.isfile(bin_path):
        st_bin = os.stat(bin_path)
        actual_md5 = gen.file_md5(bin_path)
        ok = (not json_md5) or (actual_md5 == str(json_md5).lower())
        print("[show] embed      : %s  (size=%d  mtime=%s)" % (
            bin_path, st_bin.st_size,
            datetime.datetime.fromtimestamp(st_bin.st_mtime).isoformat(timespec="seconds")))
        print("[show] md5        : bin=%s  json=%s  %s" % (
            actual_md5, json_md5, "MATCH" if ok else "MISMATCH!"))
    else:
        print("[show] embed      : 缺失 %s" % bin_path)
        print("[show] md5        : json=%s  (bin 缺失)" % json_md5)
    # 顺便对比源文件
    try:
        tp = gen.read_literal_assign(owl_targets_path, "TARGET_PROMPTS")
        th = gen.read_literal_assign(owl_targets_path, "THRESH_BY_MODE")
        if isinstance(tp, dict) and "armor" in tp:
            same_p = list(tp["armor"]) == list(prompts)
            same_t = (th or {}).get("armor") == (thresholds[0] if len(set(thresholds)) == 1 and thresholds else None)
            print("[show] owl_targets: armor %s  threshold %s  (%s)" % (
                "一致" if same_p else "不一致", "一致" if same_t else "不一致", owl_targets_path))
        else:
            print("[show] owl_targets: 读不到 TARGET_PROMPTS['armor'] (%s)" % owl_targets_path)
    except Exception as e:
        print("[show] owl_targets: 读取失败 %s" % e)
    if os.path.isfile(final_prompts_path):
        try:
            fp = gen.prompts_from_final(final_prompts_path)
            print("[show] final_prompts: armor %s (%s)" % (
                "一致" if fp == list(prompts) else "不一致", final_prompts_path))
        except Exception as e:
            print("[show] final_prompts: 读取失败 %s" % e)
    else:
        print("[show] final_prompts: 不存在 (%s)" % final_prompts_path)
    return 0


def main():
    ap = argparse.ArgumentParser(
        description="换主循环 OWL armor 提示词：生成 embedding 并原子更新 models/owl_text_armor.{bin,json}（运行中的检测器自动热加载）")
    ap.add_argument("prompts", nargs="*", help="提示词（每个位置参数一条）")
    ap.add_argument("--prompt", action="append", default=[], help="提示词（可重复）")
    ap.add_argument("--file", default=None, help="从文件读提示词：每行一条，# 后为注释")
    ap.add_argument("--threshold", type=float, default=None, help="所有提示词的置信度阈值（默认 0.085；--from-owl-targets 时取文件里的值）")
    ap.add_argument("--out-dir", default=os.path.normpath(os.path.join(HERE, "..", "models")),
                    help="模型目录（默认脚本相对 ../models）")
    ap.add_argument("--name", default="owl_text_armor", help="文件名前缀（默认 owl_text_armor）")
    ap.add_argument("--owl-targets", default=os.path.expanduser("~/owlvit/owl_targets.py"))
    ap.add_argument("--final-prompts", default=os.path.expanduser("~/owlvit/final_prompts.json"))
    ap.add_argument("--no-sync-owl-targets", action="store_true",
                    help="不写回 ~/owlvit/owl_targets.py 与 final_prompts.json")
    ap.add_argument("--from-owl-targets", action="store_true",
                    help="从当前 owl_targets.py 的 TARGET_PROMPTS['armor']/THRESH_BY_MODE['armor'] 生成")
    ap.add_argument("--show", action="store_true", help="只显示当前挂载的 prompts/thresholds/md5/mtime")
    args = ap.parse_args()

    if args.show:
        sys.exit(cmd_show(args.out_dir, args.name, args.owl_targets, args.final_prompts))

    if args.from_owl_targets:
        if args.prompts or args.prompt or args.file:
            print("[error] --from-owl-targets 不能同时给提示词/--file", file=sys.stderr)
            sys.exit(2)
        if not os.path.isfile(args.owl_targets):
            print("[error] 找不到 owl_targets.py：%s" % args.owl_targets, file=sys.stderr)
            sys.exit(2)
        tp = gen.read_literal_assign(args.owl_targets, "TARGET_PROMPTS")
        thm = gen.read_literal_assign(args.owl_targets, "THRESH_BY_MODE")
        if not isinstance(tp, dict) or "armor" not in tp:
            print("[error] 读不到 TARGET_PROMPTS['armor']：%s" % args.owl_targets, file=sys.stderr)
            sys.exit(2)
        prompts = [str(x).strip() for x in tp["armor"]]
        thr_raw = args.threshold if args.threshold is not None else (thm or {}).get("armor", gen.DEFAULT_THRESH_ARMOR)
        source = "TARGET_PROMPTS['armor'] in %s" % args.owl_targets
    else:
        prompts = [p.strip() for p in args.prompts] + [p.strip() for p in args.prompt]
        if args.file:
            try:
                with open(args.file, "r", encoding="utf-8") as f:
                    for raw in f:
                        s = raw.split("#", 1)[0].strip()
                        if s:
                            prompts.append(s)
            except OSError as e:
                print("[error] 读不到提示词文件 %s：%s" % (args.file, e), file=sys.stderr)
                sys.exit(2)
        if not prompts:
            print("[error] 没有提示词：请给位置参数、--prompt 或 --file；用 --show 查看当前挂载；--from-owl-targets 按源文件生成", file=sys.stderr)
            sys.exit(2)
        if any(not p for p in prompts):
            print("[error] 提示词不能为空字符串", file=sys.stderr)
            sys.exit(2)
        thr_raw = gen.DEFAULT_THRESH_ARMOR if args.threshold is None else args.threshold
        source = ("owl_prompt.py --file %s" % os.path.abspath(args.file)) if args.file else "owl_prompt.py CLI"
    try:
        threshold = gen.validate_threshold(thr_raw)
    except ValueError as e:
        print("[error] " + str(e), file=sys.stderr)
        sys.exit(2)
    if len(prompts) > 64:
        print("[error] 提示词太多（%d 条），上限 64 条" % len(prompts), file=sys.stderr)
        sys.exit(2)

    # 写回路径预检（权限/存在性），失败在重活之前报清楚
    do_sync = not args.no_sync_owl_targets
    if do_sync:
        try:
            preflight_sync(args.owl_targets, args.final_prompts)
        except Exception as e:
            print("[error] " + str(e), file=sys.stderr)
            sys.exit(2)

    # 先加载 processor 校验 token（轻量；超长直接报错）
    try:
        proc = gen.load_processor()
        lens = gen.validate_prompt_tokens(proc, prompts)
    except ValueError as e:
        print("[error] " + str(e), file=sys.stderr)
        sys.exit(2)
    except Exception as e:
        print("[error] 加载 OWL 分词器/processor 失败：%s" % e, file=sys.stderr)
        sys.exit(1)
    print("[prompt] 共 %d 条，source=%s，threshold=%.3f" % (len(prompts), source, threshold), flush=True)
    for p, n in zip(prompts, lens):
        print("  [token %2d] %s" % (n, p), flush=True)

    try:
        model = gen.load_detection_model()
        emb = gen.compute_embeddings(model, proc, prompts, verbose=False)
    except Exception as e:
        print("[error] 计算文本 embedding 失败（旧配置未被改动）：%s" % e, file=sys.stderr)
        sys.exit(1)

    max_area_frac = 0.62
    try:
        ma = gen.read_literal_assign(args.owl_targets, "MAX_AREA_FRAC") if os.path.isfile(args.owl_targets) else None
        if isinstance(ma, dict) and "armor" in ma:
            max_area_frac = float(ma["armor"])
    except Exception:
        pass
    meta = gen.build_meta(emb, prompts, [threshold] * len(prompts), args.name + ".bin", source,
                          max_area_frac=max_area_frac)
    try:
        bin_path, json_path = gen.write_embedding_atomic(args.out_dir, args.name, emb, meta, verbose=True)
    except Exception as e:
        print("[error] 写模型文件失败（旧配置可能保持完整）：%s" % e, file=sys.stderr)
        sys.exit(1)
    print("[prompt] 已挂载新配置：prompts=%d  threshold=%.3f  md5=%s" % (
        len(prompts), threshold, meta["embed_md5"]), flush=True)
    print("[prompt] 正在运行的主循环会在下一帧/下一轮询按 mtime+size 检测并自动热加载（无需重启/重编）", flush=True)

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
            print("[error] 模型文件已更新并会热加载，但写回 owl_targets.py/final_prompts.json 失败：%s" % e,
                  file=sys.stderr)
            sys.exit(2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
