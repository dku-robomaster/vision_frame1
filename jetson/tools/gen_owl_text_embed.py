#!/usr/bin/env python3
"""按 rm_config.yaml 的 model.prompts[target] / model.thresholds[target] 生成 OWL-ViT 文本 embedding。

在 Jetson 上运行（需要 torch + transformers + 已缓存的 google/owlvit-base-patch32 模型）：
  python3 tools/gen_owl_text_embed.py [--target armor|green_tape|dot_matrix|all]
                                      [--config config/rm_config.yaml] [--out-dir models]
输出（每个目标一份；行顺序 = YAML 对应组的 prompts 顺序）：
  owl_text_<target>.bin   [Q,512] float32 raw（行主序，小端；与 owl_rt.load_text_embeds 的 embeds 相同）
  owl_text_<target>.json  元数据：mode=target / prompts / thresholds / embed_file / embed_md5 / NMS 参数

三个检测目标（每个目标只对应固定条数，yaml 与生成的 json/bin 必须一致）：
  armor      —— owl_text_armor.{bin,json}       max_area_frac=0.62
  green_tape —— owl_text_green_tape.{bin,json}  max_area_frac=0.60（仅 --mode test 允许运行；
                检测走 green_tape_detector.hpp 的颜色几何路径，prompt/embedding/阈值保留作合法 OWL 配置）
  dot_matrix —— owl_text_dot_matrix.{bin,json}  max_area_frac=0.90
  条数：armor / green_tape 各 1 条（row 0）；dot_matrix 恰好 2 条（0=Blue 我方红时用，1=Red 我方蓝时用）。
  OWL-ViT 文本上下文 16 token（含首尾特殊 token）：当前三目标提示词均 ≤16 token
  （armor 1 条、green_tape 1 条、dot_matrix 2 条），按标准 embedding 直接计算，无截断。

prompts 与阈值读取规则：
  默认读 --config（脚本相对 ../config/rm_config.yaml）的 model.prompts[target] 与
  model.thresholds[target]；生成的 json prompts 与 yaml 对应组完全同步（bin 行顺序 = yaml 顺序）。
  默认 --target all = 三个目标都检查/同步：已有 json/bin 与 YAML 完全一致时跳过（不重写，
  armor 原文件 md5 保持不变）；只改了阈值时仅同步 json（bin 不重算）；提示词变化才重算 embedding。
  旧流程 --from-owl-targets 仍可从 ~/owlvit/owl_targets.py 的 TARGET_PROMPTS[target] /
  THRESH_BY_MODE[target] / MAX_AREA_FRAC[target] 生成（只用于临时/离线文件；不写 YAML；
  检测器要求 json.prompts 与 yaml model.prompts[target] 一致）。

本文件同时提供可复用函数给 tools/owl_prompt.py：
  load_processor / load_detection_model / validate_prompt_tokens / compute_embeddings /
  build_meta / write_embedding_atomic / read_config_model / read_config_all / file_md5

日常换词/换阈值/选索引优先用 tools/owl_prompt.py（或 jetson/set_prompt.sh）：
  --target armor|green_tape|dot_matrix 指定目标；改完 rm_config.yaml 后需重启主循环程序生效（不热加载）。
"""
import argparse
import ast
import datetime
import hashlib
import json
import math
import os
import stat
import sys

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

MODEL_NAME = "google/owlvit-base-patch32"
TARGETS = ("armor", "green_tape", "dot_matrix")
EXPECTED_PROMPT_COUNTS = {"armor": 1, "green_tape": 1, "dot_matrix": 2}
# 三目标默认阈值，与 rm_config.yaml 的 model.thresholds 一致；green_tape 仅配置校验，几何路径不使用阈值
DEFAULT_THRESH = {"armor": 0.060, "green_tape": 0.020, "dot_matrix": 0.050}
DEFAULT_THRESH_ARMOR = DEFAULT_THRESH["armor"]   # 兼容旧引用
DEFAULT_MAX_AREA_FRAC = {"armor": 0.62, "green_tape": 0.60, "dot_matrix": 0.90}
DEFAULT_MAX_AREA_BY_TARGET = DEFAULT_MAX_AREA_FRAC
MAX_PROMPT_TOKENS = 16
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG = os.path.normpath(os.path.join(HERE, "..", "config", "rm_config.yaml"))
PRESERVE_META_KEYS = ("nms_iou", "max_area_frac", "min_box_px", "max_props", "max_targets", "subpixel")
DEFAULT_META_PARAMS = {
    "nms_iou": 0.55,
    "min_box_px": 16,
    "max_props": 4,
    "max_targets": 6,
    "subpixel": False,
}


# --------------------------------------------------------------------- owl_targets / 元数据读写
def read_literal_assign(path, name):
    src = open(path, "r", encoding="utf-8").read()
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == name:
                    return ast.literal_eval(node.value)
    return None


def prompts_from_final(path, target="armor"):
    if not path or not os.path.isfile(path):
        return None
    obj = json.load(open(path, "r", encoding="utf-8"))
    if isinstance(obj, dict):
        for k in (target, "TARGET_PROMPTS"):
            v = obj.get(k)
            if isinstance(v, dict) and isinstance(v.get(target), list):
                return [str(x) for x in v[target]]
            if target == "armor" and isinstance(v, list) and all(isinstance(x, str) for x in v):
                return v
        p = obj.get("prompts")
        if isinstance(p, dict) and isinstance(p.get(target), list):
            return [str(x) for x in p[target]]
        if target == "armor" and isinstance(p, list):
            if all(isinstance(x, str) for x in p):
                return p
            out = [str(x.get("prompt")) for x in p
                   if isinstance(x, dict) and x.get("mode", "armor") == target and "prompt" in x]
            if out:
                return out
    return None


def file_md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_yaml_module():
    try:
        import yaml
    except ImportError as e:
        raise ValueError("需要 PyYAML（python3 -c 'import yaml' 检查）：%s" % e)
    return yaml


def _validate_prompt_list(raw, where, config_path):
    if not isinstance(raw, list) or not raw:
        raise ValueError("%s 缺失、不是列表或为空：%s" % (where, config_path))
    out = []
    for i, p in enumerate(raw):
        if not isinstance(p, str):
            raise ValueError("%s[%d] 不是字符串：%r" % (where, i, p))
        if not p.strip():
            raise ValueError("%s[%d] 是空字符串：%s" % (where, i, config_path))
        out.append(p)
    return out


def read_config_all(config_path):
    """读 rm_config.yaml 的 model 段：prompt_mode / prompt / 三目标 prompts 与 thresholds。"""
    if not config_path or not os.path.isfile(config_path):
        raise ValueError("读不到 rm_config.yaml：%s" % config_path)
    yaml = load_yaml_module()
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            obj = yaml.safe_load(f)
    except Exception as e:
        raise ValueError("解析 %s 失败：%s" % (config_path, e))
    if not isinstance(obj, dict) or not isinstance(obj.get("model"), dict):
        raise ValueError("%s 缺少 model 段" % config_path)
    m = obj["model"]
    mode = m.get("prompt_mode")
    if mode not in TARGETS:
        raise ValueError("model.prompt_mode=%r 非法（只支持 %s）：%s" % (
            mode, " / ".join(TARGETS), config_path))
    raw_idx = m.get("prompt")
    if isinstance(raw_idx, bool) or not isinstance(raw_idx, int):
        raw_idx = None

    raw_prompts = m.get("prompts")
    groups = {}
    if isinstance(raw_prompts, dict):
        for t in TARGETS:
            if t in raw_prompts:
                groups[t] = _validate_prompt_list(raw_prompts[t], "model.prompts.%s" % t, config_path)
    elif isinstance(raw_prompts, list):
        # 兼容旧格式（单列表 = armor）
        groups["armor"] = _validate_prompt_list(raw_prompts, "model.prompts", config_path)
    else:
        raise ValueError("model.prompts 缺失或格式非法（应为按目标分组的 dict）：%s" % config_path)

    thresholds = {}
    raw_thr = m.get("thresholds")
    if isinstance(raw_thr, dict):
        for t in TARGETS:
            if t in raw_thr:
                thresholds[t] = validate_threshold(raw_thr[t])
    elif "prompt_threshold" in m:
        # 兼容旧格式（标量 prompt_threshold = armor）
        thresholds["armor"] = validate_threshold(m["prompt_threshold"])
    elif "armor" in groups:
        thresholds["armor"] = DEFAULT_THRESH["armor"]

    for t in groups:
        want = EXPECTED_PROMPT_COUNTS[t]
        if len(groups[t]) != want:
            extra = ("（0=Blue LED，1=Red LED）" if t == "dot_matrix" else "")
            raise ValueError("model.prompts.%s 有 %d 条，但必须恰好 %d 条%s：%s" % (
                t, len(groups[t]), want, extra, config_path))
        if t not in thresholds:
            raise ValueError("model.thresholds.%s 缺失（每个目标一条阈值，必须在 (0,1) 内）：%s" % (
                t, config_path))

    try:
        conf_thres = float(m.get("conf_thres", 0.04))
    except (TypeError, ValueError):
        conf_thres = 0.04
    return {
        "prompt_mode": mode,
        "prompt": raw_idx,
        "prompts": groups,
        "thresholds": thresholds,
        "conf_thres": conf_thres,
    }


def read_config_model(config_path, target=None):
    """读指定目标（默认 prompt_mode）的提示词/阈值；返回兼容旧字段名的 dict。"""
    allc = read_config_all(config_path)
    t = target or allc["prompt_mode"]
    if t not in TARGETS:
        raise ValueError("target=%r 非法（只支持 %s）：%s" % (t, " / ".join(TARGETS), config_path))
    if t not in allc["prompts"]:
        raise ValueError("model.prompts.%s 缺失（需要有 armor / green_tape / dot_matrix 三组）：%s" % (
            t, config_path))
    if t not in allc["thresholds"]:
        raise ValueError("model.thresholds.%s 缺失：%s" % (t, config_path))
    return {
        "target": t,
        "prompt_mode": allc["prompt_mode"],
        "prompt": allc["prompt"],
        "prompts": allc["prompts"][t],
        "prompt_threshold": allc["thresholds"][t],
        "thresholds": allc["thresholds"],
        "all_prompts": allc["prompts"],
        "conf_thres": allc["conf_thres"],
    }


def existing_meta_overrides(json_path):
    """保留已有 json 的检测后处理参数（nms/面积/框数等），避免重新生成时悄悄改掉行为。"""
    if not os.path.isfile(json_path):
        return {}
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
    except Exception:
        return {}
    if not isinstance(meta, dict):
        return {}
    return {k: meta[k] for k in PRESERVE_META_KEYS if k in meta}


# --------------------------------------------------------------------- tokenizer / embedding（复用入口）
def load_processor():
    from transformers import OwlViTProcessor
    return OwlViTProcessor.from_pretrained(MODEL_NAME)


def load_detection_model():
    import torch  # noqa: F401  (确保 torch 可用并已在 transformers 前加载)
    from transformers import OwlViTForObjectDetection
    return OwlViTForObjectDetection.from_pretrained(MODEL_NAME).eval()


def token_lengths(proc, prompts):
    """返回每条 prompt 含 BOS/EOS 的 token 数（不截断）。"""
    tok = proc.tokenizer(list(prompts), padding=False, truncation=False)
    return [len(ids) for ids in tok["input_ids"]]


def validate_prompt_tokens(proc, prompts, max_tokens=MAX_PROMPT_TOKENS, allow_truncation=False):
    lens = token_lengths(proc, prompts)
    bad = [(p, n) for p, n in zip(prompts, lens) if n > max_tokens]
    if bad and not allow_truncation:
        detail = "；".join("「%s」 %d token > %d" % (p, n, max_tokens) for p, n in bad)
        raise ValueError("提示词超长：%s（OWL-ViT 文本上下文上限 %d token，含首尾特殊 token）" % (
            detail, max_tokens))
    return lens


def compute_embeddings(model, proc, prompts, verbose=True):
    """按 owl_rt.load_text_embeds 的同一路径算 [Q,512] float32：text_model → text_projection(out[1])。

    超过 OWL-ViT 16-token 上下文的提示词按官方 tokenizer 默认行为截断到前 16 token
    （padding=max_length / truncation=True）；YAML 与 json 中保存的 prompts 仍是逐字原文。
    """
    import numpy as np
    import torch
    lens = validate_prompt_tokens(proc, prompts, allow_truncation=True)
    if verbose:
        for p, n in zip(prompts, lens):
            print("[token] %2d  %s" % (n, p), flush=True)
            if n > MAX_PROMPT_TOKENS:
                print("[warn] token %d > OWL-ViT 上下文 %d，按 tokenizer 标准截断到前 %d token "
                      "（YAML/JSON 保留原文）" % (n, MAX_PROMPT_TOKENS, MAX_PROMPT_TOKENS), flush=True)
    # 官方 OwlViTProcessor 默认：padding=max_length、truncation=True、max_length=16
    inp = proc(text=list(prompts), return_tensors="pt", padding="max_length",
               truncation=True, max_length=MAX_PROMPT_TOKENS)
    with torch.no_grad(), torch.inference_mode():
        out = model.owlvit.text_model(inp["input_ids"], inp["attention_mask"])
        emb = model.owlvit.text_projection(out[1]).cpu().numpy().astype(np.float32)
    if emb.ndim != 2 or emb.shape[0] != len(prompts) or emb.shape[1] != 512:
        raise ValueError("embedding 形状异常：%s（期望 [%d,512]）" % (emb.shape, len(prompts)))
    return np.ascontiguousarray(emb)


def validate_threshold(thr):
    try:
        v = float(thr)
    except (TypeError, ValueError):
        raise ValueError("阈值不是合法数字：%r" % (thr,))
    if not math.isfinite(v) or v <= 0.0 or v >= 1.0:
        raise ValueError("阈值必须在 (0, 1) 之间：%r" % (thr,))
    return v


def build_meta(emb, prompts, thresholds, embed_basename, source, max_area_frac=None, extra=None,
               target="armor"):
    if target not in TARGETS:
        raise ValueError("target=%r 非法（只支持 %s）" % (target, " / ".join(TARGETS)))
    if len(prompts) != len(thresholds):
        raise ValueError("prompts 与 thresholds 数量不一致")
    if max_area_frac is None:
        max_area_frac = DEFAULT_MAX_AREA_FRAC[target]
    raw = emb.tobytes(order="C")
    meta = {
        "format": "rm_owl_text_embeds_v1",
        "mode": target,
        "model": MODEL_NAME,
        "prompts": list(prompts),
        "thresholds": [float(t) for t in thresholds],
        "embed_file": embed_basename,
        "embed_dtype": "float32",
        "embed_layout": "row-major [Q,512]",
        "embed_dim": int(emb.shape[1]),
        "num_prompts": int(emb.shape[0]),
        "embed_md5": hashlib.md5(raw).hexdigest(),
        "nms_iou": 0.55,
        "max_area_frac": float(max_area_frac),
        "min_box_px": 16,
        "max_props": 4,
        "max_targets": 6,
        "subpixel": False,
        "source": source,
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    if extra:
        meta.update(extra)
    return meta


def write_text_atomic(path, text):
    """同目录临时文件 + fsync + os.replace，保留原文件权限。"""
    d = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(d, exist_ok=True)
    tmp = os.path.join(d, ".%s.tmp.%d" % (os.path.basename(path), os.getpid()))
    mode = None
    try:
        mode = stat.S_IMODE(os.stat(path).st_mode)
    except OSError:
        pass
    try:
        with open(tmp, "w", encoding="utf-8", newline="") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        if mode is not None:
            try:
                os.chmod(tmp, mode)
            except OSError:
                pass
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass


def write_embedding_atomic(out_dir, name, emb, meta, verbose=True):
    """先原子替换 .bin，再原子替换 .json（检测线程靠 md5 校验避免 Q 相同短窗口读串）。"""
    os.makedirs(out_dir, exist_ok=True)
    bin_path = os.path.join(out_dir, name + ".bin")
    json_path = os.path.join(out_dir, name + ".json")
    raw = emb.tobytes(order="C")
    # 1) 先写 bin 临时文件并替换
    bin_tmp = os.path.join(out_dir, ".%s.bin.tmp.%d" % (name, os.getpid()))
    try:
        with open(bin_tmp, "wb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.chmod(bin_tmp, stat.S_IMODE(os.stat(bin_path).st_mode))
        except OSError:
            pass
        os.replace(bin_tmp, bin_path)
    finally:
        if os.path.exists(bin_tmp):
            try:
                os.unlink(bin_tmp)
            except OSError:
                pass
    # 2) 再原子替换 json（reader 看到新 json 时 bin 一定已是新的）
    write_text_atomic(json_path, json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
    if verbose:
        print("[text] saved %s shape=%s md5=%s" % (bin_path, tuple(emb.shape), meta["embed_md5"]),
              flush=True)
        print("[text] saved %s" % json_path, flush=True)
    return bin_path, json_path


# --------------------------------------------------------------------- 已有文件复用判断
def reusable_embedding(out_dir, name, target, prompts):
    """已有 json/bin 的 prompts/mode/md5 与目标一致时返回 json dict（可复用 embedding 行）。"""
    bin_path = os.path.join(out_dir, name + ".bin")
    json_path = os.path.join(out_dir, name + ".json")
    if not (os.path.isfile(bin_path) and os.path.isfile(json_path)):
        return None
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
    except Exception:
        return None
    if not isinstance(meta, dict):
        return None
    if meta.get("mode") != target or meta.get("embed_file") != (name + ".bin"):
        return None
    if [str(x) for x in meta.get("prompts", [])] != [str(x) for x in prompts]:
        return None
    md5 = str(meta.get("embed_md5", "")).lower()
    if len(md5) != 32 or file_md5(bin_path) != md5:
        return None
    if os.path.getsize(bin_path) != len(prompts) * 512 * 4:
        return None
    return meta


def meta_matches(out_dir, name, target, prompts, threshold, source=None):
    """已有 json 是否与 YAML 完全一致（prompts/mode/阈值/元数据参数），一致则无需重写。"""
    meta = reusable_embedding(out_dir, name, target, prompts)
    if meta is None:
        return None
    try:
        thrs = meta.get("thresholds", [])
        if len(thrs) != len(prompts) or any(abs(float(t) - float(threshold)) > 1e-9 for t in thrs):
            return None
        if meta.get("format") != "rm_owl_text_embeds_v1" or meta.get("model") != MODEL_NAME:
            return None
        if meta.get("embed_dim") != 512 or meta.get("num_prompts") != len(prompts):
            return None
        if meta.get("embed_dtype") != "float32" or meta.get("embed_layout") != "row-major [Q,512]":
            return None
        for k, v in DEFAULT_META_PARAMS.items():
            if k not in meta or meta[k] != v:
                return None
        if "max_area_frac" not in meta or abs(float(meta["max_area_frac"]) - DEFAULT_MAX_AREA_FRAC[target]) > 1e-9:
            return None
    except (TypeError, ValueError):
        return None
    return meta


def sync_json_only(json_path, meta_old, target, prompts, threshold, source, default_max_area):
    """复用已有 bin，只把 json 的阈值/元数据同步到 YAML（bin 不变）。"""
    overrides = existing_meta_overrides(json_path)
    meta = {
        "format": "rm_owl_text_embeds_v1",
        "mode": target,
        "model": MODEL_NAME,
        "prompts": [str(x) for x in prompts],
        "thresholds": [float(threshold)] * len(prompts),
        "embed_file": meta_old.get("embed_file"),
        "embed_dtype": "float32",
        "embed_layout": "row-major [Q,512]",
        "embed_dim": 512,
        "num_prompts": len(prompts),
        "embed_md5": str(meta_old.get("embed_md5", "")).lower(),
        "nms_iou": 0.55,
        "max_area_frac": float(default_max_area),
        "min_box_px": 16,
        "max_props": 4,
        "max_targets": 6,
        "subpixel": False,
        "source": source or meta_old.get("source"),
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    for k in PRESERVE_META_KEYS:
        if k in overrides:
            meta[k] = overrides[k]
    write_text_atomic(json_path, json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
    return meta


# --------------------------------------------------------------------- CLI
def main():
    here = os.path.dirname(os.path.abspath(__file__))
    default_out = os.path.normpath(os.path.join(here, "..", "models"))
    ap = argparse.ArgumentParser(
        description="按 rm_config.yaml 的 model.prompts[target]/thresholds[target] 生成 OWL 文本 embedding"
                    "（默认 --target all：依次检查 armor / green_tape / dot_matrix；改 yaml 后重启生效）")
    ap.add_argument("--config", default=DEFAULT_CONFIG,
                    help="rm_config.yaml 路径（默认脚本相对 ../config/rm_config.yaml）")
    ap.add_argument("--target", choices=list(TARGETS) + ["all"], default=None,
                    help="目标：armor / green_tape / dot_matrix / all（默认 all；--from-owl-targets 时默认 armor）")
    ap.add_argument("--from-owl-targets", action="store_true",
                    help="旧流程：从 --owl-targets 的 TARGET_PROMPTS[target] 生成（不写 yaml；默认读 yaml）")
    ap.add_argument("--owl-targets", default=os.path.expanduser("~/owlvit/owl_targets.py"))
    ap.add_argument("--final-prompts", default=os.path.expanduser("~/owlvit/final_prompts.json"))
    ap.add_argument("--out-dir", default=default_out)
    ap.add_argument("--name", default=None,
                    help="文件名前缀（默认 owl_text_<target>；多目标时不可指定）")
    ap.add_argument("--force", action="store_true",
                    help="已有 json/bin 与 YAML 一致时也强制重新计算 embedding")
    args = ap.parse_args()

    # ---- 决定目标列表 ----
    if args.from_owl_targets:
        if args.target == "all":
            targets = list(TARGETS)
        else:
            targets = [args.target or "armor"]
    else:
        if args.target == "all":
            targets = list(TARGETS)
        elif args.target is None:
            # 旧用法（可能带 --name）：没指定目标且带 --name 时按旧默认只做 armor，否则三目标全同步
            targets = ["armor"] if args.name else list(TARGETS)
        else:
            targets = [args.target]
    if args.name and len(targets) != 1:
        raise SystemExit("[error] --name 只能和单个 --target 一起用（默认文件名前缀 owl_text_<target>）")

    config_all = None
    src_note_cfg = ""
    if not args.from_owl_targets:
        try:
            config_all = read_config_all(args.config)
        except ValueError as e:
            raise SystemExit("[error] " + str(e))
        src_note_cfg = "model.prompts in %s" % os.path.abspath(args.config)
        print("[text] config=%s prompt_mode=%s prompt_index=%s thresholds=%s" % (
            args.config, config_all["prompt_mode"], config_all["prompt"], config_all["thresholds"]),
            flush=True)

    proc = None
    model = None
    for target in targets:
        name = args.name or ("owl_text_" + target)
        default_max_area = DEFAULT_MAX_AREA_FRAC[target]
        src_note = src_note_cfg
        if args.from_owl_targets:
            if not os.path.isfile(args.owl_targets):
                raise SystemExit("[error] 找不到 owl_targets.py：%s" % args.owl_targets)
            tp = read_literal_assign(args.owl_targets, "TARGET_PROMPTS")
            th = read_literal_assign(args.owl_targets, "THRESH_BY_MODE")
            ma = read_literal_assign(args.owl_targets, "MAX_AREA_FRAC")
            if not isinstance(tp, dict) or target not in tp:
                raise SystemExit("[error] 读不到 TARGET_PROMPTS[%r]：%s" % (target, args.owl_targets))
            try:
                prompts = [str(x) for x in tp[target]]
                if not prompts or any(not p.strip() for p in prompts):
                    raise ValueError("prompts 为空或含空字符串")
                threshold = validate_threshold(
                    (th or {}).get(target, DEFAULT_THRESH[target]))
            except ValueError as e:
                raise SystemExit("[error] " + str(e))
            if isinstance(ma, dict) and target in ma:
                default_max_area = float(ma[target])
            src_note = "TARGET_PROMPTS[%r] in %s" % (target, args.owl_targets)
            final_prompts = prompts_from_final(args.final_prompts, target)
            if final_prompts is not None and final_prompts != prompts:
                print("[warn] %s 的 %s prompts 与 %s 不一致；以 owl_targets.py 为准" % (
                    args.final_prompts, target, args.owl_targets), flush=True)
            print("[warn] --from-owl-targets 是旧流程：不会写回 %s；若 json.prompts 与 yaml 不一致，"
                  "检测器会拒绝加载" % args.config, flush=True)
        else:
            if target not in config_all["prompts"]:
                raise SystemExit("[error] model.prompts.%s 缺失（需要 armor / green_tape / dot_matrix 三组）：%s" % (
                    target, args.config))
            if target not in config_all["thresholds"]:
                raise SystemExit("[error] model.thresholds.%s 缺失：%s" % (target, args.config))
            prompts = config_all["prompts"][target]
            threshold = config_all["thresholds"][target]

        print("[text] target=%s prompts=%d threshold=%s" % (target, len(prompts), threshold), flush=True)
        print("[text] prompts =", prompts, flush=True)

        json_path = os.path.join(args.out_dir, name + ".json")
        bin_path = os.path.join(args.out_dir, name + ".bin")

        # ---- 已有 bin/json 与 YAML 一致时跳过 / 仅同步 json，不重算 embedding ----
        if not args.force:
            same = meta_matches(args.out_dir, name, target, prompts, threshold)
            if same is not None:
                print("[text] %s 已与 YAML 一致（bin md5=%s），跳过不重写（保持原文件 md5）" % (
                    name, same["embed_md5"]), flush=True)
                continue
            reused = reusable_embedding(args.out_dir, name, target, prompts)
            if reused is not None:
                meta = sync_json_only(json_path, reused, target, prompts, threshold,
                                      src_note, default_max_area)
                print("[text] %s prompts/bin 未变，仅同步 json 阈值/元数据（bin 保持不变 md5=%s）" % (
                    name, meta["embed_md5"]), flush=True)
                print(json.dumps(meta, ensure_ascii=False, indent=2), flush=True)
                continue

        try:
            if proc is None:
                proc = load_processor()
                model = load_detection_model()
            validate_prompt_tokens(proc, prompts, allow_truncation=True)
            emb = compute_embeddings(model, proc, prompts, verbose=True)
        except ValueError as e:
            raise SystemExit("[error] " + str(e))
        overrides = existing_meta_overrides(json_path)
        max_area_frac = overrides.pop("max_area_frac", default_max_area)
        meta = build_meta(emb, prompts, [threshold] * len(prompts), name + ".bin", src_note,
                          max_area_frac=max_area_frac, extra=overrides, target=target)
        write_embedding_atomic(args.out_dir, name, emb, meta, verbose=True)
        print(json.dumps(meta, ensure_ascii=False, indent=2), flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
