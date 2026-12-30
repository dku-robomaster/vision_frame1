#!/usr/bin/env python3
"""按 rm_config.yaml 的 model.prompts 生成 OWL-ViT armor 文本 embedding（C++ 检测器用）。

在 Jetson 上运行（需要 torch + transformers + 已缓存的 google/owlvit-base-patch32 模型）：
  python3 tools/gen_owl_text_embed.py [--config config/rm_config.yaml] [--out-dir models]
输出：
  owl_text_armor.bin   [Q,512] float32 raw（行主序，小端；与 owl_rt.load_text_embeds 的 embeds 相同）
  owl_text_armor.json  元数据：prompts / 阈值 / 尺寸 / NMS 参数 / 模式（armor）

本文件同时提供可复用函数给 tools/owl_prompt.py：
  load_processor / load_detection_model / validate_prompt_tokens / compute_embeddings /
  build_meta / write_embedding_atomic / read_config_model

prompts 与阈值读取规则：
  默认读 --config（脚本相对 ../config/rm_config.yaml）的 model.prompts 全部条目与
  model.prompt_threshold；生成的 json prompts 与 yaml 完全同步（bin 行顺序 = yaml 顺序）。
  旧流程 --from-owl-targets 仍可从 ~/owlvit/owl_targets.py 的 TARGET_PROMPTS["armor"] 生成
  （只用于临时/离线文件；检测器要求 json.prompts 与 yaml model.prompts 一致）。

日常换词/换阈值/选索引优先用 tools/owl_prompt.py（或 jetson/set_prompt.sh）：改 yaml 并重新
生成 bin/json；改完 rm_config.yaml 后需重启主循环程序才生效（不再热加载）。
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
DEFAULT_THRESH_ARMOR = 0.085
MAX_PROMPT_TOKENS = 16
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG = os.path.normpath(os.path.join(HERE, "..", "config", "rm_config.yaml"))
PRESERVE_META_KEYS = ("nms_iou", "max_area_frac", "min_box_px", "max_props", "max_targets", "subpixel")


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


def prompts_from_final(path):
    if not path or not os.path.isfile(path):
        return None
    obj = json.load(open(path, "r", encoding="utf-8"))
    if isinstance(obj, dict):
        for k in ("armor", "TARGET_PROMPTS"):
            v = obj.get(k)
            if isinstance(v, dict) and isinstance(v.get("armor"), list):
                return [str(x) for x in v["armor"]]
            if isinstance(v, list) and all(isinstance(x, str) for x in v):
                return v
        p = obj.get("prompts")
        if isinstance(p, dict) and isinstance(p.get("armor"), list):
            return [str(x) for x in p["armor"]]
        if isinstance(p, list):
            if all(isinstance(x, str) for x in p):
                return p
            out = [str(x.get("prompt")) for x in p
                   if isinstance(x, dict) and x.get("mode", "armor") == "armor" and "prompt" in x]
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


def read_config_model(config_path):
    """读 rm_config.yaml 的 model 段并校验 prompt_mode/prompts/prompt_threshold。"""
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
    if mode != "armor":
        raise ValueError("model.prompt_mode=%r 非法（主循环只支持 armor）：%s" % (mode, config_path))
    prompts = m.get("prompts")
    if not isinstance(prompts, list) or not prompts:
        raise ValueError("model.prompts 缺失、不是列表或为空：%s" % config_path)
    out = []
    for i, p in enumerate(prompts):
        if not isinstance(p, str):
            raise ValueError("model.prompts[%d] 不是字符串：%r" % (i, p))
        if not p.strip():
            raise ValueError("model.prompts[%d] 是空字符串：%s" % (i, config_path))
        out.append(p)
    threshold = validate_threshold(m.get("prompt_threshold", DEFAULT_THRESH_ARMOR))
    raw_idx = m.get("prompt")
    if isinstance(raw_idx, bool) or not isinstance(raw_idx, int):
        raw_idx = None
    return {"prompt_mode": mode, "prompts": out, "prompt": raw_idx, "prompt_threshold": threshold}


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


def validate_prompt_tokens(proc, prompts, max_tokens=MAX_PROMPT_TOKENS):
    lens = token_lengths(proc, prompts)
    bad = [(p, n) for p, n in zip(prompts, lens) if n > max_tokens]
    if bad:
        detail = "；".join("「%s」 %d token > %d" % (p, n, max_tokens) for p, n in bad)
        raise ValueError("提示词超长：%s（OWL-ViT 文本上下文上限 %d token，含首尾特殊 token）" % (
            detail, max_tokens))
    return lens


def compute_embeddings(model, proc, prompts, verbose=True):
    """按 owl_rt.load_text_embeds 的同一路径算 [Q,512] float32：text_model → text_projection(out[1])。"""
    import numpy as np
    import torch
    lens = validate_prompt_tokens(proc, prompts)
    if verbose:
        for p, n in zip(prompts, lens):
            print("[token] %2d  %s" % (n, p), flush=True)
    # 显式与 ~/owlvit/owl_rt.py 一致：padding 到 16 token、不截断（超长已在上面报错）
    inp = proc(text=list(prompts), return_tensors="pt", padding="max_length",
               truncation=False, max_length=MAX_PROMPT_TOKENS)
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


def build_meta(emb, prompts, thresholds, embed_basename, source, max_area_frac=0.62, extra=None):
    if len(prompts) != len(thresholds):
        raise ValueError("prompts 与 thresholds 数量不一致")
    raw = emb.tobytes(order="C")
    meta = {
        "format": "rm_owl_text_embeds_v1",
        "mode": "armor",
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


# --------------------------------------------------------------------- CLI
def main():
    here = os.path.dirname(os.path.abspath(__file__))
    default_out = os.path.normpath(os.path.join(here, "..", "models"))
    ap = argparse.ArgumentParser(description="按 rm_config.yaml 的 model.prompts 生成 OWL 文本 embedding（改 yaml 后重启生效）")
    ap.add_argument("--config", default=DEFAULT_CONFIG,
                    help="rm_config.yaml 路径（默认脚本相对 ../config/rm_config.yaml）")
    ap.add_argument("--from-owl-targets", action="store_true",
                    help="旧流程：改从 --owl-targets 的 TARGET_PROMPTS['armor'] 生成（不写 yaml；默认读 yaml）")
    ap.add_argument("--owl-targets", default=os.path.expanduser("~/owlvit/owl_targets.py"))
    ap.add_argument("--final-prompts", default=os.path.expanduser("~/owlvit/final_prompts.json"))
    ap.add_argument("--out-dir", default=default_out)
    ap.add_argument("--name", default="owl_text_armor")
    args = ap.parse_args()

    max_area_frac = 0.62
    if args.from_owl_targets:
        tp = read_literal_assign(args.owl_targets, "TARGET_PROMPTS") if os.path.isfile(args.owl_targets) else None
        th = read_literal_assign(args.owl_targets, "THRESH_BY_MODE") if os.path.isfile(args.owl_targets) else None
        if not tp or "armor" not in tp:
            raise SystemExit("读不到 TARGET_PROMPTS['armor']：" + args.owl_targets)
        armor_prompts = [str(x) for x in tp["armor"]]
        armor_thr = validate_threshold((th or {}).get("armor", DEFAULT_THRESH_ARMOR))
        final_prompts = prompts_from_final(args.final_prompts)
        src_note = "TARGET_PROMPTS['armor'] in %s" % args.owl_targets
        if final_prompts is not None and final_prompts != armor_prompts:
            print("[warn] %s 的 armor prompts 与 %s 不一致；以 owl_targets.py 为准" % (
                args.final_prompts, args.owl_targets), flush=True)
        print("[warn] --from-owl-targets 是旧流程：不会写回 %s；若 json.prompts 与 yaml 不一致，检测器会拒绝加载" % args.config,
              flush=True)
        ma = read_literal_assign(args.owl_targets, "MAX_AREA_FRAC") if os.path.isfile(args.owl_targets) else None
        if isinstance(ma, dict) and "armor" in ma:
            max_area_frac = float(ma["armor"])
    else:
        try:
            cm = read_config_model(args.config)
        except ValueError as e:
            raise SystemExit("[error] " + str(e))
        armor_prompts = cm["prompts"]
        armor_thr = cm["prompt_threshold"]
        src_note = "model.prompts in %s" % os.path.abspath(args.config)
        print("[text] config=%s prompt_mode=%s prompt_index=%s prompt_threshold=%s" % (
            args.config, cm["prompt_mode"], cm["prompt"], cm["prompt_threshold"]), flush=True)

    print("[text] prompts =", armor_prompts, flush=True)
    proc = load_processor()
    try:
        validate_prompt_tokens(proc, armor_prompts)
    except ValueError as e:
        raise SystemExit("[error] " + str(e))
    model = load_detection_model()
    emb = compute_embeddings(model, proc, armor_prompts, verbose=True)
    json_path_existing = os.path.join(args.out_dir, args.name + ".json")
    extra = existing_meta_overrides(json_path_existing)
    meta = build_meta(emb, armor_prompts, [armor_thr] * len(armor_prompts),
                      args.name + ".bin", src_note, max_area_frac=max_area_frac, extra=extra)
    write_embedding_atomic(args.out_dir, args.name, emb, meta, verbose=True)
    print(json.dumps(meta, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
