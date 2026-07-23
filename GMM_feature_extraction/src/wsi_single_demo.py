#!/usr/bin/env python3
"""
WSI Single-Case Tokenization Demo (prob | mean | cov per prototype)
Aligned to your pipeline with per-scale prototype PKLs and naming rules.

- Scales default to: 0_1024 (→ f1024), 1_512 (→ f2048), 1_1024 (→ f4096)
- Per-scale prototypes discovered automatically from --prototype_root by patterns:
    prototypes_c{P}_*_{RES}_*{ENCODER}*.pkl (recursive)
  where P is mapped by (version, RES) and RES∈{1024,2048,4096}
  You can also override explicitly via --proto_1024/2048/4096 or pass a single --prototype_path.
- Tokenization uses soft assignments r = softmax( -||x-c||^2 / tau ), then
    mean = r * (x - c), cov = r * (x - c)^2, finally X = [prob | mean | cov]
- Outputs: per-scale .npy (keys f1024/f2048/f4096), an object npy combining all scales,
  and a meta.json with shapes & paths. No PKL outputs.

Example:
  python wsi_single_demo.py \
    --encoder MUSK \
    --version more_version \
    --prototype_root /path/to/protos_dir \
    --data_path /data/mycase/ONE_WSI_DIR \
    --out_path /data/mycase_out \
    --tau 1.0 \
    --scale_order 0_1024,1_512,1_1024 \
    --batch_size 4096 \
    --flatten
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import glob
import pickle
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
from collections import Counter

import numpy as np

ALLOWED_ENCODERS = ["conch", "MUSK", "uni_v1", "PathGen_CLIP"]
ALLOWED_VERSIONS = ["less_version", "more_version"]

# Encoder feature dims (validation)
ENCODER_DIMS = {
    "conch": 512,
    "PathGen_CLIP": 512,
    "MUSK": 1024,
    "uni_v1": 1024,
}

# Default ordered list of scales
DEFAULT_SCALE_ORDER = ["0_1024", "1_512", "1_1024"]

# Auto-detect feature files
SCALE_PATTERNS = {
    "0_1024": ["*0_1024*.npy", "*f1024*.npy"],
    "1_512": ["*1_512*.npy", "*f2048*.npy"],
    "1_1024": ["*1_1024*.npy", "*f4096*.npy"],
    # fallbacks for older naming
    "5x": ["*5x*.npy", "*x5*.npy"],
    "10x": ["*10x*.npy", "*x10*.npy"],
    "20x": ["*20x*.npy", "*x20*.npy"],
}

# Export keys the user expects
SCALE_KEY = {
    "0_1024": "f1024",
    "1_512": "f2048",
    "1_1024": "f4096",
    "5x": "f5x",
    "10x": "f10x",
    "20x": "f20x",
}

# Map scale label -> RES token used in prototype filenames
RES_FROM_SCALE = {
    '0_1024': 1024,
    '1_512': 2048,
    '1_1024': 4096,
    '5x': 1024,
    '10x': 2048,
    '20x': 4096,
}

# Number of prototypes P per (version, RES)
P_TABLE = {
    'less_version': {1024: 32, 2048: 16, 4096: 8},
    'more_version': {1024: 256, 2048: 128, 4096: 64},
}

# Encoder aliases to match filenames
ENC_ALIASES = {
    'conch': ['conch'],
    'MUSK': ['MUSK','musk'],
    'uni_v1': ['uni_v1','uni'],
    'PathGen_CLIP': ['PathGen_CLIP','PathGen-CLIP','pathgen_clip','pathgen','clip'],
}

@dataclass
class Args:
    encoder: str
    version: str
    prototype_path: str  # optional single pkl fallback
    data_path: str
    out_path: str
    tau: float
    batch_size: int
    scale_order: List[str]
    flatten: bool
    # multi-scale prototype discovery / overrides
    prototype_root: str
    proto_1024: str
    proto_2048: str
    proto_4096: str
    project_hint: str


# ---------------------------- Utility functions ---------------------------- #

def _norm(x: np.ndarray, axis: int = -1, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / (n + eps)


def infer_wsi_name(path: str) -> str:
    name = os.path.basename(os.path.normpath(path))
    name = re.sub(r"[^A-Za-z0-9_.\-]", "_", name)
    return name or "wsi"
    
def get_wsi_with_three_files(path):
    """
    找出指定目录下，恰好有三个 npy 文件的 wsi name
    """
    files = [f for f in os.listdir(path) if f.endswith(".npy")]
    
    wsi_names = []
    for f in files:
        # 去掉扩展名
        base = f[:-4]
        # 去掉最后两个 "_" 分隔的部分
        parts = base.split("_")
        wsi_name = "_".join(parts[:-2])   # 保留前面所有
        wsi_names.append(wsi_name)
    
    counter = Counter(wsi_names)
    result = [wsi for wsi, cnt in counter.items() if cnt == 3]
    return result


def find_scale_files(data_path: str, scale_order: List[str], wsi_name: str) -> Dict[str, str]:
    """
    在 data_path 下，为指定 wsi_name 查找对应 scale_order 的 npy 文件。

    Args:
        data_path: 文件目录
        scale_order: 需要的 scale 列表，比如 ["0_1024", "1_1024", "1_512"]
        wsi_name: 指定的 WSI 前缀，比如 "B201014370E"

    Returns:
        mapping: {scale: 文件路径}
    """
    mapping = {}
    missing = []

    for s in scale_order:
        # 优先精确匹配 {wsi_name}_{scale}.npy
        direct = os.path.join(data_path, f"{wsi_name}_{s}.npy")
        if os.path.exists(direct):
            mapping[s] = direct
            continue

        # 回退到带通配的 SCALE_PATTERNS，但前缀要锁定到当前 wsi_name，
        # 否则 glob 会跨 WSI 返回错文件。
        found: List[str] = []
        for pat in SCALE_PATTERNS.get(s, []):
            scoped_pat = f"{wsi_name}{pat.lstrip('*')}" if pat.startswith("*") else pat
            full_pat = os.path.join(data_path, scoped_pat)
            found.extend(glob.glob(full_pat))
        found = sorted(set(found))
        if not found:
            missing.append(s)
        else:
            mapping[s] = found[0]

    if missing:
        all_npy = sorted(glob.glob(os.path.join(data_path, f"{wsi_name}_*.npy")))
        if len(all_npy) >= len(scale_order):
            for s, fp in zip(scale_order, all_npy[:len(scale_order)]):
                mapping.setdefault(s, fp)
        else:
            raise FileNotFoundError(
                f"Not enough .npy files for scales {scale_order} under {data_path} for wsi {wsi_name}. "
                f"Found: {len(all_npy)}"
            )
    return mapping


def load_features(path: str) -> np.ndarray:
    obj = np.load(path, allow_pickle=True)
    if isinstance(obj, np.ndarray) and obj.shape == () and isinstance(obj.item(), dict):
        d = obj.item()
        if 'feature' in d:
            arr = np.asarray(d['feature'])
        else:
            for v in d.values():
                if isinstance(v, (np.ndarray, list)):
                    arr = np.asarray(v)
                    break
            else:
                raise ValueError("No array-like value found in npy dict.")
    else:
        arr = np.asarray(obj)
    if arr.dtype != np.float32:
        arr = arr.astype(np.float32)
    if arr.ndim > 2 and arr.shape[0] == 1:
        arr = arr.squeeze(0)
    if arr.ndim != 2:
        raise ValueError(f"Feature array must be 2D (N,C). Got shape {arr.shape} from {path}")
    return arr


def load_prototypes(pkl_path: str) -> np.ndarray:
    with open(pkl_path, "rb") as f:
        obj = pickle.load(f)
    if isinstance(obj, dict) and 'prototypes' in obj:
        mat = np.asarray(obj['prototypes'])
    else:
        mat = np.asarray(obj)
    if mat.ndim == 3 and mat.shape[0] == 1:
        mat = mat[0]
    if mat.ndim != 2:
        raise ValueError(f"Expected prototypes shape (P,D) or (1,P,D), got {mat.shape}")
    return mat.astype(np.float32)


def _match_encoder_in_name(name: str, encoder: str) -> bool:
    cand = name.lower()
    for alias in ENC_ALIASES.get(encoder, [encoder]):
        if alias.lower() in cand:
            return True
    return False


def discover_proto_for_scale(root: str, encoder: str, version: str, res: int,
                             project_hint: Optional[str] = None) -> Optional[str]:
    if not root:
        return None
    if version not in P_TABLE or res not in P_TABLE[version]:
        return None
    P = P_TABLE[version][res]

    patt = os.path.join(root, "**", f"prototypes_c{P}_*_{res}_*.pkl")
    # print(patt)
    cands = sorted(glob.glob(patt, recursive=True))
    # print(cands)
    cands = [p for p in cands if _match_encoder_in_name(os.path.basename(p), encoder)]
    if project_hint:
        pref = [p for p in cands if project_hint in os.path.basename(p)]
        if pref:
            return pref[0]
    return cands[0] if cands else None


def get_proto_paths_per_scale(args: Args) -> Dict[str, str]:
    paths: Dict[str,str] = {}
    override = {1024: args.proto_1024, 2048: args.proto_2048, 4096: args.proto_4096}
    for s in args.scale_order:
        res = RES_FROM_SCALE.get(s)
        if res is None:
            raise ValueError(f"Unknown scale '{s}' for prototype lookup")
        if override.get(res):
            paths[s] = override[res]
            continue
        p = discover_proto_for_scale(args.prototype_root, args.encoder, args.version, res, args.project_hint or None)
        if p:
            paths[s] = p
            continue
        if args.prototype_path:
            paths[s] = args.prototype_path
        else:
            raise FileNotFoundError(
                f"No prototype pkl found for scale {s} (res={res}). Provide --proto_{res} or --prototype_root or --prototype_path."
            )
    return paths


def ensure_dim_compat(enc: str, F: Dict[str, np.ndarray], proto_mat: np.ndarray):
    D_expected = ENCODER_DIMS[enc]
    P, Dp = proto_mat.shape
    if Dp != D_expected:
        raise ValueError(f"Prototype dim {Dp} incompatible with encoder '{enc}' expected {D_expected}")
    for s in F:
        N, D = F[s].shape
        if D != D_expected:
            raise ValueError(f"Feature dim {D} at scale '{s}' incompatible with encoder '{enc}' expected {D_expected}")


def soft_assign_and_tokenize(X: np.ndarray, C: np.ndarray, tau: float = 1.0, batch_size: int = 4096,
                             flatten: bool = False) -> np.ndarray:
    """
    计算 token 级别 [r, mean, cov]，先在 token 维度做聚合（mean），得到 slide 级 [P, 1+2D]。
    若 flatten=True，再按 PrototypeTokenizer(allcat) 期望的顺序拼成 [1, P*(1+2D)]。
    """
    N, D = X.shape
    P, D2 = C.shape
    assert D == D2

    # 逐块累加，避免一次性吃满显存
    accum = None
    count = 0
    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        x = X[start:end]                               # (n, D)
        delta = x[:, None, :] - C[None, :, :]          # (n, P, D)
        d2 = (delta ** 2).sum(axis=2)                  # (n, P)

        # r: responsibilities (softmax over -||x-c||^2 / tau)
        logits = -d2 / max(tau, 1e-8)
        logits = logits - logits.max(axis=1, keepdims=True)
        r = np.exp(logits)
        r = r / (r.sum(axis=1, keepdims=True) + 1e-12) # (n, P)

        mean = r[:, :, None] * delta                   # (n, P, D)
        cov  = r[:, :, None] * (delta ** 2)            # (n, P, D)

        pmc_chunk = np.concatenate(
            [r[:, :, None].astype(np.float32),
             mean.astype(np.float32),
             cov.astype(np.float32)],
            axis=2
        )                                              # (n, P, 1+2D)

        # 对 token 维度做“求和”，最后统一除以 token 数得到 mean
        chunk_sum = pmc_chunk.sum(axis=0)              # (P, 1+2D)
        if accum is None:
            accum = chunk_sum
        else:
            accum += chunk_sum
        count += (end - start)

    pmc_slide = (accum / max(count, 1)).astype(np.float32)   # (P, 1+2D)

    if not flatten:
        # 你主需求：保存 [P, 1+2D]
        return pmc_slide

    # flatten=True 时，拼成 PrototypeTokenizer(allcat) 期望的 [1, P*(1+2D)]
    # 拼接顺序必须是 [prob | mean.reshape(P*D) | cov.reshape(P*D)]
    L = pmc_slide.shape[1]
    D = (L - 1) // 2
    prob = pmc_slide[:, 0]                  # (P,)
    mean = pmc_slide[:, 1:1+D]              # (P, D)
    cov  = pmc_slide[:, 1+D:1+2*D]          # (P, D)

    X_tokenizer = np.concatenate(
        [
            prob[None, :],                  # (1, P)
            mean.reshape(1, P * D),         # (1, P*D)
            cov.reshape(1, P * D),          # (1, P*D)
        ],
        axis=1
    ).astype(np.float32)                    # (1, P*(1+2D))

    return X_tokenizer



def save_npy(path: str, arr: np.ndarray):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.save(path, arr)


# ------------------------------- Main runner ------------------------------- #

def run(args: Args) -> None:
    if args.encoder not in ALLOWED_ENCODERS:
        raise ValueError(f"encoder must be one of {ALLOWED_ENCODERS}")
    if args.version not in ALLOWED_VERSIONS:
        raise ValueError(f"version must be one of {ALLOWED_VERSIONS}")

    
    # wsi_name = infer_wsi_name(args.data_path)
    wsi_name_list = get_wsi_with_three_files(args.data_path)
    os.makedirs(args.out_path, exist_ok=True)

    print(f"find {len(wsi_name_list)} WSI features!")

    for wsi_name in wsi_name_list:

        # 1) Locate feature files
        scale_files = find_scale_files(args.data_path, args.scale_order, wsi_name)
        # print("[info] scale files detected:")
        # for s, fp in scale_files.items():
        #     print(f"  - {s}: {fp}")

        # 2) Load features
        F = {s: load_features(fp) for s, fp in scale_files.items()}

        # 3) Resolve prototype paths per scale
        proto_paths = get_proto_paths_per_scale(args)
        # print("[info] prototype files detected:")
        # for s, pp in proto_paths.items():
        #     print(f"  - {s}: {pp}")

        # 4) Load prototypes per scale & validate dims
        proto_mats = {s: load_prototypes(pp) for s, pp in proto_paths.items()}  # each (P,D)
        for s in args.scale_order:
            ensure_dim_compat(args.encoder, {s: F[s]}, proto_mats[s])

        # 5) Tokenize per scale
        per_scale_tok: Dict[str, np.ndarray] = {}
        for s in args.scale_order:
            X = F[s]
            C = proto_mats[s]
            tok = soft_assign_and_tokenize(X, C, tau=args.tau,
                                        batch_size=args.batch_size,
                                        flatten=args.flatten)
            per_scale_tok[s] = tok

        # 6) Save outputs
        tag = f"{wsi_name}__{args.encoder}__{args.version}"
        # for s, tok in per_scale_tok.items():
        #     key = SCALE_KEY.get(s, s)
        #     save_npy(os.path.join(args.out_path, f"{tag}__{key}.npy"), tok)

        # Also save object npy for convenience
        obj = {SCALE_KEY.get(s, s): per_scale_tok[s] for s in args.scale_order}
        np.save(os.path.join(args.out_path, f"{wsi_name}.npy"), np.array(obj, dtype=object))

        # 7) Save metadata
        meta = {
            "wsi_name": wsi_name,
            "encoder": args.encoder,
            "version": args.version,
            "prototype_root": os.path.abspath(args.prototype_root) if args.prototype_root else None,
            "prototype_path": os.path.abspath(args.prototype_path) if args.prototype_path else None,
            "prototype_paths_per_scale": proto_paths,
            "data_path": os.path.abspath(args.data_path),
            "out_path": os.path.abspath(args.out_path),
            "scale_files": scale_files,
            "tau": args.tau,
            "scale_order": args.scale_order,
            "flatten": args.flatten,
            "per_scale_shapes": {SCALE_KEY.get(s, s): per_scale_tok[s].shape for s in per_scale_tok},
            "proto_shapes": {s: proto_mats[s].shape for s in proto_mats},
            "encoder_dim": ENCODER_DIMS[args.encoder],
        }
        with open(os.path.join(args.out_path, f"{wsi_name}.json"), "w") as f:
            json.dump(meta, f, indent=2)

        print(f"[done] wrote {wsi_name} tokenized arrays and meta.json")


# --------------------------------- CLI ------------------------------------- #

def parse_args() -> Args:
    p = argparse.ArgumentParser(description="WSI single-case tokenization demo (prob+mean+cov per prototype)")
    p.add_argument("--encoder", type=str, required=True, choices=ALLOWED_ENCODERS,
                   help="image encoder name (affects dim validation and output tags)")
    p.add_argument("--version", type=str, required=True, choices=ALLOWED_VERSIONS,
                   help="less_version or more_version")

    # Prototype sources
    p.add_argument("--prototype_path", type=str, default="", help="single prototype .pkl to reuse (fallback)")
    p.add_argument("--prototype_root", type=str, default="", help="directory to discover per-scale prototype pkls by naming rule")
    p.add_argument("--proto_1024", type=str, default="", help="override prototype path for RES=1024 (scale 0_1024)")
    p.add_argument("--proto_2048", type=str, default="", help="override prototype path for RES=2048 (scale 1_512)")
    p.add_argument("--proto_4096", type=str, default="", help="override prototype path for RES=4096 (scale 1_1024)")
    p.add_argument("--project_hint", type=str, default="", help="prefer prototype files whose names contain this substring (e.g., a TCGA project tag)")

    # Data & output
    p.add_argument("--data_path", type=str, required=True, help="path to ONE WSI dir containing three .npy feature files")
    p.add_argument("--out_path", type=str, required=True, help="output directory")

    p.add_argument("--tau", type=float, default=1.0, help="temperature for softmax over -||x-c||^2 (default 1.0)")
    p.add_argument("--batch_size", type=int, default=4096, help="token batch size for memory control")
    p.add_argument("--scale_order", type=str, default=",".join(DEFAULT_SCALE_ORDER),
                   help=f"comma-separated ordering of scales (default: {','.join(DEFAULT_SCALE_ORDER)})")
    p.add_argument("--flatten", action="store_true", help="flatten (P,1+2D) into a single axis -> (N, P*(1+2D))")

    a = p.parse_args()
    scale_order = [s.strip() for s in a.scale_order.split(',') if s.strip()]
    return Args(
        encoder=a.encoder,
        version=a.version,
        prototype_path=a.prototype_path,
        data_path=a.data_path,
        out_path=a.out_path,
        tau=a.tau,
        batch_size=a.batch_size,
        scale_order=scale_order,
        flatten=bool(a.flatten),
        prototype_root=a.prototype_root,
        proto_1024=a.proto_1024,
        proto_2048=a.proto_2048,
        proto_4096=a.proto_4096,
        project_hint=a.project_hint,
    )


if __name__ == "__main__":
    try:
        args = parse_args()
        run(args)
    except Exception as e:
        print(f"[error] {e}", file=sys.stderr)
        sys.exit(1)
