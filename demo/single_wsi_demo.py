#!/usr/bin/env python3
"""End-to-end demo: from CONCH features of a single WSI to an ALPaCA answer.

This script picks up *after* patch tiling and CONCH feature extraction. Use
ZeyuGaoAi's `CLAM_PreProcessing <https://github.com/ZeyuGaoAi/CLAM_PreProcessing>`_
to turn a raw ``.svs`` into the three-scale CONCH feature files this demo
expects.

Pipeline (2 stages, after CLAM_PreProcessing):
    1. Tokenize CONCH features into GMM prototype tokens    -> 1 GMM feature .npy file
    2. Load WPathVLM + checkpoint, build a single-sample
       batch, and call .generate() with the user's question -> printed answer

Expected layout of ``--conch-dir`` (produced by CLAM_PreProcessing with CONCH):

    <conch-dir>/
        <slide_id>_0_1024.npy        # level-0 40x, 1024px tiles
        <slide_id>_1_512.npy         # level-1 20x,  512px tiles
        <slide_id>_1_1024.npy        # level-1 20x, 1024px tiles

Each file is a 0-d ``np.ndarray`` wrapping a dict
``{"feature": (N, 512) float32, "index": ["row_col_*", ...]}`` — the same
format consumed by ``MyDataCollatorForWPathVLM.__load_full_feature__``.

External assets you need:
    - CLAM_PreProcessing outputs   : https://github.com/ZeyuGaoAi/CLAM_PreProcessing
    - Llama-3.1-8B-Instruct        : huggingface.co/meta-llama/Llama-3.1-8B-Instruct
    - A Llama-slideQA checkpoint   : alongside the model card on HF

``--mode`` selects the prompt template (matches ``utils/formatting_funcs.py``):

    open     : free-text answer (default; mirrors ``wsi_formatting_qa_open_test``)
    close-mc : multiple-choice -> forces "A" / "B" / ... (close-QA, non-yes/no)
    close-tf : true/false      -> forces "Yes" / "No"   (close-QA, yes/no)

Batch inference: pass ``--slides-csv path.csv`` with header ``slide_id,question[,mode]``
to run multiple slides in one model load. Optionally save the table with
``--results-csv``. GMM features can be resolved per-row via ``--gmm-root`` (a
directory of pre-computed ``<slide_id>.npy`` files).

Example (open-ended, default mode):
    python demo/single_wsi_demo.py \\
        --conch-dir  /path/to/conch_features \\
        --slide-id   TCGA-XX-XXXX-01Z-00-DX1.<uuid> \\
        --out-dir    ./demo_out \\
        --proto-root GMM_feature_extraction/GTEx-TCGA-prototypes/GTEx_TCGA_merged_output_more \\
        --vlm-ckpt   /path/to/Llama-slideQA.bin \\
        --llm-name   meta-llama/Llama-3.1-8B-Instruct \\
        --question   "Describe the morphology of this slide."

Example (multiple-choice):
    python demo/single_wsi_demo.py ... --mode close-mc \\
        --question "Which tissue type is shown? A. liver  B. kidney  C. lung  D. breast"

Example (true/false):
    python demo/single_wsi_demo.py ... --mode close-tf \\
        --question "Is there evidence of necrosis in this slide?"
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

# Make sibling packages importable when the script is invoked as
# `python demo/single_wsi_demo.py ...`
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "GMM_feature_extraction" / "src"))


# ---------------------------------------------------------------------------
# Stage 1: GMM tokenisation
# ---------------------------------------------------------------------------

def stage1_gmm_tokenize(conch_dir: Path, proto_root: Path, slide_id: str,
                        out_dir: Path, tau: float = 1.0) -> Path:
    """Soft-assign each CONCH feature scale onto the CONCH prototype set and
    produce ``<out_dir>/<slide_id>.npy`` containing ``{f1024, f2048, f4096}``.

    Reuses helpers from ``GMM_feature_extraction/src/wsi_single_demo.py``.
    """
    from wsi_single_demo import (
        RES_FROM_SCALE, SCALE_KEY,
        discover_proto_for_scale, load_features, load_prototypes,
        soft_assign_and_tokenize,
    )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    scale_order = ["0_1024", "1_512", "1_1024"]
    tokenised: dict[str, np.ndarray] = {}

    for s in scale_order:
        fea_path = _first_sorted_match(Path(conch_dir), [
            f"{slide_id}_{s}.npy",
            f"{slide_id}*_{s}.npy",
        ])
        if fea_path is None:
            raise FileNotFoundError(
                f"Expected CONCH feature {slide_id}_{s}.npy under {conch_dir}. Did CLAM_PreProcessing produce "
                f"this scale? Re-run it with the matching --target_patch_size.")
        X = load_features(str(fea_path))
        proto_path = discover_proto_for_scale(
            str(proto_root), encoder="conch", version="more_version",
            res=RES_FROM_SCALE[s])
        if proto_path is None:
            raise FileNotFoundError(
                f"No conch prototype found for scale {s} under {proto_root}")
        C = load_prototypes(proto_path)
        tok = soft_assign_and_tokenize(X, C, tau=tau, batch_size=4096, flatten=False)
        tokenised[SCALE_KEY[s]] = tok
        print(f"[stage 1] {s}: X{X.shape} x C{C.shape} -> {tok.shape}")

    out_path = out_dir / f"{slide_id}.npy"
    np.save(out_path, np.array(tokenised, dtype=object))
    print(f"[stage 1] saved {out_path}")
    return out_path


# ---------------------------------------------------------------------------
# Stage 2: WPathVLM inference
# ---------------------------------------------------------------------------

_CLOSE_MC_PROMPT = (" Please provide only the answer (for example, A, B, etc.) "
                    "for the following question. Do not include any explanations or "
                    "additional text. Just give the letter.")
_CLOSE_TF_PROMPT = (" Please provide only the answer (either Yes or No) for the "
                    "following statement. Do not include any explanations or "
                    "additional text. Just give Yes or No.")


def _as_float32_numpy(x) -> np.ndarray:
    if torch.is_tensor(x):
        return x.detach().cpu().numpy().astype(np.float32)
    return np.asarray(x, dtype=np.float32)


def _format_prompt(question: str, mode: str) -> str:
    """Build the text input string in the same format the train/test formatters use.

    Mirrors ``utils.formatting_funcs.wsi_formatting_qa_*_test``.
    """
    if mode == "open":
        return f"<|Question|>{question}<|Answer|>"
    if mode == "close-mc":
        return f"<|Question|>{question}<|Prompt|>{_CLOSE_MC_PROMPT}<|Answer|>"
    if mode == "close-tf":
        return f"<|Question|>{question}<|Prompt|>{_CLOSE_TF_PROMPT}<|Answer|>"
    raise ValueError(f"Unknown mode {mode!r}; expected one of open / close-mc / close-tf")


def _first_sorted_match(root: Path, patterns: list[str]) -> Path | None:
    """Resolve exact paths first, then deterministic recursive glob matches."""
    for pattern in patterns:
        direct = root / pattern
        if direct.exists():
            return direct
    for pattern in patterns:
        matches = sorted(root.rglob(pattern))
        if matches:
            if len(matches) > 1:
                print(f"[resolve] {len(matches)} matches for {pattern}; using {matches[0]}")
            return matches[0]
    return None


def _resolve_conch_feature(conch_dir: Path, slide_id: str, label: str,
                           gmm_path: Path) -> Path:
    """Resolve CONCH features from short TCGA IDs or full UUID-bearing stems."""
    stems = [slide_id]
    if gmm_path.stem not in stems:
        stems.insert(0, gmm_path.stem)
    patterns = [f"{stem}_{label}.npy" for stem in stems]
    patterns.append(f"{slide_id}*_{label}.npy")
    match = _first_sorted_match(conch_dir, patterns)
    if match is None:
        raise FileNotFoundError(
            f"No CONCH feature for slide {slide_id} scale {label} under {conch_dir}")
    return match


def _build_single_batch(question: str, slide_id: str,
                        conch_dir: Path, gmm_path: Path,
                        tokenizer, mode: str = "open",
                        max_seq_length: int = 128) -> dict:
    """Replicates what ``MyDataCollatorForWPathVLM`` would produce for one sample
    when ``--agg_strategy longnet,gmm`` is used.
    """
    text = _format_prompt(question, mode)
    enc = tokenizer(text, add_special_tokens=True, truncation=True,
                    padding=False, max_length=max_seq_length)
    enc_q = tokenizer(question, add_special_tokens=True, truncation=True,
                      padding=False, max_length=max_seq_length)
    input_ids = torch.tensor([enc["input_ids"]])
    attention_mask = torch.tensor([enc["attention_mask"]])
    # Match MyDataCollatorForWPathVLM: strip the leading BOS token from the
    # instruction stream (it is re-added when the LongNet cross-attention
    # consumes embedding_layer(input_ids_instruct)).
    input_ids_instruct = torch.tensor([enc_q["input_ids"][1:]])
    attention_mask_instruct = torch.tensor([enc_q["attention_mask"][1:]])

    # Longnet branch: raw CONCH features per scale
    longnet = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "input_ids_instruct": input_ids_instruct,
        "attention_mask_instruct": attention_mask_instruct,
        "slide_ids": [slide_id],
        "questions": [question],
        "answers": [""],
    }
    for lvl, label in enumerate(["0_1024", "1_512", "1_1024"]):
        fea_file = _resolve_conch_feature(conch_dir, slide_id, label, gmm_path)
        fea = np.load(fea_file, allow_pickle=True)[()]
        f = _as_float32_numpy(fea["feature"])
        idx = fea["index"]
        cor = np.array([s.split("_")[:2] for s in idx], dtype=int)
        T = f.shape[0]
        longnet[f"fea{lvl}"] = torch.from_numpy(f).unsqueeze(0)       # (1, T, D)
        longnet[f"cor{lvl}"] = torch.from_numpy(cor).unsqueeze(0)      # (1, T, 2)
        longnet[f"mask{lvl}"] = torch.ones(1, T, dtype=torch.long)

    # GMM branch: prototype-tokenised features
    gmm_blob = np.load(gmm_path, allow_pickle=True)[()]
    gmm = {}
    for lvl, key in enumerate(["f1024", "f2048", "f4096"]):
        tok = _as_float32_numpy(gmm_blob[key])  # (K, 2D+1)
        K = tok.shape[0]
        gmm[f"fea{lvl}"] = torch.from_numpy(tok).unsqueeze(0)
        gmm[f"cor{lvl}"] = torch.zeros(1, K, 2, dtype=torch.long)
        gmm[f"mask{lvl}"] = torch.ones(1, K, dtype=torch.long)

    return {"longnet": longnet, "gmm": gmm}


def _to_device(obj, device):
    if torch.is_tensor(obj):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: _to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_device(v, device) for v in obj)
    return obj


def _load_vlm(vlm_ckpt: Path, llm_name: str,
              n_heads: str, embed_dim: int, agg_strategy: str,
              gmm_need_query: bool, hierachical_token: bool, hierachical_adaptor: bool,
              data_cache_dir: str | None, device: str):
    """Build tokenizer + WPathVLM and load checkpoint. Heavy — call once per run."""
    from transformers import AutoTokenizer
    from model.my_model import WPathVLM

    tokenizer = AutoTokenizer.from_pretrained(llm_name)
    tokenizer.pad_token = "<|finetune_right_pad_id|>"
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"

    new_tokens = ["<|Question|>", "<|Prompt|>", "<|Answer|>", "<|Image|>"]
    if hierachical_token:
        new_tokens += ["<|High|>", "<|Mid|>", "<|Low|>"]
    tokenizer.add_special_tokens({"additional_special_tokens": new_tokens})
    new_token_ids = tokenizer.convert_tokens_to_ids(new_tokens)

    print(f"[stage 2] building WPathVLM (agg={agg_strategy}, embed_dim={embed_dim})")
    model = WPathVLM(
        llm_requires_grad=False,
        load_in_8bit=False,
        load_in_4bit=False,
        llm_name=llm_name,
        trust_remote_code=False,
        token=True,
        tokenizer=tokenizer,
        image_token_id=new_token_ids[3:],          # <|Image|> (+ <|High|><|Mid|><|Low|> if hier)
        n_heads=n_heads,
        n_level=3,
        embed_dim=embed_dim,
        agg_strategy=agg_strategy,
        hierachical_token=hierachical_token,
        hierachical_adaptor=hierachical_adaptor,
        gmm_need_query=gmm_need_query,
        data_cache_dir=data_cache_dir,
    )
    print(f"[stage 2] loading checkpoint {vlm_ckpt}")
    state = torch.load(vlm_ckpt, map_location=device)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"[stage 2] {len(missing)} missing keys (e.g. {missing[:3]})")
    if unexpected:
        print(f"[stage 2] {len(unexpected)} unexpected keys (e.g. {unexpected[:3]})")
    model = model.to(device).eval()
    return model, tokenizer


def _infer_one(model, tokenizer, question: str, slide_id: str,
               conch_dir: Path, gmm_path: Path, mode: str, device: str) -> str:
    """Run one (slide, question) through an already-loaded model."""
    batch = _build_single_batch(question, slide_id, Path(conch_dir), Path(gmm_path),
                                tokenizer, mode=mode)
    batch = _to_device(batch, device)
    answers = model.generate(**batch)
    return answers[0]


def stage2_infer(question: str, slide_id: str, conch_dir: Path, gmm_path: Path,
                 vlm_ckpt: Path, llm_name: str,
                 mode: str = "open",
                 n_heads: str = "32,16,8",
                 embed_dim: int = 512,
                 agg_strategy: str = "longnet,gmm",
                 gmm_need_query: bool = True,
                 hierachical_token: bool = True,
                 hierachical_adaptor: bool = True,
                 data_cache_dir: str | None = None,
                 device: str = "cuda") -> str:
    """Convenience one-shot: load model and infer one question. For batch
    inference, call ``_load_vlm`` once and then ``_infer_one`` per slide."""
    model, tokenizer = _load_vlm(vlm_ckpt, llm_name, n_heads, embed_dim, agg_strategy,
                                  gmm_need_query, hierachical_token, hierachical_adaptor,
                                  data_cache_dir, device)
    print(f"[stage 2] generating (mode={mode}) ...")
    return _infer_one(model, tokenizer, question, slide_id, conch_dir, gmm_path, mode, device)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--conch-dir",  required=True, type=Path,
                   help="Directory containing the three CONCH feature files produced by CLAM_PreProcessing")
    p.add_argument("--out-dir",    required=True, type=Path,
                   help="Where to write the intermediate GMM feature file")
    p.add_argument("--vlm-ckpt",   required=True, type=Path, help="Llama-slideQA*.bin")
    p.add_argument("--llm-name",   default="meta-llama/Llama-3.1-8B-Instruct")
    # Single-slide inputs (mutually exclusive with --slides-csv)
    p.add_argument("--slide-id",   default=None,
                   help="Slide-id prefix of the CONCH feature files (e.g. TCGA-XX-XXXX-...). "
                        "Required unless --slides-csv is given.")
    p.add_argument("--question",   default=None,
                   help="Free-text question to ask about the slide. "
                        "Required unless --slides-csv is given.")
    p.add_argument("--mode", default="open", choices=["open", "close-mc", "close-tf"],
                   help="Prompt template: 'open' = free-text answer (default); "
                        "'close-mc' = multiple-choice, forces a single-letter answer; "
                        "'close-tf' = true/false, forces a Yes / No answer. "
                        "Used as the per-row default when --slides-csv has no 'mode' column.")
    # Batch input
    p.add_argument("--slides-csv", type=Path, default=None,
                   help="CSV with columns: slide_id,question[,mode]. "
                        "When given, ignores --slide-id / --question and iterates over rows. "
                        "The model is loaded once for the whole batch.")
    p.add_argument("--results-csv", type=Path, default=None,
                   help="Optional output CSV path. When given, writes columns "
                        "slide_id,question,mode,answer for every processed row.")
    # GMM feature sources (precedence: --gmm-path > --gmm-root > --skip-stage1 > --proto-root)
    p.add_argument("--proto-root", type=Path, default=None,
                   help="Directory containing CONCH GMM prototypes "
                        "(typically GMM_feature_extraction/GTEx-TCGA-prototypes/GTEx_TCGA_merged_output_more). "
                        "Required unless --gmm-path / --gmm-root / --skip-stage1 is provided.")
    p.add_argument("--gmm-path", type=Path, default=None,
                   help="Direct path to a single pre-computed GMM .npy file. "
                        "Only meaningful in single-slide mode. Stage 1 is skipped.")
    p.add_argument("--gmm-root", type=Path, default=None,
                   help="Directory of pre-computed per-slide GMM .npy files "
                        "(<gmm-root>/<slide_id>.npy). Useful in batch mode.")
    p.add_argument("--skip-stage1", action="store_true",
                   help="Reuse existing GMM feature .npy in <out-dir>/<slide-id>.npy.")
    p.add_argument("--device", default="cuda")
    p.add_argument("--data-cache-dir", default=None,
                   help="Cache directory passed to WPathVLM/Transformers for the LLM weights. "
                        "Use the same path as test_wsi.py --data_cache_dir.")
    return p.parse_args()


def _read_slides_csv(path: Path, default_mode: str) -> list[tuple[str, str, str]]:
    """Parse a CSV with header 'slide_id,question[,mode]'. Mode defaults to ``default_mode``
    when the column is missing or empty."""
    import csv
    rows: list[tuple[str, str, str]] = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            sid = (r.get("slide_id") or "").strip()
            q = (r.get("question") or "").strip()
            mode = (r.get("mode") or "").strip() or default_mode
            if not sid or not q:
                continue
            if mode not in {"open", "close-mc", "close-tf"}:
                raise ValueError(f"Unknown mode {mode!r} on row {r}")
            rows.append((sid, q, mode))
    if not rows:
        raise ValueError(f"No usable rows in {path}")
    return rows


def _resolve_gmm_path(args: argparse.Namespace, slide_id: str, out_dir: Path) -> Path:
    """Pick a GMM .npy path per slide, falling back through the precedence chain."""
    if args.gmm_path is not None:
        if not args.gmm_path.exists():
            raise FileNotFoundError(f"--gmm-path {args.gmm_path} does not exist")
        return args.gmm_path
    if args.gmm_root is not None:
        match = _first_sorted_match(args.gmm_root, [f"{slide_id}.npy", f"{slide_id}*.npy"])
        if match is None:
            raise FileNotFoundError(
                f"No GMM .npy for {slide_id} under {args.gmm_root}")
        return match
    if args.skip_stage1:
        p = out_dir / f"{slide_id}.npy"
        if not p.exists():
            raise FileNotFoundError(f"--skip-stage1 set but {p} does not exist")
        return p
    if args.proto_root is None:
        raise SystemExit("Provide one of --gmm-path / --gmm-root / --skip-stage1 / --proto-root.")
    return stage1_gmm_tokenize(args.conch_dir, args.proto_root, slide_id, out_dir)


def main() -> None:
    args = parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Resolve work list ----------------------------------------------------
    if args.slides_csv:
        rows = _read_slides_csv(args.slides_csv, default_mode=args.mode)
        print(f"[batch] {len(rows)} slide-question pairs loaded from {args.slides_csv}")
    else:
        if not args.slide_id or not args.question:
            raise SystemExit("Provide --slide-id and --question, or use --slides-csv.")
        rows = [(args.slide_id, args.question, args.mode)]

    # Load model once ------------------------------------------------------
    model, tokenizer = _load_vlm(
        vlm_ckpt=args.vlm_ckpt,
        llm_name=args.llm_name,
        n_heads="32,16,8",
        embed_dim=512,
        agg_strategy="longnet,gmm",
        gmm_need_query=True,
        hierachical_token=True,
        hierachical_adaptor=True,
        data_cache_dir=args.data_cache_dir,
        device=args.device,
    )

    # Iterate --------------------------------------------------------------
    results: list[tuple[str, str, str, str]] = []
    for i, (slide_id, question, mode) in enumerate(rows):
        gmm_path = _resolve_gmm_path(args, slide_id, out_dir)
        print(f"\n[infer] ({i + 1}/{len(rows)}) slide={slide_id}  mode={mode}")
        print(f"        Q: {question}")
        answer = _infer_one(model, tokenizer, question, slide_id,
                            args.conch_dir, gmm_path, mode, args.device)
        print(f"        A: {answer}")
        results.append((slide_id, question, mode, answer))

    # Save -----------------------------------------------------------------
    if args.results_csv:
        import csv
        args.results_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(args.results_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["slide_id", "question", "mode", "prediction"])
            w.writerows(results)
        print(f"\nSaved {len(results)} results to {args.results_csv}")

    print("\n" + "=" * 70)
    for sid, q, m, a in results:
        print(f"[{m}] {sid}: {a}")
    print("=" * 70)


if __name__ == "__main__":
    main()
