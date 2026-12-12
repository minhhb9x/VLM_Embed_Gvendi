"""Evaluate MMEB retrieval using separate EOS, mean-image, and mean-text
representations (cross-evaluated across all 3x3 query x target pairs).

In a single forward pass per unique query and per unique target candidate,
extracts three pooled representations from ``layer_idx`` (default: ``-1``,
the final layer L-1) via ``src.criterions.utils.extract_modality_tokens``:
  - ``eos`` : last valid token (EOS)
  - ``img`` : mean(image tokens), or None if no image tokens are present
  - ``txt`` : mean(text tokens, excluding EOS), or None if no text tokens are present

Then evaluates all 9 cross-modality retrieval pairs:
    (eos-eos, eos-img, eos-txt,
     img-eos, img-img, img-txt,
     txt-eos, txt-img, txt-txt)
using cosine similarity ``s_j = cos(r_qry, r_tgt_j)`` under the exact MMEB
retrieval protocol from ``eval_mmeb.py`` (ground-truth positive at index 0).
Pairs whose query or target modality is unavailable are left empty (None / N/A).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# Allow running from either repository root or inside layer_cosine_analysis/.
THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
for _p in (str(REPO_ROOT), str(THIS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoConfig

from analyze_layer_cosine import (
    POS_MOD_DICT,
    CleanEvalCollator,
    find_final_norm,
    resolve_batch_padding_side,
    resolve_dtype,
    resolve_padding_side,
    safe_load_processor,
    sanitize_fastvlm_image_features,
    str2bool,
    to_device,
)
from src.arguments import DataArguments, ModelArguments
from src.criterions.utils import extract_modality_tokens
from src.data.dataset.mmeb_dataset import process_image
from src.model.model import MMEBModel
from src.model.processor import (
    PHI3V,
    VLM_IMAGE_TOKENS,
    get_backbone_name,
)

MODALITIES = ("eos", "img", "txt")
MODALITY_PAIRS = tuple((q, t) for q in MODALITIES for t in MODALITIES)


class UniquePairDataset(Dataset):
    """Dataset over a deduplicated list of (raw_text, raw_img_path) pairs.

    Matches ``EvalDataset`` preprocessing (``tgt_prefix_mod``, image token
    replacement, and ``process_image``), while keeping raw keys aligned with
    ``eval_data`` for exact MMEB lookup.
    """

    def __init__(
        self,
        pairs: Sequence[Tuple[str, str]],
        data_args: DataArguments,
        model_args: ModelArguments,
        mod_instruction: Optional[str] = None,
    ) -> None:
        self.pairs = list(pairs)
        self.data_args = data_args
        self.model_args = model_args
        self.backbone = model_args.model_backbone
        self.mod_instruction = mod_instruction if data_args.tgt_prefix_mod else None

    def __len__(self) -> int:
        return len(self.pairs)

    def _get_image(self, img_path: str):
        if not img_path:
            return None
        full_img_path = os.path.join(self.data_args.image_dir, img_path)
        image = Image.open(full_img_path)
        if self.backbone != PHI3V and self.data_args.image_resolution:
            image = process_image(image, self.data_args.image_resolution)
            setattr(image, "filename", full_img_path)
        else:
            setattr(image, "filename", full_img_path)
        return image

    def __getitem__(self, idx: int):
        raw_text, raw_img_path = self.pairs[idx]
        text = f"{self.mod_instruction}{raw_text}" if self.mod_instruction else raw_text
        if self.backbone != PHI3V:
            text = text.replace(VLM_IMAGE_TOKENS[PHI3V], VLM_IMAGE_TOKENS[self.backbone])
        return text, self._get_image(raw_img_path)


def _normalize_candidate_pairs(tgt_text, tgt_img_path) -> List[Tuple[str, str]]:
    """Pair candidate texts and image paths cleanly, matching EvalDataset.get_paired_data."""
    if isinstance(tgt_text, str) and isinstance(tgt_img_path, str):
        return [(tgt_text, tgt_img_path)]
    if isinstance(tgt_text, str):
        return [(tgt_text, p) for p in tgt_img_path]
    if isinstance(tgt_img_path, str):
        return [(t, tgt_img_path) for t in tgt_text]
    if len(tgt_text) != len(tgt_img_path):
        raise ValueError(
            f"Candidate list length mismatch: len(tgt_text)={len(tgt_text)} "
            f"!= len(tgt_img_path)={len(tgt_img_path)}"
        )
    return list(zip(tgt_text, tgt_img_path))


def _pool_item_at_layer(
    item: Dict[str, torch.Tensor],
    layer_idx: int,
    final_norm: Optional[nn.Module],
    apply_final_norm: bool,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Extract (eos, mean_img, mean_txt) at a single layer for one sample."""
    eos_all = item["last_token"]  # [L, D]
    num_layers = eos_all.size(0)
    resolved_l = layer_idx if layer_idx >= 0 else num_layers + layer_idx
    if not (0 <= resolved_l < num_layers):
        raise ValueError(f"layer_idx={layer_idx} out of range for num_layers={num_layers}")

    need_norm = apply_final_norm and (resolved_l != num_layers - 1) and (final_norm is not None)

    def _maybe_norm(t: torch.Tensor) -> torch.Tensor:
        if not need_norm or t.numel() == 0:
            return t
        param = next(final_norm.parameters(), None)
        dev = param.device if param is not None else t.device
        dt = param.dtype if param is not None else t.dtype
        return final_norm(t.to(device=dev, dtype=dt)).to(device=t.device, dtype=t.dtype)

    eos_vec = _maybe_norm(eos_all[resolved_l]).float().detach().cpu()

    img_tokens = item["image"][resolved_l]  # [N_v, D]
    if img_tokens.size(0) > 0:
        img_vec = _maybe_norm(img_tokens).float().mean(dim=0).detach().cpu()
    else:
        img_vec = None

    txt_tokens = item["text"][resolved_l]  # [N_t, D] (already excludes EOS)
    if txt_tokens.size(0) > 0:
        txt_vec = _maybe_norm(txt_tokens).float().mean(dim=0).detach().cpu()
    else:
        txt_vec = None

    return eos_vec, img_vec, txt_vec


def encode_unique_pairs(
    pairs: Sequence[Tuple[str, str]],
    model: MMEBModel,
    processor,
    collator: CleanEvalCollator,
    model_args: ModelArguments,
    data_args: DataArguments,
    device: torch.device,
    dtype: torch.dtype,
    layer_idx: int,
    final_norm: Optional[nn.Module],
    apply_final_norm: bool,
    batch_size: int,
    num_workers: int,
    mod_instruction: Optional[str],
    desc: str,
) -> Dict[str, object]:
    """Encode deduplicated (text, img_path) pairs once and return pooled modality tensors."""
    if not pairs:
        raise ValueError(f"Empty pairs list for {desc}")

    dataset = UniquePairDataset(
        pairs=pairs,
        data_args=data_args,
        model_args=model_args,
        mod_instruction=mod_instruction,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collator,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=False,
    )

    eos_list: List[torch.Tensor] = []
    img_list: List[Optional[torch.Tensor]] = []
    txt_list: List[Optional[torch.Tensor]] = []

    backbone = model_args.model_backbone
    use_autocast = device.type == "cuda" and dtype in (torch.bfloat16, torch.float16)
    warned_eos_mismatch = False

    with torch.inference_mode():
        for batch in tqdm(loader, desc=desc):
            model_inputs_dev = to_device(batch, device)
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_autocast):
                output = model.encode_input(model_inputs_dev)

            if not isinstance(output, tuple) or len(output) != 4:
                raise RuntimeError(
                    f"Backbone {backbone!r} returned unsupported encode_input output; "
                    "expected (pooled_output, image_features, attention_matrix, output_hidden_states)."
                )
            pooled_output, image_features, attention_matrix, output_hidden_states = output
            image_features = sanitize_fastvlm_image_features(image_features, backbone)
            batch_padding_side = resolve_batch_padding_side(
                model, processor, model_inputs_dev, backbone
            )

            extracted = extract_modality_tokens(
                processor,
                model_inputs_dev,
                image_features,
                attention_matrix,
                output_hidden_states,
                backbone,
                padding_side=batch_padding_side,
            )
            batch_eos_vecs: List[torch.Tensor] = []
            for item in extracted:
                eos_v, img_v, txt_v = _pool_item_at_layer(
                    item,
                    layer_idx=layer_idx,
                    final_norm=final_norm,
                    apply_final_norm=apply_final_norm,
                )
                eos_list.append(eos_v)
                img_list.append(img_v)
                txt_list.append(txt_v)
                batch_eos_vecs.append(eos_v)

            if (
                not warned_eos_mismatch
                and extracted
                and torch.is_tensor(pooled_output)
                and (layer_idx == -1 or layer_idx == extracted[0]["last_token"].size(0) - 1)
            ):
                eos_b = F.normalize(torch.stack(batch_eos_vecs, dim=0).float(), p=2, dim=-1, eps=1e-8)
                pool_b = F.normalize(pooled_output.detach().float().cpu(), p=2, dim=-1, eps=1e-8)
                if eos_b.shape == pool_b.shape:
                    min_cos = float((eos_b * pool_b).sum(dim=-1).min().item())
                    if min_cos < 0.99:
                        warned_eos_mismatch = True
                        print(
                            f"[Warning] Extracted EOS vs model pooled_output min_cos={min_cos:.4f} "
                            f"(desc={desc}, padding_side={batch_padding_side})"
                        )

            del (
                output,
                pooled_output,
                image_features,
                attention_matrix,
                output_hidden_states,
                extracted,
                model_inputs_dev,
            )
            if device.type == "cuda":
                torch.cuda.empty_cache()

    n = len(eos_list)
    if n != len(pairs):
        raise RuntimeError(f"Encoded {n} items, expected {len(pairs)}")

    hidden_dim = eos_list[0].numel()
    eos_tensor = torch.stack(eos_list, dim=0)  # [N, D] float32

    has_img = torch.tensor([v is not None for v in img_list], dtype=torch.bool)
    img_tensor = torch.zeros((n, hidden_dim), dtype=torch.float32)
    for i, v in enumerate(img_list):
        if v is not None:
            img_tensor[i] = v

    has_txt = torch.tensor([v is not None for v in txt_list], dtype=torch.bool)
    txt_tensor = torch.zeros((n, hidden_dim), dtype=torch.float32)
    for i, v in enumerate(txt_list):
        if v is not None:
            txt_tensor[i] = v

    return {
        "keys": list(pairs),
        "eos": eos_tensor,
        "img": img_tensor,
        "txt": txt_tensor,
        "has_eos": torch.ones(n, dtype=torch.bool),
        "has_img": has_img,
        "has_txt": has_txt,
    }


def evaluate_cross_modality_retrieval(
    eval_rows: Sequence[Dict],
    qry_pack: Dict[str, object],
    tgt_pack: Dict[str, object],
    eps: float = 1e-8,
) -> Dict[str, object]:
    """Evaluate all 3x3 (qry_mod, tgt_mod) cosine retrieval pairs on eval_rows."""
    qry_key2idx = {k: i for i, k in enumerate(qry_pack["keys"])}
    tgt_key2idx = {k: i for i, k in enumerate(tgt_pack["keys"])}

    # Pre-normalize available vectors in float32 for exact cosine similarity.
    qry_norm: Dict[str, np.ndarray] = {}
    tgt_norm: Dict[str, np.ndarray] = {}
    qry_has: Dict[str, np.ndarray] = {}
    tgt_has: Dict[str, np.ndarray] = {}

    for m in MODALITIES:
        q_t = F.normalize(qry_pack[m].float(), p=2, dim=-1, eps=eps).numpy()
        t_t = F.normalize(tgt_pack[m].float(), p=2, dim=-1, eps=eps).numpy()
        qry_norm[m] = q_t
        tgt_norm[m] = t_t
        qry_has[m] = qry_pack[f"has_{m}"].numpy().astype(bool)
        tgt_has[m] = tgt_pack[f"has_{m}"].numpy().astype(bool)

    # Pre-resolve row indices once so all 9 pairs run in milliseconds.
    resolved_rows: List[Tuple[int, np.ndarray]] = []
    for row in eval_rows:
        q_idx = qry_key2idx[(row["qry_text"], row["qry_img_path"])]
        cand_pairs = _normalize_candidate_pairs(row["tgt_text"], row["tgt_img_path"])
        c_ids = np.array([tgt_key2idx[tk] for tk in cand_pairs], dtype=np.int64)
        resolved_rows.append((q_idx, c_ids))

    num_total = len(resolved_rows)
    pair_results: Dict[str, Optional[Dict[str, object]]] = {}

    for q_mod, t_mod in MODALITY_PAIRS:
        pair_name = f"{q_mod}-{t_mod}"
        q_mat = qry_norm[q_mod]
        t_mat = tgt_norm[t_mod]
        q_ok = qry_has[q_mod]
        t_ok = tgt_has[t_mod]

        num_eval = 0
        num_correct = 0
        num_top5 = 0
        rr_sum = 0.0
        rank_sum = 0.0

        for q_idx, c_ids in resolved_rows:
            if len(c_ids) == 0 or not q_ok[q_idx]:
                continue
            # Require all candidates in this row to have t_mod for fair MMEB comparison.
            if not bool(t_ok[c_ids].all()):
                continue

            scores = t_mat[c_ids] @ q_mat[q_idx]  # [num_candidates]
            pred = int(np.argmax(scores))
            # Exact match to argmax tie-breaking: ground truth is candidate 0.
            rank = 1 + int(np.sum(scores[1:] > scores[0]))

            num_eval += 1
            if pred == 0:
                num_correct += 1
            if rank <= 5:
                num_top5 += 1
            rr_sum += 1.0 / rank
            rank_sum += float(rank)

        if num_eval == 0:
            pair_results[pair_name] = None
        else:
            pair_results[pair_name] = {
                "p_at_1": num_correct / num_eval,
                "r_at_5": num_top5 / num_eval,
                "mrr": rr_sum / num_eval,
                "mean_rank": rank_sum / num_eval,
                "num_correct": num_correct,
                "num_eval": num_eval,
                "num_total": num_total,
            }

    return {
        "num_queries_total": num_total,
        "num_unique_qry": len(qry_pack["keys"]),
        "num_unique_tgt": len(tgt_pack["keys"]),
        "modality_availability": {
            "qry": {m: int(qry_has[m].sum()) for m in MODALITIES},
            "tgt": {m: int(tgt_has[m].sum()) for m in MODALITIES},
        },
        "pairs": pair_results,
    }


def _pack_for_save(pack: Dict[str, object], save_fp16: bool) -> Dict[str, object]:
    out = {
        "keys": pack["keys"],
        "has_eos": pack["has_eos"],
        "has_img": pack["has_img"],
        "has_txt": pack["has_txt"],
    }
    for m in MODALITIES:
        t = pack[m]
        out[m] = t.half() if save_fp16 else t.float()
    return out


def compute_macro_overall(per_subset: Dict[str, Dict]) -> Dict[str, Optional[Dict[str, object]]]:
    overall: Dict[str, Optional[Dict[str, object]]] = {}
    for q_mod, t_mod in MODALITY_PAIRS:
        pair_name = f"{q_mod}-{t_mod}"
        valid = [
            sub_data["pairs"][pair_name]
            for sub_data in per_subset.values()
            if sub_data["pairs"][pair_name] is not None
        ]
        if not valid:
            overall[pair_name] = None
            continue
        overall[pair_name] = {
            "p_at_1": float(np.mean([v["p_at_1"] for v in valid])),
            "r_at_5": float(np.mean([v["r_at_5"] for v in valid])),
            "mrr": float(np.mean([v["mrr"] for v in valid])),
            "mean_rank": float(np.mean([v["mean_rank"] for v in valid])),
            "num_subsets": len(valid),
            "total_eval": int(sum(v["num_eval"] for v in valid)),
        }
    return overall


def print_matrix_table(title: str, pair_dict: Dict[str, Optional[Dict]]) -> None:
    print(f"\n{title}")
    header = f"{'Query \\ Target':<15} | {'eos':>16} | {'img':>16} | {'txt':>16}"
    print(header)
    print("-" * len(header))
    for q_mod in MODALITIES:
        cells = []
        for t_mod in MODALITIES:
            res = pair_dict.get(f"{q_mod}-{t_mod}")
            if res is None:
                cells.append(f"{'N/A':>16}")
            else:
                count_val = res.get("num_eval", res.get("num_subsets", 0))
                cells.append(f"{res['p_at_1']:7.4f} ({count_val:>5})")
        print(f"{q_mod:<15} | {cells[0]} | {cells[1]} | {cells[2]}")


def print_detail_table(subset: str, pair_dict: Dict[str, Optional[Dict]], num_total: int) -> None:
    print(f"\n[{subset}] Detailed cross-modality retrieval metrics:")
    header = (
        f"{'Pair':<10} | {'P@1':>8} | {'R@5':>8} | {'MRR':>8} | "
        f"{'MeanRank':>10} | {'Eval/Total':>12}"
    )
    print(header)
    print("-" * len(header))
    for q_mod, t_mod in MODALITY_PAIRS:
        pair_name = f"{q_mod}-{t_mod}"
        res = pair_dict.get(pair_name)
        if res is None:
            cov = f"0/{num_total}"
            print(f"{pair_name:<10} | {'N/A':>8} | {'N/A':>8} | {'N/A':>8} | {'N/A':>10} | {cov:>12}")
        else:
            cov = f"{res['num_eval']}/{res['num_total']}"
            print(
                f"{pair_name:<10} | {res['p_at_1']:8.4f} | {res['r_at_5']:8.4f} | "
                f"{res['mrr']:8.4f} | {res['mean_rank']:10.2f} | {cov:>12}"
            )


def save_csv(csv_path: Path, summary: Dict) -> None:
    fieldnames = [
        "subset",
        "qry_mod",
        "tgt_mod",
        "pair",
        "p_at_1",
        "r_at_5",
        "mrr",
        "mean_rank",
        "num_correct",
        "num_eval",
        "num_total",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()

        # Macro average across subsets
        for q_mod, t_mod in MODALITY_PAIRS:
            pair_name = f"{q_mod}-{t_mod}"
            res = summary["overall"].get(pair_name)
            writer.writerow(
                {
                    "subset": "ALL_MACRO",
                    "qry_mod": q_mod,
                    "tgt_mod": t_mod,
                    "pair": pair_name,
                    "p_at_1": "" if res is None else f"{res['p_at_1']:.6f}",
                    "r_at_5": "" if res is None else f"{res['r_at_5']:.6f}",
                    "mrr": "" if res is None else f"{res['mrr']:.6f}",
                    "mean_rank": "" if res is None else f"{res['mean_rank']:.4f}",
                    "num_correct": "",
                    "num_eval": "" if res is None else res["total_eval"],
                    "num_total": "" if res is None else res["num_subsets"],
                }
            )

        for subset_name, sub_data in summary["per_subset"].items():
            for q_mod, t_mod in MODALITY_PAIRS:
                pair_name = f"{q_mod}-{t_mod}"
                res = sub_data["pairs"].get(pair_name)
                writer.writerow(
                    {
                        "subset": subset_name,
                        "qry_mod": q_mod,
                        "tgt_mod": t_mod,
                        "pair": pair_name,
                        "p_at_1": "" if res is None else f"{res['p_at_1']:.6f}",
                        "r_at_5": "" if res is None else f"{res['r_at_5']:.6f}",
                        "mrr": "" if res is None else f"{res['mrr']:.6f}",
                        "mean_rank": "" if res is None else f"{res['mean_rank']:.4f}",
                        "num_correct": "" if res is None else res["num_correct"],
                        "num_eval": "" if res is None else res["num_eval"],
                        "num_total": "" if res is None else res["num_total"],
                    }
                )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate MMEB retrieval across all 3x3 (eos/img/txt) query x target pooling pairs."
    )
    # Model options
    parser.add_argument("--model_name", required=True, help="HF model id or local model directory")
    parser.add_argument("--checkpoint_path", default=None, help="Optional LoRA checkpoint directory")
    parser.add_argument("--model_backbone", default=None, help="Backbone name (qwen2_vl, llava_qwen2, ...)")
    parser.add_argument("--model_type", default=None)
    parser.add_argument("--lora", type=str2bool, default=False)
    parser.add_argument("--lora_r", type=int, default=64)
    parser.add_argument("--lora_alpha", type=int, default=64)
    parser.add_argument("--pooling", default="eos")
    parser.add_argument("--normalize", type=str2bool, default=True)
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "bf16", "float16", "fp16", "float32", "fp32"])
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")

    # Eval dataset options (aligned with eval_mmeb.py)
    parser.add_argument("--dataset_name", default="TIGER-Lab/MMEB-eval")
    parser.add_argument(
        "--subsets",
        nargs="+",
        default=["ImageNet-1K", "OK-VQA", "MSCOCO_i2t"],
        help="List of MMEB-eval subsets",
    )
    parser.add_argument("--dataset_split", default="test")
    parser.add_argument("--image_dir", default="eval_images/")
    parser.add_argument("--image_resolution", default="low", help="low | mid | high | tiny | none")
    parser.add_argument("--max_len", type=int, default=None)
    parser.add_argument("--tgt_prefix_mod", type=str2bool, default=True, help="Apply POS_MOD_DICT prefix on targets")

    # Layer & subsampling options
    parser.add_argument(
        "--layer_idx",
        type=int,
        default=-1,
        help="Layer index to pool from (-1 = last layer L-1, -2 = penultimate layer L-2, etc.)",
    )
    parser.add_argument(
        "--apply_final_norm",
        type=str2bool,
        default=False,
        help="Apply model final_norm per token when --layer_idx is not the last layer",
    )
    parser.add_argument(
        "--max_queries",
        type=int,
        default=0,
        help="Subsample eval queries per subset (0 = all queries). Deterministic with --seed so Teacher/Student match.",
    )
    parser.add_argument(
        "--shuffle",
        type=str2bool,
        default=True,
        help="When --max_queries > 0, sample deterministically with --seed (False = first K rows)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=0)

    # Caching & output options
    parser.add_argument(
        "--save_embeddings",
        type=str2bool,
        default=True,
        help="Save pooled (eos, img, txt) query & target vectors to <output_prefix>_embeddings/<subset>.pt",
    )
    parser.add_argument(
        "--reuse_embeddings",
        type=str2bool,
        default=False,
        help="If saved embeddings file already exists for a subset, reload it instead of re-encoding",
    )
    parser.add_argument(
        "--save_fp16",
        type=str2bool,
        default=True,
        help="Store saved embeddings in float16 to reduce disk usage",
    )
    parser.add_argument(
        "--output_prefix",
        default="layer_cosine_analysis/results/eval_modality_retrieval",
        help="Output path prefix; writes <prefix>.json, <prefix>.csv, and optional <prefix>_embeddings/",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch_size must be >= 1")
    if not args.image_resolution or args.image_resolution.lower() == "none":
        args.image_resolution = None

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device(args.device)
    dtype = resolve_dtype(args.dtype, device)

    backbone = args.model_backbone
    if not backbone:
        cfg_source = args.checkpoint_path or args.model_name
        hf_cfg = AutoConfig.from_pretrained(cfg_source, trust_remote_code=True)
        backbone = get_backbone_name(hf_config=hf_cfg, model_type=args.model_type)
        print(f"Auto-detected model_backbone: {backbone}")

    model_args = ModelArguments(
        model_name=args.model_name,
        model_type=args.model_type,
        checkpoint_path=args.checkpoint_path,
        model_backbone=backbone,
        lora=args.lora,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        pooling=args.pooling,
        normalize=args.normalize,
    )
    data_args = DataArguments(
        dataset_name=args.dataset_name,
        subset_name=args.subsets,
        dataset_split=args.dataset_split,
        image_dir=args.image_dir,
        image_resolution=args.image_resolution,
        max_len=args.max_len,
        tgt_prefix_mod=args.tgt_prefix_mod,
    )

    prefix = Path(args.output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    embed_dir = Path(f"{prefix}_embeddings")
    if args.save_embeddings:
        embed_dir.mkdir(parents=True, exist_ok=True)

    # Lazy-load model only if at least one subset needs encoding.
    model = None
    processor = None
    collator = None
    padding_side = None
    final_norm_path = None
    final_norm = None

    def _ensure_model_loaded():
        nonlocal model, processor, collator, padding_side, final_norm_path, final_norm
        if model is not None:
            return
        processor = safe_load_processor(model_args, data_args)
        collator = CleanEvalCollator(processor=processor, model_args=model_args, data_args=data_args)
        print(
            f"Loading model: {args.model_name} "
            f"(checkpoint={args.checkpoint_path}, backbone={backbone}, lora={args.lora}, dtype={dtype})"
        )
        model = MMEBModel.load(model_args, is_trainable=False)
        model = model.to(device=device, dtype=dtype).eval()
        padding_side = resolve_padding_side(model, processor)
        final_norm_path, final_norm = find_final_norm(model)
        if args.apply_final_norm and args.layer_idx != -1 and final_norm is None:
            print(f"[Warning] --apply_final_norm=True requested, but final_norm not found for backbone={backbone}.")
        print(
            f"Resolved default padding_side={padding_side} | final_norm={final_norm_path} | "
            f"layer_idx={args.layer_idx} | apply_final_norm={args.apply_final_norm}"
        )

    per_subset_results: Dict[str, Dict] = {}

    for subset in args.subsets:
        print(f"\n========== Evaluating subset: {subset} ==========")
        eval_data = load_dataset(
            data_args.dataset_name,
            subset,
            split=data_args.dataset_split,
        )
        # Match eval_mmeb.py / EvalDataset normalization for WebQA & EDIS on FastVLM.
        if (
            subset in ("WebQA", "EDIS")
            and "qry_text" in eval_data.column_names
            and backbone == "llava_qwen2"
        ):
            eval_data = eval_data.map(
                lambda x: {"qry_text": x["qry_text"].replace("<|image_1|>", "").strip()}
            )

        total_rows = len(eval_data)
        if args.max_queries > 0 and args.max_queries < total_rows:
            if args.shuffle:
                eval_indices = sorted(random.Random(args.seed).sample(range(total_rows), args.max_queries))
            else:
                eval_indices = list(range(args.max_queries))
            eval_rows = [eval_data[i] for i in eval_indices]
        else:
            eval_indices = list(range(total_rows))
            eval_rows = [eval_data[i] for i in eval_indices]

        # Collect only unique queries & targets needed for the selected eval_rows.
        qry_seen = set()
        qry_pairs: List[Tuple[str, str]] = []
        tgt_seen = set()
        tgt_pairs: List[Tuple[str, str]] = []

        for row in eval_rows:
            qk = (row["qry_text"], row["qry_img_path"])
            if qk not in qry_seen:
                qry_seen.add(qk)
                qry_pairs.append(qk)
            for tk in _normalize_candidate_pairs(row["tgt_text"], row["tgt_img_path"]):
                if tk not in tgt_seen:
                    tgt_seen.add(tk)
                    tgt_pairs.append(tk)

        embed_path = embed_dir / f"{subset}.pt"
        loaded_from_cache = False
        if args.reuse_embeddings and embed_path.exists():
            cached = torch.load(embed_path, map_location="cpu", weights_only=False)
            if (
                cached.get("model_name") == args.model_name
                and cached.get("checkpoint_path") == args.checkpoint_path
                and cached.get("model_backbone") == backbone
                and bool(cached.get("lora", False)) == bool(args.lora)
                and cached.get("eval_indices") == eval_indices
                and cached.get("layer_idx") == args.layer_idx
                and bool(cached.get("apply_final_norm", False)) == bool(args.apply_final_norm)
                and bool(cached.get("tgt_prefix_mod", True)) == bool(args.tgt_prefix_mod)
                and cached.get("image_resolution") == args.image_resolution
                and cached.get("max_len") == args.max_len
            ):
                print(f"Reusing cached pooled embeddings: {embed_path}")
                qry_pack = cached["qry"]
                tgt_pack = cached["tgt"]
                loaded_from_cache = True
            else:
                print(f"[Info] Cache mismatch in {embed_path}; re-encoding {subset}.")

        if not loaded_from_cache:
            _ensure_model_loaded()
            mod_instruction = POS_MOD_DICT.get(subset, None) if data_args.tgt_prefix_mod else None
            qry_pack = encode_unique_pairs(
                pairs=qry_pairs,
                model=model,
                processor=processor,
                collator=collator,
                model_args=model_args,
                data_args=data_args,
                device=device,
                dtype=dtype,
                layer_idx=args.layer_idx,
                final_norm=final_norm,
                apply_final_norm=args.apply_final_norm,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                mod_instruction=None,
                desc=f"Encode qry [{subset}] ({len(qry_pairs)} unique)",
            )
            tgt_pack = encode_unique_pairs(
                pairs=tgt_pairs,
                model=model,
                processor=processor,
                collator=collator,
                model_args=model_args,
                data_args=data_args,
                device=device,
                dtype=dtype,
                layer_idx=args.layer_idx,
                final_norm=final_norm,
                apply_final_norm=args.apply_final_norm,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                mod_instruction=mod_instruction,
                desc=f"Encode tgt [{subset}] ({len(tgt_pairs)} unique)",
            )
            if args.save_embeddings:
                torch.save(
                    {
                        "subset": subset,
                        "model_name": args.model_name,
                        "checkpoint_path": args.checkpoint_path,
                        "model_backbone": backbone,
                        "lora": args.lora,
                        "layer_idx": args.layer_idx,
                        "apply_final_norm": args.apply_final_norm,
                        "tgt_prefix_mod": args.tgt_prefix_mod,
                        "image_resolution": args.image_resolution,
                        "max_len": args.max_len,
                        "eval_indices": eval_indices,
                        "qry": _pack_for_save(qry_pack, save_fp16=args.save_fp16),
                        "tgt": _pack_for_save(tgt_pack, save_fp16=args.save_fp16),
                    },
                    embed_path,
                )
                print(f"Saved pooled embeddings: {embed_path}")

        sub_res = evaluate_cross_modality_retrieval(eval_rows, qry_pack, tgt_pack)
        sub_res["subsampled"] = len(eval_indices) < total_rows
        if sub_res["subsampled"]:
            sub_res["eval_indices"] = eval_indices
        per_subset_results[subset] = sub_res

        print_matrix_table(
            f"[{subset}] Cross-Modality Retrieval P@1 (num_queries={len(eval_rows)}, layer={args.layer_idx})",
            sub_res["pairs"],
        )
        print_detail_table(subset, sub_res["pairs"], len(eval_rows))

    overall_macro = compute_macro_overall(per_subset_results)
    print_matrix_table(
        f"OVERALL MACRO-AVG P@1 across {len(per_subset_results)} subset(s) (count = num_subsets)",
        overall_macro,
    )

    summary = {
        "config": {
            "model_name": args.model_name,
            "checkpoint_path": args.checkpoint_path,
            "model_backbone": backbone,
            "lora": args.lora,
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "final_norm_module": final_norm_path,
            "layer_idx": args.layer_idx,
            "apply_final_norm": args.apply_final_norm,
            "dataset_name": args.dataset_name,
            "subsets": args.subsets,
            "dataset_split": args.dataset_split,
            "tgt_prefix_mod": args.tgt_prefix_mod,
            "image_resolution": args.image_resolution,
            "max_queries": args.max_queries,
            "shuffle": args.shuffle,
            "seed": args.seed,
            "batch_size": args.batch_size,
            "save_embeddings": args.save_embeddings,
            "modalities_note": (
                "eos = last valid token; img = mean(image tokens); "
                "txt = mean(text tokens excluding EOS)."
            ),
        },
        "overall": overall_macro,
        "per_subset": per_subset_results,
    }

    json_path = Path(f"{prefix}.json")
    csv_path = Path(f"{prefix}.csv")
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    save_csv(csv_path, summary)

    print(f"\nSaved JSON: {json_path}")
    print(f"Saved CSV : {csv_path}")


if __name__ == "__main__":
    main()
