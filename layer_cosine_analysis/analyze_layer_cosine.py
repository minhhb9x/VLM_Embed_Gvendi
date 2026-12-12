"""Analyze layer-wise cosine similarities between mean image/text tokens and EOS
on MMEB-eval subsets.

Uses ``src.criterions.utils.extract_modality_tokens`` to split hidden states per
layer into image tokens, text tokens, and the final valid (EOS) token, then
computes for each eval subset and overall (ALL), across requested norm modes
(``raw``, ``post_norm``, ``pre_norm``) and both ``uncentered`` and
dataset-``centered`` (outlier / common-mode removed) representations:
  1. Same-layer cosine:
       cos(mean(image_tokens[l]), eos[l])        for l = 0 .. L-1
       cos(mean(text_tokens[l]),  eos[l])        for l = 0 .. L-1
  2. Next-layer EOS cosine:
       cos(mean(image_tokens[l]), eos[l + 1])    for l = 0 .. L-2
       cos(mean(text_tokens[l]),  eos[l + 1])    for l = 0 .. L-2
  3. Reference metrics & full L x L cross-layer matrices:
       cos(mean(image_tokens[l]), mean(text_tokens[l]))
       cos(eos[l], eos[l + 1])
       cos(mean(image_tokens[l]), eos[k])        for all (l, k)
       cos(mean(text_tokens[l]),  eos[k])        for all (l, k)

Norm modes (all computed in a SINGLE forward pass per batch):
  - ``raw``      : HuggingFace default hidden_states (layers 0..L-2 pre-norm,
                   layer L-1 post-norm).
  - ``post_norm``: applies the model's final RMSNorm/LayerNorm to every token of
                   layers 0..L-2 before pooling (layer L-1 is already post-norm),
                   so all L layers share the final post-norm embedding space.
  - ``pre_norm`` : captures layer L-1 immediately BEFORE the final norm via a
                   forward pre-hook, so all L layers share the pre-norm space.

Layer index ``l = 0 .. L-1`` follows ``extract_modality_tokens`` (excludes the
initial token embedding layer, so ``l = 0`` is transformer block 1).
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# Allow running from either repository root or inside layer_cosine_analysis/.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
from transformers import AutoConfig

from src.arguments import DataArguments, ModelArguments
from src.criterions.utils import extract_modality_tokens
from src.data.dataset.mmeb_dataset import EvalDataset
from src.model.model import MMEBModel
from src.model.processor import (
    INTERN_VL3,
    LLAVA_QWEN2,
    LLAVA_QWEN2_OLD,
    get_backbone_name,
    load_processor,
    process_vlm_inputs_fns,
)

POS_MOD_CLASS_LABEL = "Represent the class label: "
POS_MOD_IMAGE_CAPTION = "Represent the image caption: "
POS_MOD_ANSWER = "Represent the answer: "

POS_MOD_DICT = {
    "ImageNet-1K": POS_MOD_CLASS_LABEL,
    "HatefulMemes": POS_MOD_CLASS_LABEL,
    "SUN397": POS_MOD_CLASS_LABEL,
    "N24News": POS_MOD_CLASS_LABEL,
    "VOC2007": POS_MOD_CLASS_LABEL,
    "Place365": POS_MOD_CLASS_LABEL,
    "ImageNet-A": POS_MOD_CLASS_LABEL,
    "ImageNet-R": POS_MOD_CLASS_LABEL,
    "ObjectNet": POS_MOD_CLASS_LABEL,
    "Country211": POS_MOD_CLASS_LABEL,
    "OK-VQA": POS_MOD_ANSWER,
    "A-OKVQA": POS_MOD_ANSWER,
    "DocVQA": POS_MOD_ANSWER,
    "InfographicsVQA": POS_MOD_ANSWER,
    "ChartQA": POS_MOD_ANSWER,
    "Visual7W": POS_MOD_ANSWER,
    "ScienceQA": POS_MOD_ANSWER,
    "GQA": POS_MOD_ANSWER,
    "TextVQA": POS_MOD_ANSWER,
    "VizWiz": POS_MOD_ANSWER,
    "MSCOCO_i2t": POS_MOD_IMAGE_CAPTION,
    "VisualNews_i2t": POS_MOD_IMAGE_CAPTION,
}

METRIC_KEYS = (
    "img_to_eos_same",
    "txt_to_eos_same",
    "img_to_eos_next",
    "txt_to_eos_next",
    "img_to_txt_same",
    "eos_to_eos_next",
)

CROSS_SAMPLE_METRIC_KEYS = (
    "img_to_img_diff",
    "txt_to_txt_diff",
    "eos_to_eos_diff",
    "img_to_txt_diff",
    "img_to_eos_diff",
    "txt_to_eos_diff",
)

ALL_METRIC_KEYS = METRIC_KEYS + CROSS_SAMPLE_METRIC_KEYS

VALID_NORM_MODES = ("raw", "post_norm", "pre_norm")
VALID_CROSS_SAMPLE_SCOPES = ("batch", "dataset")


def str2bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    lowered = value.strip().lower()
    if lowered in {"1", "true", "t", "yes", "y"}:
        return True
    if lowered in {"0", "false", "f", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean value, got: {value!r}")


def to_device(obj, device: torch.device):
    if torch.is_tensor(obj):
        return obj.to(device, non_blocking=True)
    if isinstance(obj, Mapping):
        return {k: to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(to_device(v, device) for v in obj)
    if hasattr(obj, "to") and callable(obj.to):
        return obj.to(device)
    return obj


def find_final_norm(model: MMEBModel) -> Tuple[Optional[str], Optional[nn.Module]]:
    """Locate the LLM's final RMSNorm/LayerNorm module across supported VLM backbones."""
    root = model.encoder
    while hasattr(root, "get_base_model"):
        base = root.get_base_model()
        if base is root:
            break
        root = base

    candidate_paths = [
        ("model", "language_model", "model", "norm"),
        ("model", "language_model", "norm"),
        ("language_model", "model", "norm"),
        ("language_model", "norm"),
        ("model", "norm"),
        ("norm",),
    ]
    for path in candidate_paths:
        cur = root
        found = True
        for attr in path:
            if not hasattr(cur, attr):
                found = False
                break
            cur = getattr(cur, attr)
        if found and isinstance(cur, nn.Module) and not isinstance(cur, nn.Identity):
            return ".".join(path), cur
    return None, None


def apply_final_norm_to_earlier_layers(
    tokens: torch.Tensor,
    final_norm: nn.Module,
) -> torch.Tensor:
    """Apply final_norm to layers 0..L-2 per token; keep layer L-1 unchanged (already normed)."""
    if tokens.size(0) <= 1 or tokens.numel() == 0:
        return tokens
    prev = tokens[:-1]
    param = next(final_norm.parameters(), None)
    target_device = param.device if param is not None else prev.device
    target_dtype = param.dtype if param is not None else prev.dtype
    normed_prev = final_norm(prev.to(device=target_device, dtype=target_dtype))
    normed_prev = normed_prev.to(device=tokens.device, dtype=tokens.dtype)
    return torch.cat([normed_prev, tokens[-1:]], dim=0)


def convert_item_to_post_norm(
    item: Dict[str, torch.Tensor],
    final_norm: nn.Module,
) -> Dict[str, torch.Tensor]:
    """Return a post-norm copy of an extracted sample dict (per-token norm before mean)."""
    return {
        "image": apply_final_norm_to_earlier_layers(item["image"], final_norm),
        "text": apply_final_norm_to_earlier_layers(item["text"], final_norm),
        "last_token": apply_final_norm_to_earlier_layers(item["last_token"], final_norm),
    }


class RunningTensorStats:
    """Numerically stable online mean/std accumulator in float64 on CPU."""

    def __init__(self) -> None:
        self.count: int = 0
        self.mean: Optional[torch.Tensor] = None
        self.m2: Optional[torch.Tensor] = None

    def update(self, value: torch.Tensor) -> None:
        x = value.detach().to(device="cpu", dtype=torch.float64)
        self.count += 1
        if self.mean is None:
            self.mean = x.clone()
            self.m2 = torch.zeros_like(x)
            return
        delta = x - self.mean
        self.mean = self.mean + delta / self.count
        delta2 = x - self.mean
        self.m2 = self.m2 + delta * delta2

    def mean_list(self) -> Optional[List]:
        if self.mean is None or self.count == 0:
            return None
        return self.mean.tolist()

    def std_list(self) -> Optional[List]:
        if self.m2 is None or self.count == 0:
            return None
        var = (self.m2 / self.count).clamp_min(0.0)
        return var.sqrt().tolist()


def _merge_chan_stats(
    n_acc: int,
    mean_acc: Optional[torch.Tensor],
    m2_acc: Optional[torch.Tensor],
    vals: torch.Tensor,
) -> Tuple[int, torch.Tensor, torch.Tensor]:
    """Merge a [L, K] block of values into running (count, mean, m2) via Chan's formula."""
    n_b = int(vals.size(1))
    mean_b = vals.mean(dim=1)
    m2_b = ((vals - mean_b.unsqueeze(1)) ** 2).sum(dim=1)
    if n_acc == 0 or mean_acc is None or m2_acc is None:
        return n_b, mean_b, m2_b
    new_n = n_acc + n_b
    delta = mean_b - mean_acc
    new_mean = mean_acc + delta * (n_b / new_n)
    new_m2 = m2_acc + m2_b + delta.pow(2) * (n_acc * n_b / new_n)
    return new_n, new_mean, new_m2


def _pairwise_offdiag_stats(
    A: torch.Tensor,
    B: torch.Tensor,
    ids_a: torch.Tensor,
    ids_b: torch.Tensor,
    keys_a: List[Tuple[str, int]],
    keys_b: List[Tuple[str, int]],
    scope: str,
) -> Dict:
    """Compute mean/std over cross-sample pairs (ids_a[r] != ids_b[c]) per layer.

    When ``scope == 'batch'``, only pairs sharing the same batch key are included.
    When ``scope == 'dataset'``, all pairs across the group are included in chunks.
    """
    Na = A.size(0)
    Nb = B.size(0)
    if Na == 0 or Nb == 0:
        return {"count": 0, "mean": None, "std": None}

    if scope == "batch":
        rows_by_key: Dict[Tuple[str, int], List[int]] = {}
        for idx, k in enumerate(keys_a):
            rows_by_key.setdefault(k, []).append(idx)
        cols_by_key: Dict[Tuple[str, int], List[int]] = {}
        for idx, k in enumerate(keys_b):
            cols_by_key.setdefault(k, []).append(idx)

        n_acc = 0
        mean_acc: Optional[torch.Tensor] = None
        m2_acc: Optional[torch.Tensor] = None
        for k, r_list in rows_by_key.items():
            c_list = cols_by_key.get(k)
            if not c_list:
                continue
            r_idx = torch.tensor(r_list, dtype=torch.long)
            c_idx = torch.tensor(c_list, dtype=torch.long)
            mask = ids_a[r_idx].unsqueeze(1) != ids_b[c_idx].unsqueeze(0)
            if not bool(mask.any()):
                continue
            sim = torch.einsum("ild,jld->lij", A[r_idx], B[c_idx])  # [L, br, bc]
            vals = sim[:, mask]  # [L, num_pairs]
            n_acc, mean_acc, m2_acc = _merge_chan_stats(n_acc, mean_acc, m2_acc, vals)

        if n_acc == 0 or mean_acc is None or m2_acc is None:
            return {"count": 0, "mean": None, "std": None}
        std_acc = (m2_acc / n_acc).clamp_min(0.0).sqrt()
        return {"count": int(n_acc), "mean": mean_acc.tolist(), "std": std_acc.tolist()}

    # scope == "dataset": chunked per-layer pass so large N stays low-memory.
    num_layers = A.size(1)
    chunk_size = 512
    means: List[float] = []
    stds: List[float] = []
    total_count = 0
    for l in range(num_layers):
        n_l = 0
        mean_l = 0.0
        m2_l = 0.0
        B_l_T = B[:, l, :].T  # [D, Nb]
        for r0 in range(0, Na, chunk_size):
            r1 = min(r0 + chunk_size, Na)
            mask = ids_a[r0:r1].unsqueeze(1) != ids_b.unsqueeze(0)
            if not bool(mask.any()):
                continue
            sim = A[r0:r1, l, :] @ B_l_T  # [chunk, Nb]
            vals = sim[mask]
            n_b = int(vals.numel())
            mean_b = float(vals.mean().item())
            m2_b = float(((vals - mean_b) ** 2).sum().item())
            if n_l == 0:
                n_l, mean_l, m2_l = n_b, mean_b, m2_b
            else:
                new_n = n_l + n_b
                delta = mean_b - mean_l
                mean_l = mean_l + delta * (n_b / new_n)
                m2_l = m2_l + m2_b + (delta ** 2) * (n_l * n_b / new_n)
                n_l = new_n
        if n_l == 0:
            return {"count": 0, "mean": None, "std": None}
        total_count = n_l
        means.append(mean_l)
        stds.append(float(max(m2_l / n_l, 0.0) ** 0.5))

    return {"count": int(total_count), "mean": means, "std": stds}


def compute_cross_sample_metrics(
    samples: List[Tuple[Tuple[str, int], Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor]],
    centered: bool,
    scope: str,
    eps: float = 1e-8,
) -> Dict[str, Dict]:
    """Compute cross-sample (i != j) pairwise cosines for mean image, mean text, and EOS."""
    out: Dict[str, Dict] = {
        k: {"count": 0, "mean": None, "std": None} for k in CROSS_SAMPLE_METRIC_KEYS
    }
    if len(samples) < 2:
        return out

    def _prepare(slot: int) -> Tuple[Optional[torch.Tensor], torch.Tensor, List[Tuple[str, int]]]:
        valid = [(idx, s[0], s[slot]) for idx, s in enumerate(samples) if s[slot] is not None]
        if len(valid) < 2:
            return None, torch.empty(0, dtype=torch.long), []
        X = torch.stack([t for _, _, t in valid], dim=0).double()  # [M, L, D]
        if centered:
            X = X - X.mean(dim=0, keepdim=True)
        Xn = F.normalize(X, p=2, dim=-1, eps=eps)
        ids = torch.tensor([idx for idx, _, _ in valid], dtype=torch.long)
        keys = [bk for _, bk, _ in valid]
        return Xn, ids, keys

    Vn, v_ids, v_keys = _prepare(1)
    Tn, t_ids, t_keys = _prepare(2)
    En, e_ids, e_keys = _prepare(3)

    if Vn is not None:
        out["img_to_img_diff"] = _pairwise_offdiag_stats(Vn, Vn, v_ids, v_ids, v_keys, v_keys, scope)
    if Tn is not None:
        out["txt_to_txt_diff"] = _pairwise_offdiag_stats(Tn, Tn, t_ids, t_ids, t_keys, t_keys, scope)
    if En is not None:
        out["eos_to_eos_diff"] = _pairwise_offdiag_stats(En, En, e_ids, e_ids, e_keys, e_keys, scope)
    if Vn is not None and Tn is not None:
        out["img_to_txt_diff"] = _pairwise_offdiag_stats(Vn, Tn, v_ids, t_ids, v_keys, t_keys, scope)
    if Vn is not None and En is not None:
        out["img_to_eos_diff"] = _pairwise_offdiag_stats(Vn, En, v_ids, e_ids, v_keys, e_keys, scope)
    if Tn is not None and En is not None:
        out["txt_to_eos_diff"] = _pairwise_offdiag_stats(Tn, En, t_ids, e_ids, t_keys, e_keys, scope)

    return out


def compute_centered_summary(
    samples: List[Tuple[Tuple[str, int], Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor]],
    total_seen: int,
    skipped_missing_modality: int,
    save_cross_layer_matrix: bool = True,
    cross_sample_scope: str = "batch",
    eps: float = 1e-8,
) -> Dict:
    """Compute dataset-centered cosine stats across all collected samples.

    Per-modality centering subtracts the across-sample mean vector at each layer:
        v_tilde[i, l] = v[i, l] - mean_j v[j, l]
        t_tilde[i, l] = t[i, l] - mean_j t[j, l]
        e_tilde[i, l] = e[i, l] - mean_j e[j, l]
    removing shared outlier / common-mode directions before measuring cosine.
    """
    metrics: Dict[str, Dict] = {
        k: {"count": 0, "mean": None, "std": None} for k in ALL_METRIC_KEYS
    }
    img_mat_mean = None
    txt_mat_mean = None

    def _pack_stats(values: torch.Tensor) -> Dict:
        # values: [N, ...] in float64
        return {
            "count": int(values.size(0)),
            "mean": values.mean(dim=0).tolist(),
            "std": values.std(dim=0, correction=0).tolist(),
        }

    # 1. Image <-> EOS
    img_pairs = [(v, e) for _, v, _, e in samples if v is not None]
    if len(img_pairs) >= 2:
        V = torch.stack([v for v, _ in img_pairs], dim=0).double()  # [N, L, D]
        E = torch.stack([e for _, e in img_pairs], dim=0).double()  # [N, L, D]
        Vn = F.normalize(V - V.mean(dim=0, keepdim=True), p=2, dim=-1, eps=eps)
        En = F.normalize(E - E.mean(dim=0, keepdim=True), p=2, dim=-1, eps=eps)
        mats = torch.einsum("nld,nkd->nlk", Vn, En)  # [N, L, L]
        metrics["img_to_eos_same"] = _pack_stats(mats.diagonal(offset=0, dim1=1, dim2=2))
        if V.size(1) > 1:
            metrics["img_to_eos_next"] = _pack_stats(mats.diagonal(offset=1, dim1=1, dim2=2))
        if save_cross_layer_matrix:
            img_mat_mean = mats.mean(dim=0).tolist()

    # 2. Text <-> EOS
    txt_pairs = [(t, e) for _, _, t, e in samples if t is not None]
    if len(txt_pairs) >= 2:
        T = torch.stack([t for t, _ in txt_pairs], dim=0).double()
        E = torch.stack([e for _, e in txt_pairs], dim=0).double()
        Tn = F.normalize(T - T.mean(dim=0, keepdim=True), p=2, dim=-1, eps=eps)
        En = F.normalize(E - E.mean(dim=0, keepdim=True), p=2, dim=-1, eps=eps)
        mats = torch.einsum("nld,nkd->nlk", Tn, En)  # [N, L, L]
        metrics["txt_to_eos_same"] = _pack_stats(mats.diagonal(offset=0, dim1=1, dim2=2))
        if T.size(1) > 1:
            metrics["txt_to_eos_next"] = _pack_stats(mats.diagonal(offset=1, dim1=1, dim2=2))
        if save_cross_layer_matrix:
            txt_mat_mean = mats.mean(dim=0).tolist()

    # 3. Image <-> Text (same layer)
    both_pairs = [(v, t) for _, v, t, _ in samples if v is not None and t is not None]
    if len(both_pairs) >= 2:
        V = torch.stack([v for v, _ in both_pairs], dim=0).double()
        T = torch.stack([t for _, t in both_pairs], dim=0).double()
        Vn = F.normalize(V - V.mean(dim=0, keepdim=True), p=2, dim=-1, eps=eps)
        Tn = F.normalize(T - T.mean(dim=0, keepdim=True), p=2, dim=-1, eps=eps)
        metrics["img_to_txt_same"] = _pack_stats((Vn * Tn).sum(dim=-1))

    # 4. EOS[l] <-> EOS[l+1]
    if len(samples) >= 2:
        E_all = torch.stack([e for _, _, _, e in samples], dim=0).double()
        if E_all.size(1) > 1:
            En_all = F.normalize(E_all - E_all.mean(dim=0, keepdim=True), p=2, dim=-1, eps=eps)
            metrics["eos_to_eos_next"] = _pack_stats((En_all[:, :-1] * En_all[:, 1:]).sum(dim=-1))

    # 5. Cross-sample (i != j) pairwise cosines on dataset-centered vectors
    metrics.update(
        compute_cross_sample_metrics(
            samples, centered=True, scope=cross_sample_scope, eps=eps
        )
    )

    result = {
        "counts": {
            "total_seen": total_seen,
            "skipped_missing_modality": skipped_missing_modality,
            "img_samples": metrics["img_to_eos_same"]["count"],
            "txt_samples": metrics["txt_to_eos_same"]["count"],
            "both_modalities_samples": metrics["img_to_txt_same"]["count"],
        },
        "metrics": metrics,
    }
    if save_cross_layer_matrix:
        result["cross_layer_matrices"] = {
            "description": (
                "Entry [l][k] = mean over samples of cos(centered_mean_modality[l], centered_eos[k])."
            ),
            "img_to_eos_mean": img_mat_mean,
            "txt_to_eos_mean": txt_mat_mean,
        }
    return result


class GroupAccumulator:
    """Tracks uncentered stats, cross-sample pairwise cosines, and optional centered stats."""

    def __init__(
        self,
        save_cross_layer_matrix: bool = True,
        compute_centered: bool = True,
        cross_sample_scope: str = "batch",
    ) -> None:
        self.save_cross_layer_matrix = save_cross_layer_matrix
        self.compute_centered = compute_centered
        self.cross_sample_scope = cross_sample_scope
        self.total_seen = 0
        self.skipped_missing_modality = 0
        self.stats: Dict[str, RunningTensorStats] = {k: RunningTensorStats() for k in METRIC_KEYS}
        if save_cross_layer_matrix:
            self.stats["img_to_eos_matrix"] = RunningTensorStats()
            self.stats["txt_to_eos_matrix"] = RunningTensorStats()
        self.pooled_samples: List[
            Tuple[Tuple[str, int], Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor]
        ] = []

    def add_sample(
        self,
        sample_cos: Dict[str, Optional[torch.Tensor]],
        require_both: bool,
        batch_key: Tuple[str, int] = ("", 0),
    ) -> bool:
        self.total_seen += 1
        has_img = sample_cos["num_image_tokens"] > 0
        has_txt = sample_cos["num_text_tokens"] > 0
        if require_both and not (has_img and has_txt):
            self.skipped_missing_modality += 1
            return False

        for key in METRIC_KEYS:
            if sample_cos[key] is not None:
                self.stats[key].update(sample_cos[key])

        if self.save_cross_layer_matrix:
            if sample_cos["img_to_eos_matrix"] is not None:
                self.stats["img_to_eos_matrix"].update(sample_cos["img_to_eos_matrix"])
            if sample_cos["txt_to_eos_matrix"] is not None:
                self.stats["txt_to_eos_matrix"].update(sample_cos["txt_to_eos_matrix"])

        img_m = sample_cos["img_mean"]
        txt_m = sample_cos["txt_mean"]
        eos_v = sample_cos["eos"]
        self.pooled_samples.append(
            (
                batch_key,
                img_m.detach().cpu() if img_m is not None and img_m.device.type != "cpu" else img_m,
                txt_m.detach().cpu() if txt_m is not None and txt_m.device.type != "cpu" else txt_m,
                eos_v.detach().cpu() if eos_v.device.type != "cpu" else eos_v,
            )
        )
        return True

    def to_uncentered_dict(self) -> Dict:
        metrics: Dict[str, Dict] = {
            key: {
                "count": self.stats[key].count,
                "mean": self.stats[key].mean_list(),
                "std": self.stats[key].std_list(),
            }
            for key in METRIC_KEYS
        }
        metrics.update(
            compute_cross_sample_metrics(
                self.pooled_samples, centered=False, scope=self.cross_sample_scope
            )
        )
        result = {
            "counts": {
                "total_seen": self.total_seen,
                "skipped_missing_modality": self.skipped_missing_modality,
                "img_samples": self.stats["img_to_eos_same"].count,
                "txt_samples": self.stats["txt_to_eos_same"].count,
                "both_modalities_samples": self.stats["img_to_txt_same"].count,
            },
            "metrics": metrics,
        }
        if self.save_cross_layer_matrix:
            result["cross_layer_matrices"] = {
                "description": "Entry [l][k] = mean over samples of cos(mean_modality_tokens[l], eos[k]).",
                "img_to_eos_mean": self.stats["img_to_eos_matrix"].mean_list(),
                "txt_to_eos_mean": self.stats["txt_to_eos_matrix"].mean_list(),
            }
        return result

    def to_dict(self) -> Dict:
        out = {"uncentered": self.to_uncentered_dict()}
        if self.compute_centered:
            out["centered"] = compute_centered_summary(
                self.pooled_samples,
                total_seen=self.total_seen,
                skipped_missing_modality=self.skipped_missing_modality,
                save_cross_layer_matrix=self.save_cross_layer_matrix,
                cross_sample_scope=self.cross_sample_scope,
            )
        return out


class CleanEvalCollator:
    """Collator for EvalDataset that outputs clean model inputs for all backbones."""

    def __init__(self, processor, model_args: ModelArguments, data_args: DataArguments):
        self.processor = processor
        self.model_args = model_args
        self.data_args = data_args
        self.process_fn = process_vlm_inputs_fns[model_args.model_backbone]

    @staticmethod
    def _sanitize_image(img):
        if not isinstance(img, Image.Image):
            return img
        filename = getattr(img, "filename", None)
        if img.mode != "RGB":
            img = img.convert("RGB")
        width, height = img.size
        min_size = 16
        if width < min_size or height < min_size:
            new_w, new_h = max(width, min_size), max(height, min_size)
            canvas = Image.new("RGB", (new_w, new_h), (0, 0, 0))
            canvas.paste(img, ((new_w - width) // 2, (new_h - height) // 2))
            img = canvas
        if filename is not None:
            img.filename = filename
        return img

    def __call__(self, examples):
        texts = [e[0] for e in examples]
        raw_images = [e[1] for e in examples]
        backbone = self.model_args.model_backbone

        if backbone == INTERN_VL3:
            images = [[img.filename] if img is not None else None for img in raw_images]
            return self.process_fn(
                {"text": texts, "images": images},
                processor=self.processor,
                max_length=self.data_args.max_len,
            )

        images = [self._sanitize_image(img) for img in raw_images]
        if backbone in (LLAVA_QWEN2, LLAVA_QWEN2_OLD):
            return self.process_fn({"text": texts, "images": images}, processor=self.processor)

        return self.process_fn(
            {"text": texts, "images": images},
            processor=self.processor,
            max_length=self.data_args.max_len,
        )


def resolve_dtype(dtype_name: str, device: torch.device) -> torch.dtype:
    mapping = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    dtype = mapping[dtype_name.lower()]
    if device.type == "cpu" and dtype == torch.float16:
        return torch.float32
    return dtype


def resolve_padding_side(model: MMEBModel, processor) -> Optional[str]:
    base = model.encoder
    while hasattr(base, "get_base_model"):
        nxt = base.get_base_model()
        if nxt is base:
            break
        base = nxt
    cfg_side = getattr(getattr(base, "config", None), "tokenizer_padding_side", None)
    if cfg_side in ("left", "right"):
        return cfg_side
    tok = getattr(processor, "tokenizer", processor)
    tok_side = getattr(tok, "padding_side", None)
    if tok_side in ("left", "right"):
        return tok_side
    return None


def resolve_batch_padding_side(
    model: MMEBModel,
    processor,
    model_inputs: Mapping,
    backbone: str,
) -> Optional[str]:
    """Resolve the actual padding side of output_hidden_states for a specific batch.

    For FastVLM (llava_qwen2):
      - Text-only batches (images absent): llava_arch.py exits early without re-padding,
        preserving FastVLMProcessor's right-padded pad_sequence layout.
      - Multimodal batches (images present): llava_arch.py re-pads to 'left' iff
        config.tokenizer_padding_side == 'left', else 'right'.
    """
    if backbone in (LLAVA_QWEN2, LLAVA_QWEN2_OLD):
        if model_inputs.get("images") is None:
            return "right"
        base = model.encoder
        while hasattr(base, "get_base_model"):
            nxt = base.get_base_model()
            if nxt is base:
                break
            base = nxt
        cfg = getattr(base, "config", None)
        return "left" if getattr(cfg, "tokenizer_padding_side", "right") == "left" else "right"
    return resolve_padding_side(model, processor)


def sanitize_fastvlm_image_features(image_features, backbone: str):
    """Strip None placeholders from FastVLM image_features on text-only/mixed batches."""
    if backbone not in (LLAVA_QWEN2, LLAVA_QWEN2_OLD) or image_features is None:
        return image_features
    if isinstance(image_features, (list, tuple)):
        non_null = [f for f in image_features if f is not None]
        return non_null if non_null else None
    return image_features


def safe_load_processor(model_args: ModelArguments, data_args: DataArguments):
    try:
        return load_processor(model_args, data_args)
    except Exception as exc:
        if model_args.checkpoint_path:
            print(
                f"[Warning] Failed to load processor from checkpoint_path "
                f"({exc}); falling back to base model_name={model_args.model_name}"
            )
            fallback_args = ModelArguments(
                model_name=model_args.model_name,
                model_type=model_args.model_type,
                model_backbone=model_args.model_backbone,
                checkpoint_path=None,
                pooling=model_args.pooling,
                normalize=model_args.normalize,
                lora=model_args.lora,
                lora_r=model_args.lora_r,
                lora_alpha=model_args.lora_alpha,
            )
            return load_processor(fallback_args, data_args)
        raise


def build_subset_loader(
    subset: str,
    args,
    model_args: ModelArguments,
    data_args: DataArguments,
    collator: CleanEvalCollator,
):
    if args.side == "qry":
        text_field, img_field = "qry_text", "qry_img_path"
        mod_instruction = None
    else:
        text_field, img_field = "tgt_text", "tgt_img_path"
        mod_instruction = POS_MOD_DICT.get(subset, None) if data_args.tgt_prefix_mod else None

    dataset = EvalDataset(
        data_args=data_args,
        model_args=model_args,
        subset=subset,
        text_field=text_field,
        img_path_field=img_field,
        mod_instruction=mod_instruction,
    )
    total_len = len(dataset)
    if total_len == 0:
        raise ValueError(f"Eval subset {subset!r} is empty.")

    target_count = total_len
    if args.max_samples > 0:
        target_count = min(target_count, args.max_samples)
    if args.max_batches > 0:
        target_count = min(target_count, args.max_batches * args.batch_size)

    if target_count < total_len:
        if args.shuffle:
            indices = random.Random(args.seed).sample(range(total_len), target_count)
        else:
            indices = list(range(target_count))
        dataset = Subset(dataset, indices)

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collator,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=False,
    )
    return loader, target_count


def compute_sample_layer_cosines(
    item: Dict[str, torch.Tensor],
    eps: float = 1e-8,
) -> Dict[str, Optional[torch.Tensor]]:
    """Compute same-layer and next-layer-EOS cosines + pooled vectors for a single sample."""
    eos = item["last_token"].float()  # [L, D]
    num_layers = eos.size(0)
    eos_norm = F.normalize(eos, p=2, dim=-1, eps=eps)

    img_tokens = item["image"]  # [L, N_v, D]
    txt_tokens = item["text"]   # [L, N_t, D]

    has_img = img_tokens.size(1) > 0
    has_txt = txt_tokens.size(1) > 0

    img_mean = None
    txt_mean = None
    img_norm = None
    txt_norm = None

    out: Dict[str, Optional[torch.Tensor]] = {
        "num_layers": num_layers,
        "num_image_tokens": int(img_tokens.size(1)),
        "num_text_tokens": int(txt_tokens.size(1)),
        "img_mean": None,
        "txt_mean": None,
        "eos": eos.detach().cpu(),
        "img_to_eos_same": None,
        "img_to_eos_next": None,
        "img_to_eos_matrix": None,
        "txt_to_eos_same": None,
        "txt_to_eos_next": None,
        "txt_to_eos_matrix": None,
        "img_to_txt_same": None,
        "eos_to_eos_next": (eos_norm[:-1] * eos_norm[1:]).sum(dim=-1) if num_layers > 1 else None,
    }

    if has_img:
        img_mean = img_tokens.float().mean(dim=1)  # [L, D]
        out["img_mean"] = img_mean.detach().cpu()
        img_norm = F.normalize(img_mean, p=2, dim=-1, eps=eps)
        img_eos_mat = img_norm @ eos_norm.T  # [L, L]: entry (l, k) = cos(mean_img[l], eos[k])
        out["img_to_eos_matrix"] = img_eos_mat
        out["img_to_eos_same"] = img_eos_mat.diagonal(offset=0)
        if num_layers > 1:
            out["img_to_eos_next"] = img_eos_mat.diagonal(offset=1)

    if has_txt:
        txt_mean = txt_tokens.float().mean(dim=1)  # [L, D]
        out["txt_mean"] = txt_mean.detach().cpu()
        txt_norm = F.normalize(txt_mean, p=2, dim=-1, eps=eps)
        txt_eos_mat = txt_norm @ eos_norm.T  # [L, L]: entry (l, k) = cos(mean_txt[l], eos[k])
        out["txt_to_eos_matrix"] = txt_eos_mat
        out["txt_to_eos_same"] = txt_eos_mat.diagonal(offset=0)
        if num_layers > 1:
            out["txt_to_eos_next"] = txt_eos_mat.diagonal(offset=1)

    if has_img and has_txt:
        out["img_to_txt_same"] = (img_norm * txt_norm).sum(dim=-1)

    return out


def format_val(arr: Optional[Sequence[float]], idx: int) -> str:
    if arr is None or idx >= len(arr):
        return "   N/A  "
    return f"{arr[idx]:8.4f}"


def print_summary_table(title: str, num_layers: int, stats_dict: Dict) -> None:
    m = stats_dict["metrics"]
    img_same = m["img_to_eos_same"]["mean"]
    txt_same = m["txt_to_eos_same"]["mean"]
    img_next = m["img_to_eos_next"]["mean"]
    txt_next = m["txt_to_eos_next"]["mean"]
    img_txt = m["img_to_txt_same"]["mean"]
    eos_next = m["eos_to_eos_next"]["mean"]

    print(f"\n{title} (layer 0 = transformer block 1):")
    header = (
        f"{'Layer':>5} | {'cos(img_l,eos_l)':>16} | {'cos(txt_l,eos_l)':>16} | "
        f"{'cos(img_l,eos_l+1)':>18} | {'cos(txt_l,eos_l+1)':>18} | "
        f"{'cos(img_l,txt_l)':>16} | {'cos(eos_l,eos_l+1)':>18}"
    )
    print(header)
    print("-" * len(header))
    for l in range(num_layers):
        print(
            f"{l:5d} | {format_val(img_same, l):>16} | {format_val(txt_same, l):>16} | "
            f"{format_val(img_next, l):>18} | {format_val(txt_next, l):>18} | "
            f"{format_val(img_txt, l):>16} | {format_val(eos_next, l):>18}"
        )


def print_cross_sample_table(title: str, num_layers: int, stats_dict: Dict) -> None:
    m = stats_dict["metrics"]
    img_img = m["img_to_img_diff"]["mean"]
    txt_txt = m["txt_to_txt_diff"]["mean"]
    eos_eos = m["eos_to_eos_diff"]["mean"]
    img_txt = m["img_to_txt_diff"]["mean"]
    img_eos = m["img_to_eos_diff"]["mean"]
    txt_eos = m["txt_to_eos_diff"]["mean"]

    print(f"\n{title} (cross-sample i != j):")
    header = (
        f"{'Layer':>5} | {'cos(img_i,img_j)':>16} | {'cos(txt_i,txt_j)':>16} | "
        f"{'cos(eos_i,eos_j)':>16} | {'cos(img_i,txt_j)':>16} | "
        f"{'cos(img_i,eos_j)':>16} | {'cos(txt_i,eos_j)':>16}"
    )
    print(header)
    print("-" * len(header))
    for l in range(num_layers):
        print(
            f"{l:5d} | {format_val(img_img, l):>16} | {format_val(txt_txt, l):>16} | "
            f"{format_val(eos_eos, l):>16} | {format_val(img_txt, l):>16} | "
            f"{format_val(img_eos, l):>16} | {format_val(txt_eos, l):>16}"
        )


def save_csv(csv_path: Path, summary: Dict) -> None:
    num_layers = summary["num_layers"]
    fieldnames = [
        "subset",
        "norm_mode",
        "centering",
        "layer_idx",
        "next_eos_layer_idx",
    ]
    for metric_name in ALL_METRIC_KEYS:
        fieldnames.append(f"{metric_name}_mean")
        fieldnames.append(f"{metric_name}_std")

    groups = [("ALL", summary["overall"])] + list(summary["per_subset"].items())
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for subset_name, modes_dict in groups:
            for norm_mode, centering_dict in modes_dict.items():
                for centering_name, stats_dict in centering_dict.items():
                    m = stats_dict["metrics"]

                    def _get(metric_name: str, stat: str, idx: int):
                        values = m[metric_name][stat]
                        if values is None or idx >= len(values):
                            return ""
                        return f"{values[idx]:.6f}"

                    for l in range(num_layers):
                        row = {
                            "subset": subset_name,
                            "norm_mode": norm_mode,
                            "centering": centering_name,
                            "layer_idx": l,
                            "next_eos_layer_idx": l + 1 if l + 1 < num_layers else "",
                        }
                        for metric_name in ALL_METRIC_KEYS:
                            row[f"{metric_name}_mean"] = _get(metric_name, "mean", l)
                            row[f"{metric_name}_std"] = _get(metric_name, "std", l)
                        writer.writerow(row)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compute layer-wise cosine similarity between mean image/text tokens and EOS on MMEB-eval subsets."
    )
    # Model options
    parser.add_argument("--model_name", required=True, help="HF model id or local model directory")
    parser.add_argument(
        "--checkpoint_path",
        default=None,
        help="Optional LoRA checkpoint directory (use together with base --model_name)",
    )
    parser.add_argument(
        "--model_backbone",
        default=None,
        help="Backbone name (llava_qwen2, qwen2_vl, qwen2_5_vl, qwen3_vl, llava_onevision, internvl_chat, ...)",
    )
    parser.add_argument("--model_type", default=None, help="Optional HF model_type override")
    parser.add_argument("--lora", type=str2bool, default=False, help="Whether to load LoRA weights")
    parser.add_argument("--lora_r", type=int, default=64)
    parser.add_argument("--lora_alpha", type=int, default=64)
    parser.add_argument("--pooling", default="eos")
    parser.add_argument("--normalize", type=str2bool, default=True)
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "bf16", "float16", "fp16", "float32", "fp32"])
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")

    # Eval dataset options
    parser.add_argument("--dataset_name", default="TIGER-Lab/MMEB-eval")
    parser.add_argument(
        "--subsets",
        nargs="+",
        default=["ImageNet-1K", "N24News", "HatefulMemes", "VOC2007", "SUN397"],
        help="List of MMEB-eval subsets",
    )
    parser.add_argument("--dataset_split", default="test")
    parser.add_argument("--image_dir", default="eval_images/")
    parser.add_argument("--image_resolution", default="low", help="low | mid | high | tiny | none")
    parser.add_argument("--max_len", type=int, default=None)
    parser.add_argument("--side", default="qry", choices=["qry", "tgt"], help="Eval side to analyze: qry or tgt")
    parser.add_argument("--tgt_prefix_mod", type=str2bool, default=True, help="Apply POS_MOD_DICT prefix when --side tgt")

    # Analysis modes
    parser.add_argument(
        "--norm_modes",
        nargs="+",
        default=["raw", "post_norm", "pre_norm"],
        choices=list(VALID_NORM_MODES),
        help="Layer norm spaces to evaluate in a single forward pass",
    )
    parser.add_argument(
        "--compute_centered",
        type=str2bool,
        default=True,
        help="Also compute dataset-centered cosines (subtract per-layer across-sample mean to remove outliers)",
    )
    parser.add_argument(
        "--cross_sample_scope",
        default="batch",
        choices=list(VALID_CROSS_SAMPLE_SCOPES),
        help="Scope for cross-sample (i != j) pairwise cosines: 'batch' (in-batch pairs) or 'dataset' (all pairs)",
    )

    # Inference & output options
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_batches", type=int, default=0, help="Max batches per subset (0 = all batches)")
    parser.add_argument("--max_samples", type=int, default=0, help="Max samples per subset (0 = all samples)")
    parser.add_argument("--shuffle", type=str2bool, default=True, help="Randomly subsample when max_batches/max_samples > 0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument(
        "--require_both_modalities",
        type=str2bool,
        default=True,
        help="Skip samples that lack either image tokens or text tokens so both curves use identical samples",
    )
    parser.add_argument(
        "--save_cross_layer_matrix",
        type=str2bool,
        default=True,
        help="Include full [L, L] mean cos(modality_l, eos_k) matrices in the output JSON",
    )
    parser.add_argument(
        "--save_per_sample",
        type=str2bool,
        default=False,
        help="Also save per-sample cosine tensors to <output_prefix>_per_sample.pt",
    )
    parser.add_argument(
        "--output_prefix",
        default="layer_cosine_analysis/results/eval_layer_cosine",
        help="Output path prefix; writes <prefix>.json and <prefix>.csv",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch_size must be >= 1")
    if args.cross_sample_scope == "batch" and args.batch_size < 2:
        print(
            "[Warning] --cross_sample_scope=batch requires --batch_size >= 2; "
            "falling back to --cross_sample_scope=dataset."
        )
        args.cross_sample_scope = "dataset"
    if not args.image_resolution or args.image_resolution.lower() == "none":
        args.image_resolution = None

    # Deduplicate norm_modes preserving order.
    requested_modes: List[str] = list(dict.fromkeys(args.norm_modes))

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
    active_modes: List[str] = []
    for mode in requested_modes:
        if mode in ("post_norm", "pre_norm") and final_norm is None:
            print(f"[Warning] Final norm module not found for backbone={backbone}; skipping norm_mode='{mode}'.")
            continue
        active_modes.append(mode)
    if not active_modes:
        raise RuntimeError("No active norm_modes available to evaluate.")

    print(
        f"Resolved default padding_side={padding_side} | final_norm={final_norm_path} | "
        f"norm_modes={active_modes} | compute_centered={args.compute_centered} | "
        f"cross_sample_scope={args.cross_sample_scope} | eval subsets={args.subsets}"
    )

    overall_accs: Dict[str, GroupAccumulator] = {
        mode: GroupAccumulator(
            save_cross_layer_matrix=args.save_cross_layer_matrix,
            compute_centered=args.compute_centered,
            cross_sample_scope=args.cross_sample_scope,
        )
        for mode in active_modes
    }
    subset_accs: Dict[str, Dict[str, GroupAccumulator]] = {}
    per_sample_records: List[Dict] = []
    num_layers: Optional[int] = None

    use_autocast = device.type == "cuda" and dtype in (torch.bfloat16, torch.float16)

    captured_pre_norm: Dict[str, object] = {"tensor": None, "active": False}
    hook_handle = None
    if "pre_norm" in active_modes and final_norm is not None:
        def _capture_pre_norm_hook(_module, hook_args):
            if captured_pre_norm["active"] and hook_args and torch.is_tensor(hook_args[0]):
                captured_pre_norm["tensor"] = hook_args[0].detach()

        hook_handle = final_norm.register_forward_pre_hook(_capture_pre_norm_hook)

    try:
        with torch.inference_mode():
            for subset in args.subsets:
                loader, target_count = build_subset_loader(subset, args, model_args, data_args, collator)
                sub_mode_accs = {
                    mode: GroupAccumulator(
                        save_cross_layer_matrix=args.save_cross_layer_matrix,
                        compute_centered=args.compute_centered,
                        cross_sample_scope=args.cross_sample_scope,
                    )
                    for mode in active_modes
                }
                subset_accs[subset] = sub_mode_accs

                for batch_idx, batch in enumerate(tqdm(loader, desc=f"Eval [{subset}] ({target_count} samples)")):
                    model_inputs_dev = to_device(batch, device)
                    captured_pre_norm["tensor"] = None
                    captured_pre_norm["active"] = True
                    try:
                        with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_autocast):
                            output = model.encode_input(model_inputs_dev)
                    finally:
                        captured_pre_norm["active"] = False
                    pre_last = captured_pre_norm["tensor"]
                    captured_pre_norm["tensor"] = None

                    if not isinstance(output, tuple) or len(output) != 4:
                        raise RuntimeError(
                            f"Backbone {backbone!r} returned unsupported encode_input output; "
                            "expected (pooled_output, image_features, attention_matrix, output_hidden_states)."
                        )
                    _, image_features, attention_matrix, output_hidden_states = output
                    image_features = sanitize_fastvlm_image_features(image_features, backbone)
                    batch_padding_side = resolve_batch_padding_side(
                        model, processor, model_inputs_dev, backbone
                    )

                    # Extract raw hidden states once; reuse for raw and post_norm.
                    extracted_by_mode: Dict[str, List[Dict[str, torch.Tensor]]] = {}
                    raw_extracted = None
                    if "raw" in active_modes or "post_norm" in active_modes:
                        raw_extracted = extract_modality_tokens(
                            processor,
                            model_inputs_dev,
                            image_features,
                            attention_matrix,
                            output_hidden_states,
                            backbone,
                            padding_side=batch_padding_side,
                        )
                        if "raw" in active_modes:
                            extracted_by_mode["raw"] = raw_extracted
                        if "post_norm" in active_modes and final_norm is not None:
                            extracted_by_mode["post_norm"] = [
                                convert_item_to_post_norm(item, final_norm)
                                for item in raw_extracted
                            ]

                    if "pre_norm" in active_modes:
                        hs_tuple = getattr(output_hidden_states, "hidden_states", output_hidden_states)
                        if pre_last is None or pre_last.shape != hs_tuple[-1].shape:
                            raise RuntimeError(
                                f"pre_norm hook mismatch: captured={None if pre_last is None else tuple(pre_last.shape)}, "
                                f"expected={tuple(hs_tuple[-1].shape)}"
                            )
                        pre_hs = tuple(hs_tuple[:-1]) + (pre_last,)
                        extracted_by_mode["pre_norm"] = extract_modality_tokens(
                            processor,
                            model_inputs_dev,
                            image_features,
                            attention_matrix,
                            pre_hs,
                            backbone,
                            padding_side=batch_padding_side,
                        )

                    for mode in active_modes:
                        for sample_i, item in enumerate(extracted_by_mode[mode]):
                            sample_cos = compute_sample_layer_cosines(item)

                            if num_layers is None:
                                num_layers = sample_cos["num_layers"]
                            elif sample_cos["num_layers"] != num_layers:
                                raise RuntimeError(
                                    f"Inconsistent layer count: expected {num_layers}, got {sample_cos['num_layers']}"
                                )

                            batch_key = (subset, batch_idx)
                            kept = sub_mode_accs[mode].add_sample(
                                sample_cos,
                                require_both=args.require_both_modalities,
                                batch_key=batch_key,
                            )
                            overall_accs[mode].add_sample(
                                sample_cos,
                                require_both=args.require_both_modalities,
                                batch_key=batch_key,
                            )

                            if kept and args.save_per_sample:
                                per_sample_records.append(
                                    {
                                        "subset": subset,
                                        "norm_mode": mode,
                                        "batch_idx": batch_idx,
                                        "sample_idx": sample_i,
                                        "side": args.side,
                                        "num_image_tokens": sample_cos["num_image_tokens"],
                                        "num_text_tokens": sample_cos["num_text_tokens"],
                                        "img_to_eos_same": (
                                            sample_cos["img_to_eos_same"].detach().clone().cpu()
                                            if sample_cos["img_to_eos_same"] is not None
                                            else None
                                        ),
                                        "txt_to_eos_same": (
                                            sample_cos["txt_to_eos_same"].detach().clone().cpu()
                                            if sample_cos["txt_to_eos_same"] is not None
                                            else None
                                        ),
                                        "img_to_eos_next": (
                                            sample_cos["img_to_eos_next"].detach().clone().cpu()
                                            if sample_cos["img_to_eos_next"] is not None
                                            else None
                                        ),
                                        "txt_to_eos_next": (
                                            sample_cos["txt_to_eos_next"].detach().clone().cpu()
                                            if sample_cos["txt_to_eos_next"] is not None
                                            else None
                                        ),
                                    }
                                )

                    captured_pre_norm["tensor"] = None
                    del (
                        output,
                        image_features,
                        attention_matrix,
                        output_hidden_states,
                        extracted_by_mode,
                        raw_extracted,
                        pre_last,
                        model_inputs_dev,
                    )
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
    finally:
        if hook_handle is not None:
            hook_handle.remove()

    if num_layers is None:
        raise RuntimeError("No samples were processed.")

    summary = {
        "config": {
            "model_name": args.model_name,
            "checkpoint_path": args.checkpoint_path,
            "model_backbone": backbone,
            "lora": args.lora,
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "final_norm_module": final_norm_path,
            "norm_modes": active_modes,
            "compute_centered": args.compute_centered,
            "cross_sample_scope": args.cross_sample_scope,
            "dataset_name": args.dataset_name,
            "subsets": args.subsets,
            "dataset_split": args.dataset_split,
            "side": args.side,
            "tgt_prefix_mod": args.tgt_prefix_mod,
            "image_resolution": args.image_resolution,
            "batch_size": args.batch_size,
            "max_batches": args.max_batches,
            "max_samples": args.max_samples,
            "require_both_modalities": args.require_both_modalities,
            "seed": args.seed,
            "layer_indexing_note": (
                "layer_idx 0..L-1 follows extract_modality_tokens (excludes initial embedding layer)."
            ),
        },
        "num_layers": num_layers,
        "overall": {mode: acc.to_dict() for mode, acc in overall_accs.items()},
        "per_subset": {
            subset_name: {mode: acc.to_dict() for mode, acc in mode_accs.items()}
            for subset_name, mode_accs in subset_accs.items()
        },
    }

    prefix = Path(args.output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = Path(f"{prefix}.json")
    csv_path = Path(f"{prefix}.csv")

    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    save_csv(csv_path, summary)

    if args.save_per_sample:
        pt_path = Path(f"{prefix}_per_sample.pt")
        torch.save(per_sample_records, pt_path)
        print(f"Saved per-sample tensors: {pt_path}")

    for mode in active_modes:
        print_summary_table(
            f"OVERALL [{mode} | uncentered]",
            num_layers,
            summary["overall"][mode]["uncentered"],
        )
        print_cross_sample_table(
            f"OVERALL [{mode} | uncentered | scope={args.cross_sample_scope}]",
            num_layers,
            summary["overall"][mode]["uncentered"],
        )
        if args.compute_centered:
            print_summary_table(
                f"OVERALL [{mode} | centered]",
                num_layers,
                summary["overall"][mode]["centered"],
            )
            print_cross_sample_table(
                f"OVERALL [{mode} | centered | scope={args.cross_sample_scope}]",
                num_layers,
                summary["overall"][mode]["centered"],
            )

    print("\nPer-subset counts (uncentered):")
    first_mode = active_modes[0]
    for name, modes_data in summary["per_subset"].items():
        print(f"  {name}: {modes_data[first_mode]['uncentered']['counts']}")
    print(f"\nSaved JSON: {json_path}")
    print(f"Saved CSV : {csv_path}")


if __name__ == "__main__":
    main()
