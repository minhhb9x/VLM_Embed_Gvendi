"""Measure InfoNCE gradient G-Vendi, raw gradient eRank, and EOS eRank on MMEB-eval.

Run from the root of VLM_Embed_Gvendi. Loads any specified MMEB model (HF repo,
base/merged model, or LoRA checkpoint) and evaluates on MMEB-eval subsets using
the same dataset format and prefix settings as ``eval.sh`` / ``eval_mmeb.py``.
Gradient vectors are projected one anchor at a time without materializing a
dense [batch, parameters] matrix.
"""
import argparse
from collections import Counter
from collections.abc import Mapping
import json
import math
import os
from pathlib import Path
import random
from typing import Dict, List, Optional, Tuple

from datasets import load_dataset
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoConfig

from src.arguments import DataArguments, ModelArguments
from src.data.dataset.mmeb_dataset import process_image
from src.model.model import MMEBModel
from src.model.processor import (
    GME,
    INTERN_VL3,
    LLAVA_QWEN2,
    LLAVA_QWEN2_OLD,
    PHI3V,
    VLM_IMAGE_TOKENS,
    get_backbone_name,
    load_processor,
    process_vlm_inputs_fns,
)

POS_MOD_CLASS_LABEL = "Represent the class label: "
POS_MOD_IMAGE_CAPTION = "Represent the image caption: "
POS_MOD_ANSWER = "Represent the answer: "

POS_MOD_DICT = {
    "ImageNet-1K": POS_MOD_CLASS_LABEL,
    "ImageNet_1K": POS_MOD_CLASS_LABEL,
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


def str2bool(value) -> bool:
    if isinstance(value, bool):
        return value
    lowered = str(value).strip().lower()
    if lowered in {"1", "true", "t", "yes", "y"}:
        return True
    if lowered in {"0", "false", "f", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean value, got: {value!r}")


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


def to_device(obj, device):
    if torch.is_tensor(obj):
        return obj.to(device)
    if isinstance(obj, Mapping):
        return {k: to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(to_device(v, device) for v in obj)
    if hasattr(obj, "to") and callable(obj.to):
        return obj.to(device)
    return obj


def safe_load_processor(model_args: ModelArguments, data_args: DataArguments):
    try:
        return load_processor(model_args, data_args)
    except Exception as exc:
        if model_args.checkpoint_path:
            print(
                f"[Warning] Failed to load processor from checkpoint_path ({exc}); "
                f"falling back to model_name={model_args.model_name}"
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


def _extract_positive_target(row) -> Tuple[str, str]:
    """Return the ground-truth positive (tgt_text[0], tgt_img_path[0]) from MMEB-eval."""
    tgt_text = row["tgt_text"]
    tgt_img_path = row["tgt_img_path"]
    if isinstance(tgt_text, list):
        pos_text = tgt_text[0] if tgt_text else ""
    else:
        pos_text = tgt_text or ""
    if isinstance(tgt_img_path, list):
        pos_img_path = tgt_img_path[0] if tgt_img_path else ""
    else:
        pos_img_path = tgt_img_path or ""
    return pos_text or "", pos_img_path or ""


class MMEBEvalPairDataset(Dataset):
    """Paired (query, ground-truth positive) dataset built from MMEB-eval subsets."""

    def __init__(self, data_args: DataArguments, model_args: ModelArguments):
        self.data_args = data_args
        self.model_args = model_args
        self.backbone = model_args.model_backbone
        self.records: List[Dict[str, str]] = []
        self.subset_indices: Dict[str, List[int]] = {}

        for subset in data_args.subset_name:
            eval_data = load_dataset(
                data_args.dataset_name,
                subset,
                split=data_args.dataset_split,
            )
            if (
                subset in ("WebQA", "EDIS")
                and "qry_text" in eval_data.column_names
                and self.backbone in (LLAVA_QWEN2, LLAVA_QWEN2_OLD)
            ):
                eval_data = eval_data.map(
                    lambda x: {"qry_text": x["qry_text"].replace("<|image_1|>", "").strip()}
                )

            mod_instruction = (
                POS_MOD_DICT.get(subset, "") if data_args.tgt_prefix_mod else ""
            )
            idxs: List[int] = []
            for row in eval_data:
                qry_text = row["qry_text"] or ""
                qry_img_path = row["qry_img_path"] or ""
                pos_text, pos_img_path = _extract_positive_target(row)
                if mod_instruction:
                    pos_text = f"{mod_instruction}{pos_text}"
                if (not qry_text and not qry_img_path) or (not pos_text and not pos_img_path):
                    continue
                idxs.append(len(self.records))
                self.records.append(
                    {
                        "subset": subset,
                        "qry_text": qry_text,
                        "qry_img_path": qry_img_path,
                        "pos_text": pos_text,
                        "pos_img_path": pos_img_path,
                    }
                )
            self.subset_indices[subset] = idxs
            print(
                f"Loaded eval subset {subset} ({len(idxs)} pairs) "
                f"| tgt_prefix_mod={bool(mod_instruction)}"
            )

    def __len__(self) -> int:
        return len(self.records)

    def _get_image(self, img_path: str):
        if not img_path:
            return None
        full_img_path = os.path.join(self.data_args.image_dir, img_path)
        if self.backbone == INTERN_VL3:
            return full_img_path
        with Image.open(full_img_path) as raw_img:
            image = raw_img.convert("RGB")
        width, height = image.size
        min_size = 16
        if width < min_size or height < min_size:
            new_w, new_h = max(width, min_size), max(height, min_size)
            canvas = Image.new("RGB", (new_w, new_h), (0, 0, 0))
            canvas.paste(image, ((new_w - width) // 2, (new_h - height) // 2))
            image = canvas
        if self.backbone != PHI3V and self.data_args.image_resolution:
            image = process_image(image, self.data_args.image_resolution)
        setattr(image, "filename", full_img_path)
        return image

    def __getitem__(self, idx: int) -> Dict[str, object]:
        rec = self.records[idx]
        qry_text = rec["qry_text"]
        pos_text = rec["pos_text"]
        if self.backbone != PHI3V:
            qry_text = qry_text.replace(VLM_IMAGE_TOKENS[PHI3V], VLM_IMAGE_TOKENS[self.backbone])
            pos_text = pos_text.replace(VLM_IMAGE_TOKENS[PHI3V], VLM_IMAGE_TOKENS[self.backbone])
        return {
            "subset": rec["subset"],
            "qry_text": qry_text,
            "qry_image": self._get_image(rec["qry_img_path"]),
            "pos_text": pos_text,
            "pos_image": self._get_image(rec["pos_img_path"]),
        }


class EvalPairCollator:
    """Collate (query, positive) eval pairs into clean backbone-specific model inputs."""

    def __init__(self, processor, model_args: ModelArguments, data_args: DataArguments):
        self.processor = processor
        self.model_args = model_args
        self.data_args = data_args
        self.backbone = model_args.model_backbone
        self.process_fn = process_vlm_inputs_fns[self.backbone]

    def _process_side(self, texts: List[str], raw_images: List[object]):
        if self.backbone == INTERN_VL3:
            images = [
                [img] if isinstance(img, str) and img else ([img.filename] if img is not None else None)
                for img in raw_images
            ]
            return self.process_fn(
                {"text": texts, "images": images},
                processor=self.processor,
                max_length=self.data_args.max_len,
            )
        if self.backbone in (LLAVA_QWEN2, LLAVA_QWEN2_OLD):
            return self.process_fn(
                {"text": texts, "images": raw_images},
                processor=self.processor,
            )
        return self.process_fn(
            {"text": texts, "images": raw_images},
            processor=self.processor,
            max_length=self.data_args.max_len,
        )

    def __call__(self, examples: List[Dict[str, object]]) -> Dict[str, object]:
        qry_texts = [e["qry_text"] for e in examples]
        qry_images = [e["qry_image"] for e in examples]
        pos_texts = [e["pos_text"] for e in examples]
        pos_images = [e["pos_image"] for e in examples]
        return {
            "qry": self._process_side(qry_texts, qry_images),
            "pos": self._process_side(pos_texts, pos_images),
            "subsets": [e["subset"] for e in examples],
        }


def build_eval_batches(
    dataset: MMEBEvalPairDataset,
    batch_size: int,
    max_batches: int,
    seed: int,
) -> List[List[int]]:
    """Build deterministic single-subset batches sampled round-robin across subsets."""
    rng = random.Random(seed)
    per_subset_batches: Dict[str, List[List[int]]] = {}
    for subset, idxs in dataset.subset_indices.items():
        shuffled = list(idxs)
        rng.shuffle(shuffled)
        n_full = len(shuffled) // batch_size
        if n_full == 0:
            print(
                f"[Warning] Subset {subset!r} has only {len(shuffled)} samples "
                f"(< batch_size={batch_size}); skipping."
            )
            continue
        per_subset_batches[subset] = [
            shuffled[i * batch_size : (i + 1) * batch_size]
            for i in range(n_full)
        ]

    if not per_subset_batches:
        raise ValueError(
            f"Not enough samples in any subset for a complete batch of size {batch_size}."
        )

    selected_batches: List[List[int]] = []
    subset_names = list(per_subset_batches.keys())
    cursor = {s: 0 for s in subset_names}
    while len(selected_batches) < max_batches:
        progressed = False
        for subset in subset_names:
            if len(selected_batches) >= max_batches:
                break
            batches_s = per_subset_batches[subset]
            if cursor[subset] < len(batches_s):
                selected_batches.append(batches_s[cursor[subset]])
                cursor[subset] += 1
                progressed = True
        if not progressed:
            break
    return selected_batches


def find_llm_layers(model: MMEBModel) -> Tuple[str, nn.ModuleList]:
    """Locate the language model's decoder layers ModuleList across VLM backbones."""
    root = model.encoder
    while hasattr(root, "get_base_model") and callable(root.get_base_model):
        base = root.get_base_model()
        if base is root:
            break
        root = base

    candidate_paths = (
        ("model", "language_model", "model", "layers"),
        ("model", "language_model", "layers"),
        ("language_model", "model", "layers"),
        ("language_model", "layers"),
        ("model", "layers"),
        ("layers",),
    )
    for path in candidate_paths:
        cur = root
        found = True
        for attr in path:
            if not hasattr(cur, attr):
                found = False
                break
            cur = getattr(cur, attr)
        if found and isinstance(cur, nn.ModuleList) and len(cur) > 0:
            return ".".join(path), cur

    raise RuntimeError(
        f"Could not locate LLM decoder layers ModuleList on {type(root).__name__}"
    )


def select_grad_params(
    model: MMEBModel,
    num_layers: int,
    grad_params: str = "auto",
    expect_lora: bool = False,
) -> Tuple[List[nn.Parameter], str, List[int], str]:
    """Enable grads only on the last ``num_layers`` LLM decoder layers (LoRA or full)."""
    layers_path, llm_layers = find_llm_layers(model)
    total = len(llm_layers)
    if not 1 <= num_layers <= total:
        raise ValueError(f"num_layers must be in [1, {total}] (found {total} at {layers_path})")
    selected_indices = list(range(total - num_layers, total))

    model.requires_grad_(False)
    lora_params: List[nn.Parameter] = []
    all_params: List[nn.Parameter] = []
    seen_ids = set()
    for layer_idx in selected_indices:
        for name, param in llm_layers[layer_idx].named_parameters():
            if not param.is_floating_point() or id(param) in seen_ids:
                continue
            seen_ids.add(id(param))
            all_params.append(param)
            if "lora" in name.lower():
                lora_params.append(param)

    if grad_params == "lora":
        if not lora_params:
            raise RuntimeError(
                f"No LoRA/DoRA parameters in {layers_path} layers {selected_indices}. "
                "Use --grad_params auto or --grad_params all for non-LoRA/merged models."
            )
        chosen, mode = lora_params, "lora"
    elif grad_params == "all":
        chosen, mode = all_params, "all"
    elif grad_params == "auto":
        if lora_params:
            chosen, mode = lora_params, "lora"
        else:
            chosen, mode = all_params, "all"
            if expect_lora:
                print(
                    "[Warning] --lora=True but no LoRA adapters found in model "
                    "(adapters may have been merged on load). Falling back to grad_params='all'; "
                    "ensure all compared models use the same grad_param_mode."
                )
    else:
        raise ValueError(f"Unsupported grad_params={grad_params!r}")

    if not chosen:
        raise RuntimeError(f"No parameters found in {layers_path} layers {selected_indices}")

    for param in chosen:
        param.requires_grad_(True)

    print(
        f"Grad params ({mode}) in {layers_path}{selected_indices} "
        f"| parameters: {sum(p.numel() for p in chosen):,}"
    )
    return chosen, mode, selected_indices, layers_path


class RademacherProjection:
    """Fixed projection in canonical flattened-parameter blocks; no full gradient vector."""

    def __init__(self, proj_dim=512, block_size=4096, seed=42):
        self.proj_dim = proj_dim
        self.block_size = block_size
        self.seed = seed

    @torch.no_grad()
    def __call__(self, gradients):
        if not gradients:
            raise ValueError("Empty gradients")
        device = gradients[0].device
        out = torch.zeros(self.proj_dim, device=device, dtype=torch.float32)
        rng = torch.Generator(device=device)
        pending, filled, block_start = [], 0, 0

        def project_block(block, start):
            rng.manual_seed(self.seed + start)
            signs = torch.randint(
                0, 2, (block.numel(), self.proj_dim),
                device=device, generator=rng, dtype=torch.int8,
            ).float().mul_(2).sub_(1)
            out.add_(block @ signs)

        for grad in gradients:
            flat = grad.detach().reshape(-1).float()
            offset = 0
            while offset < flat.numel():
                take = min(self.block_size - filled, flat.numel() - offset)
                pending.append(flat[offset:offset + take])
                filled += take
                offset += take
                if filled == self.block_size:
                    project_block(torch.cat(pending), block_start)
                    block_start += filled
                    pending, filled = [], 0

        if filled:
            project_block(torch.cat(pending), block_start)
        return out / math.sqrt(self.proj_dim)


def spectral_erank_and_spectrum(
    X: torch.Tensor,
    center: bool = False,
    tol: float = 1e-12,
) -> Tuple[float, torch.Tensor]:
    """Exact Shannon-entropy effective rank of PSD Gram matrix K = X X^T (Eq. 10).

    Uses float64 SVD singular values squared (lambda_i = sigma_i^2) with relative
    zero-eigenvalue filtering to avoid condition-number squaring noise.
    """
    if X.numel() == 0 or X.size(0) == 0:
        return 0.0, torch.empty(0, dtype=torch.float64)
    X64 = X.detach().to(dtype=torch.float64, device="cpu")
    if center:
        X64 = X64 - X64.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(X64)
    eigvals = s.pow(2)
    max_eig = eigvals.max().item()
    if max_eig <= 0.0:
        return 0.0, torch.empty(0, dtype=torch.float64)
    eigvals = eigvals[eigvals > tol * max_eig]
    probs = eigvals / eigvals.sum()
    erank = torch.exp(-(probs * torch.log(probs)).sum()).item()
    return erank, probs


def spectral_erank(X: torch.Tensor, center: bool = False, tol: float = 1e-12) -> float:
    erank, _ = spectral_erank_and_spectrum(X, center=center, tol=tol)
    return erank


def k_for_explained_variance(probs: torch.Tensor, threshold: float) -> int:
    if probs.numel() == 0:
        return 0
    cumsum = torch.cumsum(probs, dim=0)
    hits = torch.nonzero(cumsum >= threshold, as_tuple=False)
    return int(hits[0].item() + 1) if hits.numel() > 0 else int(probs.numel())


def mean_std(values: List[float]) -> Tuple[float, float]:
    if not values:
        return 0.0, 0.0
    t = torch.tensor(values, dtype=torch.float64)
    mean = t.mean().item()
    std = t.std(unbiased=True).item() if len(values) > 1 else 0.0
    return mean, std


def projected_batch_grads(
    losses: torch.Tensor,
    params: List[nn.Parameter],
    projector: RademacherProjection,
    zero_norm_tol: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, List[float], List[bool]]:
    """Per-anchor InfoNCE gradients, returning both L2-normalized and raw projections.

    Anchors whose raw gradient norm falls below ``zero_norm_tol`` (saturated InfoNCE
    samples dominated by bf16 rounding noise) are flagged in ``valid_mask`` and zeroed
    in ``norm_rows`` so normalization does not amplify noise into random unit vectors.
    """
    norm_rows, raw_rows, norms, valid_mask = [], [], [], []
    for i in range(losses.numel()):
        grads = torch.autograd.grad(
            losses[i], params,
            retain_graph=(i < losses.numel() - 1),
            create_graph=False,
            allow_unused=False,
        )
        raw_norm = torch.stack([g.detach().float().norm() for g in grads]).norm().item()
        raw_row = projector(grads).cpu()
        proj_norm = raw_row.norm().item()
        is_valid = (raw_norm > zero_norm_tol) and (proj_norm > 1e-8)
        if is_valid:
            norm_row = F.normalize(raw_row, dim=0, eps=1e-8)
        else:
            norm_row = torch.zeros_like(raw_row)
        norms.append(raw_norm)
        valid_mask.append(is_valid)
        raw_rows.append(raw_row)
        norm_rows.append(norm_row)
        del grads
    return torch.stack(norm_rows), torch.stack(raw_rows), norms, valid_mask


def encode_reps(model: MMEBModel, batch_inputs) -> torch.Tensor:
    out = model.encode_input(batch_inputs)
    return out[0] if isinstance(out, tuple) else out


def parse_args():
    parser = argparse.ArgumentParser(
        description="Measure InfoNCE gradient G-Vendi and EOS eRank on MMEB-eval."
    )
    # Model args (matching eval.sh / eval_mmeb.py)
    parser.add_argument("--model_name", required=True, help="HF model repo or local checkpoint path")
    parser.add_argument("--checkpoint_path", default=None, help="Optional separate LoRA checkpoint path")
    parser.add_argument("--model_backbone", default=None, help="Backbone name; auto-detected if omitted")
    parser.add_argument("--model_type", default=None, help="Optional HF model_type override for backbone detection")
    parser.add_argument("--lora", nargs="?", const=True, type=str2bool, default=True)
    parser.add_argument("--lora_r", type=int, default=64)
    parser.add_argument("--lora_alpha", type=int, default=64)
    parser.add_argument("--pooling", default="eos")
    parser.add_argument("--normalize", nargs="?", const=True, type=str2bool, default=True)
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        choices=["bfloat16", "bf16", "float16", "fp16", "float32", "fp32"],
    )

    # Eval dataset args (matching eval.sh / eval_mmeb.py)
    parser.add_argument("--dataset_name", default="TIGER-Lab/MMEB-eval")
    parser.add_argument(
        "--subset_name", "--subsets",
        dest="subset_name",
        nargs="+",
        default=["ImageNet-1K"],
    )
    parser.add_argument("--dataset_split", default="test")
    parser.add_argument("--image_dir", default="eval_images/")
    parser.add_argument("--image_resolution", default=None)
    parser.add_argument("--max_len", type=int, default=None)
    parser.add_argument("--tgt_prefix_mod", nargs="?", const=True, type=str2bool, default=True)

    # Measurement args
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_batches", type=int, default=5)
    parser.add_argument("--num_layers", type=int, default=1)
    parser.add_argument("--grad_params", default="auto", choices=["auto", "lora", "all"])
    parser.add_argument("--proj_dim", type=int, default=512)
    parser.add_argument("--proj_block_size", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="erank_results/model.json")

    args = parser.parse_args()
    if args.max_batches < 1 or args.batch_size < 2 or args.proj_block_size < 1:
        parser.error("max_batches >= 1, batch_size >= 2, proj_block_size >= 1 required")
    return args


def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    checkpoint_path = args.checkpoint_path or None
    model_backbone = args.model_backbone or None
    if not model_backbone:
        try:
            hf_config = AutoConfig.from_pretrained(args.model_name, trust_remote_code=True)
        except Exception:
            if checkpoint_path:
                hf_config = AutoConfig.from_pretrained(checkpoint_path, trust_remote_code=True)
            else:
                raise
        model_backbone = get_backbone_name(hf_config=hf_config, model_type=args.model_type)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = resolve_dtype(args.dtype, device)
    use_autocast = device.type == "cuda" and dtype in (torch.bfloat16, torch.float16)

    model_args = ModelArguments(
        model_name=args.model_name,
        model_type=args.model_type,
        checkpoint_path=checkpoint_path,
        model_backbone=model_backbone,
        lora=args.lora,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        pooling=args.pooling,
        normalize=args.normalize,
        teacher_backbone=model_backbone,
    )
    data_args = DataArguments(
        dataset_name=args.dataset_name,
        subset_name=args.subset_name,
        dataset_split=args.dataset_split,
        image_dir=args.image_dir,
        image_resolution=args.image_resolution or None,
        max_len=args.max_len,
        tgt_prefix_mod=args.tgt_prefix_mod,
    )

    print(
        f"Loading model={args.model_name} | checkpoint={checkpoint_path} "
        f"| backbone={model_backbone} | lora={args.lora} | dtype={dtype}"
    )
    processor = safe_load_processor(model_args, data_args)

    dataset = MMEBEvalPairDataset(data_args, model_args)
    selected_batches = build_eval_batches(
        dataset, batch_size=args.batch_size, max_batches=args.max_batches, seed=args.seed,
    )
    collator = EvalPairCollator(processor, model_args, data_args)
    loader = DataLoader(
        dataset,
        batch_sampler=selected_batches,
        collate_fn=collator,
        num_workers=0,
    )

    load_kwargs = {"processor": processor} if model_backbone == GME else {}
    # Keep LoRA adapters unmerged when requested so grad_params='lora' is preserved.
    keep_adapters = bool(args.lora and args.grad_params != "all")
    model = MMEBModel.load(model_args, is_trainable=keep_adapters, **load_kwargs)
    model = model.to(device=device, dtype=dtype).eval()
    params, grad_param_mode, selected_layers, layers_path = select_grad_params(
        model,
        args.num_layers,
        grad_params=args.grad_params,
        expect_lora=args.lora,
    )
    projector = RademacherProjection(args.proj_dim, args.proj_block_size, args.seed)

    embedding_modules = [
        (name, mod.weight.device)
        for name, mod in model.named_modules()
        if name.endswith("embed_tokens") and isinstance(mod, nn.Embedding)
    ]
    if embedding_modules:
        print("Token embedding device:", embedding_modules[0][1])

    projected_norm, projected_raw, embeddings = [], [], []
    batch_grams, raw_norms, anchor_losses, valid_flags = [], [], [], []
    batch_gvendi_list, batch_raw_erank_list, batch_eos_erank_list = [], [], []
    subset_counts: Counter = Counter()

    for step, batch in enumerate(tqdm(loader, desc="G-Vendi (MMEB-eval)")):
        qry = to_device(batch["qry"], device)
        pos = to_device(batch["pos"], device)
        subset_counts.update(batch["subsets"])
        if step == 0 and isinstance(qry, Mapping) and "input_ids" in qry:
            print("Input IDs device:", qry["input_ids"].device)

        with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_autocast):
            q = encode_reps(model, qry)
            p = encode_reps(model, pos)

        if q.size(0) != p.size(0):
            raise ValueError(f"Expected one positive per query, got q={q.size(0)} vs p={p.size(0)}")

        scores = model.compute_similarity(q, p).float() / args.temperature
        targets = torch.arange(q.size(0), device=scores.device)
        per_anchor_losses = F.cross_entropy(scores, targets, reduction="none")

        norm_rows, raw_rows, norms, valid_mask = projected_batch_grads(
            per_anchor_losses, params, projector
        )
        valid_idx = torch.tensor(valid_mask, dtype=torch.bool)
        q_cpu = q.detach().float().cpu()

        if int(valid_idx.sum().item()) >= 2:
            batch_gvendi_list.append(spectral_erank(norm_rows[valid_idx], center=False))
        batch_raw_erank_list.append(spectral_erank(raw_rows, center=False))
        batch_eos_erank_list.append(spectral_erank(q_cpu, center=True))

        batch_grams.append((norm_rows @ norm_rows.T).to(torch.float32))
        projected_norm.append(norm_rows)
        projected_raw.append(raw_rows)
        raw_norms.extend(norms)
        anchor_losses.extend(per_anchor_losses.detach().float().cpu().tolist())
        valid_flags.extend(valid_mask)
        embeddings.append(q_cpu)

        del qry, pos, q, p, scores, per_anchor_losses
        if device.type == "cuda":
            torch.cuda.empty_cache()

    gvendi_mean, gvendi_std = mean_std(batch_gvendi_list)
    raw_erank_mean, raw_erank_std = mean_std(batch_raw_erank_list)
    eos_erank_mean, eos_erank_std = mean_std(batch_eos_erank_list)

    G_norm = torch.cat(projected_norm)
    G_raw = torch.cat(projected_raw)
    E = torch.cat(embeddings)
    valid_tensor = torch.tensor(valid_flags, dtype=torch.bool)
    G_norm_valid = G_norm[valid_tensor]

    pooled_gvendi, grad_probs = spectral_erank_and_spectrum(G_norm_valid, center=False)
    pooled_raw_erank, raw_grad_probs = spectral_erank_and_spectrum(G_raw, center=False)
    pooled_eos, eos_probs = spectral_erank_and_spectrum(E, center=True)

    norms_t = torch.tensor(raw_norms, dtype=torch.float64)
    losses_t = torch.tensor(anchor_losses, dtype=torch.float64)
    zero_grad_frac = float((~valid_tensor).double().mean().item())

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tensor_path = out_path.with_suffix(".pt")
    torch.save(
        {
            "G_norm": G_norm,
            "G_raw": G_raw,
            "valid_mask": valid_tensor,
            "batch_grams": torch.stack(batch_grams),
            "grad_eigvals": grad_probs,
            "raw_grad_eigvals": raw_grad_probs,
            "eos_eigvals": eos_probs,
            "raw_norms": norms_t,
            "anchor_losses": losses_t,
            "selected_batches": selected_batches,
        },
        tensor_path,
    )

    result = {
        "model": checkpoint_path or args.model_name,
        "model_name": args.model_name,
        "checkpoint_path": checkpoint_path,
        "backbone": model_backbone,
        "lora": args.lora,
        "grad_param_mode": grad_param_mode,
        "grad_layers_path": layers_path,
        "selected_layers": selected_layers,
        "num_grad_params": sum(p.numel() for p in params),
        "dataset_name": args.dataset_name,
        "dataset_split": args.dataset_split,
        "tgt_prefix_mod": args.tgt_prefix_mod,
        "image_resolution": args.image_resolution or None,
        "batches": len(loader),
        "batch_size": args.batch_size,
        "samples": G_norm.size(0),
        "valid_grad_samples": int(valid_tensor.sum().item()),
        "zero_grad_fraction": zero_grad_frac,
        "num_layers": args.num_layers,
        "proj_dim": args.proj_dim,
        "gradient_gvendi": gvendi_mean,
        "gradient_gvendi_std": gvendi_std,
        "raw_gradient_erank": raw_erank_mean,
        "raw_gradient_erank_std": raw_erank_std,
        "eos_erank": eos_erank_mean,
        "eos_erank_std": eos_erank_std,
        "pooled_gradient_gvendi": pooled_gvendi,
        "pooled_raw_gradient_erank": pooled_raw_erank,
        "pooled_eos_erank": pooled_eos,
        "top1_variance_ratio_gradient": float(grad_probs[0].item()) if grad_probs.numel() else 0.0,
        "k_90_gradient": k_for_explained_variance(grad_probs, 0.90),
        "k_95_gradient": k_for_explained_variance(grad_probs, 0.95),
        "top1_variance_ratio_raw_gradient": float(raw_grad_probs[0].item()) if raw_grad_probs.numel() else 0.0,
        "k_90_raw_gradient": k_for_explained_variance(raw_grad_probs, 0.90),
        "k_95_raw_gradient": k_for_explained_variance(raw_grad_probs, 0.95),
        "per_batch_gradient_gvendi": batch_gvendi_list,
        "per_batch_raw_gradient_erank": batch_raw_erank_list,
        "per_batch_eos_erank": batch_eos_erank_list,
        "pooled_gradient_eigvals": grad_probs.tolist(),
        "pooled_raw_gradient_eigvals": raw_grad_probs.tolist(),
        "pooled_eos_eigvals": eos_probs.tolist(),
        "mean_raw_gradient_norm": float(norms_t.mean().item()),
        "median_raw_gradient_norm": float(norms_t.median().item()),
        "mean_anchor_loss": float(losses_t.mean().item()),
        "median_anchor_loss": float(losses_t.median().item()),
        "seed": args.seed,
        "subsets": args.subset_name,
        "subset_sample_counts": dict(subset_counts),
        "tensor_artifact": str(tensor_path),
    }
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        f"\nBatches={result['batches']} | batch_size={result['batch_size']} "
        f"| samples={result['samples']} (valid={result['valid_grad_samples']}, "
        f"zero_grad={zero_grad_frac:.1%}) | counts={result['subset_sample_counts']}"
    )
    print(
        f"Anchor loss (mean/med):      {result['mean_anchor_loss']:.4f} / {result['median_anchor_loss']:.4f} "
        f"| raw grad norm (mean/med): {result['mean_raw_gradient_norm']:.4e} / {result['median_raw_gradient_norm']:.4e}"
    )
    print(
        f"Batch-mean Gradient G-Vendi: {result['gradient_gvendi']:.4f} "
        f"+/- {result['gradient_gvendi_std']:.4f} "
        f"(pooled: {result['pooled_gradient_gvendi']:.4f}, k90={result['k_90_gradient']})"
    )
    print(
        f"Batch-mean Raw Grad eRank:   {result['raw_gradient_erank']:.4f} "
        f"+/- {result['raw_gradient_erank_std']:.4f} "
        f"(pooled: {result['pooled_raw_gradient_erank']:.4f}, k90={result['k_90_raw_gradient']})"
    )
    print(
        f"Batch-mean EOS eRank:        {result['eos_erank']:.4f} "
        f"+/- {result['eos_erank_std']:.4f} (pooled: {result['pooled_eos_erank']:.4f})"
    )
    print(f"Saved: {out_path} and {tensor_path}")


if __name__ == "__main__":
    main()