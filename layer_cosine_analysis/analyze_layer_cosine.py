"""Analyze layer-wise cosine similarities between mean image/text tokens and EOS.

Uses ``src.criterions.utils.extract_modality_tokens`` to split hidden states
per layer into image tokens, text tokens, and the final valid (EOS) token, then
computes:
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

Layer index ``l = 0 .. L-1`` matches ``extract_modality_tokens``, which excludes
the initial token embedding layer (so ``l = 0`` is transformer block 1).
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Dict, List, Optional, Sequence

# Allow running from either repository root or inside layer_cosine_analysis/.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader, Subset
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
from src.single_wrapper import SingleCollator, SingleDataset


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


class CleanEvalCollator:
    """Collator for EvalDataset that outputs clean model inputs for all backbones."""

    def __init__(self, processor, model_args: ModelArguments, data_args: DataArguments):
        self.processor = processor
        self.model_args = model_args
        self.data_args = data_args
        self.process_fn = process_vlm_inputs_fns[model_args.model_backbone]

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

        images = []
        for img in raw_images:
            if isinstance(img, Image.Image) and img.mode != "RGB":
                filename = getattr(img, "filename", None)
                img = img.convert("RGB")
                if filename is not None:
                    img.filename = filename
            images.append(img)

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
    cfg_side = getattr(getattr(model.encoder, "config", None), "tokenizer_padding_side", None)
    if cfg_side in ("left", "right"):
        return cfg_side
    tok = getattr(processor, "tokenizer", processor)
    tok_side = getattr(tok, "padding_side", None)
    if tok_side in ("left", "right"):
        return tok_side
    return None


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


def build_dataloader(args, model_args: ModelArguments, data_args: DataArguments, processor):
    if args.dataset_mode == "train":
        if args.side not in {"qry", "pos", "both"}:
            raise ValueError("In --dataset_mode train, --side must be 'qry', 'pos', or 'both'")
        dataset = SingleDataset(data_args, model_args)
        collator = SingleCollator(
            processor=processor,
            model_args=model_args,
            data_args=data_args,
            training_args=None,
        )
    elif args.dataset_mode == "eval":
        if args.side == "qry":
            text_field, img_field = "qry_text", "qry_img_path"
        elif args.side == "tgt":
            text_field, img_field = "tgt_text", "tgt_img_path"
        else:
            raise ValueError("In --dataset_mode eval, --side must be 'qry' or 'tgt'")
        datasets = [
            EvalDataset(
                data_args=data_args,
                model_args=model_args,
                subset=subset,
                text_field=text_field,
                img_path_field=img_field,
            )
            for subset in data_args.subset_name
        ]
        dataset = datasets[0] if len(datasets) == 1 else ConcatDataset(datasets)
        collator = CleanEvalCollator(processor=processor, model_args=model_args, data_args=data_args)
    else:
        raise ValueError(f"Unknown dataset_mode: {args.dataset_mode}")

    total_len = len(dataset)
    if total_len == 0:
        raise ValueError("Dataset is empty.")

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
    """Compute same-layer and next-layer-EOS cosines for a single sample.

    Expected shapes from ``extract_modality_tokens``:
      - item["image"]:      [L, N_v, D]
      - item["text"]:       [L, N_t, D]
      - item["last_token"]: [L, D]
    """
    eos = item["last_token"].float()  # [L, D]
    num_layers = eos.size(0)
    eos_norm = F.normalize(eos, p=2, dim=-1, eps=eps)

    img_tokens = item["image"]  # [L, N_v, D]
    txt_tokens = item["text"]   # [L, N_t, D]

    has_img = img_tokens.size(1) > 0
    has_txt = txt_tokens.size(1) > 0

    img_norm = None
    txt_norm = None

    out: Dict[str, Optional[torch.Tensor]] = {
        "num_layers": num_layers,
        "num_image_tokens": int(img_tokens.size(1)),
        "num_text_tokens": int(txt_tokens.size(1)),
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
        img_norm = F.normalize(img_mean, p=2, dim=-1, eps=eps)
        img_eos_mat = img_norm @ eos_norm.T  # [L, L]: entry (l, k) = cos(mean_img[l], eos[k])
        out["img_to_eos_matrix"] = img_eos_mat
        out["img_to_eos_same"] = img_eos_mat.diagonal(offset=0)
        if num_layers > 1:
            out["img_to_eos_next"] = img_eos_mat.diagonal(offset=1)

    if has_txt:
        txt_mean = txt_tokens.float().mean(dim=1)  # [L, D]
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


def print_summary_table(summary: Dict) -> None:
    num_layers = summary["num_layers"]
    m = summary["metrics"]
    img_same = m["img_to_eos_same"]["mean"]
    txt_same = m["txt_to_eos_same"]["mean"]
    img_next = m["img_to_eos_next"]["mean"]
    txt_next = m["txt_to_eos_next"]["mean"]
    img_txt = m["img_to_txt_same"]["mean"]
    eos_next = m["eos_to_eos_next"]["mean"]

    print("\nLayer-wise Cosine Similarity Summary (layer 0 = transformer block 1):")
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


def save_csv(csv_path: Path, summary: Dict) -> None:
    num_layers = summary["num_layers"]
    m = summary["metrics"]

    def _get(metric_name: str, stat: str, idx: int):
        values = m[metric_name][stat]
        if values is None or idx >= len(values):
            return ""
        return f"{values[idx]:.6f}"

    fieldnames = [
        "layer_idx",
        "next_eos_layer_idx",
        "img_to_eos_same_mean",
        "img_to_eos_same_std",
        "txt_to_eos_same_mean",
        "txt_to_eos_same_std",
        "img_to_eos_next_mean",
        "img_to_eos_next_std",
        "txt_to_eos_next_mean",
        "txt_to_eos_next_std",
        "img_to_txt_same_mean",
        "img_to_txt_same_std",
        "eos_to_eos_next_mean",
        "eos_to_eos_next_std",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for l in range(num_layers):
            writer.writerow(
                {
                    "layer_idx": l,
                    "next_eos_layer_idx": l + 1 if l + 1 < num_layers else "",
                    "img_to_eos_same_mean": _get("img_to_eos_same", "mean", l),
                    "img_to_eos_same_std": _get("img_to_eos_same", "std", l),
                    "txt_to_eos_same_mean": _get("txt_to_eos_same", "mean", l),
                    "txt_to_eos_same_std": _get("txt_to_eos_same", "std", l),
                    "img_to_eos_next_mean": _get("img_to_eos_next", "mean", l),
                    "img_to_eos_next_std": _get("img_to_eos_next", "std", l),
                    "txt_to_eos_next_mean": _get("txt_to_eos_next", "mean", l),
                    "txt_to_eos_next_std": _get("txt_to_eos_next", "std", l),
                    "img_to_txt_same_mean": _get("img_to_txt_same", "mean", l),
                    "img_to_txt_same_std": _get("img_to_txt_same", "std", l),
                    "eos_to_eos_next_mean": _get("eos_to_eos_next", "mean", l),
                    "eos_to_eos_next_std": _get("eos_to_eos_next", "std", l),
                }
            )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compute layer-wise cosine similarity between mean image/text tokens and EOS."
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
        help="Backbone name (e.g. llava_qwen2, qwen2_vl, qwen2_5_vl, qwen3_vl, llava_onevision, internvl_chat)",
    )
    parser.add_argument("--model_type", default=None, help="Optional HF model_type override")
    parser.add_argument("--lora", type=str2bool, default=False, help="Whether to load LoRA weights")
    parser.add_argument("--lora_r", type=int, default=64)
    parser.add_argument("--lora_alpha", type=int, default=64)
    parser.add_argument("--pooling", default="eos")
    parser.add_argument("--normalize", type=str2bool, default=True)
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "bf16", "float16", "fp16", "float32", "fp32"])
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")

    # Dataset options
    parser.add_argument(
        "--dataset_mode",
        default="train",
        choices=["train", "eval"],
        help="'train' uses SingleDataset (MMEB-train / Flickr30k); 'eval' uses EvalDataset (MMEB-eval)",
    )
    parser.add_argument("--dataset_name", default="TIGER-Lab/MMEB-train")
    parser.add_argument(
        "--subsets",
        nargs="+",
        default=["ImageNet_1K", "N24News", "HatefulMemes", "VOC2007", "SUN397"],
        help="List of MMEB subsets (ignored for Flickr30k)",
    )
    parser.add_argument("--dataset_split", default="original", help="'original' for MMEB-train, 'test' for MMEB-eval/Flickr30k")
    parser.add_argument("--image_dir", default="vlm2vec_train/MMEB-train")
    parser.add_argument("--annotation_file", default=None, help="Optional Flickr30k CSV path")
    parser.add_argument("--image_resolution", default="low", help="low | mid | high | tiny | none")
    parser.add_argument("--max_len", type=int, default=None)
    parser.add_argument("--percent_data", type=float, default=1.0)
    parser.add_argument(
        "--side",
        default="qry",
        choices=["qry", "pos", "both", "tgt"],
        help="Input side to analyze ('qry'/'pos'/'both' for train mode; 'qry'/'tgt' for eval mode)",
    )

    # Inference & output options
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_batches", type=int, default=10, help="0 = run all batches")
    parser.add_argument("--max_samples", type=int, default=0, help="0 = no sample cap")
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
        default="layer_cosine_analysis/results/layer_cosine",
        help="Output path prefix; writes <prefix>.json and <prefix>.csv",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch_size must be >= 1")
    if args.image_resolution and args.image_resolution.lower() == "none":
        args.image_resolution = None

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device(args.device)
    dtype = resolve_dtype(args.dtype, device)

    # Auto-detect backbone if not provided.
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
        annotation_file=args.annotation_file,
        image_resolution=args.image_resolution,
        max_len=args.max_len,
        percent_data=args.percent_data,
    )

    processor = safe_load_processor(model_args, data_args)
    loader, total_samples = build_dataloader(args, model_args, data_args, processor)

    print(
        f"Loading model: {args.model_name} "
        f"(checkpoint={args.checkpoint_path}, backbone={backbone}, lora={args.lora}, dtype={dtype})"
    )
    model = MMEBModel.load(model_args, is_trainable=False)
    model = model.to(device=device, dtype=dtype).eval()
    padding_side = resolve_padding_side(model, processor)
    print(f"Resolved padding_side={padding_side} | samples_to_infer={total_samples}")

    stats = {
        "img_to_eos_same": RunningTensorStats(),
        "txt_to_eos_same": RunningTensorStats(),
        "img_to_eos_next": RunningTensorStats(),
        "txt_to_eos_next": RunningTensorStats(),
        "img_to_txt_same": RunningTensorStats(),
        "eos_to_eos_next": RunningTensorStats(),
        "img_to_eos_matrix": RunningTensorStats(),
        "txt_to_eos_matrix": RunningTensorStats(),
    }

    num_layers: Optional[int] = None
    total_seen = 0
    skipped_missing_modality = 0
    per_sample_records: List[Dict] = []

    sides = ("qry", "pos") if (args.dataset_mode == "train" and args.side == "both") else (args.side,)
    use_autocast = device.type == "cuda" and dtype in (torch.bfloat16, torch.float16)

    with torch.inference_mode():
        for batch_idx, batch in enumerate(tqdm(loader, desc="Infer layer cosines")):
            for side in sides:
                model_inputs = batch[side] if args.dataset_mode == "train" else batch
                encoded_dirs = batch.get("encoded_dir") if isinstance(batch, Mapping) else None
                model_inputs_dev = to_device(model_inputs, device)

                with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_autocast):
                    output = model.encode_input(model_inputs_dev)

                if not isinstance(output, tuple) or len(output) != 4:
                    raise RuntimeError(
                        f"Backbone {backbone!r} returned unsupported encode_input output; "
                        "expected (pooled_output, image_features, attention_matrix, output_hidden_states)."
                    )
                _, image_features, attention_matrix, output_hidden_states = output

                extracted = extract_modality_tokens(
                    processor,
                    model_inputs_dev,
                    image_features,
                    attention_matrix,
                    output_hidden_states,
                    backbone,
                    padding_side=padding_side,
                )

                for sample_i, item in enumerate(extracted):
                    total_seen += 1
                    sample_cos = compute_sample_layer_cosines(item)

                    if num_layers is None:
                        num_layers = sample_cos["num_layers"]
                    elif sample_cos["num_layers"] != num_layers:
                        raise RuntimeError(
                            f"Inconsistent layer count: expected {num_layers}, got {sample_cos['num_layers']}"
                        )

                    has_img = sample_cos["num_image_tokens"] > 0
                    has_txt = sample_cos["num_text_tokens"] > 0
                    if args.require_both_modalities and not (has_img and has_txt):
                        skipped_missing_modality += 1
                        continue

                    for key in (
                        "img_to_eos_same",
                        "txt_to_eos_same",
                        "img_to_eos_next",
                        "txt_to_eos_next",
                        "img_to_txt_same",
                        "eos_to_eos_next",
                    ):
                        if sample_cos[key] is not None:
                            stats[key].update(sample_cos[key])

                    if args.save_cross_layer_matrix:
                        if sample_cos["img_to_eos_matrix"] is not None:
                            stats["img_to_eos_matrix"].update(sample_cos["img_to_eos_matrix"])
                        if sample_cos["txt_to_eos_matrix"] is not None:
                            stats["txt_to_eos_matrix"].update(sample_cos["txt_to_eos_matrix"])

                    if args.save_per_sample:
                        record = {
                            "batch_idx": batch_idx,
                            "sample_idx": sample_i,
                            "side": side,
                            "encoded_dir": encoded_dirs[sample_i] if encoded_dirs else None,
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
                        per_sample_records.append(record)

                del output, image_features, attention_matrix, output_hidden_states, extracted, model_inputs_dev
                if device.type == "cuda":
                    torch.cuda.empty_cache()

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
            "dataset_mode": args.dataset_mode,
            "dataset_name": args.dataset_name,
            "subsets": args.subsets,
            "dataset_split": args.dataset_split,
            "side": args.side,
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
        "counts": {
            "total_seen": total_seen,
            "skipped_missing_modality": skipped_missing_modality,
            "img_samples": stats["img_to_eos_same"].count,
            "txt_samples": stats["txt_to_eos_same"].count,
            "both_modalities_samples": stats["img_to_txt_same"].count,
        },
        "metrics": {
            key: {
                "count": stats[key].count,
                "mean": stats[key].mean_list(),
                "std": stats[key].std_list(),
            }
            for key in (
                "img_to_eos_same",
                "txt_to_eos_same",
                "img_to_eos_next",
                "txt_to_eos_next",
                "img_to_txt_same",
                "eos_to_eos_next",
            )
        },
    }

    if args.save_cross_layer_matrix:
        summary["cross_layer_matrices"] = {
            "description": "Entry [l][k] = mean over samples of cos(mean_modality_tokens[l], eos[k]).",
            "img_to_eos_mean": stats["img_to_eos_matrix"].mean_list(),
            "txt_to_eos_mean": stats["txt_to_eos_matrix"].mean_list(),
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

    print_summary_table(summary)
    print(f"\nCounts: {summary['counts']}")
    print(f"Saved JSON: {json_path}")
    print(f"Saved CSV : {csv_path}")


if __name__ == "__main__":
    main()
