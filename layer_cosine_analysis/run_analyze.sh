#!/usr/bin/env bash
set -euo pipefail

# ====== Model config ======
MODEL_NAME="raghavlite/B3_Qwen2_2B"
CHECKPOINT_PATH=""          # Để trống nếu là base/HF model; điền path nếu là LoRA checkpoint
MODEL_BACKBONE="qwen2_vl"   # llava_qwen2 | llava_onevision | qwen2_vl | qwen2_5_vl | qwen3_vl | internvl_chat
LORA="True"                 # True nếu load LoRA, False nếu base model
LORA_R=8                    # 8 cho B3_Qwen2, 64 cho student checkpoint
LORA_ALPHA=64

# Ví dụ student FastVLM checkpoint:
# MODEL_NAME="apple/FastVLM-0.5B"
# CHECKPOINT_PATH="training/<exp_dir>/checkpoint-epoch-0"
# MODEL_BACKBONE="llava_qwen2"
# LORA="True"
# LORA_R=64
# LORA_ALPHA=64

# ====== Eval subsets config ======
DATASET_NAME="TIGER-Lab/MMEB-eval"
DATASET_SPLIT="test"
IMAGE_DIR="eval_images/"
SUBSETS=(
  "ImageNet-1K"
  # "N24News"
  # "HatefulMemes"
  # "VOC2007"
  # "SUN397"
  # "Place365"
  # "ImageNet-A"
  # "ImageNet-R"
  # "ObjectNet"
  # "Country211"
)
SIDE="qry"                  # qry (image+text) | tgt
BATCH_SIZE=8
MAX_BATCHES=0               # 0 = chạy hết từng subset; >0 = giới hạn số batch mỗi subset
IMAGE_RESOLUTION=""

# ====== Analysis modes (chạy trong 1 lần forward duy nhất) ======
NORM_MODES=("raw" "post_norm" "pre_norm")
COMPUTE_CENTERED="True"     # Tính thêm dataset-centered cosine (khử outlier/common-mode)
CROSS_SAMPLE_SCOPE="dataset"  # batch (cặp i != j trong cùng batch) | dataset (toàn bộ cặp i != j)
OUTPUT_PREFIX="layer_cosine_analysis/results/b3_qwen2_2b_eval_cls"

# ====== Run ======
EXTRA_ARGS=()
if [[ -n "${CHECKPOINT_PATH}" ]]; then
  EXTRA_ARGS+=(--checkpoint_path "${CHECKPOINT_PATH}")
fi

python layer_cosine_analysis/analyze_layer_cosine.py \
  --model_name "${MODEL_NAME}" \
  --model_backbone "${MODEL_BACKBONE}" \
  --lora "${LORA}" \
  --lora_r "${LORA_R}" \
  --lora_alpha "${LORA_ALPHA}" \
  --pooling "eos" \
  --normalize "True" \
  --dataset_name "${DATASET_NAME}" \
  --subsets "${SUBSETS[@]}" \
  --dataset_split "${DATASET_SPLIT}" \
  --image_dir "${IMAGE_DIR}" \
  --image_resolution "${IMAGE_RESOLUTION}" \
  --side "${SIDE}" \
  --norm_modes "${NORM_MODES[@]}" \
  --compute_centered "${COMPUTE_CENTERED}" \
  --cross_sample_scope "${CROSS_SAMPLE_SCOPE}" \
  --batch_size "${BATCH_SIZE}" \
  --max_batches "${MAX_BATCHES}" \
  --require_both_modalities "True" \
  --seed 42 \
  --output_prefix "${OUTPUT_PREFIX}" \
  "${EXTRA_ARGS[@]}"
