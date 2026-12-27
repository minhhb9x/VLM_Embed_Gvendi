#!/usr/bin/env bash
set -euo pipefail

# ====== Model config (chỉ định model cần chạy tại đây) ======
MODEL_NAME="raghavlite/B3_Qwen2_2B"
CHECKPOINT_PATH=""          # Để trống nếu load trực tiếp từ MODEL_NAME; điền path nếu load LoRA checkpoint riêng
MODEL_BACKBONE="qwen2_vl"   # Để trống để tự nhận diện, hoặc: llava_qwen2 | llava_onevision | qwen2_vl | qwen2_5_vl | qwen3_vl | internvl_chat
LORA="True"                 # True nếu load LoRA, False nếu base/merged model
LORA_R=8                    # 8 cho B3_Qwen2, 64 cho student checkpoint
LORA_ALPHA=64

# Ví dụ student FastVLM checkpoint:
# MODEL_NAME="./training1/FastVLM-0.5B_base_16_eos_cls/checkpoint-epoch-0"
# CHECKPOINT_PATH=""
# MODEL_BACKBONE="llava_qwen2"
# LORA="True"
# LORA_R=64
# LORA_ALPHA=64

# Ví dụ base model không dùng LoRA (giống eval.sh):
# MODEL_NAME="OpenGVLab/InternVL3-14B-Instruct"
# CHECKPOINT_PATH=""
# MODEL_BACKBONE="internvl_chat"
# LORA="False"

# ====== Eval data config (giống eval.sh) ======
DATASET_NAME="TIGER-Lab/MMEB-eval"
DATASET_SPLIT="test"
IMAGE_DIR="eval_images/"
IMAGE_RESOLUTION=""         # Để trống = giống eval.sh; hoặc "low" / "mid" / "high" nếu thiếu VRAM
TGT_PREFIX_MOD="True"
SUBSETS=(
  "ImageNet-1K"
  # "N24News" "HatefulMemes" "VOC2007" "SUN397"
  # "Place365" "ImageNet-A" "ImageNet-R" "ObjectNet" "Country211"
  # "OK-VQA" "A-OKVQA" "DocVQA" "InfographicsVQA" "ChartQA" "Visual7W"
  # "ScienceQA" "VizWiz" "GQA" "TextVQA"
)

# ====== eRank / G-Vendi config ======
MAX_BATCHES=5
BATCH_SIZE=8
NUM_LAYERS=1
GRAD_PARAMS="auto"          # auto (dùng LoRA nếu có, không thì toàn bộ layer cuối) | lora | all
PROJ_DIM=512
PROJ_BLOCK_SIZE=4096
SEED=42

# ====== Output ======
RUN_SOURCE="${CHECKPOINT_PATH:-$MODEL_NAME}"
RUN_SOURCE="${RUN_SOURCE%/}"
BASE_NAME="$(basename "$RUN_SOURCE")"
PARENT_NAME="$(basename "$(dirname "$RUN_SOURCE")")"
if [[ "$BASE_NAME" == checkpoint* && "$PARENT_NAME" != "." && "$PARENT_NAME" != "/" ]]; then
  RUN_ID="${PARENT_NAME}_${BASE_NAME}"
else
  RUN_ID="$BASE_NAME"
fi
OUTPUT="erank_results/${RUN_ID}_b${MAX_BATCHES}_bs${BATCH_SIZE}_l${NUM_LAYERS}.json"

# ====== Run ======
CMD=(
  python measure_erank.py
  --model_name "${MODEL_NAME}"
  --lora "${LORA}"
  --lora_r "${LORA_R}"
  --lora_alpha "${LORA_ALPHA}"
  --pooling "eos"
  --normalize "True"
  --dataset_name "${DATASET_NAME}"
  --subset_name "${SUBSETS[@]}"
  --dataset_split "${DATASET_SPLIT}"
  --image_dir "${IMAGE_DIR}"
  --tgt_prefix_mod "${TGT_PREFIX_MOD}"
  --max_batches "${MAX_BATCHES}"
  --batch_size "${BATCH_SIZE}"
  --num_layers "${NUM_LAYERS}"
  --grad_params "${GRAD_PARAMS}"
  --proj_dim "${PROJ_DIM}"
  --proj_block_size "${PROJ_BLOCK_SIZE}"
  --seed "${SEED}"
  --output "${OUTPUT}"
)

if [[ -n "${CHECKPOINT_PATH}" ]]; then
  CMD+=(--checkpoint_path "${CHECKPOINT_PATH}")
fi
if [[ -n "${MODEL_BACKBONE}" ]]; then
  CMD+=(--model_backbone "${MODEL_BACKBONE}")
fi
if [[ -n "${IMAGE_RESOLUTION}" ]]; then
  CMD+=(--image_resolution "${IMAGE_RESOLUTION}")
fi

"${CMD[@]}"
