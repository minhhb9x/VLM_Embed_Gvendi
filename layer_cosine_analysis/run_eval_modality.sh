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

# ====== Eval subsets config (cùng SEED & MAX_QUERIES -> Teacher & Student eval đúng cùng tập mẫu) ======
DATASET_NAME="TIGER-Lab/MMEB-eval"
DATASET_SPLIT="test"
IMAGE_DIR="eval_images/"
SUBSETS=(
  "ImageNet-1K"
  # "OK-VQA"
  # "MSCOCO_i2t"
  # "MSCOCO_t2i"
)
MAX_QUERIES=200             # 0 = chạy hết subset; >0 = lấy cố định K query giống nhau giữa Teacher & Student
BATCH_SIZE=4
IMAGE_RESOLUTION="low"

# ====== Pooling & output config ======
LAYER_IDX=-1                # -1 = layer cuối (L-1), -2 = layer áp chót (L-2)
APPLY_FINAL_NORM="False"    # Chỉ tác dụng khi LAYER_IDX != -1
SAVE_EMBEDDINGS="True"      # Lưu vector pooled (eos, img, txt) ra <OUTPUT_PREFIX>_embeddings/<subset>.pt
REUSE_EMBEDDINGS="False"    # True = đọc lại embeddings đã lưu nếu có (không cần forward lại)
OUTPUT_PREFIX="layer_cosine_analysis/results/b3_qwen2_2b_modality_retrieval"

# ====== Run ======
EXTRA_ARGS=()
if [[ -n "${CHECKPOINT_PATH}" ]]; then
  EXTRA_ARGS+=(--checkpoint_path "${CHECKPOINT_PATH}")
fi

python layer_cosine_analysis/eval_modality_retrieval.py \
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
  --tgt_prefix_mod "True" \
  --layer_idx "${LAYER_IDX}" \
  --apply_final_norm "${APPLY_FINAL_NORM}" \
  --max_queries "${MAX_QUERIES}" \
  --shuffle "True" \
  --seed 42 \
  --batch_size "${BATCH_SIZE}" \
  --save_embeddings "${SAVE_EMBEDDINGS}" \
  --reuse_embeddings "${REUSE_EMBEDDINGS}" \
  --output_prefix "${OUTPUT_PREFIX}" \
  "${EXTRA_ARGS[@]}"
