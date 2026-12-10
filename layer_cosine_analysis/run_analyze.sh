#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash layer_cosine_analysis/run_analyze.sh <preset> [checkpoint_or_model] [max_batches] [batch_size]
#
# Presets:
#   fastvlm      : apple/FastVLM-0.5B + LoRA checkpoint (pass checkpoint path as arg 2)
#   fastvlm_base : apple/FastVLM-0.5B (no LoRA)
#   llava_ov     : llava-hf/llava-onevision-qwen2-0.5b-ov-hf (+ optional LoRA checkpoint as arg 2)
#   qwen25_vl    : Qwen/Qwen2.5-VL-3B-Instruct (+ optional LoRA checkpoint as arg 2)
#   b3_2b        : raghavlite/B3_Qwen2_2B (LoRA r=8)
#   b3_7b        : raghavlite/B3_Qwen2_7B (LoRA r=8)
#   qwen3_vl     : Qwen/Qwen3-VL-8B-Instruct (no LoRA)
#   internvl3    : OpenGVLab/InternVL3-14B-Instruct (no LoRA)
#
# Optional env overrides:
#   DATASET_MODE=train|eval          (default: train)
#   DATASET_NAME=TIGER-Lab/MMEB-train
#   DATASET_SPLIT=original           (use "test" for eval mode)
#   IMAGE_DIR=vlm2vec_train/MMEB-train
#   SUBSETS="ImageNet_1K N24News HatefulMemes VOC2007 SUN397"
#   SIDE=qry                         (qry|pos|both for train, qry|tgt for eval)
#   IMAGE_RESOLUTION=low
#   REQUIRE_BOTH=True
#   SAVE_PER_SAMPLE=False
#   OUTPUT_DIR=layer_cosine_analysis/results

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

PRESET="${1:?Usage: bash layer_cosine_analysis/run_analyze.sh <preset> [checkpoint_or_model] [max_batches] [batch_size]}"
PATH_OR_REPO="${2:-}"
MAX_BATCHES="${3:-10}"
BATCH_SIZE="${4:-4}"

DATASET_MODE="${DATASET_MODE:-train}"
DATASET_NAME="${DATASET_NAME:-TIGER-Lab/MMEB-train}"
DATASET_SPLIT="${DATASET_SPLIT:-original}"
IMAGE_DIR="${IMAGE_DIR:-vlm2vec_train/MMEB-train}"
SUBSETS_STR="${SUBSETS:-ImageNet_1K N24News HatefulMemes VOC2007 SUN397}"
SIDE="${SIDE:-qry}"
IMAGE_RESOLUTION="${IMAGE_RESOLUTION:-low}"
REQUIRE_BOTH="${REQUIRE_BOTH:-True}"
SAVE_PER_SAMPLE="${SAVE_PER_SAMPLE:-False}"
OUTPUT_DIR="${OUTPUT_DIR:-layer_cosine_analysis/results}"
SEED="${SEED:-42}"

read -r -a SUBSETS_ARR <<< "${SUBSETS_STR}"

LORA="False"
LORA_R="64"
LORA_ALPHA="64"
EXTRA_ARGS=()

case "${PRESET}" in
  fastvlm)
    : "${PATH_OR_REPO:?Pass FastVLM LoRA checkpoint path as arg 2 (or use preset 'fastvlm_base')}"
    MODEL="apple/FastVLM-0.5B"
    BACKBONE="llava_qwen2"
    LORA="True"
    LORA_R="64"
    EXTRA_ARGS+=(--checkpoint_path "${PATH_OR_REPO}")
    RUN_ID="fastvlm_$(basename "$(dirname "${PATH_OR_REPO}")")_$(basename "${PATH_OR_REPO}")"
    ;;
  fastvlm_base)
    MODEL="${PATH_OR_REPO:-apple/FastVLM-0.5B}"
    BACKBONE="llava_qwen2"
    LORA="False"
    RUN_ID="fastvlm_base"
    ;;
  llava_ov)
    MODEL="llava-hf/llava-onevision-qwen2-0.5b-ov-hf"
    BACKBONE="llava_onevision"
    if [[ -n "${PATH_OR_REPO}" ]]; then
      LORA="True"
      LORA_R="64"
      EXTRA_ARGS+=(--checkpoint_path "${PATH_OR_REPO}")
      RUN_ID="llava_ov_$(basename "$(dirname "${PATH_OR_REPO}")")_$(basename "${PATH_OR_REPO}")"
    else
      LORA="False"
      RUN_ID="llava_ov_base"
    fi
    ;;
  qwen25_vl)
    MODEL="Qwen/Qwen2.5-VL-3B-Instruct"
    BACKBONE="qwen2_5_vl"
    if [[ -n "${PATH_OR_REPO}" ]]; then
      LORA="True"
      LORA_R="64"
      EXTRA_ARGS+=(--checkpoint_path "${PATH_OR_REPO}")
      RUN_ID="qwen25_vl_$(basename "$(dirname "${PATH_OR_REPO}")")_$(basename "${PATH_OR_REPO}")"
    else
      LORA="False"
      RUN_ID="qwen25_vl_base"
    fi
    ;;
  b3_2b)
    MODEL="${PATH_OR_REPO:-raghavlite/B3_Qwen2_2B}"
    BACKBONE="qwen2_vl"
    LORA="True"
    LORA_R="8"
    RUN_ID="$(basename "${MODEL}")"
    ;;
  b3_7b)
    MODEL="${PATH_OR_REPO:-raghavlite/B3_Qwen2_7B}"
    BACKBONE="qwen2_vl"
    LORA="True"
    LORA_R="8"
    RUN_ID="$(basename "${MODEL}")"
    ;;
  qwen3_vl)
    MODEL="${PATH_OR_REPO:-Qwen/Qwen3-VL-8B-Instruct}"
    BACKBONE="qwen3_vl"
    LORA="False"
    RUN_ID="$(basename "${MODEL}")"
    ;;
  internvl3)
    MODEL="${PATH_OR_REPO:-OpenGVLab/InternVL3-14B-Instruct}"
    BACKBONE="internvl_chat"
    LORA="False"
    RUN_ID="$(basename "${MODEL}")"
    ;;
  *)
    echo "Unknown preset: ${PRESET}" >&2
    exit 1
    ;;
esac

OUTPUT_PREFIX="${OUTPUT_DIR}/${RUN_ID}_${DATASET_MODE}_${SIDE}_b${MAX_BATCHES}_bs${BATCH_SIZE}"

echo "============================================================"
echo "Preset          : ${PRESET}"
echo "Model           : ${MODEL}"
echo "Backbone        : ${BACKBONE}"
echo "LoRA            : ${LORA} (r=${LORA_R}, alpha=${LORA_ALPHA})"
echo "Dataset         : ${DATASET_NAME} (${DATASET_MODE}, split=${DATASET_SPLIT}, side=${SIDE})"
echo "Subsets         : ${SUBSETS_ARR[*]}"
echo "Batches x BS    : ${MAX_BATCHES} x ${BATCH_SIZE}"
echo "Output prefix   : ${OUTPUT_PREFIX}"
echo "============================================================"

python layer_cosine_analysis/analyze_layer_cosine.py \
  --model_name "${MODEL}" \
  --model_backbone "${BACKBONE}" \
  --lora "${LORA}" \
  --lora_r "${LORA_R}" \
  --lora_alpha "${LORA_ALPHA}" \
  --pooling "eos" \
  --normalize "True" \
  --dataset_mode "${DATASET_MODE}" \
  --dataset_name "${DATASET_NAME}" \
  --subsets "${SUBSETS_ARR[@]}" \
  --dataset_split "${DATASET_SPLIT}" \
  --image_dir "${IMAGE_DIR}" \
  --image_resolution "${IMAGE_RESOLUTION}" \
  --side "${SIDE}" \
  --batch_size "${BATCH_SIZE}" \
  --max_batches "${MAX_BATCHES}" \
  --require_both_modalities "${REQUIRE_BOTH}" \
  --save_per_sample "${SAVE_PER_SAMPLE}" \
  --seed "${SEED}" \
  --output_prefix "${OUTPUT_PREFIX}" \
  "${EXTRA_ARGS[@]}"
