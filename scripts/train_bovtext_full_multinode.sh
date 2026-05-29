#!/usr/bin/env bash
set -euo pipefail

OUTPUT_DIR="${1:-logs/train_bovtext_full_2gpu}"
BASE_CHECKPOINT="${2:-logs/train_existing_totaltext_ctw1500_1gpu_20260428/checkpoint.pth}"
CHARACTER_DICT_PATH="${3:-data/bovtext_full2/annotations/charset.json}"

NODE_RANK="${NODE_RANK:?NODE_RANK is required}"
WORLD_SIZE="${WORLD_SIZE:-2}"
MASTER_ADDR="${MASTER_ADDR:?MASTER_ADDR is required}"
MASTER_PORT="${MASTER_PORT:?MASTER_PORT is required}"
BOVTEXT_ROOT="${BOVTEXT_ROOT:-data/bovtext_full2}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
EPOCHS="${EPOCHS:-5}"
SAVE_CHECKPOINT_INTERVAL="${SAVE_CHECKPOINT_INTERVAL:-1}"
TRAIN_DATASET_REPEAT_FACTORS="${TRAIN_DATASET_REPEAT_FACTORS:-1:1:1}"
TRAIN_DATASET="${TRAIN_DATASET:-totaltext_train:ctw1500_train:bovtext_train}"
VAL_DATASET="${VAL_DATASET:-totaltext_val}"
NUM_WORKERS="${NUM_WORKERS:-4}"
USE_AMP="${USE_AMP:-1}"
FIND_UNUSED_PARAMS="${FIND_UNUSED_PARAMS:-0}"

EXTRA_ARGS=()
if [[ "${USE_AMP}" == "1" ]]; then
  EXTRA_ARGS+=(--amp)
fi
if [[ "${FIND_UNUSED_PARAMS}" == "1" ]]; then
  EXTRA_ARGS+=(--find_unused_params)
fi

VIMTS_BOVTEXT_ROOT="${BOVTEXT_ROOT}" \
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" \
python -m torch.distributed.launch --nnodes="${WORLD_SIZE}" --node_rank="${NODE_RANK}" \
  --master_addr="${MASTER_ADDR}" --master_port="${MASTER_PORT}" \
  --nproc_per_node=1 --use_env main.py \
  -c config/VimTS/VimTS_multi_finetune.py \
  --coco_path data \
  --output_dir "${OUTPUT_DIR}" \
  --train_dataset "${TRAIN_DATASET}" \
  --train_dataset_repeat_factors "${TRAIN_DATASET_REPEAT_FACTORS}" \
  --val_dataset "${VAL_DATASET}" \
  --pretrain_model_path "${BASE_CHECKPOINT}" \
  --character_dict_path "${CHARACTER_DICT_PATH}" \
  --num_workers "${NUM_WORKERS}" \
  "${EXTRA_ARGS[@]}" \
  --save_log \
  --options dn_scalar=100 embed_init_tgt=TRUE \
  dn_label_coef=1.0 dn_bbox_coef=1.0 use_ema=False \
  dn_box_noise_scale=1.0 epochs="${EPOCHS}" save_checkpoint_interval="${SAVE_CHECKPOINT_INTERVAL}"
