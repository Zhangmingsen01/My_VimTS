#!/usr/bin/env bash
set -euo pipefail

OUTPUT_DIR="${1:-logs/train_bovtext_short_5epoch_fixed}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
python main.py \
  -c config/VimTS/VimTS_multi_finetune.py \
  --coco_path data \
  --output_dir "${OUTPUT_DIR}" \
  --train_dataset totaltext_train:ctw1500_train:my_bovtext_train \
  --val_dataset totaltext_val \
  --pretrain_model_path multi_checkpoint.pth \
  --character_dict_path data/my_bovtext/annotations/charset.json \
  --num_workers 2 \
  --save_log \
  --options dn_scalar=100 embed_init_tgt=TRUE \
  dn_label_coef=1.0 dn_bbox_coef=1.0 use_ema=False \
  dn_box_noise_scale=1.0 epochs=5 save_checkpoint_interval=1
