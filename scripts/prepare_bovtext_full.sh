#!/usr/bin/env bash
set -euo pipefail

BOVTEXT_SRC="${1:-data/bovtext2}"
BOVTEXT_OUT="${2:-data/bovtext_full2}"
TRAIN_FRAMES_PER_VIDEO="${TRAIN_FRAMES_PER_VIDEO:-12}"
TEST_FRAMES_PER_VIDEO="${TEST_FRAMES_PER_VIDEO:-4}"

args=(
  --only-bovtext
  --skip-vtd
  --bovtext-src "${BOVTEXT_SRC}"
  --bovtext-out "${BOVTEXT_OUT}"
  --bovtext-train-frames-per-video "${TRAIN_FRAMES_PER_VIDEO}"
  --bovtext-test-frames-per-video "${TEST_FRAMES_PER_VIDEO}"
)

if [[ "${FORCE_BOVTEXT_FRAMES:-0}" == "1" ]]; then
  args+=(--force-bovtext-frames)
fi

python tools/prepare_repro_data.py "${args[@]}"
