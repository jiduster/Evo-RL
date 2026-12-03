#!/usr/bin/env bash
set -eo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source /data/home/zyh/miniconda3/etc/profile.d/conda.sh
conda activate evo-rl

export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
DATASET_ROOT="${DATASET_ROOT:-$PWD/.cache/towel_1127_value_v1/train}"
OUT_ROOT="${OUT_ROOT:-$PWD/outputs/value_train}"
RUN="${RUN:-towel_1127_value_v1_8gpu}"
RUN_DIR="$OUT_ROOT/$RUN"
VISION_MODEL="${VISION_MODEL:-google/siglip-so400m-patch14-384}"
LANGUAGE_MODEL="${LANGUAGE_MODEL:-google/gemma-3-270m}"

if [[ ! -f "$DATASET_ROOT/manifest.json" ]]; then
  printf 'Training manifest missing in %s\n' "$DATASET_ROOT" >&2
  exit 1
fi
if [[ -e "$RUN_DIR" ]]; then
  printf 'Output directory already exists: %s. Set RUN to a new name.\n' "$RUN_DIR" >&2
  exit 1
fi
mkdir -p -- "$OUT_ROOT"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}" \
  accelerate launch --multi_gpu --num_processes=8 --num_machines=1 \
  --mixed_precision=bf16 --dynamo_backend=no --main_process_port="${MAIN_PROCESS_PORT:-29527}" \
  -m lerobot.scripts.lerobot_value_train \
  --dataset.repo_id=local/towel_1127_value_train \
  --dataset.root="$DATASET_ROOT" \
  --dataset.video_backend=torchcodec \
  --dataset.image_transforms.enable=false \
  --value.type=pistar06 \
  --value.vision_repo_id="$VISION_MODEL" \
  --value.language_repo_id="$LANGUAGE_MODEL" \
  --value.dtype=bfloat16 \
  --value.freeze_vision_encoder=true \
  --value.freeze_language_model=true \
  --value.push_to_hub=false \
  --value.scheduler_warmup_steps=300 \
  --value.scheduler_decay_steps=4000 \
  --batch_size=4 \
  --num_workers=2 \
  --steps=4000 \
  --log_freq=50 \
  --save_freq=1000 \
  --wandb.enable=false \
  --output_dir="$RUN_DIR" \
  --job_name="$RUN" \
  2>&1 | tee -a "$RUN_DIR.log"
