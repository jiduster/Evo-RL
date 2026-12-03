#!/usr/bin/env bash
set -eo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source /data/home/zyh/miniconda3/etc/profile.d/conda.sh
conda activate evo-rl

export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

TOWEL_ROOT="${TOWEL_ROOT:-/mnt/ceph2/SIPAIR_SO101_ARM_TeleOp_Bimanual}"
DATASET_ROOT="${DATASET_ROOT:-$PWD/.cache/towel_1127_value_v1/train}"
VALUE_CKPT="${VALUE_CKPT:-$PWD/outputs/value_train/towel_1127_value_v1_8gpu/checkpoints/003000/pretrained_model}"
POLICY_CKPT="${POLICY_CKPT:-$TOWEL_ROOT/training_outputs/evo1_towel_1126_full_sft_8gpu/checkpoints/040000/pretrained_model}"
OUT_ROOT="${OUT_ROOT:-$TOWEL_ROOT/training_outputs}"
ACP_STEPS="${ACP_STEPS:-3000}"
ACP_SAVE_FREQ="${ACP_SAVE_FREQ:-1000}"
RUN="${RUN:-evo1_towel_1127_acp_3k_8gpu}"
RUN_DIR="$OUT_ROOT/$RUN"
PHASE="${1:-}"
INDICATOR_FIELD="complementary_info.acp_indicator_v1"

if [[ "$PHASE" != "prepare" && "$PHASE" != "train" ]]; then
  printf 'Usage: %s {prepare|train}\n' "$0" >&2
  exit 2
fi
for required in "$DATASET_ROOT/meta/info.json" "$DATASET_ROOT/manifest.json" \
  "$VALUE_CKPT/config.json" "$VALUE_CKPT/model.safetensors" \
  "$VALUE_CKPT/policy_preprocessor.json" "$POLICY_CKPT/config.json" "$POLICY_CKPT/model.safetensors"; do
  if [[ ! -f "$required" ]]; then
    printf 'Required file is missing: %s\n' "$required" >&2
    exit 1
  fi
done

if [[ "$PHASE" == "prepare" ]]; then
  CUDA_VISIBLE_DEVICES="${VALUE_GPUS:-0,1,2,3,4,5,6,7}" \
    accelerate launch --multi_gpu --num_processes=8 --num_machines=1 \
    --mixed_precision=bf16 --dynamo_backend=no --main_process_port="${VALUE_PORT:-29528}" \
    -m lerobot.scripts.lerobot_value_infer \
    --dataset.repo_id=local/towel_1127_value_train \
    --dataset.root="$DATASET_ROOT" \
    --dataset.download_videos=false \
    --inference.checkpoint_path="$VALUE_CKPT" \
    --runtime.device=cuda \
    --runtime.batch_size=4 \
    --runtime.num_workers=2 \
    --acp.enable=true \
    --acp.n_step=50 \
    --acp.positive_ratio=0.3 \
    --acp.force_intervention_positive=true \
    --acp.value_field=complementary_info.value_v1 \
    --acp.advantage_field=complementary_info.advantage_v1 \
    --acp.indicator_field="$INDICATOR_FIELD" \
    --output_dir="$OUT_ROOT/value_infer/towel_1127_value_v1_3k" \
    --job_name=towel_1127_value_v1_3k_acp

  DATASET_ROOT="$DATASET_ROOT" INDICATOR_FIELD="$INDICATOR_FIELD" \
    /data/home/zyh/miniconda3/envs/evo-rl/bin/python -B - <<'PY'
import os
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

root = Path(os.environ["DATASET_ROOT"])
field = os.environ["INDICATOR_FIELD"]
episodes = {
    int(ep["episode_index"]): ep
    for path in sorted((root / "meta/episodes").glob("*/*.parquet"))
    for ep in pq.read_table(path, columns=["episode_index", "episode_success"]).to_pylist()
}
by_outcome = defaultdict(Counter)
for path in sorted((root / "data").glob("chunk-*/*.parquet")):
    table = pq.read_table(path, columns=["episode_index", "complementary_info.is_intervention", field])
    for ep_idx, intervention, label in zip(
        table["episode_index"].to_pylist(),
        table["complementary_info.is_intervention"].to_pylist(),
        table[field].to_pylist(),
        strict=True,
    ):
        if label not in (0, 1):
            raise ValueError(f"Non-binary ACP label: {label}")
        counts = by_outcome[episodes[ep_idx]["episode_success"]]
        counts["frames"] += 1
        counts["positive"] += label
        if intervention > 0.5:
            counts["intervention_frames"] += 1
            counts["intervention_positive"] += label
for outcome, counts in sorted(by_outcome.items()):
    print(
        f"{outcome}: positive={counts['positive']}/{counts['frames']} "
        f"({counts['positive'] / counts['frames']:.1%}), "
        f"intervention positive={counts['intervention_positive']}/"
        f"{counts['intervention_frames']}"
    )
PY
  printf '\nACP labels are written only to the training split.\n'
  printf 'Inspect failed/intervened episodes before starting policy training.\n'
  printf 'Validation split was not modified: %s\n' "$PWD/.cache/towel_1127_value_v1/val"
  exit 0
fi

if [[ ! -e "$DATASET_ROOT/data/chunk-000/file-000.parquet" ]] || \
  ! DATASET_ROOT="$DATASET_ROOT" INDICATOR_FIELD="$INDICATOR_FIELD" \
    /data/home/zyh/miniconda3/envs/evo-rl/bin/python -B - <<'PY'
import os
import pyarrow.parquet as pq
from pathlib import Path

root = Path(os.environ["DATASET_ROOT"])
field = os.environ["INDICATOR_FIELD"]
paths = sorted((root / "data").glob("chunk-*/*.parquet"))
if not paths or any(field not in pq.read_schema(path).names for path in paths):
    raise SystemExit(1)
PY
then
  printf 'ACP labels are missing. Run %s prepare first.\n' "$0" >&2
  exit 1
fi

if [[ -e "$RUN_DIR" ]]; then
  printf 'Output directory already exists: %s. Set RUN to a new name.\n' "$RUN_DIR" >&2
  exit 1
fi
mkdir -p -- "$OUT_ROOT"

CUDA_VISIBLE_DEVICES="${POLICY_GPUS:-0,1,2,3,4,5,6,7}" \
  accelerate launch --multi_gpu --num_processes=8 --num_machines=1 \
  --mixed_precision=bf16 --dynamo_backend=no --main_process_port="${POLICY_PORT:-29529}" \
  -m lerobot.scripts.lerobot_train \
  --dataset.repo_id=local/towel_1127_value_train \
  --dataset.root="$DATASET_ROOT" \
  --dataset.video_backend=torchcodec \
  --dataset.image_transforms.enable=false \
  --policy.path="$POLICY_CKPT" \
  --policy.training_stage=stage2 \
  --policy.vlm_model_name=/mnt/ceph2/ckpt/InternVL3-1B \
  --policy.vlm_num_layers=14 \
  --policy.use_peft=false \
  --policy.use_flash_attn=true \
  --policy.embedder_tensor_fastpath=true \
  --policy.enable_vlm_gradient_checkpointing=true \
  --policy.gradient_checkpointing_use_reentrant=false \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --policy.dropout=0.2 \
  --policy.optimizer_lr=1e-6 \
  --policy.optimizer_weight_decay=1e-3 \
  --policy.optimizer_grad_clip_norm=1.0 \
  --policy.scheduler_warmup_steps=300 \
  --policy.chunk_size=50 \
  --policy.n_action_steps=50 \
  --batch_size=4 \
  --num_workers=2 \
  --steps="$ACP_STEPS" \
  --log_freq=50 \
  --save_checkpoint=true \
  --save_freq="$ACP_SAVE_FREQ" \
  --eval_freq=0 \
  --wandb.enable=false \
  --acp.enable=true \
  --acp.indicator_field="$INDICATOR_FIELD" \
  --acp.indicator_dropout_prob=0.05 \
  --output_dir="$RUN_DIR" \
  --job_name="$RUN" \
  2>&1 | tee -a "$RUN_DIR.log"
