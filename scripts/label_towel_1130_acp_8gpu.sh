#!/usr/bin/env bash
set -eo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source /data/home/zyh/miniconda3/etc/profile.d/conda.sh
conda activate evo-rl
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

TOWEL_ROOT="${TOWEL_ROOT:-/mnt/ceph2/SIPAIR_SO101_ARM_TeleOp_Bimanual}"
DATASET_ROOT="${DATASET_ROOT:-$TOWEL_ROOT/prepared_datasets/towel_1130_acp_v1}"
VALUE_CKPT="${VALUE_CKPT:-$TOWEL_ROOT/training_outputs/towel_1130_value_v1_8gpu/checkpoints/004000/pretrained_model}"
OUT_ROOT="${OUT_ROOT:-$TOWEL_ROOT/training_outputs}"
INFER_OUT="${INFER_OUT:-$OUT_ROOT/value_infer/towel_1130_acp_v1_newvalue}"
INDICATOR_FIELD="complementary_info.acp_indicator_v1"

for required in "$DATASET_ROOT/meta/info.json" "$DATASET_ROOT/manifest.json" \
  "$VALUE_CKPT/config.json" "$VALUE_CKPT/model.safetensors" "$VALUE_CKPT/policy_preprocessor.json"; do
  if [[ ! -f "$required" ]]; then
    printf 'Required file is missing: %s\n' "$required" >&2
    exit 1
  fi
done

CUDA_VISIBLE_DEVICES="${VALUE_GPUS:-0,1,2,3,4,5,6,7}" \
  accelerate launch --multi_gpu --num_processes=8 --num_machines=1 \
  --mixed_precision=bf16 --dynamo_backend=no --main_process_port="${VALUE_PORT:-29528}" \
  -m lerobot.scripts.lerobot_value_infer \
  --dataset.repo_id=local/towel_1130_hil_50 \
  --dataset.root="$DATASET_ROOT" \
  --dataset.download_videos=false \
  --inference.checkpoint_path="$VALUE_CKPT" \
  --runtime.device=cuda \
  --runtime.batch_size=4 \
  --runtime.num_workers=2 \
  --acp.enable=true \
  --acp.n_step=50 \
  --acp.positive_ratio=0.3 \
  --acp.force_intervention_positive=false \
  --acp.value_field=complementary_info.value_v1 \
  --acp.advantage_field=complementary_info.advantage_v1 \
  --acp.indicator_field="$INDICATOR_FIELD" \
  --output_dir="$INFER_OUT" \
  --job_name=towel_1130_value_v1_acp

DATASET_ROOT="$DATASET_ROOT" INDICATOR_FIELD="$INDICATOR_FIELD" \
  /data/home/zyh/miniconda3/envs/evo-rl/bin/python -B - <<'PY'
import os
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

root = Path(os.environ["DATASET_ROOT"])
indicator = os.environ["INDICATOR_FIELD"]
episodes = {
    int(row["episode_index"]): row
    for path in sorted((root / "meta/episodes").glob("*/*.parquet"))
    for row in pq.read_table(path, columns=["episode_index", "episode_success"]).to_pylist()
}
counts = defaultdict(Counter)
for path in sorted((root / "data").glob("chunk-*/*.parquet")):
    table = pq.read_table(path, columns=["episode_index", "complementary_info.is_intervention", indicator])
    for episode, intervention, label in zip(
        table["episode_index"].to_pylist(),
        table["complementary_info.is_intervention"].to_pylist(),
        table[indicator].to_pylist(),
        strict=True,
    ):
        group = counts[episodes[int(episode)]["episode_success"]]
        group["frames"] += 1
        group["positive"] += int(label)
        if float(intervention) > 0.5:
            group["intervention_frames"] += 1
            group["intervention_positive"] += int(label)
for outcome in ("success", "failure"):
    group = counts[outcome]
    print(
        f"{outcome}: {group['positive']}/{group['frames']} positive frames; "
        f"intervention-positive={group['intervention_positive']}/{group['intervention_frames']}"
    )
PY
