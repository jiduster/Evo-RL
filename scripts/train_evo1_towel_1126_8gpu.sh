#!/usr/bin/env bash
set -eo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source /data/home/zyh/miniconda3/etc/profile.d/conda.sh
conda activate evo-rl

export TOWEL_ROOT="${TOWEL_ROOT:-/mnt/ceph2/SIPAIR_SO101_ARM_TeleOp_Bimanual}"
export DATASET_ROOT="${DATASET_ROOT:-$TOWEL_ROOT/prepared_datasets/bi_so101_1126_towel_100eps}"
export DATASET_REPO=local/bi_so101_1126_towel_100eps
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
MODEL_DIR=/mnt/ceph2/ckpt/InternVL3-1B
OUT_ROOT="${OUT_ROOT:-$TOWEL_ROOT/training_outputs}"
RUN="${RUN:-evo1_towel_1126_full_sft_8gpu}"
RUN_DIR="$OUT_ROOT/$RUN"

if [[ -e "$RUN_DIR" ]]; then
  printf 'Output directory already exists: %s. Set RUN to a new name and retry.\n' "$RUN_DIR" >&2
  exit 1
fi

mkdir -p -- "$OUT_ROOT"

python - <<'PY'
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from lerobot.datasets.aggregate import aggregate_datasets

source = Path(os.environ["TOWEL_ROOT"])
target = Path(os.environ["DATASET_ROOT"])


def check_dataset(root: Path) -> None:
    info = json.loads((root / "meta/info.json").read_text())
    if (info["total_episodes"], info["total_frames"]) != (100, 83033):
        raise RuntimeError(f"Unexpected episode/frame count in merged dataset: {root}")


if target.exists():
    check_dataset(target)
else:
    shards = [
        source / ("20261126_0-49" if start < 50 else "20261126_50-99")
        / f"bi_so101_1126_towel_{start:02d}-{start + 9:02d}"
        for start in range(0, 100, 10)
    ]
    missing = [str(path) for path in shards if not path.is_dir()]
    if missing:
        raise FileNotFoundError("Missing dataset shards:\n" + "\n".join(missing))

    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{target.name}-", dir=target.parent) as tmp:
        staged = Path(tmp) / "dataset"
        aggregate_datasets(
            repo_ids=[f"local/{shard.name}" for shard in shards],
            roots=shards,
            aggr_repo_id=os.environ["DATASET_REPO"],
            aggr_root=staged,
            video_files_size_in_mb=1,
        )
        check_dataset(staged)
        staged.rename(target)

print(f"Dataset ready: {target}")
PY

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  accelerate launch \
  --multi_gpu --num_processes=8 --num_machines=1 \
  --mixed_precision=bf16 --dynamo_backend=no --main_process_port=29520 \
  -m lerobot.scripts.lerobot_train \
  --dataset.repo_id="$DATASET_REPO" \
  --dataset.root="$DATASET_ROOT" \
  --dataset.video_backend=torchcodec \
  --dataset.image_transforms.enable=false \
  --policy.type=evo1 \
  --policy.training_stage=stage2 \
  --policy.vlm_model_name="$MODEL_DIR" \
  --policy.vlm_num_layers=14 \
  --policy.use_peft=false \
  --policy.use_flash_attn=true \
  --policy.embedder_tensor_fastpath=true \
  --policy.enable_vlm_gradient_checkpointing=true \
  --policy.gradient_checkpointing_use_reentrant=false \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --policy.dropout=0.2 \
  --policy.optimizer_lr=1e-5 \
  --policy.optimizer_weight_decay=1e-3 \
  --policy.optimizer_grad_clip_norm=1.0 \
  --policy.scheduler_warmup_steps=1000 \
  --policy.chunk_size=50 \
  --policy.n_action_steps=50 \
  --batch_size=4 \
  --num_workers=2 \
  --steps=40000 \
  --log_freq=50 \
  --save_checkpoint=true \
  --save_freq=10000 \
  --eval_freq=0 \
  --wandb.enable=false \
  --output_dir="$RUN_DIR" \
  --job_name="$RUN" \
  2>&1 | tee -a "$RUN_DIR.log"
