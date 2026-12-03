#!/usr/bin/env bash
set -eo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source /data/home/zyh/miniconda3/etc/profile.d/conda.sh
conda activate evo-rl
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

TOWEL_ROOT="${TOWEL_ROOT:-/mnt/ceph2/SIPAIR_SO101_ARM_TeleOp_Bimanual}"
SOURCE_ROOT="${SOURCE_ROOT:-$TOWEL_ROOT/20261130_HIL_0-49}"
DATASET_ROOT="${DATASET_ROOT:-$TOWEL_ROOT/prepared_datasets/towel_1130_acp_v1}"
VALUE_CKPT="${VALUE_CKPT:-$PWD/outputs/value_train/towel_1127_value_v1_8gpu/checkpoints/003000/pretrained_model}"
POLICY_CKPT="${POLICY_CKPT:-$TOWEL_ROOT/training_outputs/evo1_towel_1126_full_sft_8gpu/checkpoints/040000/pretrained_model}"
OUT_ROOT="${OUT_ROOT:-$TOWEL_ROOT/training_outputs}"
VALUE_INFER_OUT="${VALUE_INFER_OUT:-$OUT_ROOT/value_infer/towel_1130_acp_v1}"
ACP_STEPS="${ACP_STEPS:-20000}"
ACP_SAVE_FREQ="${ACP_SAVE_FREQ:-5000}"
RUN="${RUN:-evo1_towel_1130_acp_v1_20k_8gpu}"
RUN_DIR="$OUT_ROOT/$RUN"
INDICATOR_FIELD="complementary_info.acp_indicator_v1"
PHASE="${1:-}"

if [[ "$PHASE" != "prepare" && "$PHASE" != "train" ]]; then
  printf 'Usage: %s {prepare|train}\n' "$0" >&2
  exit 2
fi

for required in \
  "$VALUE_CKPT/config.json" "$VALUE_CKPT/model.safetensors" \
  "$VALUE_CKPT/policy_preprocessor.json" \
  "$POLICY_CKPT/config.json" "$POLICY_CKPT/model.safetensors"; do
  if [[ ! -f "$required" ]]; then
    printf 'Required checkpoint file is missing: %s\n' "$required" >&2
    exit 1
  fi
done

if [[ "$PHASE" == "prepare" ]]; then
  if [[ ! -d "$SOURCE_ROOT" ]]; then
    printf 'Source data directory is missing: %s\n' "$SOURCE_ROOT" >&2
    exit 1
  fi

  SOURCE_ROOT="$SOURCE_ROOT" DATASET_ROOT="$DATASET_ROOT" \
    /data/home/zyh/miniconda3/envs/evo-rl/bin/python -B - <<'PY'
import json
import os
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq
import numpy as np
from lerobot.datasets.aggregate import aggregate_datasets
from lerobot.datasets.compute_stats import get_feature_stats
from lerobot.datasets.utils import load_stats, write_stats

source = Path(os.environ["SOURCE_ROOT"])
target = Path(os.environ["DATASET_ROOT"])
shards = [
    source / f"20261130_HIL_{start:02d}-{start + 9:02d}"
    for start in range(0, 50, 10)
]
missing = [str(path) for path in shards if not path.is_dir()]
if missing:
    raise FileNotFoundError("Missing source shards:\n" + "\n".join(missing))
if target.exists():
    raise FileExistsError(
        f"Prepared dataset already exists: {target}. Choose a new DATASET_ROOT to preserve it."
    )

expected_failures = {38, *range(40, 50)}
source_manifest = []
outcomes = Counter()
for start, shard in zip(range(0, 50, 10), shards, strict=True):
    episode_files = sorted((shard / "meta/episodes").glob("*/*.parquet"))
    if not episode_files:
        raise FileNotFoundError(f"Episode metadata missing from {shard}")
    episodes = [row for path in episode_files for row in pq.read_table(path).to_pylist()]
    if len(episodes) != 10:
        raise ValueError(f"Expected 10 episodes in {shard}, got {len(episodes)}")
    for episode in episodes:
        local_id = int(episode["episode_index"])
        global_id = start + local_id
        recorded = episode.get("episode_success")
        outcome = "success" if global_id == 18 else recorded
        expected = "failure" if global_id in expected_failures else "success"
        if outcome != expected:
            raise ValueError(
                f"Unexpected outcome for episode {global_id}: metadata={recorded!r}, "
                f"confirmed expected={expected!r}"
            )
        outcomes[outcome] += 1
        source_manifest.append({
            "episode_index": global_id,
            "source_shard": shard.name,
            "source_episode_index": local_id,
            "episode_success": outcome,
            "length": int(episode["length"]),
        })

if outcomes != Counter({"success": 39, "failure": 11}):
    raise ValueError(f"Unexpected confirmed outcome counts: {dict(outcomes)}")

target.parent.mkdir(parents=True, exist_ok=True)
with TemporaryDirectory(prefix=f".{target.name}-", dir=target.parent) as tmp:
    staged = Path(tmp) / "dataset"
    aggregate_datasets(
        repo_ids=[f"local/{shard.name}" for shard in shards],
        roots=shards,
        aggr_repo_id="local/towel_1130_hil_50",
        aggr_root=staged,
        video_files_size_in_mb=256,
    )

    # The recording loop stores the policy's requested normalized action. The
    # SO101 motor bus saturates body joints to [-100, 100] and grippers to
    # [0, 100]. Reconstruct that saturation in this prepared copy; raw shards
    # remain untouched. This assumes max_relative_target=None during recording.
    info = json.loads((staged / "meta/info.json").read_text())
    action_names = info["features"]["action"].get("names")
    if not action_names or len(action_names) != 12:
        raise ValueError(f"Unexpected SO101 action feature names: {action_names}")
    action_min = np.array([0.0 if name.endswith("gripper.pos") else -100.0 for name in action_names])
    action_max = np.full(len(action_names), 100.0)
    actions_by_episode = {}
    clipped_frames = 0
    for path in sorted((staged / "data").glob("chunk-*/*.parquet")):
        table = pq.read_table(path)
        action_idx = table.schema.get_field_index("action")
        episode_ids = np.asarray(table["episode_index"].to_pylist(), dtype=np.int64)
        actions = np.asarray(table["action"].to_pylist(), dtype=np.float32)
        clipped = np.clip(actions, action_min, action_max)
        clipped_frames += int(np.any(clipped != actions, axis=1).sum())
        for episode_id in np.unique(episode_ids):
            actions_by_episode[int(episode_id)] = clipped[episode_ids == episode_id]
        if clipped_frames:
            table = table.set_column(
                action_idx,
                table.schema.field(action_idx),
                pa.array(clipped.tolist(), type=table.schema.field(action_idx).type),
            )
            temp_path = path.with_suffix(".parquet.tmp")
            pq.write_table(table, temp_path)
            temp_path.replace(path)

    full_action_stats = get_feature_stats(
        np.concatenate(list(actions_by_episode.values()), axis=0), axis=0, keepdims=False
    )
    dataset_stats = load_stats(staged)
    if dataset_stats is None:
        raise FileNotFoundError(f"Missing merged dataset statistics under {staged / 'meta'}")
    dataset_stats["action"] = full_action_stats
    write_stats(dataset_stats, staged)

    for path in sorted((staged / "meta/episodes").glob("*/*.parquet")):
        table = pq.read_table(path)
        episode_ids = [int(value) for value in table["episode_index"].to_pylist()]
        for stat, values in {
            key: [get_feature_stats(actions_by_episode[idx], axis=0, keepdims=False)[key].tolist()
                  for idx in episode_ids]
            for key in full_action_stats
        }.items():
            column = f"stats/action/{stat}"
            if column in table.column_names:
                col_idx = table.schema.get_field_index(column)
                table = table.set_column(
                    col_idx, table.schema.field(col_idx), pa.array(values, type=table.schema.field(col_idx).type)
                )
        temp_path = path.with_suffix(".parquet.tmp")
        pq.write_table(table, temp_path)
        temp_path.replace(path)

    # Correct episode 18 in the prepared copy only. Preserve the raw source shards.
    updated = False
    for path in sorted((staged / "meta/episodes").glob("*/*.parquet")):
        table = pq.read_table(path)
        ids = table["episode_index"].to_pylist()
        labels = table["episode_success"].to_pylist()
        for i, episode_id in enumerate(ids):
            if int(episode_id) == 18:
                labels[i] = "success"
                updated = True
        if any(int(i) == 18 for i in ids):
            table = table.set_column(
                table.schema.get_field_index("episode_success"),
                table.schema.field("episode_success"),
                pa.array(labels, type=table.schema.field("episode_success").type),
            )
            temp_path = path.with_suffix(".parquet.tmp")
            pq.write_table(table, temp_path)
            temp_path.replace(path)
    if not updated:
        raise RuntimeError("Could not apply the episode 18 success correction")

    episode_rows = {
        int(row["episode_index"]): row
        for path in sorted((staged / "meta/episodes").glob("*/*.parquet"))
        for row in pq.read_table(path, columns=["episode_index", "episode_success"]).to_pylist()
    }
    if len(episode_rows) != 50:
        raise RuntimeError(f"Merged dataset has {len(episode_rows)} episodes, expected 50")
    for row in source_manifest:
        merged = episode_rows[row["episode_index"]]
        if merged["episode_success"] != row["episode_success"]:
            raise RuntimeError(f"Outcome mismatch after merge for episode {row['episode_index']}")
    (staged / "manifest.json").write_text(json.dumps(source_manifest, indent=2) + "\n")
    staged.rename(target)

print(f"Prepared dataset: {target}")
print("Confirmed outcomes: 39 success, 11 failure")
print(f"Reconstructed SO101 normalized-command saturation for {clipped_frames} frames.")
print("Assumption: collection used max_relative_target=None; check the recorder launch config.")
print("Episode 18 is success in this prepared copy; raw recording remains unchanged.")
PY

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
    --output_dir="$VALUE_INFER_OUT" \
    --job_name=towel_1130_value_v1_acp

  DATASET_ROOT="$DATASET_ROOT" INDICATOR_FIELD="$INDICATOR_FIELD" \
    /data/home/zyh/miniconda3/envs/evo-rl/bin/python -B - <<'PY'
import json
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
manifest = json.loads((root / "manifest.json").read_text())
print("Episodes:", ", ".join(f"{row['episode_index']}={row['episode_success']}" for row in manifest))
print("Review these counts before running the train phase.")
PY
  exit 0
fi

if [[ ! -f "$DATASET_ROOT/meta/info.json" || ! -f "$DATASET_ROOT/manifest.json" ]]; then
  printf 'Prepared dataset missing. Run %s prepare first.\n' "$0" >&2
  exit 1
fi
DATASET_ROOT="$DATASET_ROOT" INDICATOR_FIELD="$INDICATOR_FIELD" \
  /data/home/zyh/miniconda3/envs/evo-rl/bin/python -B - <<'PY'
import os
from pathlib import Path
import pyarrow.parquet as pq

root = Path(os.environ["DATASET_ROOT"])
field = os.environ["INDICATOR_FIELD"]
episodes = [
    row for path in sorted((root / "meta/episodes").glob("*/*.parquet"))
    for row in pq.read_table(path, columns=["episode_index", "episode_success"]).to_pylist()
]
if len(episodes) != 50 or sum(row["episode_success"] == "success" for row in episodes) != 39:
    raise SystemExit("Prepared episode outcomes are missing or unexpected; rerun prepare to inspect.")
outcomes = {int(row["episode_index"]): row["episode_success"] for row in episodes}
if outcomes.get(18) != "success" or outcomes.get(38) != "failure":
    raise SystemExit("Episode 18/38 corrections do not match the human review.")
files = sorted((root / "data").glob("chunk-*/*.parquet"))
if not files or any(field not in pq.read_schema(path).names for path in files):
    raise SystemExit("ACP labels are missing; run prepare first.")
PY

if [[ -e "$RUN_DIR" ]]; then
  printf 'Output directory already exists: %s. Set RUN to a new name.\n' "$RUN_DIR" >&2
  exit 1
fi
mkdir -p -- "$OUT_ROOT"

POLICY_GPUS="${POLICY_GPUS:-0,1,2,3,4,5,6,7}"
POLICY_BATCH_SIZE="${POLICY_BATCH_SIZE:-4}"
IFS=, read -r -a policy_devices <<< "$POLICY_GPUS"

CUDA_VISIBLE_DEVICES="$POLICY_GPUS" \
  accelerate launch --multi_gpu --num_processes="${#policy_devices[@]}" --num_machines=1 \
  --mixed_precision=bf16 --dynamo_backend=no --main_process_port="${POLICY_PORT:-29529}" \
  -m lerobot.scripts.lerobot_train \
  --dataset.repo_id=local/towel_1130_hil_50 \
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
  --batch_size="$POLICY_BATCH_SIZE" \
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
