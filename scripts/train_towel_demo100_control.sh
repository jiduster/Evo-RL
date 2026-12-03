#!/usr/bin/env bash
# Independent control: 100 SFT demos + 50 HIL, same policy initialization/settings.
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source /data/home/zyh/miniconda3/etc/profile.d/conda.sh
conda activate evo-rl
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

CONTROL_ROOT="${CONTROL_ROOT:-$PWD/.cache/towel_demo100_control_v1}"
CONTROL_OUT="${CONTROL_OUT:-$PWD/outputs/towel_demo100_control_v1}"
FILTER_ROOT="${FILTER_ROOT:-$CONTROL_ROOT/acp_filtered_v1}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$PWD/.cache/hf_datasets_demo100}"
VALUE_RUN="$CONTROL_OUT/value"
POLICY_RUN="$CONTROL_OUT/acp_20k"
FILTER_POLICY_RUN="$CONTROL_OUT/acp_filtered_20k"
REPORT="$CONTROL_OUT/value_eval"
VALUE_STEPS=10000
VALUE_SAVE_FREQ=2000
VALUE_BATCH=8
phase="${1:-}"
case "$phase" in
  value) GPUS="${GPUS:-0,1,2,3,4,5,6,7}" ;;
  train) GPUS="${GPUS:-4,5,6,7}" ;;
  train-filtered) GPUS="${GPUS:-0,1,2,3}" ;;
  *) GPUS="${GPUS:-2,3,4,7}" ;;
esac
IFS=, read -r -a devices <<< "$GPUS"
NPROC="${#devices[@]}"
if (( NPROC < 2 || 32 % NPROC != 0 )); then
  printf 'Use a GPU count dividing global batch 32, with at least 2 GPUs.\n' >&2
  exit 1
fi
POLICY_BATCH=$((32 / NPROC))
POLICY_CKPT=/mnt/ceph2/SIPAIR_SO101_ARM_TeleOp_Bimanual/training_outputs/evo1_towel_1126_full_sft_8gpu/checkpoints/040000/pretrained_model
export CUDA_VISIBLE_DEVICES="$GPUS"
if [[ "$phase" == train-filtered ]]; then
  DEFAULT_PORT=29533
else
  DEFAULT_PORT=29532
fi
launch=(accelerate launch --multi_gpu --num_processes="$NPROC" --num_machines=1
        --mixed_precision=bf16 --dynamo_backend=no --main_process_port="${PORT:-$DEFAULT_PORT}")
case "$phase" in
prepare)
  python -B scripts/prepare_towel_demo100_control.py --output "$CONTROL_ROOT"
  ;;
prepare-filtered)
  test -f "$CONTROL_ROOT/acp/label_provenance.json"
  python -B scripts/prepare_towel_demo100_filtered.py --source "$CONTROL_ROOT/acp" --output "$FILTER_ROOT"
  ;;
value)
  test -f "$CONTROL_ROOT/value_train/manifest.json"
  if [[ -e "$VALUE_RUN" ]]; then printf 'Value output already exists: %s\n' "$VALUE_RUN" >&2; exit 1; fi
  mkdir -p "$CONTROL_OUT"
  "${launch[@]}" -m lerobot.scripts.lerobot_value_train \
    --dataset.repo_id=local/towel_demo100_value_train --dataset.root="$CONTROL_ROOT/value_train" \
    --dataset.video_backend=torchcodec --dataset.image_transforms.enable=false \
    --value.type=pistar06 --value.vision_repo_id=google/siglip-so400m-patch14-384 \
    --value.language_repo_id=/mnt/ceph2/ckpt/gemma-3-270m --value.dtype=bfloat16 \
    --value.freeze_vision_encoder=true --value.freeze_language_model=true --value.push_to_hub=false \
    --value.scheduler_warmup_steps=300 --value.scheduler_decay_steps="$VALUE_STEPS" \
    --batch_size="$VALUE_BATCH" --num_workers=2 --steps="$VALUE_STEPS" --log_freq=50 --save_freq="$VALUE_SAVE_FREQ" \
    --wandb.enable=false --output_dir="$VALUE_RUN" --job_name=towel_demo100_value_v1 \
    2>&1 | tee "$CONTROL_OUT/value.log"
  ;;
eval)
  value_checkpoints=()
  for ((step = VALUE_SAVE_FREQ; step < VALUE_STEPS; step += VALUE_SAVE_FREQ)); do
    printf -v checkpoint '%06d' "$step"
    value_checkpoints+=("$checkpoint")
  done
  printf -v checkpoint '%06d' "$VALUE_STEPS"
  value_checkpoints+=("$checkpoint")
  python -B scripts/eval_towel_1127_value.py --val-root "$CONTROL_ROOT/value_val" \
    --run-root "$VALUE_RUN" --checkpoints "${value_checkpoints[@]}" --output-dir "$REPORT"
  python -B scripts/towel_demo100_control_tools.py select --root "$CONTROL_ROOT" \
    --report "$REPORT" --value-run "$VALUE_RUN" --checkpoints "${value_checkpoints[@]}"
  ;;
label)
  if [[ -z "${VALUE_CKPT:-}" ]]; then
    read -r VALUE_CKPT < "$CONTROL_ROOT/selected_value_checkpoint.txt"
  fi
  test -f "$VALUE_CKPT/model.safetensors"
  test -f "$CONTROL_ROOT/acp/manifest.json"
  "${launch[@]}" -m lerobot.scripts.lerobot_value_infer \
    --dataset.repo_id=local/towel_demo100_acp --dataset.root="$CONTROL_ROOT/acp" \
    --dataset.download_videos=false --inference.checkpoint_path="$VALUE_CKPT" \
    --runtime.device=cuda --runtime.batch_size=4 --runtime.num_workers=2 \
    --acp.enable=true --acp.n_step=50 --acp.positive_ratio=0.3 --acp.force_intervention_positive=false \
    --acp.value_field=complementary_info.value_v1 --acp.advantage_field=complementary_info.advantage_v1 \
    --acp.indicator_field=complementary_info.acp_indicator_v1 \
    --output_dir="$CONTROL_OUT/value_infer" --job_name=towel_demo100_labels
  python -B scripts/audit_towel_1130_acp_labels.py --root "$CONTROL_ROOT/acp" --output "$CONTROL_OUT/label_audit"
  python -B scripts/towel_demo100_control_tools.py audit --root "$CONTROL_ROOT/acp" \
    --report "$CONTROL_OUT/label_audit" --checkpoint "$VALUE_CKPT"
  ;;
train)
  python -B scripts/towel_demo100_control_tools.py check --root "$CONTROL_ROOT/acp"
  test -f "$POLICY_CKPT/model.safetensors"
  if [[ -e "$POLICY_RUN" ]]; then printf 'Policy output already exists: %s\n' "$POLICY_RUN" >&2; exit 1; fi
  mkdir -p "$CONTROL_OUT"
  "${launch[@]}" -m lerobot.scripts.lerobot_train \
    --dataset.repo_id=local/towel_demo100_acp --dataset.root="$CONTROL_ROOT/acp" \
    --dataset.video_backend=torchcodec --dataset.image_transforms.enable=false \
    --policy.path="$POLICY_CKPT" --policy.training_stage=stage2 \
    --policy.vlm_model_name=/mnt/ceph2/ckpt/InternVL3-1B --policy.vlm_num_layers=14 \
    --policy.use_peft=false --policy.use_flash_attn=true --policy.embedder_tensor_fastpath=true \
    --policy.enable_vlm_gradient_checkpointing=true --policy.gradient_checkpointing_use_reentrant=false \
    --policy.device=cuda --policy.push_to_hub=false --policy.dropout=0.2 \
    --policy.optimizer_lr=1e-6 --policy.optimizer_weight_decay=1e-3 --policy.optimizer_grad_clip_norm=1.0 \
    --policy.scheduler_warmup_steps=300 --policy.chunk_size=50 --policy.n_action_steps=50 \
    --batch_size="$POLICY_BATCH" --num_workers=2 --steps=20000 --log_freq=50 \
    --save_checkpoint=true --save_freq=5000 --eval_freq=0 --wandb.enable=false \
    --acp.enable=true --acp.indicator_field=complementary_info.acp_indicator_v1 --acp.indicator_dropout_prob=0.05 \
    --output_dir="$POLICY_RUN" --job_name=towel_demo100_acp_20k \
    2>&1 | tee "$CONTROL_OUT/acp.log"
  ;;
train-filtered)
  python -B scripts/towel_demo100_control_tools.py check --root "$FILTER_ROOT"
  test -f "$FILTER_ROOT/manifest.json"
  test -f "$POLICY_CKPT/model.safetensors"
  if [[ -e "$FILTER_POLICY_RUN" ]]; then printf 'Policy output already exists: %s\n' "$FILTER_POLICY_RUN" >&2; exit 1; fi
  mkdir -p "$CONTROL_OUT"
  "${launch[@]}" -m lerobot.scripts.lerobot_train \
    --dataset.repo_id=local/towel_demo100_acp_filtered --dataset.root="$FILTER_ROOT" \
    --dataset.video_backend=torchcodec --dataset.image_transforms.enable=false \
    --policy.path="$POLICY_CKPT" --policy.training_stage=stage2 \
    --policy.vlm_model_name=/mnt/ceph2/ckpt/InternVL3-1B --policy.vlm_num_layers=14 \
    --policy.use_peft=false --policy.use_flash_attn=true --policy.embedder_tensor_fastpath=true \
    --policy.enable_vlm_gradient_checkpointing=true --policy.gradient_checkpointing_use_reentrant=false \
    --policy.device=cuda --policy.push_to_hub=false --policy.dropout=0.2 \
    --policy.optimizer_lr=1e-6 --policy.optimizer_weight_decay=1e-3 --policy.optimizer_grad_clip_norm=1.0 \
    --policy.scheduler_warmup_steps=300 --policy.chunk_size=50 --policy.n_action_steps=50 \
    --batch_size="$POLICY_BATCH" --num_workers=2 --steps=20000 --log_freq=50 \
    --save_checkpoint=true --save_freq=5000 --eval_freq=0 --wandb.enable=false \
    --acp.enable=true --acp.indicator_field=complementary_info.acp_indicator_v1 \
    --acp.sample_mask_field=complementary_info.acp_train_mask --acp.indicator_dropout_prob=0.05 \
    --output_dir="$FILTER_POLICY_RUN" --job_name=towel_demo100_acp_filtered_20k \
    2>&1 | tee "$CONTROL_OUT/acp_filtered.log"
  ;;
*) printf 'Usage: bash %s {prepare|value|eval|label|prepare-filtered|train|train-filtered}\n' "$0" >&2; exit 2 ;;
esac
