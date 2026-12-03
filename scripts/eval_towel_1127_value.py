"""Compare Pistar06 checkpoints on the held-out November 27 HIL episodes."""

import argparse
import csv
import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
from lerobot.values.pistar06.modeling_pistar06 import (
    EpisodeTargetInfo,
    compute_normalized_value_targets,
    expected_value_from_logits,
    project_values_to_bins,
)
from lerobot.values.pistar06.processor_pistar06 import PISTAR06_IMAGE_MASK_KEY, PISTAR06_IMAGES_KEY

REPO_ROOT = Path(__file__).resolve().parents[1]
VAL_ROOT = REPO_ROOT / ".cache/towel_1127_value_v1/val"
RUN_ROOT = REPO_ROOT / "outputs/value_train/towel_1127_value_v1_8gpu"
OUTPUT_DIR = REPO_ROOT / "outputs/value_eval/towel_1127_value_v1"
INTERVENTION = "complementary_info.is_intervention"


def load_checkpoint(pretrained, dataset, device):
    value_cfg = PreTrainedConfig.from_pretrained(pretrained, local_files_only=True)
    value_cfg.device = device.type
    value_cfg.pretrained_path = pretrained
    policy = make_policy(cfg=value_cfg, ds_meta=dataset.meta)
    preprocessor, _ = make_pre_post_processors(
        policy_cfg=value_cfg,
        pretrained_path=pretrained,
        preprocessor_overrides={"device_processor": {"device": device.type}},
    )
    return policy, value_cfg, preprocessor


def make_targets(dataset, raw, train_cfg, value_cfg):
    targets_cfg = train_cfg["targets"]
    success_field = targets_cfg["success_field"]
    episode_info = {}
    for episode in dataset.meta.episodes:
        label = episode[success_field]
        if label not in ("success", "failure"):
            raise ValueError("All held-out episodes must have explicit success or failure labels.")
        idx = episode["episode_index"]
        episode_info[idx] = EpisodeTargetInfo(
            episode_index=idx,
            task_index=int(dataset.meta.tasks.loc[episode["tasks"][0], "task_index"]),
            length=episode["length"],
            success=(label == "success"),
        )

    # The held-out set can have a different longest episode. Use the training scale.
    train_dataset = train_cfg["dataset"]
    train_meta = LeRobotDatasetMetadata(train_dataset["repo_id"], root=train_dataset["root"])
    train_max_by_task = {}
    for episode in train_meta.episodes:
        task = episode["tasks"][0]
        train_max_by_task[task] = max(episode["length"], train_max_by_task.get(task, 0))
    task_max_lengths = {
        int(row.task_index): train_max_by_task[task]
        for task, row in dataset.meta.tasks.iterrows()
    }
    return compute_normalized_value_targets(
        episode_indices=np.asarray(raw["episode_index"], dtype=np.int64),
        frame_indices=np.asarray(raw["frame_index"], dtype=np.int64),
        episode_info=episode_info,
        task_max_lengths=task_max_lengths,
        c_fail_coef=targets_cfg["c_fail_coef"],
        clip_min=value_cfg.bin_min,
        clip_max=value_cfg.bin_max,
    )


@torch.inference_mode()
def predict_batches(policy, preprocessor, loader, targets, device, description):
    policy.eval()
    targets = torch.as_tensor(targets, device=device)
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()
    for raw_batch in tqdm(loader, desc=description, unit="batch"):
        indices = raw_batch["index"].to(device=device, dtype=torch.long)
        target = targets[indices]
        batch = preprocessor(raw_batch)
        with amp:
            logits = policy.model(
                input_ids=batch[OBS_LANGUAGE_TOKENS],
                attention_mask=batch[OBS_LANGUAGE_ATTENTION_MASK],
                images=batch[PISTAR06_IMAGES_KEY],
                image_attention_mask=batch[PISTAR06_IMAGE_MASK_KEY],
            )
        logits = logits.float()
        bins = policy.bin_centers
        value = expected_value_from_logits(logits, bins)
        ce = -(project_values_to_bins(target, bins) * logits.log_softmax(dim=-1)).sum(dim=-1)
        yield indices.cpu().numpy(), value.cpu().numpy(), ce.cpu().numpy()


def summarize(checkpoint, manifest, episode_indices, predictions, targets, ce, fps):
    abs_error = np.abs(predictions - targets)
    rows = []
    for episode in manifest:
        mask = episode_indices == episode["episode_index"]
        if mask.sum() != episode["length"]:
            raise ValueError(f"Frame count differs from the manifest for episode {episode['episode_index']}.")
        terminal_frames = min(episode["length"], round(3 * fps))
        rows.append(
            {
                "checkpoint": checkpoint,
                "episode_index": episode["episode_index"],
                "source_episode_number": episode["source_episode_number"],
                "outcome": episode["episode_success"],
                "had_intervention": bool(episode["intervention_frames"]),
                "frames": episode["length"],
                "value_mae": float(abs_error[mask].mean()),
                "distribution_ce": float(ce[mask].mean()),
                "terminal_predicted_value": float(predictions[mask][-terminal_frames:].mean()),
                "terminal_target_value": float(targets[mask][-terminal_frames:].mean()),
            }
        )
    summary = {
        "checkpoint": checkpoint,
        "episode_macro_mae": float(np.mean([row["value_mae"] for row in rows])),
        "frame_mae": float(abs_error.mean()),
        "frame_distribution_ce": float(ce.mean()),
    }
    for outcome in ("success", "failure"):
        group = [row for row in rows if row["outcome"] == outcome]
        summary[f"{outcome}_episode_mae"] = float(np.mean([row["value_mae"] for row in group]))
        summary[f"{outcome}_terminal_value"] = float(
            np.mean([row["terminal_predicted_value"] for row in group])
        )
    return summary, rows


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val-root", type=Path, default=VAL_ROOT)
    parser.add_argument("--run-root", type=Path, default=RUN_ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--checkpoints", nargs="+", default=["001000", "002000", "003000", "004000"])
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Run this on a GPU host or pass --device cpu.")

    dataset = LeRobotDataset("local/towel_1127_value_val", root=args.val_root, video_backend="torchcodec")
    manifest = json.loads((args.val_root / "manifest.json").read_text())
    raw = dataset.hf_dataset.with_format(None)
    raw_indices = np.asarray(raw["index"], dtype=np.int64)
    if not np.array_equal(raw_indices, np.arange(len(dataset))):
        raise ValueError("Expected contiguous frame indices in the prepared validation split.")
    episode_indices = np.asarray(raw["episode_index"], dtype=np.int64)
    frame_indices = np.asarray(raw["frame_index"], dtype=np.int64)
    interventions = np.asarray(raw[INTERVENTION], dtype=np.float32)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        pin_memory=device.type == "cuda",
    )
    summaries, episodes, frame_results = [], [], {}
    for checkpoint in args.checkpoints:
        pretrained = args.run_root / "checkpoints" / checkpoint / "pretrained_model"
        train_cfg = json.loads((pretrained / "value_train_config.json").read_text())
        policy, value_cfg, preprocessor = load_checkpoint(pretrained, dataset, device)
        targets = make_targets(dataset, raw, train_cfg, value_cfg)
        batches = list(predict_batches(policy, preprocessor, loader, targets, device, checkpoint))
        indices, predictions, ce = (np.concatenate(parts) for parts in zip(*batches, strict=True))
        if (
            not np.array_equal(indices, raw_indices)
            or not np.isfinite(predictions).all()
            or not np.isfinite(ce).all()
        ):
            raise RuntimeError(f"Missing, misordered, or non-finite predictions in {checkpoint}.")
        summary, rows = summarize(
            checkpoint, manifest, episode_indices, predictions, targets, ce, dataset.fps
        )
        summaries.append(summary)
        episodes.extend(rows)
        frame_results[checkpoint] = (targets, predictions)
        del policy, preprocessor

    summaries.sort(key=lambda result: result["episode_macro_mae"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "summary.csv", summaries)
    write_csv(args.output_dir / "episodes.csv", episodes)
    for checkpoint, (targets, predictions) in frame_results.items():
        with (args.output_dir / f"frames_{checkpoint}.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                ["episode_index", "frame_index", "is_intervention", "value_target", "predicted_value"]
            )
            writer.writerows(
                zip(episode_indices, frame_indices, interventions, targets, predictions, strict=True)
            )

    print(f"Validation: {len(manifest)} episodes, {len(dataset)} frames")
    for result in summaries:
        print(
            f"{result['checkpoint']}  episode MAE={result['episode_macro_mae']:.4f}  "
            f"success MAE={result['success_episode_mae']:.4f}  "
            f"failure MAE={result['failure_episode_mae']:.4f}  "
            f"CE={result['frame_distribution_ce']:.4f}"
        )
    print(f"Reports: {args.output_dir}")


if __name__ == "__main__":
    main()
