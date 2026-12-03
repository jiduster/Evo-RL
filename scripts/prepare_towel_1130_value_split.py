#!/usr/bin/env python
"""Create episode-disjoint value train/validation splits for the Nov 30 HIL set."""

import json
import random
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))

from scripts.prepare_towel_1127_value import write_split


SOURCE = Path("/mnt/ceph2/SIPAIR_SO101_ARM_TeleOp_Bimanual/prepared_datasets/towel_1130_acp_v1")
OUTPUT = Path("/mnt/ceph2/SIPAIR_SO101_ARM_TeleOp_Bimanual/prepared_datasets/towel_1130_value_v1")


def main() -> None:
    if not (SOURCE / "meta/info.json").is_file() or not (SOURCE / "manifest.json").is_file():
        raise FileNotFoundError(f"Prepared ACP dataset is missing: {SOURCE}")
    if OUTPUT.exists():
        raise FileExistsError(f"Value split already exists: {OUTPUT}")

    info = json.loads((SOURCE / "meta/info.json").read_text())
    episode_rows = [
        row
        for path in sorted((SOURCE / "meta/episodes").glob("*/*.parquet"))
        for row in pq.read_table(path).to_pylist()
    ]
    frame_paths = sorted((SOURCE / "data").glob("chunk-*/*.parquet"))
    frames = pa.concat_tables([pq.read_table(path) for path in frame_paths]).sort_by("index")
    if len(episode_rows) != 50 or len(frames) != int(info["total_frames"]):
        raise ValueError("Prepared HIL dataset must contain 50 complete episodes.")

    manifest = {int(row["episode_index"]): row for row in json.loads((SOURCE / "manifest.json").read_text())}
    outcomes = Counter(row["episode_success"] for row in episode_rows)
    if outcomes != Counter({"success": 39, "failure": 11}):
        raise ValueError(f"Unexpected episode labels: {dict(outcomes)}")
    outcomes_by_id = {int(row["episode_index"]): row["episode_success"] for row in episode_rows}
    if outcomes_by_id.get(18) != "success" or outcomes_by_id.get(38) != "failure":
        raise ValueError("Episode 18/38 do not match the human-confirmed labels.")

    records = []
    for episode in episode_rows:
        episode_id = int(episode["episode_index"])
        start, end = int(episode["dataset_from_index"]), int(episode["dataset_to_index"])
        data = frames.slice(start, end - start)
        if len(data) != int(episode["length"]):
            raise ValueError(f"Frame count mismatch for episode {episode_id}")
        interventions = data["complementary_info.is_intervention"].to_pylist()
        records.append({
            "root": SOURCE,
            "source": "hil",
            "global_episode": episode_id,
            "outcome": episode["episode_success"],
            "intervention_frames": sum(float(value) > 0.5 for value in interventions),
            "info": info,
            "episode": episode,
            "data": data,
        })

    success_ids = [row["global_episode"] for row in records if row["outcome"] == "success"]
    failure_ids = [row["global_episode"] for row in records if row["outcome"] == "failure"]
    if failure_ids != [38, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49]:
        raise ValueError(f"Unexpected failure episode IDs: {failure_ids}")

    rng = random.Random(1130)
    validation_ids = set(rng.sample(success_ids, 8) + [38] + rng.sample(failure_ids[1:], 2))
    train_records = [row for row in records if row["global_episode"] not in validation_ids]
    val_records = [row for row in records if row["global_episode"] in validation_ids]
    if Counter(row["outcome"] for row in train_records) != Counter({"success": 31, "failure": 8}):
        raise ValueError("Unexpected value training split balance.")
    if Counter(row["outcome"] for row in val_records) != Counter({"success": 8, "failure": 3}):
        raise ValueError("Unexpected value validation split balance.")

    reference = {"root": SOURCE, "info": info, "data": frames}
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{OUTPUT.name}-", dir=OUTPUT.parent) as temp:
        staged = Path(temp) / OUTPUT.name
        write_split(staged / "train", train_records, reference)
        write_split(staged / "val", val_records, reference)
        staged.rename(OUTPUT)

    print(f"Value datasets: {OUTPUT}")
    print("Train: 39 episodes (31 success, 8 failure)")
    print("Validation: 11 episodes (8 success, 3 failure)")
    print("Validation episode IDs:", sorted(validation_ids))


if __name__ == "__main__":
    main()
