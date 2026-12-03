"""Build the episode-level split for the November 27 towel value run."""

import argparse
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from lerobot.datasets.compute_stats import aggregate_stats, get_feature_stats
from lerobot.datasets.utils import write_stats

SOURCE = Path("/mnt/ceph2/SIPAIR_SO101_ARM_TeleOp_Bimanual")
OUTPUT = Path(__file__).resolve().parents[1] / ".cache/towel_1127_value_v1"
REVIEWED_TELEOP = (0, 3, 10, 13, 23, 29, 30, 39, 43, 46, 53, 56, 60, 66, 70, 73, 80, 86, 96, 99)
VAL_QUOTAS = {("success", False): 1, ("success", True): 2, ("failure", False): 4, ("failure", True): 3}
POLICY_ID = "complementary_info.collector_policy_id"
INTERVENTION = "complementary_info.is_intervention"


def read_shard(root, source):
    info = json.loads((root / "meta/info.json").read_text())
    episodes = pq.read_table(sorted(root.glob("meta/episodes/*/*.parquet"))).to_pylist()
    frames = pq.read_table(sorted(root.glob("data/*/*.parquet"))).sort_by("index")
    if len(episodes) != 10 or sum(ep["length"] for ep in episodes) != frames.num_rows:
        raise ValueError(f"Inconsistent source episode/frame totals in {root}")
    start_number = int(root.name.rsplit("_", 1)[-1].split("-")[0])
    for ep in episodes:
        idx, length = ep["episode_index"], ep["length"]
        start, end = ep["dataset_from_index"], ep["dataset_to_index"]
        data = frames.slice(start, end - start)
        if (
            len(data) != length
            or not np.all(data["episode_index"].to_numpy() == idx)
            or not np.array_equal(data["frame_index"].to_numpy(), np.arange(length))
            or not np.array_equal(data["index"].to_numpy(), np.arange(start, end))
        ):
            raise ValueError(f"Invalid frame indices for episode {idx} in {root}")
        outcome = ep.get("episode_success")
        if source == "teleop":
            if start_number + idx not in REVIEWED_TELEOP:
                continue
            outcome = "success"
            data = data.append_column(POLICY_ID, pa.array(["human"] * length))
        if outcome not in ("success", "failure"):
            raise ValueError(f"Missing or invalid outcome for episode {idx} in {root}")
        flags = data[INTERVENTION].to_numpy()
        if not np.isin(flags, (0, 1)).all():
            raise ValueError(f"Invalid intervention flags for episode {idx} in {root}")
        yield {
            "root": root,
            "source": source,
            "global_episode": start_number + idx,
            "outcome": outcome,
            "intervention_frames": int(flags.sum()),
            "info": info,
            "episode": ep,
            "data": data,
        }


def choose_validation(hil):
    strata = defaultdict(list)
    for record in hil:
        strata[record["outcome"], record["intervention_frames"] > 0].append(record)
    rng = random.Random(1127)
    validation = set()
    for key, quota in VAL_QUOTAS.items():
        validation.update(row["global_episode"] for row in rng.sample(strata[key], quota))
    return validation


def write_split(root, records, reference):
    info = reference["info"].copy()
    video_keys = [key for key, feature in info["features"].items() if feature["dtype"] == "video"]
    schema = reference["data"].schema
    tables, episode_rows, manifest, episode_video_stats = [], [], [], []
    video_links = {}
    start = 0
    for idx, row in enumerate(records):
        meta = row["episode"].copy()
        shard, source_info = row["root"], row["info"]
        common_features = set(source_info["features"]) - {POLICY_ID}
        if (
            any(info[k] != source_info[k] for k in ("fps", "robot_type", "codebase_version"))
            or common_features != set(info["features"]) - {POLICY_ID}
            or any(info["features"][k] != source_info["features"][k] for k in common_features)
            or meta["tasks"] != ["fold the towel"]
        ):
            raise ValueError(f"Source schema or task differs in {shard}")
        data = row["data"].select(schema.names).cast(schema)
        length = len(data)
        for column, values in {
            "episode_index": np.full(length, idx, dtype=np.int64),
            "index": np.arange(start, start + length, dtype=np.int64),
        }.items():
            data = data.set_column(schema.get_field_index(column), schema.field(column), pa.array(values))
        tables.append(data)
        manifest.append({
            "episode_index": idx,
            "source": row["source"],
            "source_root": str(shard),
            "source_episode_index": meta["episode_index"],
            "source_episode_number": row["global_episode"],
            "episode_success": row["outcome"],
            "intervention_frames": row["intervention_frames"],
            "length": length,
        })
        meta.update({
            "episode_index": idx,
            "episode_success": row["outcome"],
            "dataset_from_index": start,
            "dataset_to_index": start + length,
            "data/chunk_index": 0,
            "data/file_index": 0,
            "meta/episodes/chunk_index": 0,
            "meta/episodes/file_index": 0,
        })
        start += length
        for key in video_keys:
            prefix = f"videos/{key}/"
            original = (shard / source_info["video_path"].format(
                video_key=key, chunk_index=meta[prefix + "chunk_index"], file_index=meta[prefix + "file_index"]
            )).resolve(strict=True)
            chunk, file = video_links.setdefault(original, divmod(len(video_links), info["chunks_size"]))
            target = root / info["video_path"].format(video_key=key, chunk_index=chunk, file_index=file)
            if not target.is_symlink():
                target.parent.mkdir(parents=True, exist_ok=True)
                target.symlink_to(original)
            meta[prefix + "chunk_index"] = chunk
            meta[prefix + "file_index"] = file

        video_stats = defaultdict(dict)
        for field in list(meta):
            if field.startswith("stats/"):
                _, key, stat = field.split("/", 2)
                if key in video_keys:
                    value = np.asarray(meta[field])
                    if stat != "count":
                        value = value.reshape(3, 1, 1)
                    video_stats[key][stat] = value
                    meta[field] = value.tolist()
                else:
                    del meta[field]
        episode_video_stats.append(dict(video_stats))
        for key in schema.names:
            if not pa.types.is_string(schema.field(key).type):
                for stat, value in numeric_stats(data[key]).items():
                    meta[f"stats/{key}/{stat}"] = value.tolist()
        episode_rows.append(meta)

    frames = pa.concat_tables(tables)
    paths = {
        "data": root / info["data_path"].format(chunk_index=0, file_index=0),
        "episodes": root / "meta/episodes/chunk-000/file-000.parquet",
    }
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(frames, paths["data"])
    pq.write_table(pa.Table.from_pylist(episode_rows), paths["episodes"])
    shutil.copyfile(reference["root"] / "meta/tasks.parquet", root / "meta/tasks.parquet")
    info.update(total_episodes=len(records), total_frames=frames.num_rows, splits={"train": f"0:{len(records)}"})
    (root / "meta/info.json").write_text(json.dumps(info, indent=2) + "\n")
    stats = aggregate_stats(episode_video_stats)
    stats.update({
        key: numeric_stats(frames[key])
        for key in schema.names if not pa.types.is_string(schema.field(key).type)
    })
    write_stats(stats, root)
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    counts = Counter((row["source"], row["episode_success"]) for row in manifest)
    frame_counts = Counter()
    for row in manifest:
        frame_counts[row["episode_success"]] += row["length"]
    print(root.name, dict(counts), "frames by outcome:", dict(frame_counts), flush=True)


def numeric_stats(column):
    is_list = (
        pa.types.is_fixed_size_list(column.type)
        or pa.types.is_list(column.type)
        or pa.types.is_large_list(column.type)
    )
    array = (
        pc.list_flatten(column).to_numpy(zero_copy_only=False).reshape(len(column), -1)
        if is_list
        else column.to_numpy(zero_copy_only=False).reshape(-1, 1)
    )
    return get_feature_stats(array, axis=0, keepdims=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    hil = [
        row for shard in sorted((args.source / "20261127_HIL_0-49").glob("20261127_HIL_stage1_*"))
        for row in read_shard(shard, "hil")
    ]
    teleop = [
        row for day in ("20261126_0-49", "20261126_50-99")
        for shard in sorted((args.source / day).glob("bi_so101_1126_towel_*"))
        for row in read_shard(shard, "teleop")
    ]
    if {row["global_episode"] for row in hil} != set(range(50)) or len(hil) != 50:
        raise ValueError("Expected all 50 distinct HIL episodes")
    if tuple(row["global_episode"] for row in teleop) != REVIEWED_TELEOP:
        raise ValueError("Missing or duplicated visually reviewed teleoperation episodes")
    val_ids = choose_validation(hil)
    train = [row for row in hil if row["global_episode"] not in val_ids] + teleop
    val = [row for row in hil if row["global_episode"] in val_ids]
    if Counter(row["outcome"] for row in train) != {"success": 33, "failure": 27}:
        raise ValueError("Unexpected outcomes for the training split")
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".towel_value_", dir=args.output.parent) as temp:
        staged = Path(temp) / "dataset"
        write_split(staged / "train", train, hil[0])
        write_split(staged / "val", val, hil[0])
        staged.rename(args.output)
    print(f"Datasets ready at {args.output}", flush=True)


if __name__ == "__main__":
    main()
