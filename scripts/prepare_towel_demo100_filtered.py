"""Create a masked ACP dataset without changing the original labeled dataset.

The rows remain contiguous so LeRobot can still query 50-step action chunks.
Only action-chunk starts that cross from policy control into human control are
masked out of the policy sampler. The mask includes the bootstrap frame at
t+50, because that frame is used when computing the stored advantage.
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


REPO = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = REPO / ".cache/towel_demo100_control_v1/acp"
DEFAULT_OUTPUT = REPO / ".cache/towel_demo100_control_v1/acp_filtered_v1"
INTERVENTION = "complementary_info.is_intervention"
MASK = "complementary_info.acp_train_mask"


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    source = args.source.resolve()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"{output} already exists; refusing to overwrite it.")

    info = json.loads((source / "meta/info.json").read_text())
    if info["total_episodes"] != 150:
        raise ValueError(f"Expected 150 episodes, found {info['total_episodes']}.")
    paths = sorted((source / "data").glob("*/*.parquet"))
    if len(paths) != 1:
        raise ValueError(f"Expected one ACP data parquet, found {len(paths)}.")
    table = pq.read_table(paths[0]).sort_by("index")
    if table.column_names.count(MASK):
        raise ValueError(f"Source already contains {MASK}.")

    episode = np.asarray(table["episode_index"].to_numpy(), dtype=np.int64)
    frame = np.asarray(table["frame_index"].to_numpy(), dtype=np.int64)
    intervention = np.asarray(table[INTERVENTION].to_numpy(), dtype=np.int64)
    if not np.array_equal(np.asarray(table["index"].to_numpy()), np.arange(len(table))):
        raise ValueError("ACP data index is not contiguous.")
    keep = np.ones(len(table), dtype=np.int8)
    crossing_starts = []
    for ep in np.unique(episode):
        indices = np.flatnonzero(episode == ep)
        if not np.array_equal(frame[indices], np.arange(len(indices))):
            raise ValueError(f"Episode {ep} frame index is not contiguous.")
        human = intervention[indices] > 0
        for local in np.flatnonzero(~human):
            # The action chunk is t:t+50 and the t+50 observation is the
            # bootstrap used by the stored n-step advantage.
            end = min(local + 51, len(indices))
            if human[local:end].any():
                keep[indices[local]] = 0
                crossing_starts.append((int(ep), int(local)))

    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, output, symlinks=True)
    filtered_path = output / paths[0].relative_to(source)
    filtered = table.append_column(MASK, pa.array(keep, type=pa.int8()))
    pq.write_table(filtered, filtered_path, compression="snappy")

    info["features"][MASK] = {"dtype": "int8", "shape": [1], "names": ["acp_train_mask"]}
    (output / "meta/info.json").write_text(json.dumps(info, indent=4) + "\n")
    stats_path = output / "meta/stats.json"
    stats = json.loads(stats_path.read_text())
    stats[MASK] = {
        "min": [int(keep.min())],
        "max": [int(keep.max())],
        "mean": [float(keep.mean())],
        "std": [float(keep.std())],
        "count": [int(len(keep))],
    }
    stats_path.write_text(json.dumps(stats, indent=4) + "\n")

    source_provenance = json.loads((source / "label_provenance.json").read_text())
    data_hashes = {
        str(path.relative_to(output)): digest(path)
        for path in sorted((output / "data").glob("*/*.parquet"))
    }
    (output / "label_provenance.json").write_text(
        json.dumps(
            {
                "checkpoint": source_provenance["checkpoint"],
                "checkpoint_sha256": source_provenance["checkpoint_sha256"],
                "data_sha256": data_hashes,
                "filter": {
                    "mask_field": MASK,
                    "rule": "Exclude policy starts whose t:t+50 window contains human control.",
                    "masked_policy_starts": len(crossing_starts),
                    "kept_starts": int(keep.sum()),
                    "total_starts": len(keep),
                },
            },
            indent=2,
        )
        + "\n"
    )
    (output / "filter_provenance.json").write_text(
        json.dumps(
            {
                "source": str(source),
                "mask_field": MASK,
                "masked_policy_starts": len(crossing_starts),
                "kept_starts": int(keep.sum()),
                "total_starts": len(keep),
                "crossings_by_episode": {
                    str(ep): sum(1 for current, _ in crossing_starts if current == ep)
                    for ep in sorted({ep for ep, _ in crossing_starts})
                },
            },
            indent=2,
        )
        + "\n"
    )
    print(json.dumps({
        "source": str(source),
        "output": str(output),
        "mask_field": MASK,
        "masked_policy_starts": len(crossing_starts),
        "kept_starts": int(keep.sum()),
        "total_starts": len(keep),
        "kept_ratio": float(keep.mean()),
    }, indent=2))


if __name__ == "__main__":
    main()
