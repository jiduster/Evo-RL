import os
from pathlib import Path
from lerobot.datasets.aggregate import aggregate_datasets
from lerobot.datasets.dataset_tools import remove_feature
from lerobot.datasets.lerobot_dataset import LeRobotDataset

src = Path(os.environ["SRC"])
work = Path(os.environ["WORK"])

names = [
    "bi_so101_0722_towel_0-9",
    "bi_so101_0722_towel_10-19",
    "bi_so101_0722_towel_20-29",
    "bi_so101_0722_towel_30-39",
    "bi_so101_0722_towel_40-49",
    "bi_so101_0722_towel_50-59",
    "bi_so101_0722_towel_60-69",
    "bi_so101_0722_towel_70-79",
    "bi_so101_0722_towel_80-89",
    "bi_so101_0722_towel_90-99",
]

compat_root = work / "bi_so101_0722_towel_0-9_compat"
merged_root = work / "bi_so101_0722_towel_100eps"

if compat_root.exists() or merged_root.exists():
    raise FileExistsError(
        f"输出目录已存在，请换一个 WORK 目录：{compat_root} 或 {merged_root}"
    )

first = LeRobotDataset(
    repo_id="local/bi_so101_0722_towel_0-9",
    root=src / names[0],
    video_backend="pyav",
)

remove_feature(
    first,
    feature_names="complementary_info.collector_policy_id",
    output_dir=compat_root,
    repo_id="local/bi_so101_0722_towel_0-9_compat",
)

roots = [compat_root] + [src / name for name in names[1:]]
repo_ids = ["local/bi_so101_0722_towel_0-9_compat"] + [
    f"local/{name}" for name in names[1:]
]

aggregate_datasets(
    repo_ids=repo_ids,
    roots=roots,
    aggr_repo_id="local/bi_so101_0722_towel_100eps",
    aggr_root=merged_root,
)

print(f"Merged dataset: {merged_root}")
