"""Build isolated demo100 + HIL50 datasets; never modify the source datasets."""

import argparse
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from prepare_towel_1127_value import write_split

REPO = Path(__file__).resolve().parents[1]
BASE = Path('/mnt/ceph2/SIPAIR_SO101_ARM_TeleOp_Bimanual/prepared_datasets')
DEFAULT_OUTPUT = REPO / '.cache/towel_demo100_control_v1'
OLD_ANNOTATIONS = {
    'complementary_info.value_v1', 'complementary_info.advantage_v1',
    'complementary_info.acp_indicator_v1',
}
COLLECTOR = 'complementary_info.collector_policy_id'
INTERVENTION = 'complementary_info.is_intervention'


def read_records(root, source):
    info = json.loads((root / 'meta/info.json').read_text())
    info['features'] = {key: value for key, value in info['features'].items() if key not in OLD_ANNOTATIONS}
    frames = pq.read_table(sorted(root.glob('data/*/*.parquet'))).sort_by('index')
    frames = frames.drop([key for key in OLD_ANNOTATIONS if key in frames.column_names])
    if source == 'demo':
        # Pure teleoperation is recorded separately from policy intervention.
        # Preserve the original intervention flag and identify its source explicitly.
        if COLLECTOR in frames.column_names:
            frames = frames.drop([COLLECTOR])
        frames = frames.append_column(COLLECTOR, pa.array(['human'] * len(frames)))
        info['features'][COLLECTOR] = {'dtype': 'string', 'shape': [1], 'names': ['collector_policy_id']}
    episodes = sorted(pq.read_table(sorted(root.glob('meta/episodes/*/*.parquet'))).to_pylist(),
                      key=lambda ep: ep['episode_index'])
    expected_count = 100 if source == 'demo' else 50
    assert len(episodes) == expected_count == info['total_episodes']
    assert np.array_equal(frames['index'].to_numpy(), np.arange(len(frames)))
    assert len(frames) == info['total_frames'] == sum(ep['length'] for ep in episodes)
    assert [ep['episode_index'] for ep in episodes] == list(range(expected_count))
    tasks = pq.read_table(root / 'meta/tasks.parquet')
    assert set(frames['task_index'].to_pylist()) == {0} and len(tasks) == 1
    records = []
    for ep in episodes:
        idx = int(ep['episode_index'])
        start, end = int(ep['dataset_from_index']), int(ep['dataset_to_index'])
        data = frames.slice(start, end - start)
        assert len(data) == ep['length']
        assert np.all(data['episode_index'].to_numpy() == idx)
        assert np.array_equal(data['frame_index'].to_numpy(), np.arange(len(data)))
        assert ep['tasks'] == ['fold the towel']
        flags = data[INTERVENTION].to_numpy()
        assert np.isin(flags, [0, 1]).all()
        for key in ('action', 'observation.state'):
            arr = np.asarray(data[key].to_pylist(), dtype=np.float32)
            assert arr.shape == (len(data), 12) and np.isfinite(arr).all()
        outcome = 'success' if source == 'demo' else ep['episode_success']
        if source == 'hil':
            expected = 'failure' if idx == 38 or idx >= 40 else 'success'
            assert outcome == expected, (idx, outcome, expected)
        records.append(dict(root=root, source=source, global_episode=idx, outcome=outcome,
                            intervention_frames=int(flags.sum()), info=info, episode=ep, data=data))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f'{args.output} already exists; preserve it or choose --output.')
    demo = read_records(BASE / 'bi_so101_1126_towel_100eps', 'demo')
    hil = read_records(BASE / 'towel_1130_acp_v1', 'hil')
    old_val = json.loads((BASE / 'towel_1130_value_v1/val/manifest.json').read_text())
    val_ids = {int(row['source_episode_number']) for row in old_val}
    assert len(val_ids) == 11
    train = demo + [row for row in hil if row['global_episode'] not in val_ids]
    val = [row for row in hil if row['global_episode'] in val_ids]
    acp = demo + hil
    assert Counter(r['outcome'] for r in train) == {'success': 131, 'failure': 8}
    assert Counter(r['outcome'] for r in val) == {'success': 8, 'failure': 3}
    # Use a shared column order and strip stale Arrow schema metadata.
    schema = hil[0]['data'].schema.remove_metadata()
    for record in acp:
        record['data'] = record['data'].select(schema.names).cast(schema)
    report = {
        'demo_success_labels': 'All original 100 SFT demonstrations treated as success as requested by user.',
        'hil_source': str(BASE / 'towel_1130_acp_v1'),
        'hil_actions': 'Reused prepared actions unchanged; retain previous command-saturation assumptions.',
        'value_validation_original_hil_ids': sorted(val_ids),
        'value_train_episodes': len(train), 'value_val_episodes': len(val), 'acp_episodes': len(acp),
        'acp_frames': sum(r['episode']['length'] for r in acp),
        'value_validation_scope': 'Held out from value fitting only; all 50 HIL enter ACP as in baseline.',
        'sampling': 'Uniform frames, no class/source reweighting; same as baseline.',
        'positive_labels': 'Computed later from new value; episode success does not force frame positive.',
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.demo100_control_', dir=args.output.parent) as tmp:
        staged = Path(tmp) / 'dataset'
        for name, records in [('value_train', train), ('value_val', val), ('acp', acp)]:
            write_split(staged / name, records, hil[0])
        (staged / 'preparation.json').write_text(json.dumps(report, indent=2) + '\n')
        staged.rename(args.output)
    print(json.dumps(report, indent=2))
    print(f'Prepared: {args.output}')


if __name__ == '__main__':
    main()
