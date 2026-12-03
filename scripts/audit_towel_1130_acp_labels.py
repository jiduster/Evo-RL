"""Read-only audit of the stored November 30 ACP advantage and binary labels."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


BASE = Path('/mnt/ceph2/SIPAIR_SO101_ARM_TeleOp_Bimanual')


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=BASE / 'prepared_datasets/towel_1130_acp_v1')
    parser.add_argument('--output', type=Path, default=Path('outputs/acp_audit/towel_1130_newvalue'))
    args = parser.parse_args()
    info = json.loads((args.root / 'meta/info.json').read_text())
    meta = {
        int(row['episode_index']): row
        for path in sorted((args.root / 'meta/episodes').glob('*/*.parquet'))
        for row in pq.read_table(path, columns=['episode_index', 'episode_success', 'length', 'tasks']).to_pylist()
    }
    value_key = 'complementary_info.value_v1'
    advantage_key = 'complementary_info.advantage_v1'
    indicator_key = 'complementary_info.acp_indicator_v1'
    fields = ['index', 'episode_index', 'frame_index', 'task_index',
              'complementary_info.is_intervention', value_key, advantage_key, indicator_key]
    table = pq.read_table(sorted((args.root / 'data').glob('chunk-*/*.parquet')), columns=fields)
    table = table.sort_by('index')
    arrays = {name: table[name].to_numpy() for name in fields}
    n = len(table)
    assert np.array_equal(arrays['index'], np.arange(n))
    assert n == info['total_frames']
    labels = arrays[indicator_key]
    assert np.isin(labels, [0, 1]).all() and np.issubdtype(labels.dtype, np.integer)
    assert all(np.isfinite(arrays[key]).all() for key in (value_key, advantage_key))
    assert set(meta) == set(arrays['episode_index'])

    task_max = defaultdict(int)
    for idx, episode in meta.items():
        mask = arrays['episode_index'] == idx
        frame_ids = arrays['frame_index'][mask]
        assert np.array_equal(frame_ids, np.arange(episode['length']))
        task_ids = np.unique(arrays['task_index'][mask])
        assert len(task_ids) == 1
        task_max[int(task_ids[0])] = max(task_max[int(task_ids[0])], int(episode['length']))

    # Reconstruct independently: r_t = G_t - G_(t+1), final r = G_final.
    # Sum up to 50 rewards and bootstrap only within the same episode.
    targets = np.empty(n, dtype=np.float32)
    recomputed = np.empty(n, dtype=np.float32)
    human = arrays['complementary_info.is_intervention'] > .5
    for idx, episode in meta.items():
        indices = np.flatnonzero(arrays['episode_index'] == idx)
        task_id = int(arrays['task_index'][indices[0]])
        length = len(indices)
        failure = episode['episode_success'] == 'failure'
        maximum = task_max[task_id]
        target = np.clip(-(length - np.arange(length) - 1 + maximum * failure) / (2 * maximum), -1, 0).astype(np.float32)
        values = arrays[value_key][indices]
        rewards = np.empty(length, dtype=np.float32)
        rewards[:-1] = target[:-1] - target[1:]
        rewards[-1] = target[-1]
        for frame in range(length):
            end = min(frame + 50, length)
            reward_sum = sum(float(r) for r in rewards[frame:end])
            bootstrap = float(values[end]) if end < length else 0.0
            recomputed[indices[frame]] = reward_sum + bootstrap - float(values[frame])
        targets[indices] = target

    thresholds = {
        int(task): float(np.quantile(arrays[advantage_key][arrays['task_index'] == task], .7))
        for task in task_max
    }
    expected_labels = np.asarray([
        int(adv >= thresholds[int(task)])
        for adv, task in zip(arrays[advantage_key], arrays['task_index'], strict=True)
    ])
    summary = {
        'root': str(args.root),
        'assumed_label_config': {'n_step': 50, 'c_fail_coef': 1, 'positive_ratio': .3, 'force_intervention_positive': False},
        'frames': n,
        'episodes': len(meta),
        'positive': int(labels.sum()),
        'thresholds': thresholds,
        'task_max_lengths': dict(task_max),
        'advantage_reconstruction_max_error': float(np.max(np.abs(recomputed - arrays[advantage_key]))),
        'advantage_reconstruction_mismatches_at_1e_6': int((np.abs(recomputed - arrays[advantage_key]) > 1e-6).sum()),
        'binary_threshold_mismatches': int((labels != expected_labels).sum()),
        'groups': [],
    }
    for outcome in ('success', 'failure'):
        for source in ('human', 'policy'):
            mask = np.asarray([meta[int(idx)]['episode_success'] == outcome for idx in arrays['episode_index']])
            mask &= human if source == 'human' else ~human
            count = int(mask.sum())
            summary['groups'].append({
                'outcome': outcome, 'source': source, 'frames': count,
                'positive': int(labels[mask].sum()),
                'positive_rate': float(labels[mask].mean()) if count else None,
            })

    episode_results, frame_results, segments = [], [], []
    for idx in sorted(meta):
        indices = np.flatnonzero(arrays['episode_index'] == idx)
        lab, hum = labels[indices], human[indices]
        values, adv = arrays[value_key][indices], arrays[advantage_key][indices]
        positive_starts = np.flatnonzero(lab)
        mixed_labels = sum(np.any(lab[start:min(start + 50, len(lab))] != lab[start]) for start in positive_starts)
        mixed_sources = sum(np.any(hum[start:min(start + 50, len(hum))] != hum[start]) for start in positive_starts)
        takeovers = np.flatnonzero(hum & ~np.r_[False, hum[:-1]])
        episode_results.append({
            'episode': idx, 'outcome': meta[idx]['episode_success'], 'frames': len(lab),
            'human_frames': int(hum.sum()), 'positive': int(lab.sum()),
            'human_positive': int(lab[hum].sum()), 'policy_positive': int(lab[~hum].sum()),
            'positive_chunk_mixed_labels': int(mixed_labels), 'positive_chunk_mixed_sources': int(mixed_sources),
            'last_3s_mean_value': float(values[-90:].mean()),
            'last_3s_mean_target': float(targets[indices][-90:].mean()),
            'takeover_seconds': ','.join(f'{frame / info["fps"]:.2f}' for frame in takeovers),
        })
        # Frame exports keep start-label and 50-frame lookahead explicit.
        for frame in range(len(lab)):
            frame_results.append({
                'episode': idx, 'frame': frame, 'seconds': frame / info['fps'],
                'outcome': meta[idx]['episode_success'], 'human': int(hum[frame]),
                'value': float(values[frame]), 'target': float(targets[indices[frame]]),
                'advantage': float(adv[frame]), 'positive': int(lab[frame]),
            })
        # A compact two-second segmentation for manual video review.
        for start in range(0, len(lab), 60):
            end = min(start + 60, len(lab))
            segments.append({
                'episode': idx, 'outcome': meta[idx]['episode_success'],
                'start_s': start / info['fps'], 'end_s': end / info['fps'],
                'human_fraction': float(hum[start:end].mean()),
                'positive_fraction': float(lab[start:end].mean()),
                'mean_advantage': float(adv[start:end].mean()),
            })

    summary['positive_chunks_with_mixed_labels'] = sum(r['positive_chunk_mixed_labels'] for r in episode_results)
    summary['positive_chunks_with_mixed_sources'] = sum(r['positive_chunk_mixed_sources'] for r in episode_results)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    write_csv(args.output / 'episodes.csv', episode_results)
    write_csv(args.output / 'frames.csv', frame_results)
    write_csv(args.output / 'segments_2s.csv', segments)
    print(json.dumps(summary, indent=2))
    print(f'Reports: {args.output}')


if __name__ == '__main__':
    main()
