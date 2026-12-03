"""Checkpoint selection and label provenance for the demo100 control run."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['select', 'audit', 'check'])
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--report', type=Path)
    parser.add_argument('--value-run', type=Path)
    parser.add_argument('--checkpoints', nargs='+')
    parser.add_argument('--checkpoint', type=Path)
    args = parser.parse_args()
    marker = args.root / 'label_provenance.json'
    if args.phase == 'select':
        if not args.checkpoints:
            parser.error('select requires --checkpoints')
        with (args.report / 'summary.csv').open() as stream:
            rows = list(csv.DictReader(stream))
        if sorted(row['checkpoint'] for row in rows) != sorted(args.checkpoints):
            raise ValueError('Validation report does not match the requested checkpoints.')
        if not all(np.isfinite(float(row['episode_macro_mae'])) for row in rows):
            raise ValueError('Non-finite MAE in validation report.')
        best = min(rows, key=lambda row: float(row['episode_macro_mae']))
        checkpoint = (args.value_run / 'checkpoints' / best['checkpoint'] / 'pretrained_model').resolve()
        assert (checkpoint / 'model.safetensors').is_file()
        (args.root / 'selected_value_checkpoint.txt').write_text(str(checkpoint) + '\n')
        print('Selected by episode MAE (not proof of reliable advantage):', checkpoint)
        return
    paths = sorted((args.root / 'data').glob('*/*.parquet'))
    hashes = {str(p.relative_to(args.root)): digest(p) for p in paths}
    if args.phase == 'check':
        if not marker.is_file():
            raise SystemExit('No audited labels found. Run value, eval, then label before train.')
        data = json.loads(marker.read_text())
        assert data['data_sha256'] == hashes, 'Labels/data changed after audit; repeat label phase.'
        assert data['checkpoint_sha256'] == digest(Path(data['checkpoint']) / 'model.safetensors')
        print('Label provenance verified:', data['checkpoint'])
        return
    summary = json.loads((args.report / 'summary.json').read_text())
    assert summary['advantage_reconstruction_mismatches_at_1e_6'] == 0
    assert summary['binary_threshold_mismatches'] == 0
    manifest = json.loads((args.root / 'manifest.json').read_text())
    assert len(manifest) == 150
    table = pq.read_table(paths, columns=['episode_index', 'complementary_info.acp_indicator_v1'])
    indices = table['episode_index'].to_numpy()
    labels = table['complementary_info.acp_indicator_v1'].to_numpy()
    groups = []
    for source in ('demo', 'hil'):
        for outcome in ('success', 'failure'):
            ids = [row['episode_index'] for row in manifest
                   if row['source'] == source and row['episode_success'] == outcome]
            mask = np.isin(indices, ids)
            if not mask.any():
                continue
            group = dict(source=source, outcome=outcome, episodes=len(ids), frames=int(mask.sum()),
                         positive=int(labels[mask].sum()), positive_rate=float(labels[mask].mean()))
            groups.append(group)
            print(group)
    marker.write_text(json.dumps(dict(checkpoint=str(args.checkpoint.resolve()),
                                     checkpoint_sha256=digest(args.checkpoint / 'model.safetensors'),
                                     data_sha256=hashes, groups=groups), indent=2) + '\n')


if __name__ == '__main__':
    main()
