# Copyright (c) 2026 Francesco Orabona
# Licensed under the MIT License. See LICENSE in the project root.

"""Shared dataset artifacts and cleanup of verified experiment intermediates."""

import hashlib
import json
from pathlib import Path
import shutil

import numpy as np


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_npz(path, arrays):
    """Replace an archive only after its complete contents have been written."""
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    try:
        with temporary.open('wb') as destination:
            np.savez_compressed(destination, **arrays)
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def save_shared(directory, preprocessing, splits, orders=None):
    """Save one canonical copy; reject different artifacts on continuation."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'preprocessing.json'
    if path.exists():
        if json.loads(path.read_text()) != preprocessing:
            raise ValueError('Shared preprocessing differs from this experiment')
    else:
        path.write_text(json.dumps(preprocessing, indent=2) + '\n')
    archives = {'split_indices.npz': splits}
    if orders is not None:
        archives['sample_orders.npz'] = orders
    for name, arrays in archives.items():
        path = directory / name
        if path.exists():
            with np.load(path) as saved:
                if set(saved.files) != set(arrays):
                    raise ValueError('Shared array keys differ: ' + str(path))
                for key, value in arrays.items():
                    stored = saved[key]
                    if stored.dtype != np.asarray(value).dtype:
                        raise ValueError('Shared array dtype differs: ' + str(path))
                    np.testing.assert_array_equal(stored, value)
        else:
            np.savez_compressed(path, **arrays)


def verified_curves(output):
    """Reuse completed curves only while all frozen result hashes match."""
    output = Path(output)
    path = output / 'test_curves.json'
    if not path.exists():
        return False
    audit = json.loads(path.read_text())
    if not (audit['hyperparameters_frozen'] and audit['replay_matches_original_curves_and_coefficients']):
        raise ValueError('Test curves have not passed frozen replay verification')
    for name, expected in audit['source_sha256'].items():
        if digest(output / name) != expected:
            raise ValueError('Frozen test-curve source changed: ' + name)
    if digest(output / 'test_curve_metrics.csv') != audit['test_curve_metrics_sha256']:
        raise ValueError('Verified test-curve metrics changed')
    metadata = json.loads((output / 'run.json').read_text())
    with np.load(output / 'split_indices.npz') as splits:
        encoded = b''.join(splits[key].tobytes() for key in ('train', 'validation', 'test'))
        if hashlib.sha256(encoded).hexdigest() != metadata['split_sha256']:
            raise ValueError('Canonical split indices changed')
    with np.load(output / 'sample_orders.npz') as orders:
        if set(orders.files) != set(metadata['order_sha256']):
            raise ValueError('Canonical ordering seeds changed')
        for seed in orders.files:
            if hashlib.sha256(orders[seed].tobytes()).hexdigest() != metadata['order_sha256'][seed]:
                raise ValueError('Canonical sample ordering changed')
    if json.loads((output / 'preprocessing.json').read_text()) != metadata['preprocessing']:
        raise ValueError('Canonical preprocessing changed')
    return True


def compact_results(output):
    """Discard only reproducible intermediates after a successful replay."""
    output = Path(output)
    if not verified_curves(output):
        raise ValueError('Verify frozen test curves before compacting results')
    for candidate in (output / 'adam_tuning').glob('lr_*'):
        for name in ('split_indices.npz', 'sample_orders.npz', 'preprocessing.json',
                     'training_error.png', 'training_error.pdf', 'summary.csv'):
            path = candidate / name
            if path.exists():
                path.unlink()
    for name in ('test_curve_replay', 'before_adam_tuning'):
        path = output / name
        if path.exists():
            shutil.rmtree(path)


def _pair_fingerprint(output, metadata, algorithm, seed):
    """Bind a test curve to its own configuration, training metrics and model."""
    import csv
    common = {key: value for key, value in metadata.items()
              if key not in ('runs', 'adam_tuning', 'optimizer_settings')}
    common['optimizer_settings'] = metadata['optimizer_settings'][algorithm]
    common['optimizer'] = algorithm
    common['seed'] = seed
    with (output / 'metrics.csv').open() as source:
        common['metrics'] = [row for row in csv.DictReader(source)
                             if row['optimizer'] == algorithm and int(row['seed']) == seed]
    suffix = 'last' if algorithm == 'Adam' else 'schedulefree'
    with np.load(output / 'solutions.npz') as saved:
        weights = saved['{}_seed{}_{}'.format(algorithm, seed, suffix)]
        common['model'] = dict(dtype=str(weights.dtype), shape=weights.shape,
                               sha256=hashlib.sha256(weights.tobytes()).hexdigest())
    return hashlib.sha256(json.dumps(common, sort_keys=True).encode()).hexdigest()


def cache_test_curves(output):
    """Preserve verified curves before intentionally adding/removing algorithms."""
    output = Path(output)
    if not verified_curves(output):
        return
    metadata = json.loads((output / 'run.json').read_text())
    pairs = {'{}_seed{}'.format(name, seed): _pair_fingerprint(output, metadata, name, seed)
             for name in metadata['optimizer_settings'] for seed in metadata['seeds']}
    (output / 'test_curve_cache.json').write_text(json.dumps(dict(
        metrics_sha256=digest(output / 'test_curve_metrics.csv'), pairs=pairs), indent=2) + '\n')
    (output / 'test_curves.json').unlink()


def cached_test_curves(output, metadata):
    """Return only individually verified curves compatible with this run."""
    import csv
    output = Path(output)
    path = output / 'test_curve_cache.json'
    if not path.exists():
        return []
    cache = json.loads(path.read_text())
    if digest(output / 'test_curve_metrics.csv') != cache['metrics_sha256']:
        raise ValueError('Cached test-curve metrics changed')
    valid = set()
    for name in metadata['optimizer_settings']:
        for seed in metadata['seeds']:
            prefix = '{}_seed{}'.format(name, seed)
            if prefix in cache['pairs']:
                if _pair_fingerprint(output, metadata, name, seed) != cache['pairs'][prefix]:
                    raise ValueError('Cached test-curve source changed: ' + prefix)
                valid.add((name, seed))
    with (output / 'test_curve_metrics.csv').open() as source:
        rows = [row for row in csv.DictReader(source)
                if (row['optimizer'], int(row['seed'])) in valid]
    for row in rows:
        for key in ('seed', 'iteration', 'examples_seen'):
            row[key] = int(row[key])
        for key in ('test_error', 'test_logistic_loss'):
            row[key] = float(row[key])
    return rows


def remove_algorithms(output, names):
    """Remove retired methods, retaining the verified curves of all others."""
    import csv
    output, names = Path(output), set(names)
    metadata = json.loads((output / 'run.json').read_text())
    if not names.intersection(metadata['optimizer_settings']):
        return
    cache_test_curves(output)
    for name in names:
        metadata['optimizer_settings'].pop(name, None)
    metadata['runs'] = [run for run in metadata['runs'] if run['optimizer'] not in names]
    for path in output.glob('*.csv'):
        with path.open() as source:
            reader = csv.DictReader(source)
            fields, rows = reader.fieldnames, list(reader)
        if fields and 'optimizer' in fields:
            with path.open('w', newline='') as destination:
                writer = csv.DictWriter(destination, fieldnames=fields)
                writer.writeheader()
                writer.writerows(row for row in rows if row['optimizer'] not in names)
    for filename in ('solutions.npz', 'checkpoints.npz'):
        path = output / filename
        if path.exists():
            with np.load(path) as saved:
                arrays = {key: saved[key].copy() for key in saved.files
                          if not any(key.startswith(name + '_seed') for name in names)}
            save_npz(path, arrays)
    (output / 'run.json').write_text(json.dumps(metadata, indent=2) + '\n')
    path = output / 'test_curve_cache.json'
    if path.exists():
        cache = json.loads(path.read_text())
        cache['metrics_sha256'] = digest(output / 'test_curve_metrics.csv')
        cache['pairs'] = {key: value for key, value in cache['pairs'].items()
                          if not any(key.startswith(name + '_seed') for name in names)}
        path.write_text(json.dumps(cache, indent=2) + '\n')
    # Completion hashes describe the old aggregate and are no longer current.
    (output / 'test_curves.json').unlink(missing_ok=True)
