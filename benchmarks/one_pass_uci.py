# Copyright (c) 2026 Francesco Orabona
# Licensed under the MIT License. See LICENSE in the project root.

"""One shuffled pass on UCI datasets with >10,000 fitting examples.

    python -m benchmarks.one_pass_uci --compile

PF optimizers use the official Schedule-Free wrapper. Adam uses its last
iterate, 5% warm-up and cosine decay, with one peak rate selected on mean
validation loss across seeds. Test performance is evaluated after selection.
"""

import argparse
import copy
import csv
import hashlib
import json
import math
import shutil
from pathlib import Path
import time

import numpy as np
import torch

from .logistic import COLORS, OPTIMIZERS, evaluate, plot_results, run, save_metrics
from .tune_adam import read_metrics, tune
from .uci_data import CATALOG, PROTOCOL, prepare_data
from .storage import cached_test_curves, compact_results, digest, save_npz, save_shared, verified_curves


def seed_baseline_adam(output, rows, metadata):
    """Reuse the initial Adam run as a tuning candidate instead of training twice."""
    rate = metadata['optimizer_settings']['Adam']['lr']
    candidate = output / 'adam_tuning' / ('lr_' + '{:.12g}'.format(rate))
    if (candidate / 'run.json').exists():
        return
    candidate.mkdir(parents=True, exist_ok=True)
    single = copy.deepcopy(metadata)
    single.pop('adam_tuning', None)
    single['optimizer_settings'] = dict(Adam=single['optimizer_settings']['Adam'])
    single['runs'] = [status for status in single['runs'] if status['optimizer'] == 'Adam']
    with np.load(str(output / 'solutions.npz')) as saved:
        save_npz(candidate / 'solutions.npz',
                 {key: saved[key] for key in saved.files if key.startswith('Adam_')})
    with np.load(output / 'checkpoints.npz') as saved:
        save_npz(candidate / 'checkpoints.npz',
                 {key: saved[key] for key in saved.files if key.startswith('Adam_')})
    save_metrics(candidate, [row for row in rows if row['optimizer'] == 'Adam'], single)


def load_evaluation_data(name, data_dir, output):
    metadata = json.loads((output / 'run.json').read_text())
    prepared = prepare_data(name, data_dir, metadata['validation_fraction'], metadata['split_seed'],
                            metadata['device'], getattr(torch, metadata['dtype']))
    if (prepared['source'] != metadata['source']
            or prepared['preprocessing'] != metadata['preprocessing']
            or prepared['feature_scale'] != metadata['feature_scale']):
        raise ValueError('Test evaluation must reuse the frozen UCI data and fitting-only preprocessing')
    with np.load(str(output / 'split_indices.npz')) as split:
        for key in ('train', 'validation', 'test'):
            np.testing.assert_array_equal(split[key], prepared[key])
    return prepared


def load_test_data(name, data_dir, output):
    prepared = load_evaluation_data(name, data_dir, output)
    indices = prepared['test']
    return (prepared['features'][indices], prepared['labels'][indices],
            prepared['source'], prepared['test_policy'])


def evaluate_test(name, data_dir, output):
    metadata = json.loads((output / 'run.json').read_text())
    if (metadata['adam_tuning']['selection_split'] != 'validation'
            or metadata['adam_tuning']['selection_metric'] != 'logistic_loss'):
        raise ValueError('Freeze the validation-selected peak rate before test evaluation')
    features, labels, source, policy = load_test_data(name, data_dir, output)
    records = []
    with np.load(str(output / 'solutions.npz')) as saved:
        for algorithm in metadata['optimizer_settings']:
            iterate = 'last' if algorithm == 'Adam' else 'schedulefree'
            for seed in metadata['seeds']:
                weights = torch.from_numpy(saved['{}_seed{}_{}'.format(algorithm, seed, iterate)].copy()).to(features)
                error, loss = evaluate(features, labels, weights)
                records.append(dict(dataset=name, optimizer=algorithm, seed=seed,
                                    test_error=error, test_logistic_loss=loss))
    with (output / 'test_metrics.csv').open('w', newline='') as destination:
        writer = csv.DictWriter(destination, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    summaries = []
    for algorithm in metadata['optimizer_settings']:
        final = [row for row in records if row['optimizer'] == algorithm]
        errors = np.array([row['test_error'] * 100 for row in final])
        losses = np.array([row['test_logistic_loss'] for row in final])
        summaries.append(dict(dataset=name, optimizer=algorithm, fit_samples=metadata['fit_samples'],
                              test_samples=len(labels), peak_lr=metadata['optimizer_settings']['Adam']['lr'] if algorithm == 'Adam' else None,
                              test_error_mean_pct=float(errors.mean()), test_error_std_pct=float(errors.std(ddof=1)),
                              test_logistic_loss_mean=float(losses.mean()), test_logistic_loss_std=float(losses.std(ddof=1))))
    with (output / 'test_summary.csv').open('w', newline='') as destination:
        writer = csv.DictWriter(destination, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    (output / 'test_evaluation.json').write_text(json.dumps(dict(
        policy=policy, source=source, examples=len(labels), selection='mean final validation logistic loss',
        feature_scale_from_fit_only=metadata['feature_scale'], peak_lr=metadata['optimizer_settings']['Adam']['lr'],
        model_policy='fit subset only; no refit after selection', one_pass=True), indent=2) + '\n')
    return summaries


def test_curves(name, data_dir, output):
    """Score saved evaluation points after selection, without optimizer updates."""
    metadata = json.loads((output / 'run.json').read_text())
    if (metadata['adam_tuning']['selection_split'] != 'validation'
            or metadata['adam_tuning']['selection_metric'] != 'logistic_loss'
            or any(status['status'] != 'completed' for status in metadata['runs'])):
        raise ValueError('Freeze validation-selected hyperparameters before recording test curves')
    if verified_curves(output):
        compact_results(output)
        return read_metrics(output / 'test_curve_metrics.csv')
    if not (output / 'checkpoints.npz').exists():
        raise ValueError(
            'Saved training results have no evaluation-point coefficients. '
            'Completed runs will not be repeated automatically. Use a new output '
            'directory for a fresh experiment that records checkpoints.')
    immutable = {filename: hashlib.sha256((output / filename).read_bytes()).hexdigest()
                 for filename in ('run.json', 'metrics.csv', 'solutions.npz', 'checkpoints.npz', 'test_metrics.csv')}
    prepared = load_evaluation_data(name, data_dir, output)
    features, labels = prepared['features'], prepared['labels']
    x, y = features[prepared['test']], labels[prepared['test']]
    fit_x, fit_y = features[prepared['train']], labels[prepared['train']]
    val_x, val_y = features[prepared['validation']], labels[prepared['validation']]
    path = output / 'test_curve_metrics.csv'
    rows, training = cached_test_curves(output, metadata), read_metrics(output / 'metrics.csv')
    cached_pairs = {(row['optimizer'], row['seed']) for row in rows}
    with np.load(output / 'checkpoints.npz') as checkpoints, np.load(output / 'solutions.npz') as original:
        for algorithm in metadata['optimizer_settings']:
            for seed in metadata['seeds']:
                if (algorithm, seed) in cached_pairs:
                    print('Reusing verified test curve: {} | seed {}'.format(algorithm, seed), flush=True)
                    continue
                prefix = '{}_seed{}'.format(algorithm, seed)
                reference = sorted((row for row in training if row['optimizer'] == algorithm and row['seed'] == seed),
                                   key=lambda row: row['iteration'])
                if prefix + '_weights' not in checkpoints:
                    raise ValueError('Missing saved evaluation points for ' + prefix)
                steps, points = checkpoints[prefix + '_steps'], checkpoints[prefix + '_weights']
                np.testing.assert_array_equal(steps, [row['iteration'] for row in reference])
                if len(steps) == 0 or points.shape != (len(steps), features.shape[1]) or steps[-1] != metadata['iterations']:
                    raise ValueError('Incomplete evaluation-point coefficients for ' + prefix)
                suffix = 'last' if algorithm == 'Adam' else 'schedulefree'
                np.testing.assert_array_equal(points[-1], original[prefix + '_' + suffix])
                print('Evaluating saved checkpoints: {} | seed {}'.format(algorithm, seed), flush=True)
                for step, point, recorded in zip(steps, points, reference):
                    weights = torch.from_numpy(point.copy()).to(features)
                    for data_x, data_y, split in ((fit_x, fit_y, 'training'), (val_x, val_y, 'validation')):
                        error, loss = evaluate(data_x, data_y, weights)
                        if error != recorded[split + '_error'] or loss != recorded[split + '_logistic_loss']:
                            raise AssertionError('Saved coefficients differ from recorded fit/validation metrics')
                    error, loss = evaluate(x, y, weights)
                    rows.append(dict(optimizer=algorithm, seed=seed, iteration=int(step), examples_seen=int(step),
                                     test_error=error, test_logistic_loss=loss))
    with (output / 'test_metrics.csv').open() as recorded:
        final = {(row['optimizer'], int(row['seed'])): row for row in csv.DictReader(recorded)}
    for row in rows:
        if row['iteration'] == metadata['iterations']:
            original = final[row['optimizer'], row['seed']]
            for metric in ('test_error', 'test_logistic_loss'):
                if abs(row[metric] - float(original[metric])) > 1e-12:
                    raise AssertionError('Test-curve endpoint differs from final test measurement')
    for filename, expected in immutable.items():
        if hashlib.sha256((output / filename).read_bytes()).hexdigest() != expected:
            raise AssertionError('Frozen source was modified: ' + filename)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w', newline='') as destination:
        writer = csv.DictWriter(destination, fieldnames=[
            'optimizer', 'seed', 'iteration', 'examples_seen', 'test_error', 'test_logistic_loss'])
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)
    plot_results(rows, list(metadata['optimizer_settings']), output, metadata['optimizer_settings']['Adam']['lr'],
                 'test', name)
    (output / 'test_curves.json').write_text(json.dumps(dict(
        policy=prepared['test_policy'], source=prepared['source'], examples=len(y), hyperparameters_frozen=True,
        evaluation='saved coefficient checkpoints; no optimizer replay',
        hyperparameter_selection='validation loss only; no test-based tuning or checkpoint selection',
        adam_peak_lr=metadata['optimizer_settings']['Adam']['lr'], source_sha256=immutable,
        test_curve_metrics_sha256=digest(path),
        replay_matches_original_curves_and_coefficients=True), indent=2) + '\n')
    (output / 'test_curve_cache.json').unlink(missing_ok=True)
    compact_results(output)
    return rows


def overview(root, datasets, metric):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    columns = min(2, len(datasets))
    figure, axes = plt.subplots((len(datasets) + columns - 1) // columns, columns,
                                figsize=(13, 4 * ((len(datasets) + columns - 1) // columns)),
                                squeeze=False, constrained_layout=True)
    for ax, name in zip(axes.flat, datasets):
        path = 'test_curve_metrics.csv' if metric.startswith('test_') else 'metrics.csv'
        rows = read_metrics(root / name / path)
        metadata = json.loads((root / name / 'run.json').read_text())
        for algorithm in metadata['optimizer_settings']:
            subset = [row for row in rows if row['optimizer'] == algorithm]
            steps = sorted({row['iteration'] for row in subset})
            multiplier = 100. if metric.endswith('_error') else 1.
            values = [np.array([row[metric] * multiplier for row in subset if row['iteration'] == step]) for step in steps]
            mean = np.array([value.mean() for value in values])
            deviation = np.array([value.std(ddof=1) for value in values])
            ax.plot(steps, mean, label=algorithm, color=COLORS[algorithm])
            ax.fill_between(steps, mean - deviation, mean + deviation, color=COLORS[algorithm], alpha=.12)
        ax.set_xscale('log')
        ax.set_xlabel('Examples processed / optimizer updates')
        ax.set_ylabel(metric.replace('_', ' ').capitalize() + (' (%)' if metric.endswith('_error') else ''))
        ax.set_title('{}: {:,} fit examples; Adam peak {:g}'.format(name, metadata['fit_samples'], metadata['optimizer_settings']['Adam']['lr']))
        ax.grid(True, which='both', alpha=.2)
    for ax in list(axes.flat)[len(datasets):]:
        ax.set_visible(False)
    axes.flat[0].legend(fontsize=8, ncol=2)
    figure.suptitle('One shuffled pass; 3 ordering seeds; Adam last / PF official Schedule-Free output\nMean ± one sample standard deviation')
    figure.savefig(str(root / (metric + '.png')), dpi=160)
    figure.savefig(str(root / (metric + '.pdf')))
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', choices=list(CATALOG), default=list(CATALOG))
    parser.add_argument('--output-dir', default='benchmarks/uci_results')
    parser.add_argument('--data-dir', default='benchmarks/data/uci')
    parser.add_argument('--compile', action='store_true')
    parser.add_argument('--learning-rates', nargs='+', type=float, default=[.0001, .001, .01, .1, 1., 3., 10.])
    parser.add_argument('--refinement-rounds', type=int, default=1)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--test-curves-only', action='store_true', help='evaluate saved coefficient checkpoints; do not train or retune')
    mode.add_argument('--prepare-only', action='store_true', help='download UCI data and save splits/preprocessing without training')
    mode.add_argument('--compact-only', action='store_true', help='remove redundant files from verified completed results without training')
    args = parser.parse_args()
    if len(set(args.datasets)) != len(args.datasets):
        parser.error('datasets must not contain duplicates')
    if any(not math.isfinite(rate) or rate <= 0 for rate in args.learning_rates):
        parser.error('learning rates must be finite and positive')
    if args.refinement_rounds < 0:
        parser.error('refinement rounds must be nonnegative')
    if args.compile and not hasattr(torch, 'compile'):
        parser.error('--compile requires PyTorch 2 or newer')
    root, data_dir = Path(args.output_dir), Path(args.data_dir)
    root.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    for name in args.datasets:
        started = time.perf_counter()
        info = CATALOG[name]
        if args.compact_only:
            compact_results(root / name)
            continue
        if args.test_curves_only:
            test_curves(name, data_dir, root / name)
            continue
        prepared = prepare_data(name, data_dir)
        fit, validation, test = (prepared[key] for key in ('train', 'validation', 'test'))
        if len(fit) <= 10000:
            raise ValueError('Dataset must have more than 10,000 FIT examples: ' + name)
        output = root / name
        output.mkdir(parents=True, exist_ok=True)
        if (output / 'run.json').exists():
            frozen = json.loads((output / 'run.json').read_text())
            if (frozen.get('source') != prepared['source']
                    or frozen.get('preprocessing') != prepared['preprocessing']
                    or frozen.get('feature_scale') != prepared['feature_scale']):
                raise ValueError('Existing results use different data or preprocessing; choose a new output directory')
            with np.load(str(output / 'split_indices.npz')) as split:
                for key in ('train', 'validation', 'test'):
                    np.testing.assert_array_equal(split[key], prepared[key])
        summary = dict(dataset=name, uci_id=info['id'],
                       samples=len(prepared['labels']), raw_features=info['features'],
                       encoded_features=prepared['features'].shape[1] - 1,
                       fit_samples=len(fit), validation_samples=len(validation), test_samples=len(test),
                       test_policy=prepared['test_policy'], target_definition=prepared['target_definition'],
                       protocol=PROTOCOL, source=prepared['source'], feature_scale=prepared['feature_scale'])
        for key in ('train', 'validation', 'test'):
            values = prepared['labels'][prepared[key]]
            summary[key + '_class_counts'] = {'negative': int((values < 0).sum()), 'positive': int((values > 0).sum())}
        (output / 'prepared.json').write_text(json.dumps(summary, indent=2) + '\n')
        save_shared(output, prepared['preprocessing'], dict(train=fit, validation=validation, test=test))
        del prepared
        print('UCI {} ({}): {:,} fit / {:,} validation / {:,} test; {} encoded features'.format(
            name, info['id'], len(fit), len(validation), len(test), summary['encoded_features']), flush=True)
        if args.prepare_only:
            continue
        previous = json.loads((output / 'run.json').read_text()) if (output / 'run.json').exists() else None
        configuration = argparse.Namespace(
            output_dir=str(output), data_dir=str(data_dir), dataset=name,
            iterations=len(fit), batch_size=1, seeds=[0, 1, 2], eval_points=60, device='cpu', dtype='float32',
            threads=1, compile=args.compile, validation_fraction=.2, split_seed=42,
            adam_lr=previous['optimizer_settings']['Adam']['lr'] if previous else .001,
            adam_schedule='warmup_cosine', adam_warmup_fraction=.05,
            optimizers=list(OPTIMIZERS), resume=previous is not None)
        rows, metadata = run(configuration)
        seed_baseline_adam(output, rows, metadata)
        tune(argparse.Namespace(output_dir=str(output), data_dir=str(data_dir),
                                learning_rates=args.learning_rates, refinement_rounds=args.refinement_rounds))
        evaluate_test(name, data_dir, output)
        test_curves(name, data_dir, output)
        (output / 'timing.json').write_text(json.dumps(dict(wall_seconds=time.perf_counter() - started,
                                                          includes_compilation_downloads_tuning_and_plotting=True), indent=2) + '\n')
        print('Completed {} in {:.1f}s'.format(name, time.perf_counter() - started), flush=True)
    prepared_summaries = [json.loads((root / name / 'prepared.json').read_text())
                          for name in CATALOG if (root / name / 'prepared.json').exists()]
    if prepared_summaries:
        (root / 'datasets.json').write_text(json.dumps(dict(
            datasets=prepared_summaries), indent=2) + '\n')
    if args.prepare_only or args.compact_only:
        return
    # Adding datasets must preserve the earlier datasets in combined outputs.
    available = [name for name in CATALOG if (root / name / 'test_curves.json').exists()]
    summaries = []
    for name in available:
        with (root / name / 'test_summary.csv').open() as source:
            summaries.extend(csv.DictReader(source))
    if summaries:
        with (root / 'test_summary.csv').open('w', newline='') as destination:
            writer = csv.DictWriter(destination, fieldnames=list(summaries[0]))
            writer.writeheader()
            writer.writerows(summaries)
    for metric in ('training_error', 'test_error', 'training_logistic_loss', 'test_logistic_loss'):
        if available:
            overview(root, available, metric)
    if (root.resolve() == Path('benchmarks/uci_results').resolve()
            and set(available) == set(CATALOG)):
        shutil.copyfile(root / 'test_logistic_loss.png',
                        Path(__file__).resolve().parents[1] / 'figures' / 'uci_test_logistic_loss.png')


if __name__ == '__main__':
    main()
