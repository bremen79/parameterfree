# Copyright (c) 2026 Francesco Orabona
# Licensed under the MIT License. See LICENSE in the project root.

"""Shared logistic-regression engine for the one-pass UCI runner.

Adam uses its last iterate and warm-up/cosine decay. Parameter-free methods
use the official Schedule-Free evaluation point. Each seed defines one
permutation shared by every method and learning-rate candidate.
"""

import csv
from functools import partial
import hashlib
import json
import math
from pathlib import Path
import platform

import numpy as np
import torch
from torch.nn import functional as F

from parameterfree import (AdaptivePDE, COCOB, ConicFTRL, CoordinateWise,
                           KT, PDE)
from .uci_data import prepare_data
from .storage import cache_test_curves, remove_algorithms, save_npz, save_shared


OPTIMIZERS = {
    'Adam': torch.optim.Adam,
    'COCOB': COCOB,
    'KT': KT,
    'cKT': partial(CoordinateWise, KT),
    'ConicFTRL': ConicFTRL,
    'cConicFTRL': partial(CoordinateWise, ConicFTRL),
    'cPDE': partial(CoordinateWise, PDE),
    'AdaptivePDE': AdaptivePDE,
}
FIELDS = ['optimizer', 'seed', 'iteration', 'examples_seen', 'training_error',
          'training_logistic_loss', 'validation_error', 'validation_logistic_loss']
COLORS = dict(Adam='tab:blue', COCOB='tab:orange', KT='tab:purple', cKT='tab:green',
              ConicFTRL='tab:red', cConicFTRL='tab:brown', cPDE='tab:pink',
              AdaptivePDE='tab:olive')


def adam_lr_factors(iterations, warmup_fraction):
    """Linear warm-up to the peak, then cosine decay reaching zero at T."""
    warmup = min(int(iterations * warmup_fraction), iterations - 1)
    steps = np.arange(1, iterations + 1, dtype=np.float64)
    if warmup:
        return np.where(steps <= warmup, steps / warmup,
                        .5 * (1 + np.cos(np.pi * (steps - warmup) / (iterations - warmup))))
    return .5 * (1 + np.cos(np.pi * (steps - 1) / max(1, iterations - 1)))


def logistic_gradient(features, labels, weights):
    """Gradient of mean log(1+exp(-y*x.w)); the data is fixed and dense."""
    margins = labels * features.mv(weights)
    return features.T.mv(-labels * torch.sigmoid(-margins)) / labels.numel()


@torch.no_grad()
def evaluate(features, labels, weights):
    scores = features.mv(weights)
    predictions = torch.where(scores >= 0, 1., -1.)
    error = (predictions != labels).double().mean().item()
    loss = F.softplus(-labels * scores).double().mean().item()
    if not math.isfinite(error) or not math.isfinite(loss):
        raise FloatingPointError('Non-finite evaluation metrics')
    return error, loss


def make_optimizer(name, weights, compile=False, adam_lr=1e-3):
    if compile:
        # Independent optimizer instances can otherwise exhaust Dynamo's
        # per-code-object guard cache across algorithms and repeated seeds.
        # This benchmark measures optimization quality, not compilation time.
        compiler = getattr(torch, 'compiler', None)
        reset = getattr(compiler, 'reset', None)
        if reset is None:
            reset = torch._dynamo.reset
        reset()
    if name == 'Adam':
        options = {}
        if compile:
            adam_lr = torch.tensor(adam_lr, dtype=weights.dtype, device=weights.device)
            options.update(foreach=False, capturable=weights.device.type == 'cuda')
        optimizer = torch.optim.Adam([weights], lr=adam_lr, **options)
        return optimizer, torch.compile(optimizer.step) if compile else optimizer.step
    # No clipping is required: the global feature scale already enforces the
    # gradient bounds. Keep the rule's default budget and no weight decay/lr decay.
    optimizer = OPTIMIZERS[name]([weights], compile=compile, error_if_nonfinite=True)
    from schedulefree import ScheduleFreeWrapperReference
    optimizer = ScheduleFreeWrapperReference(
        optimizer, momentum=.9, weight_lr_power=0, r=0, weight_decay_at_y=0)
    return optimizer, optimizer.step


def save_metrics(output, rows, metadata):
    # Publish completion last, after models, coefficient checkpoints and metrics.
    temporary = output / 'metrics.csv.tmp'
    with temporary.open('w', newline='') as destination:
        writer = csv.DictWriter(destination, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(output / 'metrics.csv')
    temporary = output / 'run.json.tmp'
    temporary.write_text(json.dumps(metadata, indent=2) + '\n')
    temporary.replace(output / 'run.json')


def summarize(rows, metadata, output):
    summary = []
    for name in metadata['optimizer_settings']:
        final = [row for row in rows if row['optimizer'] == name
                 and row['iteration'] == metadata['iterations']]
        errors = np.array([row['training_error'] * 100 for row in final])
        losses = np.array([row['training_logistic_loss'] for row in final])
        summary.append(dict(optimizer=name, completed_seeds=len(final),
                            training_error_mean_pct=float(errors.mean()) if len(final) else None,
                            training_error_std_pct=float(errors.std(ddof=1)) if len(final) > 1 else None,
                            training_logistic_loss_mean=float(losses.mean()) if len(final) else None,
                            validation_error_mean_pct=float(np.mean([row['validation_error'] for row in final]) * 100)
                            if final and final[0].get('validation_error') is not None else None,
                            validation_logistic_loss_mean=float(np.mean([row['validation_logistic_loss'] for row in final]))
                            if final and final[0].get('validation_logistic_loss') is not None else None))
    with (output / 'summary.csv').open('w', newline='') as destination:
        writer = csv.DictWriter(destination, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    return summary


def plot_results(rows, names, output, adam_lr, split, dataset):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(13, 4.5), constrained_layout=True)
    for name in names:
        records = [row for row in rows if row['optimizer'] == name]
        if not records:
            continue
        steps = sorted({row['iteration'] for row in records})
        for ax, metric, multiplier in ((axes[0], split + '_error', 100.),
                                       (axes[1], split + '_logistic_loss', 1.)):
            values = [np.array([row[metric] * multiplier for row in records
                                if row['iteration'] == step]) for step in steps]
            means = np.array([value.mean() for value in values])
            deviations = np.array([value.std(ddof=1) if value.size > 1 else 0.
                                   for value in values])
            label = 'Adam (peak lr={:g})'.format(adam_lr) if name == 'Adam' else name
            ax.plot(steps, means, label=label, color=COLORS[name], linewidth=1.8)
            ax.fill_between(steps, means - deviations, means + deviations,
                            color=COLORS[name], alpha=.12)
            ax.set_xscale('log')
            ax.set_xlabel('Iteration (minibatch updates)')
            ax.grid(True, which='both', alpha=.2)
    axes[0].set_ylabel(split.capitalize() + ' classification error (%)')
    axes[1].set_ylabel(split.capitalize() + ' logistic loss')
    axes[0].legend(fontsize=8, ncol=2)
    seed_count = len({row['seed'] for row in rows})
    uncertainty = ('Mean ± 1 SD across {} seeds'.format(seed_count)
                   if seed_count > 1 else 'Single seed')
    uncertainty += '; Adam: warm-up + cosine decay; one shuffled pass'
    policy = 'official schedule-free output'
    figure.suptitle('{} logistic regression — Adam: last iterate; others: {}; zero initialization\n'.format(dataset, policy) + uncertainty)
    figure.savefig(str(output / (split + '_error.png')), dpi=180)
    figure.savefig(str(output / (split + '_error.pdf')))
    plt.close(figure)


@torch.no_grad()
def run(args):
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    dataset = args.dataset
    if args.batch_size != 1 or args.adam_schedule != 'warmup_cosine':
        raise ValueError('Use one sample per update and Adam warm-up/cosine decay')
    dtype = getattr(torch, args.dtype)
    prepared = prepare_data(dataset, args.data_dir, args.validation_fraction, args.split_seed,
                            args.device, dtype)
    features, labels = prepared['features'], prepared['labels']
    train_indices, validation_indices, test_indices = (prepared[key] for key in ('train', 'validation', 'test'))
    fit_features, fit_labels = features[train_indices], labels[train_indices]
    validation_features, validation_labels = features[validation_indices], labels[validation_indices]
    provenance, scale = prepared['source'], prepared['feature_scale']
    n_features = features.shape[1] - 1
    test_fraction = prepared['test_fraction']
    orders = {}
    args.iterations = len(fit_labels)
    for seed in args.seeds:
        generator = torch.Generator().manual_seed(seed)
        orders[seed] = torch.randperm(len(fit_labels), generator=generator).reshape(-1, 1)
    checkpoints = set(np.unique(np.geomspace(1, args.iterations, args.eval_points).astype(int)))
    checkpoints.add(args.iterations)
    options = dict(Adam=dict(lr=args.adam_lr), COCOB=dict(alpha=100, eps=1e-8),
                   KT=dict(w=1e-4), cKT=dict(w=1e-4), ConicFTRL=dict(epsilon=1, gamma=1),
                   cConicFTRL=dict(epsilon=1, gamma=1), cPDE=dict(C=1),
                   AdaptivePDE=dict(epsilon=1, alpha=1))
    metadata = dict(dataset=dataset + ' training split',
                    url=provenance['repository_url'],
                    download_url=provenance['data_url'],
                    sha256=provenance['sha256'],
                    samples=len(labels), features_without_intercept=n_features, intercept=True,
                    feature_scale=scale, scaling='FIT-only median imputation, numeric min/max and categorical one-hot encoding; all features including intercept divided by FIT max row L2 norm',
                    fit_samples=len(fit_labels), validation_samples=len(validation_labels),
                    validation_fraction=args.validation_fraction, split_seed=args.split_seed,
                    split_sha256=hashlib.sha256(train_indices.tobytes() + validation_indices.tobytes() + test_indices.tobytes()).hexdigest(),
                    initialization='all coefficients and intercept zero',
                    objective='unregularized mean logistic loss',
                    average='non-Adam: official schedule-free evaluation point x; Adam: last iterate',
                    evaluation='fit and validation subsets; Adam last, others schedule-free output; no test evaluation; score >= 0 predicts +1',
                    sampling='one permutation without replacement; each fit example exactly once; seed controls ordering only',
                    iterations=args.iterations, batch_size=args.batch_size, seeds=args.seeds,
                    eval_points=args.eval_points,
                    device=args.device, dtype=args.dtype, threads=args.threads,
                    torch_version=torch.__version__, numpy_version=np.__version__, python=platform.python_version(),
                    compile=args.compile, error_if_nonfinite=True,
                    schedule_free=True,
                    optimizer_settings={name: options[name] for name in args.optimizers},
                    clipping=None, weight_decay=0,
                    lr_schedule=dict(Adam=args.adam_schedule, warmup_fraction=args.adam_warmup_fraction,
                                     minimum_lr_ratio=0., others='constant'),
                    band='mean +/- one sample standard deviation across seeds', runs=[])
    metadata.update(dataset_name=dataset, one_pass=True, test_fraction=test_fraction,
                    internal_test_samples=len(test_indices) if test_fraction else 0,
                    test_samples=len(test_indices), test_policy=prepared['test_policy'],
                    uci_id=provenance['uci_id'], source=provenance,
                    preprocessing=prepared['preprocessing'], target_definition=prepared['target_definition'])
    metadata['order_sha256'] = {str(seed): hashlib.sha256(order.numpy().tobytes()).hexdigest()
                                for seed, order in orders.items()}
    rows, solutions, completed, coefficient_checkpoints = [], {}, set(), {}
    if (output / 'run.json').exists():
        previous = json.loads((output / 'run.json').read_text())
        if {key: value for key, value in previous.items() if key not in ('runs', 'adam_tuning', 'optimizer_settings')} != {
                key: value for key, value in metadata.items() if key not in ('runs', 'optimizer_settings')}:
            raise ValueError('Resume settings must match the recorded experiment')
        for name in set(previous['optimizer_settings']).intersection(metadata['optimizer_settings']):
            if previous['optimizer_settings'][name] != metadata['optimizer_settings'][name]:
                raise ValueError('Resume optimizer settings differ: ' + name)
        if previous['optimizer_settings'] != metadata['optimizer_settings']:
            remove_algorithms(output, set(previous['optimizer_settings']) - set(metadata['optimizer_settings']))
            cache_test_curves(output)
            previous = json.loads((output / 'run.json').read_text())
        if 'adam_tuning' in previous:
            metadata['adam_tuning'] = previous['adam_tuning']
        metadata['runs'] = [status for status in previous['runs'] if status['status'] == 'completed']
        completed = {(status['optimizer'], status['seed']) for status in metadata['runs']}
        with (output / 'metrics.csv').open() as source:
            for row in csv.DictReader(source):
                for key in ('seed', 'iteration', 'examples_seen'):
                    row[key] = int(row[key])
                for key in ('training_error', 'training_logistic_loss', 'validation_error', 'validation_logistic_loss'):
                    row[key] = float(row[key])
                if (row['optimizer'], row['seed']) in completed:
                    rows.append(row)
        if (output / 'solutions.npz').exists():
            with np.load(str(output / 'solutions.npz')) as saved:
                solutions = {key: saved[key].copy() for key in saved.files}
        elif completed:
            raise ValueError('Saved completed runs are missing their model coefficients')
        if (output / 'checkpoints.npz').exists():
            with np.load(output / 'checkpoints.npz') as saved:
                coefficient_checkpoints = {key: saved[key].copy() for key in saved.files}
        for name, seed in completed:
            suffix = 'last' if name == 'Adam' else 'schedulefree'
            if '{}_seed{}_{}'.format(name, seed, suffix) not in solutions:
                raise ValueError('Saved completed run is missing coefficients: {} seed {}'.format(name, seed))
    save_shared(getattr(args, 'artifact_dir', output), prepared['preprocessing'],
                dict(train=train_indices, validation=validation_indices, test=test_indices),
                {str(seed): order.numpy().reshape(-1) for seed, order in orders.items()})
    for seed in args.seeds:
        indices = orders[seed].to(args.device)
        for name in args.optimizers:
            if (name, seed) in completed:
                print('Skipping {} | seed {} (saved completed run)'.format(name, seed), flush=True)
                continue
            weights = torch.nn.Parameter(torch.zeros(features.shape[1], device=args.device, dtype=dtype))
            wrapped = name != 'Adam'
            optimizer, update = make_optimizer(name, weights, args.compile, args.adam_lr)
            if wrapped:
                optimizer.train()
            rates = args.adam_lr * adam_lr_factors(args.iterations, args.adam_warmup_fraction)
            status = dict(optimizer=name, seed=seed, status='running', last_iteration=0)
            metadata['runs'].append(status)
            print('{} | seed {}'.format(name, seed), flush=True)
            save_metrics(output, rows, metadata)
            saved_steps, saved_weights = [], []
            try:
                for step, index in enumerate(indices, 1):
                    if name == 'Adam':
                        rate = float(rates[step - 1])
                        current_lr = optimizer.param_groups[0]['lr']
                        if isinstance(current_lr, torch.Tensor):
                            current_lr.fill_(rate)
                        else:
                            optimizer.param_groups[0]['lr'] = rate
                    weights.grad = logistic_gradient(fit_features[index], fit_labels[index], weights)
                    # At the final zero learning rate Adam cannot change the
                    # coefficients. Omit that final update: some compiled Torch
                    # tensor-lr paths form 0/0 for never-observed coordinates.
                    # No optimizer checkpoint is saved or continued past T.
                    if name != 'Adam' or rate > 0:
                        update()
                    if step in checkpoints:
                        if wrapped:
                            optimizer.eval()
                        if not torch.isfinite(weights).all():
                            raise FloatingPointError('Non-finite model weights')
                        error, loss = evaluate(fit_features, fit_labels, weights)
                        validation_error, validation_loss = evaluate(validation_features, validation_labels, weights)
                        saved_steps.append(step)
                        saved_weights.append(weights.detach().cpu().numpy().copy())
                        rows.append(dict(optimizer=name, seed=seed, iteration=step,
                                         examples_seen=step * args.batch_size,
                                         training_error=error, training_logistic_loss=loss,
                                         validation_error=validation_error, validation_logistic_loss=validation_loss))
                        status['last_iteration'] = step
                        if wrapped and step != args.iterations:
                            optimizer.train()
                status['status'] = 'completed'
                if wrapped:
                    optimizer.eval()
                    solutions['{}_seed{}_schedulefree'.format(name, seed)] = weights.detach().cpu().numpy()
                if not wrapped:
                    solutions['{}_seed{}_last'.format(name, seed)] = weights.detach().cpu().numpy()
                prefix = '{}_seed{}'.format(name, seed)
                coefficient_checkpoints[prefix + '_steps'] = np.asarray(saved_steps, dtype=np.int64)
                coefficient_checkpoints[prefix + '_weights'] = np.stack(saved_weights)
                save_npz(output / 'checkpoints.npz', coefficient_checkpoints)
                save_npz(output / 'solutions.npz', solutions)
            except (FloatingPointError, RuntimeError) as exception:
                if isinstance(exception, RuntimeError) and 'non-finite' not in str(exception):
                    raise
                status.update(status='failed', error=str(exception))
                print('  FAILED: {}'.format(exception), flush=True)
            save_metrics(output, rows, metadata)
            if status['status'] == 'completed':
                print('  {:,} updates: error {:.3%}, logistic loss {:.6f}'.format(step, error, loss), flush=True)
    if not hasattr(args, 'artifact_dir'):
        summarize(rows, metadata, output)
    for split in getattr(args, 'plot_splits', ('training',)):
        plot_results(rows, args.optimizers, output, args.adam_lr, split, dataset)
    return rows, metadata
