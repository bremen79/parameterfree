# Copyright (c) 2026 Francesco Orabona
# Licensed under the MIT License. See LICENSE in the project root.

"""Tune ONE Adam peak rate by mean final last-iterate validation loss over seeds.

Called by the shared one-pass UCI runner. Uses its data, seeds and
execution settings. Saves every candidate's complete curves and coefficients.
Only Adam's rows/coefficients/settings are replaced in the comparison output.
"""

import argparse
import csv
import json
import math
from pathlib import Path
import shutil

import numpy as np
import torch

from .logistic import plot_results, run, save_metrics, summarize
from .storage import save_npz, verified_curves


def read_metrics(path):
    with Path(path).open() as source:
        rows = list(csv.DictReader(source))
    for row in rows:
        for name in ('seed', 'iteration', 'examples_seen'):
            row[name] = int(row[name])
        for name in ('training_error', 'training_logistic_loss', 'validation_error', 'validation_logistic_loss',
                     'test_error', 'test_logistic_loss'):
            if name in row:
                row[name] = float(row[name])
    return rows


def tune(args):
    output = Path(args.output_dir)
    original = json.loads((output / 'run.json').read_text())
    if 'Adam' not in original['optimizer_settings']:
        raise ValueError('The comparison must contain Adam')
    if not all(status['status'] == 'completed' for status in original['runs']):
        raise ValueError('Finish the original comparison before tuning Adam')
    selected = original.get('adam_tuning')
    if (selected is not None
            and selected['initial_grid'] == sorted(set(args.learning_rates))
            and selected['refinement_rounds'] == args.refinement_rounds
            and selected['best']['lr'] == original['optimizer_settings']['Adam']['lr']):
        return selected['best']
    tuning = output / 'adam_tuning'
    tuning.mkdir(exist_ok=True)
    torch.set_num_threads(original['threads'])
    results = {}

    def evaluate_candidate(learning_rate):
        # Canonical labels avoid duplicate candidates from geometric refinement.
        key = '{:.12g}'.format(learning_rate)
        if key in results:
            return
        learning_rate = float(key)
        candidate = tuning / ('lr_' + key)
        configuration = argparse.Namespace(
            output_dir=str(candidate), artifact_dir=str(output), data_dir=args.data_dir,
            iterations=original['iterations'],
            batch_size=original['batch_size'], seeds=original['seeds'],
            eval_points=original['eval_points'], device=original['device'],
            dtype=original['dtype'], threads=original['threads'], compile=original['compile'],
            validation_fraction=original['validation_fraction'], split_seed=original['split_seed'],
            adam_schedule=original['lr_schedule']['Adam'],
            adam_warmup_fraction=original['lr_schedule']['warmup_fraction'],
            dataset=original['dataset_name'],
            optimizers=['Adam'], adam_lr=learning_rate, resume=(candidate / 'run.json').exists(), plot_splits=())
        print('\nShared Adam lr={:g}; all seeds {}'.format(learning_rate, original['seeds']), flush=True)
        rows, metadata = run(configuration)
        if metadata['sha256'] != original['sha256']:
            raise ValueError('Tuning dataset differs from the original experiment')
        if metadata['split_sha256'] != original['split_sha256']:
            raise ValueError('Tuning split differs from the original experiment')
        final = [row for row in rows if row['iteration'] == original['iterations']]
        complete = (len(final) == len(original['seeds'])
                    and {row['seed'] for row in final} == set(original['seeds']))
        result = dict(lr=learning_rate, completed_seeds=len(final), eligible=complete,
                      mean_training_error_pct=float(np.mean([row['training_error'] for row in final]) * 100)
                      if complete else None,
                      std_training_error_pct=float(np.std([row['training_error'] for row in final], ddof=1) * 100)
                      if complete and len(final) > 1 else None,
                      mean_training_logistic_loss=float(np.mean([row['training_logistic_loss'] for row in final]))
                      if complete else None,
                      mean_validation_error_pct=float(np.mean([row['validation_error'] for row in final]) * 100)
                      if complete else None,
                      mean_validation_logistic_loss=float(np.mean([row['validation_logistic_loss'] for row in final]))
                      if complete else None, directory=str(candidate.relative_to(output)))
        results[key] = result
        with (tuning / 'sweep.csv').open('w', newline='') as destination:
            writer = csv.DictWriter(destination, fieldnames=list(result))
            writer.writeheader()
            writer.writerows(sorted(results.values(), key=lambda item: item['lr']))
        print('  mean final VALIDATION loss: {}; error: {}%'.format(
            result['mean_validation_logistic_loss'], result['mean_validation_error_pct']), flush=True)

    def best_result():
        eligible = [result for result in results.values() if result['eligible']]
        if not eligible:
            raise ValueError('No candidate completed every seed')
        return min(eligible, key=lambda item: (item['mean_validation_logistic_loss'],
                                               item['mean_validation_error_pct'], item['lr']))

    for learning_rate in sorted(set(args.learning_rates)):
        evaluate_candidate(learning_rate)
    for _ in range(args.refinement_rounds):
        best = best_result()['lr']
        rates = sorted(result['lr'] for result in results.values())
        position = rates.index(best)
        left = rates[position - 1] if position else best / 10
        right = rates[position + 1] if position + 1 < len(rates) else best * 10
        for learning_rate in (math.sqrt(left * best), math.sqrt(best * right)):
            evaluate_candidate(learning_rate)

    best = best_result()
    selected = output / best['directory']
    selected_metadata = json.loads((selected / 'run.json').read_text())
    rows = [row for row in read_metrics(output / 'metrics.csv') if row['optimizer'] != 'Adam']
    rows += read_metrics(selected / 'metrics.csv')
    with np.load(str(output / 'solutions.npz')) as saved:
        solutions = {key: saved[key].copy() for key in saved.files if not key.startswith('Adam_')}
    with np.load(str(selected / 'solutions.npz')) as saved:
        solutions.update({key: saved[key].copy() for key in saved.files})
    with np.load(output / 'checkpoints.npz') as saved:
        checkpoints = {key: saved[key].copy() for key in saved.files if not key.startswith('Adam_')}
    with np.load(selected / 'checkpoints.npz') as saved:
        checkpoints.update({key: saved[key].copy() for key in saved.files})
    metadata = dict(original)
    for key in ('average', 'evaluation'):
        metadata[key] = selected_metadata[key]
    metadata['optimizer_settings']['Adam'] = dict(lr=best['lr'])
    metadata['runs'] = [status for status in original['runs'] if status['optimizer'] != 'Adam']
    metadata['runs'] += selected_metadata['runs']
    metric_label, other_label = 'logistic loss', 'classification error'
    metadata['adam_tuning'] = dict(
        selection='one shared peak learning rate minimizing mean final LAST-ITERATE VALIDATION {} across all seeds'.format(metric_label),
        selection_split='validation',
        selection_metric='logistic_loss',
        tie_break='mean final last-iterate validation {}, then smaller learning rate'.format(other_label),
        seeds=original['seeds'], iterations=original['iterations'],
        best=best, candidates=sorted(results.values(), key=lambda item: item['lr']),
        initial_grid=sorted(set(args.learning_rates)), refinement_rounds=args.refinement_rounds)
    # A different tuning request invalidates previous test measurements.
    if (output / 'test_curves.json').exists():
        verified_curves(output)
        (output / 'test_curves.json').unlink()
    for name in ('test_curve_metrics.csv', 'test_curve_cache.json'):
        path = output / name
        if path.exists():
            path.unlink()
    replay = output / 'test_curve_replay'
    if replay.exists():
        shutil.rmtree(replay)
    save_npz(output / 'checkpoints.npz', checkpoints)
    save_npz(output / 'solutions.npz', solutions)
    save_metrics(output, rows, metadata)
    summarize(rows, metadata, output)
    plot_results(rows, list(metadata['optimizer_settings']), output, best['lr'],
                 'training', original['dataset_name'])
    (tuning / 'selection.json').write_text(json.dumps(metadata['adam_tuning'], indent=2) + '\n')
    print('\nSelected ONE shared peak lr={:g} by mean final validation {}: error {:.4f}%, loss {:.6f}'.format(
        best['lr'], metric_label, best['mean_validation_error_pct'],
        best['mean_validation_logistic_loss']), flush=True)
    return best
