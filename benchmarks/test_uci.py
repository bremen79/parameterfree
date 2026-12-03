# Copyright (c) 2026 Francesco Orabona
# Licensed under the MIT License. See LICENSE in the project root.

"""Offline regressions for UCI preprocessing and the shared experiment pipeline."""

import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import call, patch
from urllib.error import HTTPError

import numpy as np
import pandas as pd
import torch

from . import logistic, one_pass_uci, tune_adam, uci_data
from .storage import compact_results, digest, save_shared


class UCIDataTests(unittest.TestCase):
    def test_fetch_retries_database_and_connection_failures_then_caches(self):
        from ucimlrepo.fetch import DatasetNotFoundError

        with tempfile.TemporaryDirectory() as temporary, fixture_catalog() as fetch, \
                patch.object(uci_data.time, 'sleep') as sleep:
            dataset = fetch.return_value
            fetch.side_effect = [DatasetNotFoundError('Invalid this.prisma.donated_datasets.findFirst() invocation'),
                                 ConnectionError('Error connecting to server'), dataset]
            with self.assertLogs('benchmarks.uci_data', level='WARNING'):
                first, source = uci_data.load_raw('fixture', temporary)
            self.assertEqual(fetch.call_count, 3)
            self.assertEqual(sleep.call_args_list, [call(2), call(4)])
            fetch.side_effect = AssertionError('Cached data must not access UCI')
            second, repeated = uci_data.load_raw('fixture', temporary)
            self.assertEqual(fetch.call_count, 3)
            self.assertEqual(source, repeated)
            pd.testing.assert_frame_equal(first, second, check_dtype=False)

    def test_fetch_exhaustion_leaves_no_partial_cache(self):
        from ucimlrepo.fetch import DatasetNotFoundError

        with tempfile.TemporaryDirectory() as temporary, fixture_catalog() as fetch, \
                patch.object(uci_data.time, 'sleep') as sleep:
            fetch.side_effect = DatasetNotFoundError('Invalid this.prisma.donated_datasets.findFirst() invocation')
            with self.assertLogs('benchmarks.uci_data', level='WARNING'), \
                    self.assertRaisesRegex(RuntimeError, 'dataset id=999 after 4 attempts'):
                uci_data.load_raw('fixture', temporary)
            self.assertEqual(fetch.call_count, 4)
            self.assertEqual(sleep.call_args_list, [call(2), call(4), call(8)])
            self.assertEqual(list(Path(temporary).iterdir()), [])

    def test_genuine_missing_dataset_and_invalid_metadata_are_not_retried(self):
        from ucimlrepo.fetch import DatasetNotFoundError

        for error in (DatasetNotFoundError('Dataset not found in repository'), ValueError('Invalid metadata')):
            with self.subTest(error=type(error).__name__), tempfile.TemporaryDirectory() as temporary, \
                    fixture_catalog() as fetch, patch.object(uci_data.time, 'sleep') as sleep:
                fetch.side_effect = error
                with self.assertRaises(type(error)):
                    uci_data.load_raw('fixture', temporary)
                self.assertEqual(fetch.call_count, 1)
                sleep.assert_not_called()
                self.assertEqual(list(Path(temporary).iterdir()), [])

    def test_wrapped_http_errors_distinguish_missing_data_from_outages(self):
        from ucimlrepo.fetch import DatasetNotFoundError

        for status, attempts, expected in ((404, 1, DatasetNotFoundError), (503, 4, RuntimeError)):
            def fail(**kwargs):
                try:
                    raise HTTPError('https://archive.ics.uci.edu/data.csv', status, 'HTTP error', None, None)
                except HTTPError as cause:
                    raise DatasetNotFoundError('Error reading data csv file') from cause

            with self.subTest(status=status), fixture_catalog() as fetch, \
                    patch.object(uci_data.time, 'sleep'), patch.object(uci_data.logging, 'getLogger'):
                fetch.side_effect = fail
                with self.assertRaises(expected):
                    uci_data._fetch_dataset(999)
                self.assertEqual(fetch.call_count, attempts)

    def test_shared_artifacts_reject_different_splits_and_orders(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            splits = dict(train=np.array([0, 1]), validation=np.array([2]), test=np.array([3]))
            orders = {'0': np.array([1, 0])}
            save_shared(root, {'numeric': []}, splits, orders)
            hashes = {p.name: digest(p) for p in root.iterdir()}
            save_shared(root, {'numeric': []}, splits, orders)
            self.assertEqual(hashes, {p.name: digest(p) for p in root.iterdir()})
            with self.assertRaises(AssertionError):
                save_shared(root, {'numeric': []}, splits, {'0': np.array([0, 1])})
            with self.assertRaises(AssertionError):
                save_shared(root, {'numeric': []}, dict(splits, test=np.array([4])), orders)
            with self.assertRaises(ValueError):
                save_shared(root, {'numeric': ['changed']}, splits, orders)
            with self.assertRaisesRegex(ValueError, 'dtype differs'):
                save_shared(root, {'numeric': []}, splits, {'0': orders['0'].astype(np.float32)})

    def test_adult_labels_and_original_test_partition(self):
        target = pd.Series(['<=50K', '>50K', '<=50K.', '>50K.'])
        self.assertEqual(uci_data.binary_labels('adult', target).tolist(), [-1, 1, -1, 1])
        target = pd.Series(['<=50K', '>50K'] * 16280 + ['<=50K']
                           + ['<=50K.', '>50K.'] * 8140 + ['<=50K.'])
        labels = uci_data.binary_labels('adult', target)
        train, validation, test, _ = uci_data.split_indices('adult', target, labels)
        np.testing.assert_array_equal(test, np.arange(32561, 48842))
        np.testing.assert_array_equal(np.sort(np.concatenate([train, validation])), np.arange(32561))
        self.assertEqual((len(train), len(validation)), (26048, 6513))
        with self.assertRaises(ValueError):
            uci_data.split_indices('adult', target.str.rstrip('.'), labels)

    def test_binary_definitions_and_invalid_targets(self):
        self.assertEqual(uci_data.binary_labels('covertype', pd.Series(range(1, 8))).tolist(),
                         [-1, 1, -1, -1, -1, -1, -1])
        self.assertEqual(uci_data.binary_labels('skin', pd.Series([1, 2])).tolist(), [-1, 1])
        self.assertEqual(uci_data.binary_labels('bank', pd.Series(['no', 'yes'])).tolist(), [-1, 1])
        self.assertEqual(uci_data.binary_labels('credit', pd.Series([0, 1])).tolist(), [-1, 1])
        self.assertEqual(uci_data.binary_labels('magic', pd.Series(['g', 'h'])).tolist(), [1, -1])
        for name, values in [('skin', [1, 3]), ('adult', ['>50K', None]), ('covertype', [1, 8])]:
            with self.assertRaises(ValueError):
                uci_data.binary_labels(name, pd.Series(values))

    def test_preprocessing_uses_fitting_rows_only(self):
        frame = pd.DataFrame(dict(number=[0., 2., np.nan, 1000., -500.],
                                  category=['a', 'b', 'a', 'held-out', None]))
        train = np.array([0, 1, 2])
        schema = uci_data.fit_preprocessor(frame, train)
        changed = frame.copy()
        changed.loc[3:, 'number'] = [1e10, -1e10]
        changed.loc[3:, 'category'] = ['other', '?']
        self.assertEqual(schema, uci_data.fit_preprocessor(changed, train))
        self.assertEqual(schema['numeric'][0]['median'], 1.)
        self.assertEqual(schema['numeric'][0]['span'], 2.)
        matrix = uci_data.transform(frame, schema)
        np.testing.assert_array_equal(matrix[:3, 0].numpy(), [0., 1., .5])
        np.testing.assert_array_equal(matrix[3:, 1:3].numpy(), np.zeros((2, 2)))
        self.assertTrue(torch.equal(matrix[:, -1], torch.ones(5)))

    def test_wide_categorical_offsets_do_not_overflow(self):
        frame = pd.DataFrame(dict(a=['category'+str(i) for i in range(140)], b=['x', 'y'] * 70))
        schema = uci_data.fit_preprocessor(frame, np.arange(140))
        matrix = uci_data.transform(frame, schema, np.float64)
        self.assertEqual(matrix.dtype, torch.float64)
        self.assertTrue(torch.equal(matrix[:, :140].sum(1), torch.ones(140, dtype=torch.float64)))
        self.assertTrue(torch.equal(matrix[:, 140:142].sum(1), torch.ones(140, dtype=torch.float64)))

    def test_cache_downloads_once_and_rejects_corruption(self):
        with tempfile.TemporaryDirectory() as temporary, fixture_catalog() as fetch:
            first, source = uci_data.load_raw('fixture', temporary)
            second, repeated = uci_data.load_raw('fixture', temporary)
            self.assertEqual(fetch.call_count, 1)
            self.assertEqual(source, repeated)
            pd.testing.assert_frame_equal(first, second, check_dtype=False)
            path = Path(temporary) / 'fixture.csv.gz'
            path.write_bytes(path.read_bytes() + b'corruption')
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                uci_data.load_raw('fixture', temporary)


class fixture_catalog:
    def __init__(self, rows=40):
        self.rows = rows

    def __enter__(self):
        values = pd.DataFrame(dict(number=[float(i % 7) for i in range(self.rows)],
                                   category=['a' if i % 3 else 'b' for i in range(self.rows)]))
        dataset = SimpleNamespace(data=SimpleNamespace(features=values, targets=pd.DataFrame({'label': [i % 2 for i in range(self.rows)]})),
                                  metadata=dict(name='Fixture', repository_url='https://example.invalid/fixture',
                                                data_url='https://example.invalid/data.csv'))
        self.catalog = patch.dict(uci_data.CATALOG, {'fixture': dict(id=999, rows=self.rows, features=2,
                                  positive=1, allowed=[0, 1], target='fixture label 1', official_test=False)})
        self.download = patch('ucimlrepo.fetch_ucirepo', return_value=dataset)
        self.catalog.start()
        return self.download.start()

    def __exit__(self, *exception):
        self.download.stop()
        self.catalog.stop()


class UCIPipelineTests(unittest.TestCase):
    def test_interrupted_runs_resume_only_unsaved_optimizer_seed_pairs(self):
        torch.set_num_threads(1)
        for phase in ('empty', 'training', 'candidate'):
            with self.subTest(phase=phase), tempfile.TemporaryDirectory() as temporary, \
                    fixture_catalog(), redirect_stdout(io.StringIO()):
                root = Path(temporary)
                output = root / 'results'
                names = ['Adam'] if phase == 'candidate' else ['Adam', 'COCOB']
                args = argparse.Namespace(output_dir=str(output), data_dir=str(root / 'data'), dataset='fixture',
                    iterations=25, batch_size=1, seeds=[0, 1], eval_points=6, device='cpu', dtype='float32',
                    threads=1, compile=False, validation_fraction=.2, split_seed=42, adam_lr=.01,
                    adam_schedule='warmup_cosine', adam_warmup_fraction=.05,
                    optimizers=names, resume=False, plot_splits=())
                if phase == 'candidate':
                    args.artifact_dir = str(root / 'shared')
                factory = logistic.make_optimizer
                constructions = []

                def interrupted(name, *positional, **keywords):
                    constructions.append(name)
                    if phase != 'empty' and len(constructions) == 2:
                        raise KeyboardInterrupt()
                    optimizer, update = factory(name, *positional, **keywords)
                    if phase == 'empty':
                        def update():
                            raise KeyboardInterrupt()
                    return optimizer, update

                with patch.object(logistic, 'make_optimizer', side_effect=interrupted), self.assertRaises(KeyboardInterrupt):
                    logistic.run(args)
                if phase == 'empty':
                    self.assertFalse((output / 'solutions.npz').exists())
                    first = None
                else:
                    with np.load(output / 'checkpoints.npz') as saved:
                        first = saved['Adam_seed0_weights'].copy()
                constructions.clear()

                def resumed(name, *positional, **keywords):
                    constructions.append(name)
                    return factory(name, *positional, **keywords)

                # Resume is detected from disk, even without an explicit flag.
                with patch.object(logistic, 'make_optimizer', side_effect=resumed):
                    rows, metadata = logistic.run(args)
                expected = ['Adam'] if phase == 'candidate' else (['Adam', 'COCOB', 'Adam', 'COCOB'] if phase == 'empty' else ['COCOB', 'Adam', 'COCOB'])
                self.assertEqual(constructions, expected)
                self.assertTrue(all(run['status'] == 'completed' for run in metadata['runs']))
                self.assertEqual(len(metadata['runs']), len(names) * 2)
                self.assertEqual(len({(r['optimizer'], r['seed'], r['iteration']) for r in rows}), len(rows))
                if first is not None:
                    with np.load(output / 'checkpoints.npz') as saved:
                        np.testing.assert_array_equal(first, saved['Adam_seed0_weights'])
                with patch.object(logistic, 'make_optimizer', side_effect=AssertionError('Unexpected retraining')):
                    logistic.run(args)

    def test_prepare_only_writes_current_manifest_without_training_or_plotting(self):
        with tempfile.TemporaryDirectory() as temporary, fixture_catalog(rows=20000), redirect_stdout(io.StringIO()):
            root = Path(temporary)
            arguments = ['one_pass_uci', '--datasets', 'fixture', '--prepare-only',
                         '--data-dir', str(root / 'data'), '--output-dir', str(root / 'results')]
            with patch('sys.argv', arguments), \
                    patch.object(one_pass_uci, 'run', side_effect=AssertionError('Unexpected training')), \
                    patch.object(one_pass_uci, 'overview', side_effect=AssertionError('Unexpected plotting')):
                one_pass_uci.main()
            output = root / 'results'
            manifest = json.loads((output / 'datasets.json').read_text())
            self.assertEqual(set(manifest), {'datasets'})
            self.assertEqual(len(manifest['datasets']), 1)
            self.assertEqual(manifest['datasets'][0]['dataset'], 'fixture')
            self.assertEqual(manifest['datasets'][0]['fit_samples'], 12800)
            self.assertEqual(set(manifest['datasets'][0]), set(json.loads((output / 'fixture/prepared.json').read_text())))
            self.assertNotIn('previous_dataset', manifest['datasets'][0])
            self.assertFalse((output / 'fixture/run.json').exists())

    def test_replacing_optimizer_reuses_other_runs_tuning_and_test_curves(self):
        from .storage import save_npz
        with tempfile.TemporaryDirectory() as temporary, fixture_catalog(), redirect_stdout(io.StringIO()):
            root = Path(temporary)
            output, data = root / 'results', root / 'data'
            args = argparse.Namespace(output_dir=str(output), data_dir=str(data), dataset='fixture',
                iterations=25, batch_size=1, seeds=[0, 1], eval_points=6, device='cpu', dtype='float32',
                threads=1, compile=False, validation_fraction=.2, split_seed=42, adam_lr=.01,
                adam_schedule='warmup_cosine', adam_warmup_fraction=.05,
                optimizers=['Adam', 'COCOB', 'KT'], plot_splits=())
            rows, metadata = logistic.run(args)
            one_pass_uci.seed_baseline_adam(output, rows, metadata)
            tuning = argparse.Namespace(output_dir=str(output), data_dir=str(data),
                                        learning_rates=[.01], refinement_rounds=0)
            tune_adam.tune(tuning)
            one_pass_uci.evaluate_test('fixture', data, output)
            old_curves = one_pass_uci.test_curves('fixture', data, output)
            before = json.loads((output / 'run.json').read_text())
            args.optimizers = ['Adam', 'COCOB', 'AdaptivePDE']
            original_factory = logistic.make_optimizer
            with patch.object(logistic, 'make_optimizer', wraps=original_factory) as factory:
                new_rows, new_metadata = logistic.run(args)
            self.assertEqual([call.args[0] for call in factory.call_args_list], ['AdaptivePDE', 'AdaptivePDE'])
            self.assertEqual(new_metadata['adam_tuning'], before['adam_tuning'])
            order = lambda row: (row['optimizer'], row['seed'], row['iteration'])
            self.assertEqual(sorted((row for row in new_rows if row['optimizer'] != 'AdaptivePDE'), key=order),
                             sorted((row for row in rows if row['optimizer'] != 'KT'), key=order))
            with np.load(output / 'solutions.npz') as saved:
                self.assertFalse(any(key.startswith('KT_') for key in saved.files))
            # Previously verified curves are sufficient even without their old
            # coefficient checkpoints: evaluating the new method must reuse them.
            with np.load(output / 'checkpoints.npz') as saved:
                save_npz(output / 'checkpoints.npz', {key: saved[key].copy() for key in saved.files
                                                     if key.startswith('AdaptivePDE_')})
            with patch.object(logistic, 'make_optimizer', side_effect=AssertionError('Unexpected retraining')):
                tune_adam.tune(tuning)
                one_pass_uci.evaluate_test('fixture', data, output)
                curves = one_pass_uci.test_curves('fixture', data, output)
            retained = [row for row in curves if row['optimizer'] != 'AdaptivePDE']
            self.assertEqual(retained, [row for row in old_curves if row['optimizer'] != 'KT'])
            self.assertEqual({row['optimizer'] for row in curves}, set(args.optimizers))
            compact_results(output)

    def test_all_methods_tuning_test_curves_and_resume(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temporary, fixture_catalog(), redirect_stdout(io.StringIO()):
            root = Path(temporary)
            data = root / 'data'
            outputs = []
            for compiled in (False, True):
                output = root / str(compiled)
                args = argparse.Namespace(output_dir=str(output), data_dir=str(data), dataset='fixture',
                    iterations=25, batch_size=1, seeds=[0, 1], eval_points=6, device='cpu', dtype='float32',
                    threads=1, compile=compiled, validation_fraction=.2, split_seed=42, adam_lr=.01,
                    adam_schedule='warmup_cosine', adam_warmup_fraction=.05,
                    optimizers=list(logistic.OPTIMIZERS), resume=False, plot_splits=())
                rows, metadata = logistic.run(args)
                self.assertTrue(all(status['status'] == 'completed' for status in metadata['runs']))
                self.assertEqual(metadata['iterations'], 25)
                prepared = uci_data.prepare_data('fixture', data)
                self.assertLessEqual(float(prepared['features'][prepared['train']].norm(dim=1).max()), 1.000001)
                outputs.append(output)
                args.resume = True
                with patch.object(logistic, 'make_optimizer', side_effect=AssertionError('Unexpected retraining')):
                    resumed, _ = logistic.run(args)
                self.assertEqual(rows, resumed)
            with np.load(str(outputs[0] / 'solutions.npz')) as eager, np.load(str(outputs[1] / 'solutions.npz')) as compiled:
                for key in eager.files:
                    np.testing.assert_allclose(eager[key], compiled[key], rtol=1e-5, atol=1e-6)
            output = outputs[0]
            rows = tune_adam.read_metrics(output / 'metrics.csv')
            metadata = json.loads((output / 'run.json').read_text())
            one_pass_uci.seed_baseline_adam(output, rows, metadata)
            tune_adam.tune(argparse.Namespace(output_dir=str(output), data_dir=str(data),
                                             learning_rates=[.001, .01], refinement_rounds=0))
            self.assertFalse((output / 'before_adam_tuning').exists())
            for candidate in (output / 'adam_tuning').glob('lr_*'):
                for filename in ('split_indices.npz', 'sample_orders.npz', 'preprocessing.json', 'training_error.png', 'training_error.pdf'):
                    self.assertFalse((candidate / filename).exists(), candidate / filename)
            records = one_pass_uci.evaluate_test('fixture', data, output)
            checkpoints = output / 'checkpoints.npz'
            saved_checkpoints = checkpoints.read_bytes()
            checkpoints.unlink()
            with patch.object(logistic, 'make_optimizer', side_effect=AssertionError('Unexpected retraining')), \
                    self.assertRaisesRegex(ValueError, 'will not be repeated automatically'):
                one_pass_uci.test_curves('fixture', data, output)
            checkpoints.write_bytes(saved_checkpoints)
            with patch.object(logistic, 'make_optimizer', side_effect=AssertionError('Test curves must not train again')):
                curves = one_pass_uci.test_curves('fixture', data, output)
            self.assertEqual(len(records), 8)
            self.assertEqual({row['optimizer'] for row in curves}, set(logistic.OPTIMIZERS))
            audit = json.loads((output / 'test_curves.json').read_text())
            self.assertTrue(audit['replay_matches_original_curves_and_coefficients'])
            self.assertEqual(json.loads((output / 'run.json').read_text())['adam_tuning']['selection_split'], 'validation')
            self.assertFalse((output / 'test_curve_replay').exists())
            # Clean up existing redundant outputs too; retain the canonical data.
            backup = output / 'before_adam_tuning'
            backup.mkdir()
            (backup / 'duplicate').write_text('unused')
            candidate = next((output / 'adam_tuning').glob('lr_*'))
            (candidate / 'split_indices.npz').write_bytes((output / 'split_indices.npz').read_bytes())
            compact_results(output)
            self.assertFalse(backup.exists())
            self.assertFalse((candidate / 'split_indices.npz').exists())
            snapshots = {p.name: digest(p) for p in output.iterdir() if p.is_file()}
            with patch.object(logistic, 'make_optimizer', side_effect=AssertionError('Unexpected retraining')):
                tune_adam.tune(argparse.Namespace(output_dir=str(output), data_dir=str(data),
                                                 learning_rates=[.001, .01], refinement_rounds=0))
                self.assertEqual(one_pass_uci.test_curves('fixture', data, output), curves)
                compact_results(output)
            self.assertEqual(snapshots, {p.name: digest(p) for p in output.iterdir() if p.is_file()})
            path = output / 'test_curve_metrics.csv'
            saved = path.read_bytes()
            path.write_bytes(saved + b'\n')
            with self.assertRaisesRegex(ValueError, 'metrics changed'):
                one_pass_uci.test_curves('fixture', data, output)
            path.write_bytes(saved)
            source = output / 'metrics.csv'
            saved = source.read_bytes()
            source.write_bytes(saved + b'\n')
            with self.assertRaisesRegex(ValueError, 'source changed'):
                compact_results(output)
            source.write_bytes(saved)
            ordering = output / 'sample_orders.npz'
            saved = ordering.read_bytes()
            with np.load(ordering) as archive:
                arrays = {key: archive[key].copy() for key in archive.files}
            arrays['0'] = arrays['0'][::-1]
            np.savez_compressed(ordering, **arrays)
            with self.assertRaisesRegex(ValueError, 'ordering changed'):
                compact_results(output)
            ordering.write_bytes(saved)
            # An optimizer-set change may have cached verified curves before a
            # crash. A changed tuning request must invalidate this cache too.
            from .storage import cache_test_curves
            cache_test_curves(output)
            self.assertTrue((output / 'test_curve_cache.json').exists())
            # A changed sweep invalidates old curves and evaluates the new request.
            tune_adam.tune(argparse.Namespace(output_dir=str(output), data_dir=str(data),
                                             learning_rates=[.001, .01, .1], refinement_rounds=0))
            self.assertFalse((output / 'test_curves.json').exists())
            self.assertFalse(path.exists())
            self.assertFalse((output / 'test_curve_cache.json').exists())
            one_pass_uci.evaluate_test('fixture', data, output)
            one_pass_uci.test_curves('fixture', data, output)


if __name__ == '__main__':
    unittest.main()
