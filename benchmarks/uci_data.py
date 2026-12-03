# Copyright (c) 2026 Francesco Orabona
# Licensed under the MIT License. See LICENSE in the project root.

"""Official UCI downloads, fixed splits and fitting-only preprocessing."""

import gzip
from importlib.metadata import version
import io
import json
import hashlib
import math
import logging
from http.client import IncompleteRead
from pathlib import Path
import time
from urllib.error import HTTPError, URLError

import numpy as np
import pandas as pd
import torch


CATALOG = {
    'adult': dict(id=2, rows=48842, features=14,
                  positive='>50K', target='income >50K versus <=50K', official_test=True),
    'skin': dict(id=229, rows=245057, features=3,
                 positive=2, allowed=[1, 2], target='non-skin (2) versus skin (1)', official_test=False),
    'covertype': dict(id=31, rows=581012, features=54,
                      positive=2, allowed=list(range(1, 8)), target='cover type 2 versus all other types',
                      official_test=False),
    'bank': dict(id=222, rows=45211, features=16,
                 positive='yes', allowed=['no', 'yes'], target='term deposit subscription (yes versus no)',
                 official_test=False),
    'credit': dict(id=350, rows=30000, features=23,
                   positive=1, allowed=[0, 1], target='payment default (1 versus 0)', official_test=False),
    'magic': dict(id=159, rows=19020, features=10,
                  positive='g', allowed=['g', 'h'], target='gamma signal (g) versus hadron background (h)',
                  official_test=False),
}
TARGET = '__target__'
PROTOCOL = 'uci-fit-minmax-onehot-v1'


def _temporary_fetch_failure(error):
    # ucimlrepo wraps transport errors and reports non-200 API responses as
    # DatasetNotFoundError, including UCI's internal database failures.
    from ucimlrepo.fetch import DatasetNotFoundError

    context, visited = error, set()
    while context is not None and id(context) not in visited:
        visited.add(id(context))
        if isinstance(context, HTTPError):
            return context.code in (408, 429) or 500 <= context.code < 600
        context = context.__cause__ or context.__context__
    if isinstance(error, DatasetNotFoundError):
        message = str(error).lower()
        return any(marker in message for marker in (
            'prisma', 'internal server error', 'service unavailable',
            'bad gateway', 'gateway timeout', 'too many requests'))
    return isinstance(error, (ConnectionError, TimeoutError, URLError,
                              json.JSONDecodeError, IncompleteRead))


def _fetch_dataset(dataset_id):
    from ucimlrepo import fetch_ucirepo

    for attempt in range(4):
        try:
            return fetch_ucirepo(id=dataset_id)
        except Exception as error:
            if not _temporary_fetch_failure(error):
                raise
            if attempt == 3:
                raise RuntimeError(
                    'UCI service failed while downloading dataset id={} after 4 attempts. '
                    'Retry the same command later; existing verified downloads remain cached. '
                    'This is a server/connection failure, not evidence that the dataset is missing.'
                    .format(dataset_id)) from error
            delay = 2 ** (attempt + 1)
            logging.getLogger(__name__).warning(
                'Temporary UCI failure for dataset id=%s (attempt %s/4); retrying in %ss.',
                dataset_id, attempt + 1, delay)
            time.sleep(delay)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_raw(name, data_dir):
    """Cache exactly the feature/target columns returned by fetch_ucirepo."""
    info = CATALOG[name]
    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)
    path, metadata_path = root / (name + '.csv.gz'), root / (name + '.source.json')
    if path.exists() and metadata_path.exists():
        source = json.loads(metadata_path.read_text())
        if source['uci_id'] != info['id'] or sha256_file(path) != source['sha256']:
            raise ValueError('Cached UCI data does not match its recorded ID and SHA-256')
        frame = pd.read_csv(path)
    else:
        dataset = _fetch_dataset(info['id'])
        if dataset.data.targets is None or dataset.data.targets.shape[1] != 1:
            raise ValueError('Expected exactly one UCI target column')
        frame = dataset.data.features.copy(deep=False)
        if TARGET in frame or not frame.index.equals(dataset.data.targets.index):
            raise ValueError('Invalid UCI feature/target alignment')
        frame[TARGET] = dataset.data.targets.iloc[:, 0]
        temporary = path.with_name(path.name + '.partial')
        try:
            with temporary.open('wb') as destination:
                with gzip.GzipFile(fileobj=destination, mode='wb', filename='', mtime=0) as compressed:
                    with io.TextIOWrapper(compressed, encoding='utf-8') as text:
                        frame.to_csv(text, index=False, chunksize=10000, lineterminator='\n')
            temporary.replace(path)
        finally:
            if temporary.exists():
                temporary.unlink()
        source = dict(uci_id=info['id'], name=dataset.metadata['name'],
                      repository_url=dataset.metadata['repository_url'],
                      data_url=dataset.metadata['data_url'],
                      dataset_doi=dataset.metadata.get('dataset_doi'),
                      last_updated=dataset.metadata.get('last_updated'),
                      client='ucimlrepo', client_version=version('ucimlrepo'),
                      target_column=str(dataset.data.targets.columns[0]),
                      sha256=sha256_file(path))
        metadata_path.write_text(json.dumps(source, indent=2) + '\n')
    if frame.shape != (info['rows'], info['features'] + 1) or TARGET not in frame:
        raise ValueError('UCI dataset dimensions differ from the recorded catalog: ' + name)
    return frame, source


def binary_labels(name, target):
    if target.isna().any():
        raise ValueError('Missing UCI target values')
    info = CATALOG[name]
    if name == 'adult':
        values = target.astype('string').str.strip().str.rstrip('.')
        if set(values) != {'<=50K', '>50K'}:
            raise ValueError('Unexpected Adult income labels')
    else:
        values = (target.astype('string').str.strip() if isinstance(info['positive'], str)
                  else pd.to_numeric(target, errors='raise'))
        if not set(values).issubset(info['allowed']):
            raise ValueError('Unexpected UCI target labels')
    labels = np.where(values.to_numpy() == info['positive'], 1., -1.)
    if set(labels) != {-1., 1.}:
        raise ValueError('Both binary classes are required')
    return torch.from_numpy(labels).to(torch.float32)


def stratified_split(labels, fraction, seed):
    """One fixed, disjoint stratified holdout, shared by all optimizer seeds."""
    values = labels.detach().cpu().numpy()
    classes, counts = np.unique(values, return_counts=True)
    total = int(math.ceil(len(values) * fraction))
    quotas = counts * (total / len(values))
    allocated = np.floor(quotas).astype(int)
    for index in np.argsort(-(quotas - allocated))[:total - allocated.sum()]:
        allocated[index] += 1
    generator = np.random.RandomState(seed)
    train, validation = [], []
    for label, count in zip(classes, allocated):
        indices = np.flatnonzero(values == label)
        if not 0 < count < len(indices):
            raise ValueError('Each class needs training and validation examples')
        generator.shuffle(indices)
        validation.extend(indices[:count])
        train.extend(indices[count:])
    train, validation = np.array(train), np.array(validation)
    generator.shuffle(train)
    generator.shuffle(validation)
    return train, validation


def split_indices(name, target, labels, validation_fraction=.2, split_seed=42):
    if CATALOG[name]['official_test']:
        # Adult's consolidated UCI CSV retains the original test-file suffix.
        # Fail if UCI changes this convention, instead of silently changing sets.
        is_test = target.astype('string').str.strip().str.endswith('.').to_numpy(dtype=bool)
        if (int((~is_test).sum()), int(is_test.sum())) != (32561, 16281):
            raise ValueError('Cannot identify the original Adult training/test partitions')
        pool, test = np.flatnonzero(~is_test), np.flatnonzero(is_test)
        policy = 'original Adult train/test partition, identified by original target punctuation'
    else:
        pool, test = stratified_split(labels, .2, split_seed + 1)
        policy = 'fixed stratified 20% holdout of the full UCI dataset'
    fit, validation = stratified_split(labels[pool], validation_fraction, split_seed)
    return pool[fit], pool[validation], test, policy


def categorical_values(column):
    return column.astype('string').str.strip().replace('?', pd.NA).fillna('<missing>')


def fit_preprocessor(features, train):
    """Fit medians, numeric min/max and categorical levels on FIT rows only."""
    numeric, categorical, names = [], [], []
    for name in features.columns:
        column = features[name].iloc[train]
        if pd.api.types.is_numeric_dtype(column):
            median = column.median()
            median = 0. if pd.isna(median) else float(median)
            filled = column.fillna(median)
            low, high = float(filled.min()), float(filled.max())
            numeric.append(dict(name=name, median=median, minimum=low, span=high - low or 1.))
            names.append(name)
        else:
            levels = sorted(categorical_values(column).unique().tolist())
            categorical.append(dict(name=name, levels=levels))
    for column in categorical:
        names.extend('{}={}'.format(column['name'], level) for level in column['levels'])
    return dict(protocol=PROTOCOL, numeric=numeric, categorical=categorical,
                feature_names=names, unknown_categories='all-zero block', missing_category='<missing>')


def transform(features, schema, dtype=np.float32):
    # Include the anchor-independent intercept in the later uniform norm bound.
    matrix = np.zeros((len(features), len(schema['feature_names']) + 1), dtype=dtype)
    offset = 0
    for column in schema['numeric']:
        values = pd.to_numeric(features[column['name']], errors='raise').fillna(column['median'])
        matrix[:, offset] = (values.to_numpy(dtype=np.float64) - column['minimum']) / column['span']
        offset += 1
    for column in schema['categorical']:
        codes = np.asarray(pd.Categorical(categorical_values(features[column['name']]),
                                          categories=column['levels']).codes, dtype=np.int64)
        present = codes >= 0
        matrix[np.flatnonzero(present), offset + codes[present]] = 1.
        offset += len(column['levels'])
    matrix[:, -1] = 1.
    if not np.isfinite(matrix).all():
        raise ValueError('Non-finite UCI features after preprocessing')
    return torch.from_numpy(matrix)


def prepare_data(name, data_dir, validation_fraction=.2, split_seed=42,
                 device='cpu', dtype=torch.float32):
    frame, source = load_raw(name, data_dir)
    labels = binary_labels(name, frame[TARGET])
    train, validation, test, policy = split_indices(name, frame[TARGET], labels,
                                                  validation_fraction, split_seed)
    features = frame.drop(columns=TARGET)
    schema = fit_preprocessor(features, train)
    matrix = transform(features, schema, np.float64 if dtype == torch.float64 else np.float32)
    scale = float(matrix[train].norm(dim=1).max().item())
    matrix.div_(scale)
    return dict(features=matrix.to(device=device, dtype=dtype), labels=labels.to(device=device, dtype=dtype),
                train=train, validation=validation, test=test, test_policy=policy,
                test_fraction=0. if CATALOG[name]['official_test'] else .2,
                preprocessing=schema, feature_scale=scale, source=source,
                target_definition=CATALOG[name]['target'])
