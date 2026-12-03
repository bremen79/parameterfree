# Copyright (c) 2026 Francesco Orabona
# Licensed under the MIT License. See LICENSE in the project root.

"""Benchmark optimizer steps without forward/backward or state initialization.

Run from the repository root: python -m benchmarks.optimizer_step
"""

import argparse
from functools import partial

import torch
from torch.utils.benchmark import Timer

from parameterfree import COCOB, KT, ConicFTRL, CoordinateWise, BatchedOptimizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--compile', action='store_true')
    foreach_group = parser.add_mutually_exclusive_group()
    foreach_group.add_argument('--foreach', dest='foreach', action='store_true')
    foreach_group.add_argument('--no-foreach', dest='foreach', action='store_false')
    parser.set_defaults(foreach=None)
    parser.add_argument('--skip-finite-check', action='store_true')
    parser.add_argument('--workload', choices=['small', 'FashionMNIST', 'many tensors'])
    args = parser.parse_args()
    torch.manual_seed(0)
    workloads = {
        'small': [(1000,)] * 6,
        'FashionMNIST': [(1000, 784), (1000,), (1000, 1000), (1000,), (10, 1000), (10,)],
        'many tensors': [(1000,)] * 100,
    }
    print(f'PyTorch {torch.__version__}, {args.device}, {args.threads} thread(s)')
    factories = dict(Adam=torch.optim.Adam, COCOB=COCOB, KT=KT, cKT=partial(CoordinateWise, KT), ConicFTRL=ConicFTRL,
                     cConicFTRL=partial(CoordinateWise, ConicFTRL))
    for name, shapes in workloads.items():
        if args.workload is not None and name != args.workload:
            continue
        for label, factory in factories.items():
            parameters = [torch.nn.Parameter(torch.randn(shape, device=args.device)) for shape in shapes]
            optimizer_type = getattr(factory, 'func', factory)
            options = dict(compile=args.compile, error_if_nonfinite=not args.skip_finite_check) if (
                isinstance(optimizer_type, type) and issubclass(optimizer_type, (BatchedOptimizer, COCOB))) else {}
            if label in ('COCOB', 'KT', 'cKT'):
                options['foreach'] = args.foreach
            if label in ('KT', 'cKT'):
                options['max_grad_norm'] = 1.
            optimizer = factory(parameters, **options)
            update = torch.compile(optimizer.step) if args.compile and label == 'Adam' else optimizer.step
            for parameter in parameters:
                parameter.grad = torch.full_like(parameter, 1e-4)
            update()

            def step():
                update()

            measurement = Timer(stmt='step()', globals={'step': step}, num_threads=args.threads).blocked_autorange(min_run_time=0.3)
            print(f'{name:14} {label:10} {measurement.median * 1000:9.3f} ms')


if __name__ == '__main__':
    main()
