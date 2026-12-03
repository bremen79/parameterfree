# Copyright (c) 2026 Francesco Orabona
# Licensed under the MIT License. See LICENSE in the project root.

"""Profile warmed-up FashionMNIST training and optimizer updates.

python -m benchmarks.profile_fashionmnist --device cuda
"""

import argparse
from collections import defaultdict
import gc
import hashlib
import json
import math
from pathlib import Path
import statistics
import time
import zipfile

import torch
from torch.nn import functional as F

import parameterfree


def _synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def _make_case(name, initial, images, targets, hidden_size, compile, checked, foreach):
    from examples.compare_fashionmnist import FashionMNISTModel, OPTIMIZERS
    model = FashionMNISTModel(hidden_size).to(images.device)
    model.load_state_dict(initial)
    model.train()
    options = {} if name == 'Adam' else dict(compile=compile, error_if_nonfinite=checked)
    if name in ('COCOB', 'KT', 'cKT'):
        options['foreach'] = foreach
    if name in ('KT', 'cKT'):
        options['max_grad_norm'] = 1.
    optimizer = OPTIMIZERS[name](model.parameters(), **options)
    update = torch.compile(optimizer.step) if compile and name == 'Adam' else optimizer.step

    def train_step():
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(images), targets)
        loss.backward()
        update()
        return loss.detach()

    return dict(model=model, optimizer=optimizer, train_step=train_step, update=update)


def _measure(function, steps, device):
    # No per-step synchronization: retain CPU/GPU overlap inside the window.
    _synchronize(device)
    start = time.perf_counter()
    for _ in range(steps):
        function()
    _synchronize(device)
    return (time.perf_counter() - start) * 1000 / steps


def _summarize_trace(events, steps, cuda):
    kernel_times, kernel_counts = defaultdict(float), defaultdict(int)
    memory_times, memory_counts = defaultdict(float), defaultdict(int)
    launch_cpu_us = 0.
    for event in events:
        name = event.name
        # Kineto also reports CUDA-side user annotations as device events.
        # They span kernels and must not be counted again as GPU work.
        if (getattr(event, 'is_user_annotation', False)
                or name.startswith('Optimizer.step#') or name == 'profile_optimizer_update'):
            continue
        if event.device_type == torch.autograd.DeviceType.CUDA:
            duration = event.time_range.elapsed_us()
            memory = 'memcpy' in name.lower() or 'memset' in name.lower()
            times, counts = (memory_times, memory_counts) if memory else (kernel_times, kernel_counts)
            times[name] += duration
            counts[name] += 1
        elif name.lower().startswith(('cudalaunch', 'culaunch')):
            launch_cpu_us += event.self_cpu_time_total
    available = cuda and bool(kernel_counts or memory_counts)
    metrics = dict(
        gpu_kernel_ms=sum(kernel_times.values()) / (1000 * steps) if available else None,
        gpu_kernels_per_step=sum(kernel_counts.values()) / steps if available else None,
        gpu_memory_ms=sum(memory_times.values()) / (1000 * steps) if available else None,
        gpu_memory_events_per_step=sum(memory_counts.values()) / steps if available else None,
        launch_cpu_us_per_step=launch_cpu_us / steps if available else None,
    )
    details = []
    for kind, times, counts in (('kernel', kernel_times, kernel_counts), ('memory', memory_times, memory_counts)):
        for name in times:
            details.append(dict(kind=kind, name=name, calls_per_step=counts[name] / steps,
                                gpu_ms_per_step=times[name] / (1000 * steps)))
    details.sort(key=lambda row: row['gpu_ms_per_step'], reverse=True)
    return metrics, details


def profile_optimizers(data, *, optimizer_names=None, hidden_size=1000, batch_size=100,
                       warmup=20, steps=100, repeats=6, trace_steps=10, compile=True,
                       error_if_nonfinite=False, foreach=None, compare_foreach=False, seed=0,
                       output_dir='fashionmnist_profile'):
    """Measure timing without the profiler, then collect separate update traces.

    Each method starts from identical weights on the same fixed real-data batch.
    Training-core timings include zero_grad, forward/loss, backward, and update.
    They exclude data gathering, online metrics, and evaluation. Update-only
    timings reuse real gradients capped to global L2 norm 0.05, keeping repeated
    constant-feedback KT rounds from overflowing. Clipping/reduction kernels
    still run. These artificial updates measure performance, not accuracy.
    Fresh models are used; the regular comparison is unaffected.
    compare_foreach=True measures both foreach choices for COCOB/KT/cKT using
    the same precision, clipping, and compilation settings in both cases.

    CPU/GPU activity can overlap. Summed kernel durations measure GPU work, not
    wall time. Traces add instrumentation overhead; use the separately measured
    wall-time medians for speed comparisons, not trace durations or their sum.
    """
    from examples.compare_fashionmnist import FashionMNISTModel, OPTIMIZERS, seed_everything, write_csv

    base_names = list(OPTIMIZERS) if optimizer_names is None else list(optimizer_names)
    if not base_names or len(set(base_names)) != len(base_names) or any(name not in OPTIMIZERS for name in base_names):
        raise ValueError('Choose distinct optimizers from {}'.format(list(OPTIMIZERS)))
    specifications = {}
    for name in base_names:
        if compare_foreach and name in ('COCOB', 'KT', 'cKT'):
            for choice in (False, True):
                specifications[name + '.foreach=' + str(choice)] = (name, choice)
        else:
            specifications[name] = (name, foreach)
    names = list(specifications)
    if min(hidden_size, batch_size, warmup, steps, repeats, trace_steps) < 1:
        raise ValueError('All dimensions, warmup, and trial counts must be positive')
    images, targets = data['train']
    if len(targets) < batch_size or len(images) != len(targets):
        raise ValueError('The training data must contain at least one full profiling batch')
    device = images.device
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    print(f'Profiling PyTorch {torch.__version__} on {device}; compile={compile}, foreach={foreach}', flush=True)
    if device.type == 'cuda':
        print('GPU: {}'.format(torch.cuda.get_device_name(device)), flush=True)
    print('Compilation is excluded. Wall timings and profiler traces are collected separately.', flush=True)
    seed_everything(seed)
    initial = {key: value.clone() for key, value in FashionMNISTModel(hidden_size).state_dict().items()}
    cases, samples = {}, {name: dict(train=[], update=[]) for name in names}
    for name in names:
        seed_everything(seed)
        algorithm_name, choice = specifications[name]
        case = _make_case(algorithm_name, initial, images[:batch_size], targets[:batch_size],
                          hidden_size, compile, error_if_nonfinite, choice)
        for _ in range(warmup):
            loss = case['train_step']()
        _synchronize(device)
        if not math.isfinite(loss.item()):
            raise FloatingPointError('{} produced a non-finite warmup loss'.format(name))
        cases[name] = case
        print('Warmed up {}'.format(name), flush=True)
    # First measure real forward/backward/update steps. Keep update-only trials
    # separate so repeated constant feedback cannot corrupt subsequent training.
    for trial in range(repeats):
        order = names[trial % len(names):] + names[:trial % len(names)]
        for name in order:
            samples[name]['train'].append(_measure(cases[name]['train_step'], steps, device))
    for name in names:
        case = cases[name]
        gradients = [p.grad for group in case['optimizer'].param_groups
                     for p in group['params'] if p.grad is not None]
        norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in gradients]))
        norm_value = norm.item()
        if not math.isfinite(norm_value):
            raise FloatingPointError('{} produced non-finite training gradients'.format(name))
        coefficient = (0.05 / (norm + 1e-12)).clamp(max=1)
        for gradient in gradients:
            gradient.mul_(coefficient)
        case['profile_grad_norm'] = min(norm_value, 0.05)
    for trial in range(repeats):
        order = names[trial % len(names):] + names[:trial % len(names)]
        for name in order:
            samples[name]['update'].append(_measure(cases[name]['update'], steps, device))
    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.type == 'cuda':
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    rows, trace_files = [], []
    for name in names:
        case = cases[name]
        # Keep the same bounded feedback as the unprofiled update timings.
        _synchronize(device)
        with torch.profiler.profile(activities=activities) as profiler:
            trace_start = time.perf_counter()
            for _ in range(trace_steps):
                with torch.profiler.record_function('profile_optimizer_update'):
                    case['update']()
            _synchronize(device)
            instrumented_wall_ms = (time.perf_counter() - trace_start) * 1000 / trace_steps
        trace = output / (name + '.trace.json')
        profiler.export_chrome_trace(str(trace))
        trace_files.append(trace)
        metrics, details = _summarize_trace(profiler.events(), trace_steps, device.type == 'cuda')
        kernels = output / (name + '.kernels.csv')
        write_csv(kernels, details, ['kind', 'name', 'calls_per_step', 'gpu_ms_per_step'])
        trace_files.append(kernels)
        train, update = samples[name]['train'], samples[name]['update']
        row = dict(optimizer=name, algorithm=specifications[name][0], foreach=specifications[name][1],
                   train_core_wall_ms=statistics.median(train),
                   update_wall_ms=statistics.median(update),
                   train_min_ms=min(train), train_max_ms=max(train),
                   update_min_ms=min(update), update_max_ms=max(update),
                   profile_grad_norm=case['profile_grad_norm'],
                   instrumented_update_wall_ms=instrumented_wall_ms, **metrics)
        rows.append(row)
    reference = next((row for row in rows if row['optimizer'] == 'Adam'), None)
    for row in rows:
        row['extra_update_ms_vs_adam'] = (row['update_wall_ms'] - reference['update_wall_ms']
                                          if reference else None)
        kernel_ms = '-' if row['gpu_kernel_ms'] is None else f"{row['gpu_kernel_ms']:.3f}"
        kernel_count = '-' if row['gpu_kernels_per_step'] is None else f"{row['gpu_kernels_per_step']:.1f}"
        print(f"{row['optimizer']:23} core {row['train_core_wall_ms']:.3f} ms | "
              f"update {row['update_wall_ms']:.3f} ms | kernels {kernel_ms} ms ({kernel_count}/step)", flush=True)
    if device.type == 'cuda' and any(row['gpu_kernel_ms'] is None for row in rows):
        print('CUDA kernel events were unavailable for some traces; wall timings are still recorded.', flush=True)
    summary = output / 'profile_summary.csv'
    write_csv(summary, rows, list(rows[0]))
    metadata = dict(torch_version=str(torch.__version__), device=str(device),
                    gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
                    batch_size=batch_size, hidden_size=hidden_size, optimizer_names=base_names,
                    optimizer_cases={name: dict(algorithm=spec[0], foreach=spec[1])
                                     for name, spec in specifications.items()}, compare_foreach=compare_foreach,
                    warmup=warmup, steps=steps, repeats=repeats, trace_steps=trace_steps,
                    compile=compile, error_if_nonfinite=error_if_nonfinite, foreach=foreach, seed=seed,
                    max_update_profile_gradient_norm=0.05,
                    source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in sorted(Path(parameterfree.__file__).parent.glob('*.py'))},
                    note='Fixed-batch core/update timings; excludes data gathering, metrics, evaluation. '
                         'Traces add overhead; GPU user annotations are excluded from kernel totals. '
                         'Summed GPU work is not wall time.', rows=rows)
    settings = output / 'profile.json'
    settings.write_text(json.dumps(metadata, indent=2) + '\n')
    archive = output / 'profile.zip'
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as zipped:
        for path in [summary, settings] + trace_files:
            zipped.write(path, path.name)
    del cases
    gc.collect()
    print('Saved {}'.format(archive), flush=True)
    return rows, archive


def main():
    from examples.compare_fashionmnist import load_data
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--output-dir', default='fashionmnist_profile')
    parser.add_argument('--steps', type=int, default=100)
    parser.add_argument('--repeats', type=int, default=6)
    parser.add_argument('--warmup', type=int, default=20)
    parser.add_argument('--trace-steps', type=int, default=10)
    parser.add_argument('--eager', action='store_true')
    parser.add_argument('--compare-foreach', action='store_true')
    args = parser.parse_args()
    data = load_data(torch.device(args.device))
    profile_optimizers(data, output_dir=args.output_dir, steps=args.steps, repeats=args.repeats,
                       warmup=args.warmup, trace_steps=args.trace_steps, compile=not args.eager,
                       compare_foreach=args.compare_foreach)


if __name__ == '__main__':
    main()
