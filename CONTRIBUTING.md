<!--
Copyright (c) 2026 Francesco Orabona
Licensed under the MIT License. See LICENSE in the project root.
-->

# Contributing

## Development and tests

Install the package with `python -m pip install -e .`, then run the tests with
`python -m unittest discover -s tests -v`. Install `torchvision` and `numpy`
to run the public example tests as well. Tests for the optional local profiler
are skipped when that development tool is absent from the checkout or source
distribution.

Install `python -m pip install -e '.[schedulefree]'` to run the optional official
Schedule-Free integration tests as well. Those tests use the external reference
wrapper directly; no wrapper implementation is vendored in this repository.

## Running benchmarks

Run the UCI suite from the repository root of a checkout containing
`benchmarks/`. These experiment tools are not included in the PyPI package.

```bash
python -m pip install -e '.[schedulefree]' numpy matplotlib ucimlrepo
python -m benchmarks.one_pass_uci --prepare-only
TORCHINDUCTOR_COMPILE_THREADS=1 python -m benchmarks.one_pass_uci --compile
```

Preparation downloads the datasets through `ucimlrepo` and saves their splits
and preprocessing without training. The full command runs Adult, Skin,
Covertype, Bank, Credit Default and MAGIC with three ordering seeds, tunes
Adam on validation loss, and generates training/test figures. It runs on CPU;
`--compile` requires PyTorch 2 or newer. Omit that flag for eager execution.
The compiler-worker limit reduces peak memory on laptops. The full suite
includes multiple Adam candidates, so allow longer than a single training pass.
Test curves are evaluated from saved coefficient checkpoints after selection,
without a second training pass.

Select datasets with `--datasets adult bank magic`. Repeating a command
resumes matching results and skips completed optimizer/seed pairs in both the
comparison and Adam tuning. Adding an optimizer computes only its missing runs;
removing one drops its records and retains the others, including verified test curves.
An interrupted, unsaved pair restarts its own pass;
the other completed pairs are retained. Keep execution
settings, including `--compile`, consistent when resuming. For a fresh run,
including after changing optimizer code, choose a new output directory:

```bash
TORCHINDUCTOR_COMPILE_THREADS=1 python -m benchmarks.one_pass_uci --compile --output-dir benchmarks/uci_results_new
```

By default, ignored downloads are in `benchmarks/data/uci/`; results, plots
and compact reproducibility records are in `benchmarks/uci_results/`.
`--compact-only` removes redundant files from verified results without
training. Use `--help` for all options and run
`python -m unittest benchmarks.test_uci -v` for the benchmark tests.
The checkout's `benchmarks/ONE_PASS.md` documents the full protocol and outputs.

## Adding algorithms

Implement [BatchedAlgorithm](parameterfree/base.py), then use the same rule in
vector or coordinate-wise mode. No dispatch table or wrapper changes are needed:

```python
import torch
from parameterfree import BatchedAlgorithm, BatchedOptimizer, CoordinateWise

class MyRule(BatchedAlgorithm):
    def __init__(self, rate=0.1):
        self.config = dict(rate=rate)

    def init_state(self, initial_point):
        return dict(anchor=initial_point.clone())

    def update(self, state, point, gradient):
        return state, point - self.config['rate'] * gradient

model = torch.nn.Linear(10, 1)
vector = BatchedOptimizer(model.parameters(), MyRule(rate=0.1))
# Or, on another model:
other_model = torch.nn.Linear(10, 1)
coordinate = CoordinateWise(MyRule, other_model.parameters(), rate=0.1)
```

Points and gradients have shape `(learners, coordinates)`: `(1, d)` in vector
mode and `(d, 1)` in coordinate-wise mode. Reduce only the last dimension so
learners remain independent. State is a possibly nested dictionary of tensors,
each with the same leading learner dimension. `update` returns new state and
points without modifying its inputs; preserve shapes, dtypes, devices, and
dictionary keys. Keep constructor options in `config` so
`type(rule)(**rule.config)` recreates the rule on checkpoint restoration.
Set `supports_coordinatewise=False` for a vector-only construction.
Set `skip_zero_gradients=True` for a zero-round no-op policy. An optional
`is_valid(state)` can return a boolean per learner for additional checks.

For a named optimizer class, subclass `BatchedOptimizer`, set
`algorithm_type = MyRule`, and construct it with an instance of that rule.
`CoordinateWise(MyOptimizer, params, ...)` then works automatically. Ordinary
PyTorch optimizers without this interface are not supported by the wrapper.

Rules can optionally set `supports_tensor_lists=True` for direct coordinate-wise
updates without parameter packing. The same `update` method is applied to
independent state blocks for each model tensor. To optimize a vector rule too, define
`vector_point_state_keys` and the pure `update_vector_blocks` method described
in `BatchedAlgorithm`; KT is an example. Unmodified rules retain the packed
execution path. Both paths use the same checkpoint layout. A vector rule can
optionally supply `update_vector_blocks_foreach` for multi-tensor execution.
A coordinate-wise rule can supply
`update_coordinate_blocks(states, points, gradients)`, returning candidate state
and prediction lists for the active tensors. The adapter masks zero coordinates
when `skip_zero_gradients=True`. KT provides both examples; rules
without these hooks retain their existing update method.
