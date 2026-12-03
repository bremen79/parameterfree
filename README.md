<!--
Copyright (c) 2023, 2024, 2026 Francesco Orabona
Licensed under the MIT License. See LICENSE in the project root.
-->

# Parameter-Free
Parameter-Free Optimizers for PyTorch

This is a library for parameter-free optimization in PyTorch. Parameter-free is a technical term that denotes a certain ability of an optimization algorithm to adapt to the unknown distance to the optimal solution. But in practice it means ``SGD without learning rates'' :)

## Installation
To install the package, simply run `pip install parameterfree`.

## Usage

All optimizers use the standard PyTorch optimizer interface. Initialize the
model and move it to its device before constructing the optimizer, so its
initial parameters become the fixed anchor:

```python
import torch
from parameterfree import COCOB, KT, ConicFTRL, CoordinateWise, PDE, AdaptivePDE

model = torch.nn.Linear(10, 1)
optimizer = COCOB(model.parameters())

optimizer.zero_grad()
loss = model(torch.randn(8, 10)).square().mean()
loss.backward()
optimizer.step()
```

Choose the constructor for the algorithm you want; the training loop is the same:

| Algorithm | Constructor | Required effective-gradient bound |
| --- | --- | --- |
| COCOB | `COCOB(model.parameters())` | None |
| KT | `KT(model.parameters(), max_grad_norm=1.0)` | Global L2 norm at most 1 |
| Coordinate-wise KT | `CoordinateWise(KT, model.parameters(), max_grad_norm=1.0)` | Each coordinate in `[-1, 1]` |
| ConicFTRL | `ConicFTRL(model.parameters())` | None |
| Coordinate-wise ConicFTRL | `CoordinateWise(ConicFTRL, model.parameters())` | None |
| Coordinate-wise PDE | `CoordinateWise(PDE, model.parameters(), max_grad_norm=1.0)` | Each coordinate in `[-1, 1]` |
| AdaptivePDE | `AdaptivePDE(model.parameters())` | None |

The `CoordinateWise` wrapper runs independent scalar learners using batched
tensor operations, with no optimizer objects or Python loops per weight. The
examples and benchmark plots label these variants `cKT`, `cConicFTRL` and `cPDE`;
all are constructed through `CoordinateWise`. PDE is a scalar rule for this
wrapper.

COCOB defaults to `alpha=100` (initial stabilization) and `eps=1e-8` (numerical
stability). Vector and coordinate-wise KT default to initial wealth `w=1e-4`.
ConicFTRL defaults to `epsilon=1.0` (initial loss budget, not a numerical stabilizer) and `gamma=1.0`
(regularization tradeoff). PDE defaults to `C=1.0`, a positive regret-budget
scale. AdaptivePDE defaults to `epsilon=1.0` (regret-budget scale), `alpha=1.0`
(discretization parameter, must exceed 0.5). In coordinate-wise mode, `w`, `epsilon`, and `C` are
**per-coordinate** budgets; divide a total budget by
`d = sum(p.numel() for p in model.parameters())` to split it across weights.

### Shared options

| Option | Default | Behavior |
| --- | --- | --- |
| `weight_decay` | `0.0` | Adds an L2 penalty to the gradient. |
| `compile` | `False` | Uses `torch.compile` to fuse optimizer updates (PyTorch 2+); first use includes compilation. |
| `error_if_nonfinite` | `True` | Checks gradients and candidate state before committing updates; adds a synchronization on CUDA. Set to `False` to omit these checks. Vector ConicFTRL retains its own scalar-state checks. |

Pass these options to any constructor above, including `CoordinateWise`.
COCOB and KT also accept `foreach=None`, selecting multi-tensor operations
on CUDA and per-tensor operations on CPU. `True` forces multi-tensor execution;
`False` keeps per-tensor execution. COCOB's foreach path requires one dtype/device;
automatic selection falls back for heterogeneous parameters. `CoordinateWise`
accepts `foreach` and uses the supplied rule's execution paths; ConicFTRL uses
its packed update and has no `foreach` constructor option. Execution paths may
differ in floating-point rounding; benchmark them on the target device.

Parameter groups can set `lr` (initially 1) and `weight_decay`. Schedulers work
by scaling gradients through `lr`. Vector/coordinate-wise KT and coordinate-wise PDE also accept
`max_grad_norm` (default `None`); the constructors above enable global L2 clipping
for KT and global Linf clipping for coordinate-wise rules.
Clipping precedes weight decay and gradient scaling, so those transformations
must still respect the algorithm's effective-gradient bound. With `weight_decay=0` and
`lr <= 1`, `max_grad_norm=1.0` enforces the unit bounds. AdaptivePDE estimates its gradient bound internally. Updates do not modify `p.grad`.

### Schedule-Free Wrapper

Parameter-free algorithms tend to perform better with some form of online-to-batch method. Anyone will work, but here we suggest to use the Schedule-Free one because it is versatile.

Install the optional dependency with `pip install "parameterfree[schedulefree]"`.
Use the official reference wrapper directly with any constructor above:

```python
from schedulefree import ScheduleFreeWrapperReference

base = KT(model.parameters(), max_grad_norm=1.0, compile=False)
optimizer = ScheduleFreeWrapperReference(
    base, momentum=0.9, r=0, weight_lr_power=0, weight_decay_at_y=0,
)
optimizer.train()  # Before training forward/backward/step calls.
# ... ordinary training loop ...
optimizer.eval()   # Before validation, testing, or saving a checkpoint.
```

Call `optimizer.train()` again before resuming training. Evaluate the wrapper's
evaluation point directly, without additional iterate averaging. Leave the
base gradient multiplier at `lr=1` and omit learning-rate schedules. The
wrapper works with a compiled base optimizer; its own parameter copies run
eagerly. The reference implementation supports noncontiguous tensors and the
shared state of vector KT/ConicFTRL. It uses additional parameter buffers.

Save both model and optimizer state in evaluation mode. Recreate the wrapper
with the same configuration before loading: the official checkpoint saves
parameter sequences and counters, but its Python mode/configuration must be
recreated by the caller. After an exception during a wrapped update, restore
a checkpoint before continuing; the unmodified official wrapper does not
restore parameters automatically on failure.

## Details on the Algorithms

There have been many parameter-free algorithms proposed over the past 10 years.
Some of them work very well, even winning Kaggle competitions, some others are mainly interesting from a theoretical point of view.
However, the original code of many of these algorithms got lost or the authors stopped maintaining them.
This also makes it difficult to compare recent algorithms with previous variants.

Moreover, people in this field know that it is possible to combine tricks and reductions, like LEGO blocks, to obtain even more powerful parameter-free algorithms. For example, any online convex optimization algorithm can be made coordinate-wise just running an independent copy on each coordinate.
However, there is essentially no code available, but only long papers full of math :)

So, I decided to write a single library to gather all the parameter-free algorithms I know and possibly of some interesting and easy to obtain variants.
I'll add them slowly over time.
Here the current implemented algorithms:

- **COCOB** This is the first parameter-free algorithms specifically designed for deep learning. The [original code](https://github.com/bremen79/cocob) was in Tensorflow. It was used to win a [Kaggle competition](https://github.com/Arturus/kaggle-web-traffic/tree/master). The paper is 
*Francesco Orabona, Tatiana Tommasi. Training Deep Networks without Learning Rates Through Coin Betting.
 [NeurIPS'17](https://arxiv.org/abs/1705.07795)*

- **KT** First parameter-free algorithm based on the coin-betting framework. Code never released. This is the simplest version of parameter-free algorithms, do not expect state-of-the-art performance. The paper is
*Francesco Orabona, Dávid Pál. Coin Betting and Parameter-Free Online Learning.
 [NeurIPS'16](https://arxiv.org/abs/1602.04128)*
 
- **Coordinate-wise KT** Uses `CoordinateWise(KT, ...)`. This algorithm appeared for the first time in [my lecture notes on online learning](https://arxiv.org/abs/1912.13213), Section 9.3. Code never released. As for KT, do not expect state-of-the-art performance, this is interesting only from a theoretical point of view.

- **ConicFTRL** Euclidean implementation of Algorithm 4 (Section 8) in
  *Julien Grand-Clément, Joon Kwon, Francesco Orabona.
  [Conic-Lifting for Learning-rate-free Convex Optimization](https://arxiv.org/abs/2610.39531)*.
  It handles unconstrained domains without a supplied gradient bound or horizon.

- **Coordinate-wise PDE** Independent scalar learners using the new
  $\bar V_{1/2}$ potential in Algorithm 5 (Appendix C) of
  *Zhiyu Zhang, Ashok Cutkosky, Ioannis Ch. Paschalidis.
  [PDE-Based Optimal Strategy for Unconstrained Online Learning](https://arxiv.org/abs/2201.07877), ICML 2022*.
  Predictions use the discrete potential difference, anchored at the initial
  network parameters. The unit effective-gradient bound is required for its
  regret guarantee; the paper's vector reduction is not implemented.

- **AdaptivePDE** The vector algorithm in Section 5 of
  *Zhiyu Zhang, Heng Yang, Ashok Cutkosky, Ioannis Ch. Paschalidis.
  [Improving Adaptive Online Learning Using Refined Discretization](https://proceedings.mlr.press/v237/zhang24a.html), ALT 2024*.
  Uses a shared adaptive OGD direction and potential-based nonnegative magnitude,
  running-maximum gradient clipping, and expanding prediction constraints with
  surrogate feedback. No gradient bound is required in advance. Regret adapts
  to squared gradient norms uniformly over comparators relative to initialization,
  with the additional unknown-Lipschitz penalties described in Section 5.

Learning rate decay allows FTRL-based parameter-free algorithms to provably
converge to a minimizer for a large class of **non-convex** functions, as proved
in [this paper of mine](https://arxiv.org/abs/2102.00236).

If instead of the code you are interested in the theory, a good starting point is the [tutorial](https://parameterfree.com/icml-tutorial/) we gave at [ICML 2020](https://icml.cc/Conferences/2020/Schedule?showEvent=5753).
Note that these are not heuristics, there is a very solid theory behind these algorithms that shows that you can achieve the performance of a tuned SGD or even AdaGrad essentially for free.

# Generalization and Parameter-Free Algorithms

It is well-known that the learning rate of the optimization algorithm also influences the generalization performance. So, what happens to the generalization of a deep network trained with a parameter-free algorithm? Well, it is very difficult to say because we do not have a strong theory of how generalization work in deep networks. In general, if your network does not overfit the training data with the usual optimizers, it won't overfit with parameter-free algorithms. However, if your network tend to overfit and you have to set the learning rate carefully to avoid it, parameter-free algorithms might overfit.

From my personal point of view, slowing down the optimizer to increase the generalization performance is a bad idea because you are entangling two different things: optimization and generalization. I instead suggest to use the most aggressive optimization procedure coupled with a regularization method. In this way, the optimizer just has to worry about optimizing functions and the regularizer will take care of the generalization, separating these two aspects.

On the other hand, there is a recent trend on training only for 1-2 epochs on massive datasets. This is particularly true for large language models. It is very easy to show that it is impossible to overfit with only 1 epochs. The reason is that with only 1 epoch you are directly optimizing the *test loss*, together with the training loss. This is not strictly true after the first epoch, but it is still approximately true if the number of epochs is small, let's say 2-3. In this cases, parameter-free algorithms make perfect sense!
 
# Other Parameter-Free Algorithms

Recently parameter-free algorithms have become more popular, especially after the discovery that it is possible to design them in the primal space too.
Here, the links to some other variants for PyTorch.

- **DoG** This algorithm is based on SGD with a parameter-free tuning of the learning rate. (https://github.com/formll/dog)

- **D-Adaptation** Similar to the one above, but this is based on FTRL/DA instead of SGD. (https://github.com/facebookresearch/dadaptation/)
 
# Training Example

A training example is available in
[examples/test_on_fashionmnist.py](examples/test_on_fashionmnist.py). It requires
`torchvision` and `numpy` in addition to the library. From the repository root:

```bash
python -m examples.test_on_fashionmnist --optimizer COCOB
python -m examples.test_on_fashionmnist --optimizer cKT --compile --skip-finite-check
```

Choose `COCOB` (the default), `KT`, `cKT`, `ConicFTRL`, `cConicFTRL`, `cPDE`,
`AdaptivePDE`, or `Adam`. Vector/coordinate-wise KT and coordinate-wise PDE enable their required
clipping automatically. `--compile`,
`--skip-finite-check`, and `--foreach` / `--no-foreach` select the shared options
above; Adam keeps its native checks. `--cosine-decay` enables a per-minibatch
cosine schedule.

The defaults are 30 epochs, minibatches of 100, and two hidden layers of width
1000. A small data subset can check the training loop quickly:

```bash
python -m examples.test_on_fashionmnist --optimizer KT --epochs 2 --train-limit 1000 --test-limit 200
```

The script reports sample-weighted train/test loss and accuracy after each
epoch. `--device`, `--data-dir`, `--seed`, `--workers`, and `--log-interval`
configure execution; `--help` lists all options. This is a single-optimizer
training example, rather than an optimizer timing benchmark.

# Experiments

We compare linear logistic regression on six UCI datasets: Adult, Skin
Segmentation, Covertype (cover type 2 versus the rest), Bank Marketing, Default
of Credit Card Clients, and MAGIC Gamma Telescope. All models start at zero
and make one shuffled pass, using one sample per update. Preprocessing is fitted
on the fitting subset only, and training feature vectors have L2 norm at most one.

Parameter-free optimizers use the official Schedule-Free wrapper's evaluation
point. Adam uses its last iterate with 5% warm-up and cosine decay; one shared
peak learning rate per dataset is selected by mean final validation logistic
loss across three ordering seeds.

![Test logistic loss on six UCI datasets](figures/uci_test_logistic_loss.png)

The horizontal axis is logarithmic. Lines show mean test logistic loss over
three ordering seeds; shaded bands show one sample standard deviation.


### State and zero gradients

KT, ConicFTRL, AdaptivePDE, and `CoordinateWise` require dense float32 or float64
parameters of one dtype on one device, with the parameter set fixed at
construction. Floating state uses the parameter dtype; KT and PDE counters use int64.
Float32 models use float32 reductions and tensor root solves. Eager vector
ConicFTRL solves its scalar equation in Python double precision on the CPU,
then stores the result in the parameter dtype. The batched backend does not
support float16/bfloat16 parameters or introduce automatic mixed precision.

Vector KT and ConicFTRL share state across all parameters. An entirely zero or
missing effective gradient leaves parameters and state unchanged. Individual
zero or missing components can still move when other components are nonzero.
COCOB pauses tensors with missing gradients. Coordinate-wise KT and ConicFTRL pause
missing or zero effective coordinates independently, including KT's wealth
and per-coordinate round counters. Zero detection follows clipping, decay, and
`lr` scaling, so a zero raw gradient with nonzero weight decay need not be
skipped. Checkpoint loading retains stored counters; future zero rounds follow
this policy. Coordinate-wise PDE pauses missing gradients, but explicit zero
gradients advance its clock and can change its prediction, as in the paper.
AdaptivePDE pauses entirely zero or missing effective gradients. Individual
zero or missing components can move on a nonzero joint round. It stores separate squared-gradient sums for its
direction learner and its surrogate-feedback magnitude learner.
Its direction starts at zero and its magnitude is projected to be nonnegative,
so early updates can remain at the anchor until the magnitude becomes positive.


## Checkpoints

All optimizers save their state and fixed anchors through the standard PyTorch
`state_dict()` and `load_state_dict()` interface. COCOB also saves and restores
`alpha` and `eps`. Older COCOB checkpoints omitted these options and are rejected
because their configuration cannot be recovered reliably.

Note that older KT checkpoints had a bug: they omitted the
optimizer's wealth and iteration counters, so resuming training did not reproduce
the original optimization trajectory. These checkpoints are unsupported and
`KT.load_state_dict()` rejects them. New KT checkpoints save wealth and counters and
support exact continuation.

The batched backend uses a new versioned checkpoint format for KT,
ConicFTRL, and CoordinateWise. Earlier checkpoints are rejected without
conversion. New checkpoints include the algorithm configuration, tensor state,
anchors, and vector/coordinate-wise layout; loading the wrong algorithm or
layout raises an error. Device changes are supported; dtype and parameter
shapes must match. The current precision-policy version is 2. Version 1 used
float64 wealth/conic statistics even for float32 parameters; those checkpoints
are rejected without conversion so that resuming cannot silently change precision.

# License
See the [License file](LICENSE).
