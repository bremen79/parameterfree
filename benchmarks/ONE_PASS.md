<!--
Copyright (c) 2026 Francesco Orabona
Licensed under the MIT License. See LICENSE in the project root.
-->

# One-pass UCI benchmarks

## Running

From the repository root:

```bash
python -m pip install -e '.[schedulefree]' numpy matplotlib ucimlrepo
TORCHINDUCTOR_COMPILE_THREADS=1 python -m benchmarks.one_pass_uci --compile
```

This downloads all six datasets through `ucimlrepo`, runs the comparisons and
Adam tuning, and generates the figures. It uses CPU, float32 and one thread.
Compilation requires PyTorch 2 or newer; omit `--compile` for eager execution.
The compiler-worker limit reduces peak memory use.

Use `--datasets adult bank magic` to run a subset, or `--prepare-only` to
download and prepare data without training. Repeat the same command to resume:
completed optimizer/seed pairs are skipped, and unfinished pairs restart their
own pass. Adding an algorithm computes only its missing runs and reuses the
others, including Adam tuning and verified test curves. Keep the same execution
settings when resuming. Use a new
`--output-dir` for a fresh experiment or after changing optimizer code.
`--help` lists the remaining options.

## Data and preprocessing

| Dataset (command-line key) | UCI ID | Fit | Validation | Test | Positive class |
| --- | ---: | ---: | ---: | ---: | --- |
| Adult (`adult`) | [2](https://archive.ics.uci.edu/dataset/2/adult) | 26,048 | 6,513 | 16,281 | Income >50K |
| Skin Segmentation (`skin`) | [229](https://archive.ics.uci.edu/dataset/229/skin+segmentation) | 156,836 | 39,209 | 49,012 | Non-skin (2) |
| Covertype (`covertype`) | [31](https://archive.ics.uci.edu/dataset/31/covertype) | 371,847 | 92,962 | 116,203 | Cover type 2 versus the rest |
| Bank Marketing — `bank-full.csv` (`bank`) | [222](https://archive.ics.uci.edu/dataset/222/bank+marketing) | 28,934 | 7,234 | 9,043 | Subscription (yes) |
| Credit Default (`credit`) | [350](https://archive.ics.uci.edu/dataset/350/defaultofcreditcardclients) | 19,200 | 4,800 | 6,000 | Default (1) |
| MAGIC (`magic`) | [159](https://archive.ics.uci.edu/dataset/159/magic+gamma+telescope) | 12,172 | 3,044 | 3,804 | Gamma (g) versus hadron (h) |

Adult keeps its original test set; 20% of its original training set is held out
for validation. The other datasets use a stratified 20% test holdout, then 20%
of the remainder for validation. Validation split seed is 42; test split seed
is 43.

UCI supplies the published feature tables and labels as standardized CSVs.
`ucimlrepo` reads these into dataframes and separates features, targets and ID
columns using UCI's metadata. Any feature engineering already present in the
published data is retained; the client does not fit an imputer, scaler or encoder.

Our scripts create the splits above and map the targets to +1/-1, removing
Adult's trailing label punctuation. They then fit the following preprocessing
on fitting rows only:

- Impute numeric missing values with medians and apply min/max scaling.
- Replace missing text categories with a missing-value category and one-hot
  encode them; unseen categories give an all-zero block. Columns supplied as
  numeric, including numeric category codes and existing indicators, stay numeric.
- Append a constant bias feature, then divide every feature vector by the
  maximum fitting-row L2 norm, including the bias.

The same transformation is applied to validation and test data. Training
gradient norms are therefore at most one, so no clipping is needed.

## Training and optimizer settings

We fit unregularized linear logistic regression. All coefficients, including
the bias, start at zero. Each run makes one pass with one sample per update.
Seeds 0, 1 and 2 change only the sample ordering; every optimizer and Adam
candidate uses the same ordering for a given seed. There is no weight decay.

The parameter-free methods use these settings:

| Optimizer | Options |
| --- | --- |
| COCOB | `alpha=100`, `eps=1e-8` |
| KT, cKT | `w=1e-4` |
| ConicFTRL, cConicFTRL | `epsilon=1`, `gamma=1` |
| cPDE | `C=1` |
| AdaptivePDE (vector, unknown Lipschitz constant) | `epsilon=1`, `alpha=1` |

All seven use the official `ScheduleFreeWrapperReference` with momentum 0.9,
`r=0`, `weight_lr_power=0` and `weight_decay_at_y=0`. Evaluation uses its
`eval()` point, without additional averaging.

Adam uses PyTorch's default betas and epsilon, its last iterate, 5% linear
warm-up and cosine decay to zero. One peak learning rate per dataset is chosen
by mean final validation logistic loss across the three seeds. The initial
grid is `0.0001, 0.001, 0.01, 0.1, 1, 3, 10`. One refinement round tests the
geometric midpoints on either side of the best rate. Ties use validation
classification error, then the smaller rate. Test data is used only for
evaluation.

## Results

Figures show training/test classification error and logistic loss against log
iteration, with means and one sample standard deviation across the three seeds.
Test curves use saved coefficient checkpoints after rate selection, without
training again. Their training/validation metrics and final coefficients are
checked against the original records.

Downloads are cached in ignored `benchmarks/data/uci/`. Results are in
`benchmarks/uci_results/`, including metrics, fitted coefficients, Adam tuning
scores, software versions and source hashes. Split indices, sample orderings
and preprocessing are saved once per dataset. Keep `checkpoints.npz` to
regenerate test curves; completed runs are never retrained to replace missing
checkpoints.

| Metric | Training | Test |
| --- | --- | --- |
| Classification error | [Plot](uci_results/training_error.png) | [Plot](uci_results/test_error.png) |
| Logistic loss | [Plot](uci_results/training_logistic_loss.png) | [Plot](uci_results/test_logistic_loss.png) |

PDF versions are saved alongside the PNGs.
[test_summary.csv](uci_results/test_summary.csv) contains the final test scores.
