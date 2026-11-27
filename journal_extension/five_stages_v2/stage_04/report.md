# Synthetic-data reliability across generations

**Completed Wine evidence report.** Colab CPU run `e632d1fd4f494135` verified 75 arm–seed–cycle cells and 4,050 development predictions.

## Research question and design

How does repeated benign regeneration affect statistical fidelity, diversity, and predictive utility on a fixed real cohort? The experiment uses [UCI Wine, CC BY 4.0](https://archive.ics.uci.edu/dataset/109/wine) as distributed by scikit-learn. The three-class dataset has 178 observations and 13 features. A single stratified split with seed 104 yields 124 training observations and 54 development observations. Training class counts are 41, 50, and 33. Development counts are 18, 21, and 15.

Within each class, the generator independently samples each feature from the corresponding parent sample with replacement. It preserves the class counts and permits feature dependence to change. Every downstream logistic model fits its own standardizer on the corresponding training sample and scores the same 54 real development observations.

| Arm | Cycle 0 | Cycle 1 | Cycles 2–4 |
|---|---|---|---|
| Authentic | Real training observations | Same real observations | Same real observations |
| One-shot | Real training observations | First synthetic generation | Reuse cycle 1 |
| Recursive | Real training observations | Same first synthetic generation as one-shot | Resample each preceding recursive generation |

Seeds 701–705 define five independent random stream realizations on the same source cohort. Cycle 0 gives the shared real reference. The paired difference between the recursive and one-shot arms at cycle 4 isolates three further resampling steps under this design.

## Fidelity and predictive utility

The authentic reference attained 52/54 correct in every row (96.30%, macro-F1 0.96190). The first shared generation had mean scaled Wasserstein distance 0.08872 and correlation RMSE 0.13222 against authentic training data. By recursive cycle 4 these means reached 0.17400 and 0.15833. Mean scaled Wasserstein distance divides each feature's distance by its authentic training standard deviation and averages the 13 results. Correlation RMSE uses the 78 distinct Pearson correlations. All 78 were defined in each cell. Duplicate counts and class-balance total variation were zero throughout.

![Wine trajectories from the completed run. Thin lines show individual seeds, and markers show means.](evidence/lineage_metrics.png)

| Cycle 4 seed | One-shot correct / 54 | Recursive correct / 54 | Accuracy difference, pp |
|---|---:|---:|---:|
| 701 | 54 | 52 | −3.704 |
| 702 | 51 | 51 | 0.000 |
| 703 | 53 | 53 | 0.000 |
| 704 | 51 | 54 | +5.556 |
| 705 | 53 | 52 | −1.852 |

| Cycle 4 difference, recursive minus one-shot | Paired mean | 95% t interval |
|---|---:|---:|
| Accuracy, percentage points | 0.000 | [−4.302, +4.302] |
| Macro-F1 | −0.000309 | [−0.040706, +0.040088] |
| Scaled Wasserstein distance | +0.085283 | [+0.069963, +0.100603] |
| Correlation RMSE | +0.026108 | [+0.016355, +0.035861] |

Both arms averaged 97.04% accuracy at cycle 4. Scaled Wasserstein distance and correlation error increased in every final-cycle pair. Accuracy changes varied across seeds. The paired utility intervals include zero.

## Recursive trajectories and uncertainty

The recursive-only ordinary least-squares slopes use cycles 1–4 to describe change after the first generation. Mean scaled Wasserstein slope was +0.028717 per cycle (95% t interval [+0.024318, +0.033115]). Mean accuracy slope was +0.1481 percentage points per cycle (95% t interval [−1.3367, +1.6330]). The paired and slope intervals each use five values and four degrees of freedom. They represent generator-seed variation conditioned on the benchmark, generator, model, and fixed split. The development observations are shared across cells, and repeated cycles within a trajectory are dependent. A small developmental sample makes utility differences coarse. The cleaning arm remained outside the executed protocol because adjudicated issue labels were unavailable.

## Verification and artifacts

The run used Colab CPU, Python 3.13.18, NumPy 2.4.6, SciPy 1.16.3, and scikit-learn 1.6.1. Logged generation time totaled 0.00695 seconds across 20 regenerations. Aggregate fitting and prediction time was 0.76618 seconds across 75 cells. These component timers omit setup, plotting, and transfer.

We independently recomputed all 75 utility results from the ordered development IDs and recorded labels and predictions. Verification checked unchanged class mix, shared cycle-zero hashes, the shared first generation, the fixed one-shot sample, and all 20 recursive parent links. Nine compact files matched the original Drive manifest. That manifest also records the 75 sample archive hashes for use with the source directory. Full Drive evidence (authorized review storage)

`verify_evidence.py` checks the split, predictions, metrics and lineage stored under `evidence/`. See `verification.json` for the paired means, intervals and recursive trajectory summaries.
