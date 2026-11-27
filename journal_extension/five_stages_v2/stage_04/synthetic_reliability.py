"""Run benign synthetic-data reliability comparisons on UCI Wine."""
import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
import sklearn
from scipy.stats import t, wasserstein_distance
from sklearn.datasets import load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


SOURCE = "https://archive.ics.uci.edu/dataset/109/wine"
PROTOCOL = "wine-marginal-resampling-v1"
SEEDS = (701, 702, 703, 704, 705)
ARMS = ("authentic", "one_shot", "recursive")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def array_hash(x, y):
    return digest(x.astype("<f8").tobytes() + y.astype("<i8").tobytes())


def synthesize(x, y, rng):
    output = np.empty_like(x)
    for label in np.unique(y):
        mask = y == label
        pool = x[mask]
        indices = rng.integers(0, len(pool), size=pool.shape)
        output[mask] = pool[indices, np.arange(x.shape[1])]
    return output


def metrics(x, reference, scale):
    marginal = np.mean([
        wasserstein_distance(x[:, index], reference[:, index]) / scale[index]
        for index in range(x.shape[1])
    ])
    upper = np.triu_indices(x.shape[1], k=1)
    correlation = np.corrcoef(x, rowvar=False)[upper]
    truth = np.corrcoef(reference, rowvar=False)[upper]
    valid = np.isfinite(correlation) & np.isfinite(truth)
    error = np.sqrt(np.mean((correlation[valid] - truth[valid]) ** 2)) if np.any(valid) else None
    return {
        "mean_scaled_wasserstein": float(marginal),
        "correlation_rmse": None if error is None else float(error),
        "correlation_pairs": int(valid.sum()),
        "duplicates": len(x) - len(np.unique(x, axis=0)),
    }


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(output, rows, slopes):
    import matplotlib.pyplot as plt

    fields = ("mean_scaled_wasserstein", "correlation_rmse", "macro_f1")
    fig, axes = plt.subplots(1, len(fields), figsize=(12, 3.5), layout="constrained")
    for axis, field in zip(axes, fields):
        for arm, color in zip(ARMS, ("#193748", "#aa6837", "#156d69")):
            curves = [[r[field] if r[field] is not None else np.nan
                       for r in rows if r["seed"] == seed and r["arm"] == arm] for seed in SEEDS]
            for curve in curves:
                axis.plot(range(5), curve, color=color, alpha=0.16)
            axis.plot(range(5), np.nanmean(curves, axis=0), marker="o", color=color, label=arm)
        axis.set(xlabel="Cycle", ylabel=field.replace("_", " "), xticks=range(5))
    axes[-1].legend(frameon=False)
    fig.savefig(output / "lineage_metrics.png", dpi=300)
    plt.close(fig)

    by_cell = {(r["arm"], r["seed"], r["cycle"]): r for r in rows}
    contrasts = []
    for cycle in range(1, 5):
        for seed in SEEDS:
            recursive = by_cell["recursive", seed, cycle]
            one_shot = by_cell["one_shot", seed, cycle]
            contrasts.append({"cycle": cycle, "seed": seed, **{
                field: (recursive[field] - one_shot[field]
                        if recursive[field] is not None and one_shot[field] is not None else None)
                for field in fields
            }})
    write_csv(output / "paired_recursive_minus_one_shot.csv", contrasts)
    intervals = {}
    for name in ("accuracy_slope", "wasserstein_slope"):
        values = np.asarray([row[name] for row in slopes])
        mean = float(values.mean())
        half = float(t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values)))
        intervals[name] = {"mean": mean, "lower_95": mean - half, "upper_95": mean + half}
    (output / "slope_intervals.json").write_text(
        json.dumps({"conditioning": "one fixed dataset and development split; five trajectories",
                    "intervals": intervals}, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New output directory on local scratch")
    args = parser.parse_args()
    x, y = load_wine(return_X_y=True)
    if x.shape != (178, 13) or len(np.unique(x, axis=0)) != len(x):
        raise ValueError("Dataset dimensions or feature duplicates differ from the frozen protocol")
    train, development = train_test_split(np.arange(len(x)), test_size=0.30,
                                          random_state=104, stratify=y)
    train, development = np.sort(train), np.sort(development)
    x_train, y_train = x[train], y[train]
    x_dev, y_dev = x[development], y[development]
    scale = np.std(x_train, axis=0)
    scale[scale == 0] = 1
    split = json.dumps({"train": train.tolist(), "development": development.tolist()},
                       sort_keys=True)
    config = {
        "protocol": PROTOCOL, "source": SOURCE, "license": "CC BY 4.0",
        "dataset_sha256": array_hash(x, y), "split_sha256": digest(split.encode()),
        "code_sha256": digest(Path(__file__).read_bytes()), "seeds": SEEDS,
        "cycles": [0, 1, 2, 3, 4], "train_class_counts": np.bincount(y_train).tolist(),
        "development_class_counts": np.bincount(y_dev).tolist(),
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "scipy": scipy.__version__, "sklearn": sklearn.__version__,
                        "machine": platform.machine(), "device": "CPU"},
    }
    output = args.output / digest(json.dumps(config, sort_keys=True).encode())[:16]
    output.mkdir(parents=True, exist_ok=False)
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (output / "split.json").write_text(split, encoding="utf-8")
    rows, predictions = [], []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        current = x_train
        initial = None
        for cycle in range(5):
            parent = array_hash(current, y_train)
            generated = 0.0
            if cycle > 0:
                start = perf_counter()
                current = synthesize(current, y_train, rng)
                generated = perf_counter() - start
                if cycle == 1:
                    initial = current.copy()
            for arm in ARMS:
                samples = (x_train if cycle == 0 or arm == "authentic" else
                           initial if arm == "one_shot" else current)
                start = perf_counter()
                model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
                model.fit(samples, y_train)
                pred = model.predict(x_dev)
                elapsed = perf_counter() - start
                checksum = array_hash(samples, y_train)
                np.savez_compressed(output / f"{arm}-{seed}-{cycle}.npz", x=samples, y=y_train)
                row = {
                    "arm": arm, "seed": seed, "cycle": cycle, "train_n": len(samples),
                    "development_n": len(y_dev), "correct": int((pred == y_dev).sum()),
                    "macro_f1": float(f1_score(y_dev, pred, average="macro")),
                    **metrics(samples, x_train, scale), "class_balance_tv": 0.0,
                    "generation_seconds": generated if arm == "recursive" else 0.0,
                    "train_and_predict_seconds": elapsed, "sample_sha256": checksum,
                    "generator_parent_sha256": parent if arm == "recursive" and cycle else "",
                    "reused_generation": "recursive cycle 1" if arm == "one_shot" and cycle else "",
                }
                rows.append(row)
                predictions.extend({"arm": arm, "seed": seed, "cycle": cycle,
                                    "sample_id": index, "label": label, "prediction": value}
                                   for index, label, value in zip(development, y_dev, pred))
                write_csv(output / "metrics.csv", rows)
                print(seed, cycle, arm, row["correct"], row["development_n"], flush=True)
    write_csv(output / "predictions.csv", predictions)
    slopes = []
    for seed in SEEDS:
        cells = [r for r in rows if r["seed"] == seed and r["arm"] == "recursive" and r["cycle"]]
        slopes.append({"seed": seed,
                       "accuracy_slope": float(np.polyfit([r["cycle"] for r in cells],
                       [r["correct"] / r["development_n"] for r in cells], 1)[0]),
                       "wasserstein_slope": float(np.polyfit([r["cycle"] for r in cells],
                       [r["mean_scaled_wasserstein"] for r in cells], 1)[0])})
    write_csv(output / "trajectory_slopes.csv", slopes)
    summarize(output, rows, slopes)
    (output / "COMPLETE.json").write_text(json.dumps({"metric_rows": len(rows),
        "prediction_rows": len(predictions), "trajectory_rows": len(slopes)}), encoding="utf-8")


if __name__ == "__main__":
    main()
