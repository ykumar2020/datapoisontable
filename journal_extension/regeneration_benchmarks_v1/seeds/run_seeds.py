"""Run the preregistered benign UCI Seeds regeneration comparison."""

import argparse
import csv
from hashlib import sha256
import json
import platform
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import scipy
from scipy.optimize import minimize
from scipy.stats import t, wasserstein_distance
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler


FIELDS = ("mean_scaled_wasserstein", "correlation_rmse", "accuracy", "macro_f1")
CLASSES = (1, 2, 3)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(raw):
    return sha256(raw).hexdigest()


def sha(path):
    return digest(path.read_bytes())


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sample_hash(x, y):
    return digest(x.astype("<f8").tobytes() + y.astype("<i8").tobytes())


def read_locked_inputs(root):
    lock = json.loads((root / "PROTOCOL_LOCK.json").read_bytes())
    require(lock["protocol"] == "uci-seeds-marginal-resampling-v1", "Protocol identity changed")
    require(all(sha(root / name) == expected for name, expected in lock["input_sha256"].items()),
            "A frozen input checksum changed")
    split = json.loads((root / "split.json").read_bytes())
    payload = json.loads((root / "train_dev.json").read_bytes())
    require(set(payload) == {"train", "development"}, "Run inputs must omit all reserve data")
    require(set(split) == set(lock["cohort"]) and all(len(split[key]) == size for key, size in lock["cohort"].items()),
            "Split roles or counts differ from the protocol")
    require(sorted(item for group in split.values() for item in group) == list(range(210)),
            "Source IDs must form a disjoint complete partition")
    arrays = []
    for role in ("train", "development"):
        rows = payload[role]
        x = np.asarray([row["x"] for row in rows], dtype=np.float64)
        y = np.asarray([row["label"] for row in rows], dtype=np.int64)
        require([row["sample_id"] for row in rows] == split[role] and x.shape == (len(y), 7) and np.isfinite(x).all(),
                f"Unexpected records or feature values in {role}")
        require([int(np.sum(y == label)) for label in CLASSES] == lock["class_counts_per_split"][role],
                f"Unexpected class balance in {role}")
        arrays.append((x, y))
    return lock, split, arrays


def regenerate(x, y, rng):
    output = np.empty_like(x)
    for label in CLASSES:
        mask = y == label
        pool = x[mask]
        draws = rng.integers(0, len(pool), size=pool.shape)
        output[mask] = pool[draws, np.arange(x.shape[1])]
    return output


def fidelity(x, reference):
    scale = reference.std(axis=0)
    require((scale > 0).all(), "Authentic feature standard deviations must be positive")
    w = [wasserstein_distance(x[:, index], reference[:, index]) / s for index, s in enumerate(scale)]
    upper = np.triu_indices(reference.shape[1], k=1)
    diff = (np.corrcoef(x, rowvar=False)[upper] - np.corrcoef(reference, rowvar=False)[upper])
    require(np.isfinite(diff).all(), "Undefined Pearson correlation in a study cell")
    return {"mean_scaled_wasserstein": float(np.mean(w)), "correlation_rmse": float(np.sqrt(np.mean(diff ** 2))),
            "correlation_pairs": len(diff), "duplicate_feature_rows": len(x) - len(np.unique(x, axis=0)),
            "class_balance_total_variation": 0.0}


def choose_device(request):
    if request == "cpu":
        return None
    try:
        import torch
    except ImportError:
        if request == "cuda":
            raise RuntimeError("CUDA requested but PyTorch is unavailable") from None
        return None
    if not torch.cuda.is_available():
        if request == "cuda":
            raise RuntimeError("CUDA requested but Colab assigned no CUDA device")
        return None
    return torch


def model_probabilities(train, y, dev, torch):
    scaler = StandardScaler().fit(train)
    x = scaler.transform(train)
    dev = scaler.transform(dev)
    if torch is None:
        model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, tol=1e-4).fit(x, y)
        return model.predict_proba(dev)

    device = torch.device("cuda:0")
    train_tensor = torch.tensor(x, dtype=torch.float64, device=device)
    targets = torch.tensor(y - 1, dtype=torch.long, device=device)
    dev_tensor = torch.tensor(dev, dtype=torch.float64, device=device)
    dimensions = (len(CLASSES), x.shape[1] + 1)

    def objective(vector):
        params = torch.tensor(vector.reshape(dimensions), dtype=torch.float64, device=device, requires_grad=True)
        coeff = params[:, :-1]
        logits = train_tensor @ coeff.T + params[:, -1]
        loss = torch.nn.functional.cross_entropy(logits, targets) + coeff.square().sum() / (2 * len(x))
        gradient, = torch.autograd.grad(loss, params)
        return loss.item(), gradient.detach().cpu().numpy().reshape(-1)

    fitted = minimize(objective, np.zeros(np.prod(dimensions)), jac=True, method="L-BFGS-B",
                      options={"maxiter": 1000, "maxls": 50, "gtol": 1e-4,
                               "ftol": 64 * np.finfo(np.float64).eps})
    require(fitted.success, f"CUDA logistic optimization failed: {fitted.message}")
    params = torch.tensor(fitted.x.reshape(dimensions), dtype=torch.float64, device=device)
    return (dev_tensor @ params[:, :-1].T + params[:, -1]).softmax(dim=1).cpu().numpy()


def synthetic_check(torch):
    rng = np.random.default_rng(2663)
    label = np.repeat(CLASSES, 8)
    train = rng.normal(size=(24, 7)) + (label[:, None] - 2) * 1.4
    dev = rng.normal(size=(12, 7))
    regenerated = regenerate(train, label, rng)
    require(fidelity(train, train)["mean_scaled_wasserstein"] == 0.0, "Synthetic identity check failed")
    require(all(set(regenerated[label == c, i]) <= set(train[label == c, i])
                for c in CLASSES for i in range(7)), "Synthetic within-class support check failed")
    baseline = model_probabilities(train, label, dev, None)
    observed = model_probabilities(train, label, dev, torch) if torch is not None else baseline
    max_diff = float(np.max(np.abs(baseline - observed)))
    require(np.array_equal(np.argmax(baseline, axis=1), np.argmax(observed, axis=1)) and max_diff < 0.003,
            f"Device probabilities diverged on the synthetic reference fixture: {max_diff}")
    return {"evidence_role": "synthetic_fixture", "status": "passed", "rows": 12,
            "cuda_cpu_comparison_performed": torch is not None,
            "max_absolute_probability_difference": max_diff if torch is not None else None}


def paired_summary(metrics, seeds):
    indexed = {(row["arm"], row["seed"], row["cycle"]): row for row in metrics}
    final = [dict(seed=seed, **{field: indexed["recursive", seed, 4][field] - indexed["one_shot", seed, 4][field]
                              for field in FIELDS}) for seed in seeds]
    summaries = {}
    for field in FIELDS:
        values = np.asarray([row[field] for row in final])
        mean = float(values.mean())
        half = float(t.ppf(.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values)))
        summaries[field] = {"mean": mean, "lower_95": mean - half, "upper_95": mean + half}
    return {"cycle": 4, "contrast": "recursive_minus_one_shot", "paired_seeds": final,
            "conditional_seed_intervals": summaries,
            "authentic_reference": {field: indexed["authentic", seeds[0], 0][field] for field in FIELDS}}


def execute(inputs, output, requested_device):
    torch = choose_device(requested_device)
    software = {"python": platform.python_version(), "machine": platform.machine(), "numpy": np.__version__,
                "scipy": scipy.__version__, "scikit_learn": sklearn.__version__,
                "torch": str(torch.__version__) if torch else None}
    device = torch.cuda.get_device_name(0) if torch else "CPU"
    smoke = synthetic_check(torch)
    lock, split, ((x, y), (dev, labels)) = read_locked_inputs(inputs)
    config = {"protocol_lock_sha256": sha(inputs / "PROTOCOL_LOCK.json"), "runner_sha256": sha(Path(__file__)),
              "protocol": lock["protocol"], "input_sha256": lock["input_sha256"], "actual_device": device,
              "accelerator": "CUDA" if torch else "CPU", "requested_device": requested_device,
              "environment": software, "synthetic_fixture": smoke}
    run_id = digest(json.dumps(config, sort_keys=True).encode())[:16]
    output.mkdir(parents=True, exist_ok=True)
    target = output / run_id
    if target.exists():
        require((target / "COMPLETE.json").is_file(), "An incomplete output holds the configured run ID")
        print(target)
        return
    with TemporaryDirectory(dir=output, prefix=".partial-") as work:
        root = Path(work) / run_id
        root.mkdir()
        samples = root / "samples"
        samples.mkdir()
        metrics, predictions = [], []
        for seed in lock["trajectory_seeds"]:
            rng = np.random.default_rng(seed)
            current = first = x
            for cycle in lock["cycles"]:
                parent = "" if cycle == 0 else sample_hash(current, y)
                start = perf_counter()
                if cycle:
                    current = regenerate(current, y, rng)
                    if cycle == 1:
                        first = current
                generation = perf_counter() - start if cycle else 0.0
                cells = {"authentic": x, "one_shot": first, "recursive": current}
                for arm in lock["arms"]:
                    fitted = cells[arm]
                    start = perf_counter()
                    predict = np.argmax(model_probabilities(fitted, y, dev, torch), axis=1) + 1
                    elapsed = perf_counter() - start
                    correct = int(np.sum(predict == labels))
                    metrics.append({"arm": arm, "seed": seed, "cycle": cycle, "train_n": len(y),
                                    "eligible": len(labels), "correct": correct, "accuracy": correct / len(labels),
                                    "macro_f1": f1_score(labels, predict, labels=CLASSES, average="macro"),
                                    **fidelity(fitted, x), "sample_sha256": sample_hash(fitted, y),
                                    "parent_sha256": parent if arm == "recursive" else "",
                                    "generation_seconds": generation if arm == "recursive" else 0.0,
                                    "fit_predict_seconds": elapsed})
                    predictions.extend({"arm": arm, "seed": seed, "cycle": cycle, "sample_id": item,
                                        "label": int(label), "prediction": int(pred)}
                                       for item, label, pred in zip(split["development"], labels, predict, strict=True))
                    np.savez_compressed(samples / f"{arm}-{seed}-{cycle}.npz", x=fitted, y=y)
            print(f"Trajectory {seed} complete on {device}", flush=True)
        require(len(metrics) == lock["expected_cells"] and len(predictions) == lock["expected_predictions"],
                "Run output counts differ from the frozen plan")
        write_json(root / "config.json", config)
        write_csv(root / "metrics.csv", metrics)
        write_csv(root / "predictions.csv", predictions)
        write_json(root / "summary.json", paired_summary(metrics, lock["trajectory_seeds"]))
        manifest = {file.relative_to(root).as_posix(): sha(file) for file in sorted(root.rglob("*")) if file.is_file()}
        write_json(root / "COMPLETE.json", {"role": "executed_field_experiment", "run_id": run_id,
                   "actual_device": device, "cells": len(metrics), "predictions": len(predictions),
                   "reserved_test_records_scored": 0, "file_sha256": manifest})
        root.rename(target)
    print(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    if args.smoke_only:
        print(json.dumps(synthetic_check(choose_device(args.device)), indent=2))
    elif args.output is None:
        parser.error("--output is required for the full experiment")
    else:
        execute(args.inputs, args.output, args.device)


if __name__ == "__main__":
    main()
