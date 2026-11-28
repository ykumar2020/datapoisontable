"""Independently verify the frozen-input Seeds run using recorded predictions."""

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
from itertools import product
import json
from math import isclose, sqrt
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from scipy.stats import t


CLASSES = (1, 2, 3)
FIELDS = ("mean_scaled_wasserstein", "correlation_rmse", "accuracy", "macro_f1")


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def hash_file(path):
    return sha256(path.read_bytes()).hexdigest()


def same_number(a, b):
    return isclose(float(a), float(b), abs_tol=1e-12, rel_tol=1e-10)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def cell(row):
    return row["arm"], int(row["seed"]), int(row["cycle"])


def key_hash(values, labels):
    return sha256(values.astype("<f8").tobytes() + labels.astype("<i8").tobytes()).hexdigest()


def read_sample(path):
    with np.load(path, allow_pickle=False) as data:
        check(set(data.files) == {"x", "y"}, f"Unexpected archive members in {path.name}")
        return data["x"], data["y"]


def independently_regenerate(source, labels, stream):
    output = np.zeros_like(source)
    for label in CLASSES:
        ids = np.nonzero(labels == label)[0]
        rows = stream.integers(len(ids), size=(len(ids), source.shape[1]))
        for column, draw in enumerate(rows.T):
            output[ids, column] = source[ids[draw], column]
    return output


def fidelity_from_arrays(reference, sample):
    marginal_w1 = np.abs(np.sort(reference, axis=0) - np.sort(sample, axis=0)).mean(axis=0)
    wasserstein = (marginal_w1 / np.std(reference, axis=0)).mean()
    normalized = []
    for data in (reference, sample):
        centered = data - data.mean(axis=0)
        normalized.append(centered / np.linalg.norm(centered, axis=0))
    left, right = normalized
    diff = left.T @ left - right.T @ right
    correlation_rmse = sqrt(float(np.square(diff[np.triu_indices(diff.shape[0], 1)]).mean()))
    return {"mean_scaled_wasserstein": wasserstein, "correlation_rmse": correlation_rmse,
            "correlation_pairs": reference.shape[1] * (reference.shape[1] - 1) // 2,
            "duplicate_feature_rows": len(sample) - len({tuple(row) for row in sample}),
            "class_balance_total_variation": 0.0}


def utility_from_predictions(rows, dev, truth):
    observed = [(int(row["sample_id"]), int(row["label"])) for row in rows]
    check(observed == list(zip(dev, truth, strict=True)), "Incorrect development IDs, labels or order")
    actual = [int(row["prediction"]) for row in rows]
    check(set(actual) <= set(CLASSES), "Out-of-range label in predictions")
    correct = sum(left == right for left, right in zip(truth, actual, strict=True))
    f1 = [2 * sum(wanted == got == label for wanted, got in zip(truth, actual, strict=True)) /
          (actual.count(label) + truth.count(label)) for label in CLASSES]
    return {"correct": correct, "eligible": len(truth), "accuracy": correct / len(truth), "macro_f1": mean(f1)}


def verify(inputs, run):
    lock_path = inputs / "PROTOCOL_LOCK.json"
    lock = json.loads(lock_path.read_bytes())
    check(all(hash_file(inputs / name) == digest for name, digest in lock["input_sha256"].items()),
          "Frozen inputs failed checksum verification")
    split = json.loads((inputs / "split.json").read_bytes())
    payload = json.loads((inputs / "train_dev.json").read_bytes())
    check(set(payload) == {"train", "development"} and
          sorted(id_ for ids in split.values() for id_ in ids) == list(range(210)), "Reserve isolation check failed")
    for role in payload:
        check([row["sample_id"] for row in payload[role]] == split[role], "Frozen split mismatch")
    reference = np.asarray([row["x"] for row in payload["train"]], dtype="<f8")
    labels = np.asarray([row["label"] for row in payload["train"]], dtype="<i8")
    truth = [row["label"] for row in payload["development"]]

    complete = json.loads((run / "COMPLETE.json").read_bytes())
    check(complete["role"] == "executed_field_experiment" and complete["run_id"] == run.name and
          complete["reserved_test_records_scored"] == 0, "Completion receipt does not describe the locked field run")
    listed = complete["file_sha256"]
    observed = {file.relative_to(run).as_posix() for file in run.rglob("*")
                if file.is_file() and file != run / "COMPLETE.json"}
    check(observed == set(listed) and all(hash_file(run / name) == digest for name, digest in listed.items()),
          "Run file manifest failed readback")
    config = json.loads((run / "config.json").read_bytes())
    check(config["protocol_lock_sha256"] == hash_file(lock_path) and config["input_sha256"] == lock["input_sha256"]
          and complete["actual_device"] == config["actual_device"] and config["synthetic_fixture"]["status"] == "passed",
          "Run configuration does not trace to the frozen protocol")
    check(config["runner_sha256"] == hash_file(inputs / "run_seeds.py"), "The executed runner differs from the present source")
    arms, seeds, cycles = lock["arms"], lock["trajectory_seeds"], lock["cycles"]
    expected_cells = set(product(arms, seeds, cycles))
    metric_rows = read_csv(run / "metrics.csv")
    metrics = {cell(row): row for row in metric_rows}
    predictions = defaultdict(list)
    prediction_rows = read_csv(run / "predictions.csv")
    for row in prediction_rows:
        predictions[cell(row)].append(row)
    check(len(metrics) == len(metric_rows) == lock["expected_cells"] == complete["cells"] and
          set(metrics) == set(predictions) == expected_cells and
          len(prediction_rows) == lock["expected_predictions"] == complete["predictions"], "Incomplete run grid")
    values = {}
    for seed in seeds:
        stream = np.random.default_rng(seed)
        previous = first = current = reference
        for cycle in cycles:
            if cycle:
                previous = current
                current = independently_regenerate(previous, labels, stream)
                if cycle == 1:
                    first = current
            expected_arrays = {"authentic": reference, "one_shot": first, "recursive": current}
            for arm in arms:
                ref = arm, seed, cycle
                x, y = read_sample(run / "samples" / f"{arm}-{seed}-{cycle}.npz")
                check(np.array_equal(x, expected_arrays[arm]) and np.array_equal(y, labels), f"Lineage drift in {ref}")
                row = metrics[ref]
                parent = key_hash(previous, labels) if arm == "recursive" and cycle else ""
                check(row["sample_sha256"] == key_hash(x, y) and row["parent_sha256"] == parent and
                      int(row["train_n"]) == len(labels), f"Sample digest, parent or denominator drift in {ref}")
                recomputed = {**fidelity_from_arrays(reference, x),
                              **utility_from_predictions(predictions[ref], split["development"], truth)}
                check(all(same_number(row[field], value) for field, value in recomputed.items()), f"Metrics drift in {ref}")
                values[ref] = recomputed

    summary = json.loads((run / "summary.json").read_bytes())
    check(summary["cycle"] == 4 and summary["contrast"] == "recursive_minus_one_shot" and
          [row["seed"] for row in summary["paired_seeds"]] == seeds, "Wrong contrast or ordering")
    intervals = {}
    for field in FIELDS:
        contrasts = [float(values["recursive", seed, 4][field] - values["one_shot", seed, 4][field]) for seed in seeds]
        center = mean(contrasts)
        half = float(t.isf(0.025, 4)) * stdev(contrasts) / sqrt(len(contrasts))
        intervals[field] = {"mean": center, "lower_95": center - half, "upper_95": center + half}
        check(all(same_number(row[field], delta) for row, delta in zip(summary["paired_seeds"], contrasts, strict=True)) and
              all(same_number(summary["conditional_seed_intervals"][field][edge], bound)
                  for edge, bound in intervals[field].items()), f"Paired summary drift in {field}")
        check(same_number(summary["authentic_reference"][field], values["authentic", seeds[0], 0][field]),
              f"Authentic reference summary drift in {field}")
    return {"role": "independent_artifact_verification", "status": "passed", "run_id": run.name,
            "device_recorded_in_run": config["actual_device"], "metrics_recomputed": len(metrics),
            "prediction_rows_checked": len(prediction_rows), "recursive_parent_links_recreated": len(seeds) * (len(cycles) - 1),
            "reserved_test_rows_scored": 0, "run_manifest_sha256": hash_file(run / "COMPLETE.json"),
            "verifier_sha256": hash_file(Path(__file__)),
            "cycle_4_arm_means": {arm: {field: mean(float(values[arm, seed, 4][field]) for seed in seeds)
                                         for field in (*FIELDS, "correct", "eligible")} for arm in arms},
            "cycle_4_recursive_minus_one_shot": intervals, "paired_seeds": summary["paired_seeds"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    raw = (json.dumps(verify(args.inputs, args.run), indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    if args.receipt:
        if args.receipt.exists():
            check(args.receipt.read_bytes() == raw, "Existing verification receipt differs")
        else:
            with args.receipt.open("xb") as stream:
                stream.write(raw)
    print(raw.decode("utf-8"), end="")


if __name__ == "__main__":
    main()
