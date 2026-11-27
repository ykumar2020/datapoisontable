"""Verify compact artifacts from Stage 4 Wine regeneration without rerunning models."""
import argparse
from collections import Counter
import csv
import hashlib
from itertools import product
import json
from math import isclose, sqrt
from pathlib import Path
from statistics import mean, stdev

RUN_ID = "e632d1fd4f494135"
SEEDS = (701, 702, 703, 704, 705)
CYCLES = (0, 1, 2, 3, 4)
ARMS = ("authentic", "one_shot", "recursive")
T_CRITICAL = 2.7764451051977987
FIDELITY = ("mean_scaled_wasserstein", "correlation_rmse")
METRICS = FIDELITY + ("macro_f1",)
DELTA_FIELDS = ("accuracy_pp",) + METRICS


def require(test, message):
    if not test:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def interval(values):
    average = mean(values)
    half = T_CRITICAL * stdev(values) / sqrt(len(values))
    return {"mean": average, "sd": stdev(values), "lower_95": average - half, "upper_95": average + half,
            "n": len(values)}


def keys(row):
    return row["arm"], int(row["seed"]), int(row["cycle"])


def check_predictions(evidence, metrics, split, config):
    predictions = csv_rows(evidence / "predictions.csv")
    grouped = {}
    for row in predictions:
        group = grouped.setdefault(keys(row), {})
        sample = int(row["sample_id"])
        require(sample not in group, f"Duplicate dev ID in {keys(row)}")
        group[sample] = int(row["label"]), int(row["prediction"])
    require(set(metrics) == set(grouped), "Predictions and metric keys differ")
    prior_labels = None
    for cell, pairs in grouped.items():
        require(list(pairs) == split["development"], f"Ordered dev membership changed in {cell}")
        labels = [truth for truth, _ in pairs.values()]
        if prior_labels is None:
            prior_labels = labels
        require(labels == prior_labels, f"Development labels changed in {cell}")
        require([labels.count(i) for i in range(3)] == config["development_class_counts"],
                f"Development classes differ from plan in {cell}")
        require(all(pred in range(3) for _, pred in pairs.values()), f"Invalid class prediction in {cell}")
        confusion = Counter(pairs.values())
        exact = sum(confusion[i, i] for i in range(3))
        macro = mean(2 * confusion[i, i] /
                     (sum(confusion[i, j] for j in range(3)) + sum(confusion[j, i] for j in range(3)))
                     for i in range(3))
        require(len(pairs) == int(metrics[cell]["development_n"]) and exact == int(metrics[cell]["correct"])
                and isclose(macro, float(metrics[cell]["macro_f1"]), abs_tol=1e-12), f"Utility mismatch in {cell}")
    return len(predictions)


def verify(evidence, source):
    manifest_path = evidence / "drive_sha256.json"
    manifest = read_json(manifest_path)
    compact_names = sorted(path.name for path in evidence.iterdir()
                           if path.is_file() and path.name in manifest)
    require(len(compact_names) == 9, "Expected nine original compact artifacts plus the Drive manifest")
    require(all(sha(evidence / name) == manifest[name] for name in compact_names), "Compact Drive hash drift")
    expected_samples = {f"{arm}-{seed}-{cycle}.npz" for arm, seed, cycle in product(ARMS, SEEDS, CYCLES)}
    require(set(manifest) == set(compact_names) | expected_samples, "Drive manifest key coverage drift")
    config = read_json(evidence / "config.json")
    require(sha(source) == config["code_sha256"], "Original runner hash drift")
    config_identity = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]
    require(config_identity == RUN_ID, "Run ID and configuration disagree")
    require(tuple(config["cycles"]) == CYCLES and tuple(config["seeds"]) == SEEDS, "Seeds or cycle plan changed")
    split = read_json(evidence / "split.json")
    require(sha(evidence / "split.json") == config["split_sha256"], "Split content changed")
    require(len(split["train"]) == 124 and len(split["development"]) == 54 and
            sorted(split["train"] + split["development"]) == list(range(178)), "Wine split coverage drift")
    ordered = csv_rows(evidence / "metrics.csv")
    cells = {keys(row): row for row in ordered}
    require(len(cells) == len(ordered) == 75 and set(cells) == set(product(ARMS, SEEDS, CYCLES)),
            "Unexpected treatment cells or duplicate keys")
    raw_correct = int(cells["authentic", SEEDS[0], 0]["correct"])
    authentic = cells["authentic", SEEDS[0], 0]["sample_sha256"]
    require(raw_correct == 52, "Unexpected authentic reference")
    for (arm, seed, cycle), row in cells.items():
        require(int(row["train_n"]) == 124 and int(row["development_n"]) == 54, f"Counts changed in {(arm, seed, cycle)}")
        require(float(row["class_balance_tv"]) == 0.0, f"Label mix changed in {(arm, seed, cycle)}")
        require(int(row["correlation_pairs"]) == 78, f"Missing correlation pairs in {(arm, seed, cycle)}")
        sample = row["sample_sha256"]
        parent = row["generator_parent_sha256"]
        require(len(sample) == 64, "Malformed sample hash")
        if cycle == 0 or arm == "authentic":
            require(sample == authentic and parent == "" and int(row["correct"]) == raw_correct,
                    "Authentic-row content or utility drift")
        if cycle and arm == "one_shot":
            require(sample == cells["recursive", seed, 1]["sample_sha256"] and not parent and
                    row["reused_generation"] == "recursive cycle 1", "Incorrect one-shot parent")
        if cycle and arm == "recursive":
            require(parent == cells["recursive", seed, cycle - 1]["sample_sha256"], "Broken recursive lineage")

    prediction_count = check_predictions(evidence, cells, split, config)
    contrast_rows = csv_rows(evidence / "paired_recursive_minus_one_shot.csv")
    by_pair = {(int(row["seed"]), int(row["cycle"])): row for row in contrast_rows}
    require(len(by_pair) == len(contrast_rows) == 20 and set(by_pair) == set(product(SEEDS, CYCLES[1:])),
            "Paired contrast coverage drift")
    cycle_4 = []
    for (seed, cycle), paired in by_pair.items():
        recursive = cells["recursive", seed, cycle]
        one_shot = cells["one_shot", seed, cycle]
        differences = {field: float(recursive[field]) - float(one_shot[field]) for field in METRICS}
        require(all(isclose(float(paired[field]), difference, abs_tol=1e-12)
                    for field, difference in differences.items()), "Paired contrast value drift")
        if cycle == 4:
            a, b = int(recursive["correct"]), int(one_shot["correct"])
            cycle_4.append({"seed": seed, "one_shot_correct": b, "recursive_correct": a,
                            "accuracy_pp": 100 * (a - b) / 54, **differences})
    cycle_4.sort(key=lambda row: row["seed"])

    slopes = csv_rows(evidence / "trajectory_slopes.csv")
    require(tuple(int(row["seed"]) for row in slopes) == SEEDS, "Slope coverage changed")
    slope_checks = {}
    recorded_ci = read_json(evidence / "slope_intervals.json")["intervals"]
    for key, field in (("accuracy_slope", "correct"), ("wasserstein_slope", "mean_scaled_wasserstein")):
        recomputed = []
        for seed, row in zip(SEEDS, slopes):
            values = [float(cells["recursive", seed, cycle][field]) for cycle in CYCLES[1:]]
            if field == "correct":
                values = [value / 54 for value in values]
            slope = sum((cycle - 2.5) * value for cycle, value in zip(CYCLES[1:], values)) / 5
            require(isclose(slope, float(row[key]), abs_tol=1e-12), f"Wrong recursive-only slope for seed {seed}")
            recomputed.append(slope)
        summary = interval(recomputed)
        require(all(isclose(summary[name], value, abs_tol=1e-12)
                    for name, value in recorded_ci[key].items()), f"Stored interval differs for {key}")
        slope_checks[key] = summary

    counts = {"metric_rows": len(cells), "prediction_rows": prediction_count, "trajectory_rows": len(slopes)}
    require(counts == read_json(evidence / "COMPLETE.json"), "Completion counts drift")
    per_cycle = {}
    for arm in ARMS:
        per_cycle[arm] = []
        for cycle in CYCLES:
            selected = [cells[arm, seed, cycle] for seed in SEEDS]
            per_cycle[arm].append({"cycle": cycle, "counts": [int(row["correct"]) for row in selected],
                                   **{field: mean(float(row[field]) for row in selected)
                                      for field in (*METRICS, "duplicates")}})
    return {
        "run_id": RUN_ID, "verified": counts,
        "source_sha256": config["code_sha256"], "dataset_sha256": config["dataset_sha256"],
        "split_sha256": config["split_sha256"], "manifest_sha256": sha(manifest_path),
        "local_readback_hashes_verified": {name: manifest[name] for name in compact_names},
        "sample_manifests_listed": len(expected_samples),
        "sample_archive_bytes_rehashed": 0,
        "seed_order": list(SEEDS), "per_cycle_by_arm": per_cycle,
        "cycle_4_pairs_recursive_minus_one_shot": cycle_4,
        "cycle_4_paired_intervals": {field: interval([row[field] for row in cycle_4]) for field in DELTA_FIELDS},
        "recursive_only_intervals": slope_checks,
        "training_seconds_total": sum(float(row["train_and_predict_seconds"]) for row in ordered),
        "generation_seconds_total": sum(float(row["generation_seconds"]) for row in ordered),
        "actual_regenerations": len(SEEDS) * len(CYCLES[1:]),
        "conditioning": "Fixed Wine dataset and one real development split. Five independently seeded generation trajectories.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    here = Path(__file__).resolve().parent
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = verify(here / "evidence", here / "synthetic_reliability.py")
    data = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(data, encoding="utf-8")
    else:
        print(data, end="")


if __name__ == "__main__":
    main()
