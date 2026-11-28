"""Verify the sealed Bike Sharing predictions, partitions, and paired metrics without fitting."""

import argparse
import csv
from hashlib import sha256
from itertools import product
import json
from math import isclose, sqrt
from pathlib import Path
from statistics import fmean, stdev, median

import numpy as np

from prepare_bike import LOCK_PATH, commit, digest, frozen_receipt, json_bytes, object_from
from run_bike import HUMIDITY_INDEX, load_model_rows


def check(test, message):
    if not test:
        raise ValueError(message)


def match(a, b):
    return isclose(float(a), float(b), rel_tol=2e-10, abs_tol=5e-9)


def feature_digest(values):
    return sha256(values.astype("<f4", copy=False).tobytes(order="C")).hexdigest()


def audit_partitions(folder, lock):
    disjoint = set()
    for role, seal in lock["partitions"].items():
        reserved = role == "reserve"
        name = "reserve_ids.csv" if reserved else f"{role}.csv"
        with (folder / name).open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            check(reader.fieldnames == lock["header"]["reserve" if reserved else "modeling"],
                  f"Unexpected columns in {role}")
            rows = [(int(row["instant"]), row["dteday"]) for row in reader]
        observed_ids = [identifier for identifier, _ in rows]
        expected_ids = list(range(seal["first_id"], seal["last_id"] + 1))
        dates = [day for _, day in rows]
        check(observed_ids == expected_ids and len(rows) == seal["rows"]
              and len(set(dates)) == seal["days"] and sorted(dates) == dates
              and all(seal["start"] <= day < seal["stop_exclusive"] for day in dates)
              and not disjoint.intersection(observed_ids), f"Unexpected partition membership in {role}")
        disjoint.update(observed_ids)
    check(len(disjoint) == 17379, "Wrong total release count")


def audit_seed(seed, receipt, train, dev, output, lock, config_hash):
    check(receipt["seed"] == seed and receipt["config_sha256"] == config_hash
          and receipt["development_rows"] == len(dev["ids"]), "Prediction receipt does not match seed/cohort")
    data_path = output / f"seed-{seed}.npz"
    check(digest(data_path) == receipt["predictions_sha256"], "Seed prediction checksum mismatch")
    original = train["x"]
    canonical_hash = feature_digest(original)
    original_humidity = original[:, HUMIDITY_INDEX]
    dates = [str(day) for day in train["dates"]]
    candidates = sorted(set(dates), key=lambda day: (sha256(f"bike-day-v1:{seed}:{day}".encode()).hexdigest(), day))
    expected_hashes = {"clean": canonical_hash}
    rates = lock["nominal_selected_train_day_percent"][1:]
    check(set(receipt["day_audits"]) == {str(rate) for rate in rates}, "Incomplete severity audits")
    for rate in rates:
        scheduled = candidates[:len(candidates) * rate // 100]
        selected = [i for i, day in enumerate(dates) if day in scheduled]
        reported = receipt["day_audits"][str(rate)]
        check(scheduled == reported["selected_days"] and len(selected) == reported["selected_rows"],
              "Day-level schedule or counts disagree")
        incoming = original.copy()
        incoming[selected, HUMIDITY_INDEX] = [int(train["humidity_percent"][i]) for i in selected]
        observed_humidity = incoming[:, HUMIDITY_INDEX]
        flags = {i for i, value in enumerate(observed_humidity) if not 0 <= value <= 1}
        changes = {i for i in selected if observed_humidity[i] != original_humidity[i]}
        expected_counts = [len(flags), len(changes), len(flags - changes), len(changes - flags)]
        actual_counts = [reported[name] for name in ("range_flags", "changed_rows", "range_false_flags", "range_missed_changes")]
        check(expected_counts == actual_counts, "Schema-screen count reconciliation failed")
        fill = median([float(v) for i, v in enumerate(observed_humidity) if i not in flags])
        check(match(fill, reported["fallback_humidity_median"]), "Train-only fallback median mismatch")
        fallback = incoming.copy()
        fallback[sorted(flags), HUMIDITY_INDEX] = fill
        corrected = incoming.copy()
        corrected[selected, HUMIDITY_INDEX] = [float(observed_humidity[i]) / 100 for i in selected]
        hashes = {"clean": canonical_hash, "unchecked": feature_digest(incoming),
                  "range_median": feature_digest(fallback), "source_corrected": feature_digest(corrected)}
        check(hashes == reported["input_sha256"] and hashes["source_corrected"] == canonical_hash,
              "Source repair or transformed input digest is inconsistent")
        expected_hashes.update({f"{rate}_{arm}": hashes[arm] for arm in ("unchecked", "range_median", "source_corrected")})

    expected_cells = {(model, case) for model, case in product(lock["architectures"], expected_hashes)}
    expected_keys = {"development_ids", *[
        f"{model}_{case}" for model, case in expected_cells if not case.endswith("_source_corrected")
    ]}
    found = {}
    actual = np.asarray(dev["y"], dtype="float64")
    with np.load(data_path, allow_pickle=False) as arrays:
        check(np.array_equal(arrays["development_ids"], dev["ids"]) and set(arrays.files) == expected_keys,
              "Prediction keys or held-out identifiers disagree")
        for cell in receipt["cells"]:
            model, case = cell["architecture"], cell["case"]
            fitted = not case.endswith("_source_corrected")
            key = f"{model}_{case if fitted else 'clean'}"
            check((model, case) in expected_cells and (model, case) not in found
                  and cell["fitted"] is fitted and cell["prediction_key"] == key
                  and cell["input_sha256"] == expected_hashes[case]
                  and cell["selected_day_percent"] == (0 if case == "clean" else int(case.split("_", 1)[0])),
                  "Unknown, repeated, or incompatible model cell")
            predicted = arrays[key]
            check(predicted.shape == actual.shape and predicted.dtype == np.float32
                  and np.isfinite(predicted).all() and (predicted >= 0).all(), "Invalid held-out predictions")
            errors = [float(y_hat) - float(y) for y_hat, y in zip(predicted, actual, strict=True)]
            metrics = {"mae": fmean(map(abs, errors)), "rmse": sqrt(fmean(error * error for error in errors)),
                       "mean_error": fmean(errors)}
            check(all(match(value, cell["metrics"][name]) for name, value in metrics.items()),
                  "Development metrics fail independent prediction replay")
            found[model, case] = metrics
    check(set(found) == expected_cells and len(found) == receipt["logical_cells"] == 20
          and len(expected_keys) - 1 == receipt["actual_fits"] == 14,
          "Unexpected model coverage or counts")
    return found


def statistics_match(stats, values, paired):
    average, sample_sd = fmean(values), stdev(values)
    width = 2.7764451051977987 * sample_sd / sqrt(5)
    check(len(stats["seed_values"]) == 5 and all(match(old, new) for old, new in zip(stats["seed_values"], values, strict=True))
          and match(average, stats["mean"]) and match(sample_sd, stats["sample_sd"])
          and all(match(a, b) for a, b in zip((average - width, average + width), stats["paired_or_seed_t_95"], strict=True)),
          "Published inference does not reconcile with seed observations")
    if paired:
        observed = abs(sum(values))
        p = fmean(abs(sum(a * c for a, c in zip(values, signs, strict=True))) >= observed - 1e-12
                  for signs in product((1, -1), repeat=5))
        check(match(stats["exact_two_sided_sign_flip_p"], p), "Exact paired p-value is inconsistent")


def verify(inputs, report):
    lock = object_from(LOCK_PATH)
    freeze = frozen_receipt(inputs, lock)
    audit_partitions(inputs, lock)
    data = {role: load_model_rows(inputs / f"{role}.csv", lock["header"]["modeling"], lock["partitions"][role])
            for role in ["train", "development"]}
    summary = object_from(report / "SUMMARY.json")
    config_file = report / "RUN_CONFIG.json"
    config = object_from(config_file)
    run_id = "bike-hourly-" + sha256(json_bytes(config)).hexdigest()[:16]
    check(config["input_receipt_sha256"] == digest(inputs / "BIKE_INPUT_RECEIPT.json")
          and config["protocol_sha256"] == digest(LOCK_PATH)
          and config["runner_sha256"] == digest(Path(__file__).with_name("run_bike.py"))
          and all(config["train_development_sha256"][f"{role}.csv"] == freeze["payloads_sha256"][f"{role}.csv"]
                  for role in ("train", "development"))
          and run_id == report.name == summary["run_id"]
          and config["device"] == summary["device"] and summary["config_sha256"] == digest(config_file)
          and summary["partitions"] == freeze["partitions"]
          and summary["seeds"] == lock["seeds"], "Input or GPU acquisition identity does not reconcile")
    check(summary["reserve_feature_rows_loaded"] == summary["reserved_rows_scored"] == 0
          and summary["actual_fits"] == 70 and summary["logical_evaluation_cells"] == 100,
          "Runs do not satisfy the frozen extent")
    validations = {}
    for seed in lock["seeds"]:
        name = f"seed-{seed}.json"
        check(digest(report / name) == summary["seed_receipts_sha256"][name], "Seed receipt bytes mismatch")
        validations[seed] = audit_seed(seed, object_from(report / name), data["train"], data["development"],
                                       report, lock, digest(config_file))
    for key, metrics in summary["by_cell"].items():
        model, case = key.split(":")
        for endpoint, row in metrics.items():
            values = [validations[seed][model, case][endpoint] for seed in lock["seeds"]]
            statistics_match(row, values, paired=False)
    for key, metrics in summary["contrasts"].items():
        model, rate, comparison = key.split(":")
        left, right = comparison.split("_minus_")
        control = "clean" if right == "clean" else f"{rate}_{right}"
        for endpoint, row in metrics.items():
            values = [validations[seed][model, f"{rate}_{left}"][endpoint] - validations[seed][model, control][endpoint]
                      for seed in lock["seeds"]]
            statistics_match(row, values, paired=True)
    check(len(summary["by_cell"]) == 20 and len(summary["contrasts"]) == 18
          and all(set(entry) == {"mae", "rmse", "mean_error"}
                  for block in ("by_cell", "contrasts") for entry in summary[block].values()),
          "Incomplete outcome table")
    proof = {"status": "verified_complete", "run_id": run_id, "device": config["device"],
             "fits": 70, "evaluation_cells": 100, "seeds": lock["seeds"], "source_day_audits_verified": 15,
             "development_records": len(data["development"]["ids"]),
             "prediction_rows_independently_verified": 70 * len(data["development"]["ids"]),
             "conditional_seed_contrasts_verified": 18, "reserved_rows_scored": 0,
             "primary_metric": summary["primary_metric"], "summary_sha256": digest(report / "SUMMARY.json"),
             "verification_code_sha256": digest(Path(__file__))}
    commit(report / "INDEPENDENT_VERIFICATION.json", json_bytes(proof))
    print(json.dumps(proof, sort_keys=True), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args()
    verify(args.inputs, args.run)
