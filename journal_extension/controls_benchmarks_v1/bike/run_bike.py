"""Fit the frozen hourly regression study on Colab CUDA and seal per-seed predictions."""

import argparse
import csv
from datetime import datetime, timezone
from decimal import Decimal
from hashlib import sha256
from itertools import product
import json
from math import sqrt
import os
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from prepare_bike import LOCK_PATH, commit, digest, frozen_receipt, json_bytes, object_from


HUMIDITY_INDEX = 15
T_975_DF4 = 2.7764451051977987


def require(check, detail):
    if not check:
        raise ValueError(detail)


def feature_digest(array):
    contiguous = np.ascontiguousarray(array, dtype="<f4")
    return sha256(contiguous.tobytes()).hexdigest()


def load_model_rows(path, expected_header, bounds):
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames == expected_header, f"Unexpected model columns in {path.name}")
        rows = list(reader)
    ids = np.array([int(row["instant"]) for row in rows], dtype="<i4")
    days = np.array([row["dteday"] for row in rows])
    expected = np.arange(bounds["first_id"], bounds["last_id"] + 1)
    require(np.array_equal(ids, expected) and len(days) == bounds["rows"],
            f"Unexpected IDs in {path.name}")
    require(np.all(days[:-1] <= days[1:]) and days[0] >= bounds["start"]
            and days[-1] < bounds["stop_exclusive"] and len(np.unique(days)) == bounds["days"],
            f"Unexpected chronology in {path.name}")
    features, targets, hundredths = [], [], []
    for row in rows:
        month, hour = int(row["mnth"]), int(row["hr"])
        weekday, weather = int(row["weekday"]), int(row["weathersit"])
        holiday, working = int(row["holiday"]), int(row["workingday"])
        percent = Decimal(row["hum"]) * 100
        count = int(row["cnt"])
        require(1 <= month <= 12 and 0 <= hour < 24 and 0 <= weekday < 7
                and 1 <= weather <= 4 and holiday in [0, 1] and working in [0, 1]
                and 0 <= percent <= 100 and percent == int(percent) and count >= 0,
                "Out-of-contract source features or target")
        angles = [2 * np.pi * (month - 1) / 12, 2 * np.pi * hour / 24]
        cycle = [f(angle) for angle in angles for f in (np.sin, np.cos)]
        wd = [int(weekday == level) for level in range(7)]
        wx = [int(weather == level) for level in range(1, 5)]
        numbers = [int(percent) / 100, float(row["temp"]), float(row["atemp"]), float(row["windspeed"])]
        features.append([*cycle, *wd, *wx, *numbers, holiday, working])
        targets.append(count)
        hundredths.append(int(percent))
    design = np.asarray(features, dtype="<f4")
    require(np.isfinite(design).all(), "Nonfinite features in source file")
    return {"ids": ids, "dates": days, "x": design, "y": np.asarray(targets, dtype="<f4"),
            "humidity_percent": np.asarray(hundredths, dtype="<i2")}


def evaluation_metrics(predicted, actual):
    errors = predicted.astype("float64") - actual
    return {"mae": float(np.abs(errors).mean()),
            "rmse": float(np.sqrt(np.square(errors).mean())),
            "mean_error": float(errors.mean())}


def day_order(values, seed):
    return sorted(set(values), key=lambda day: (sha256(f"bike-day-v1:{seed}:{day}".encode()).digest(), day))


def changed_design(train, selected_days):
    clean = train["x"]
    scheduled = np.isin(train["dates"], selected_days)
    incoming = clean.copy()
    incoming[scheduled, HUMIDITY_INDEX] = train["humidity_percent"][scheduled]
    humidity = incoming[:, HUMIDITY_INDEX]
    flags = (humidity < 0) | (humidity > 1)
    median = float(np.median(humidity[~flags]))
    fallback = incoming.copy()
    fallback[flags, HUMIDITY_INDEX] = median
    fixed = incoming.copy()
    fixed[scheduled, HUMIDITY_INDEX] = humidity[scheduled].astype("float64") / 100
    require(feature_digest(fixed) == feature_digest(clean), "Source correction did not restore canonical feature bytes")
    altered = humidity != clean[:, HUMIDITY_INDEX]
    audit = {
        "selected_days": list(selected_days),
        "selected_rows": int(scheduled.sum()),
        "changed_rows": int(altered.sum()),
        "range_flags": int(flags.sum()),
        "range_false_flags": int((flags & ~altered).sum()),
        "range_missed_changes": int((altered & ~flags).sum()),
        "fallback_humidity_median": median,
        "input_sha256": {
            "clean": feature_digest(clean), "unchecked": feature_digest(incoming),
            "range_median": feature_digest(fallback), "source_corrected": feature_digest(fixed),
        },
    }
    return {"unchecked": incoming, "range_median": fallback}, audit


def normalization(train, development, y, torch, device):
    x = torch.as_tensor(train, device=device)
    dev = torch.as_tensor(development, device=device)
    targets = torch.as_tensor(y, device=device)
    avg, std = x.mean(dim=0), x.std(dim=0, correction=0)
    std = torch.where(std < 1e-6, torch.ones_like(std), std)
    target_scale, target_mean = targets.std(correction=0), targets.mean()
    require(target_scale.item() > 0.0, "Constant source target")
    return ((x - avg) / std, (dev - avg) / std, (targets - target_mean) / target_scale,
            target_mean, target_scale)


def fit_model(architecture, training, development, y, seed, sequence, lock, torch, device, label):
    x, dev, targets, target_mean, target_scale = normalization(training, development, y, torch, device)
    torch.manual_seed(seed)
    nn = torch.nn
    dimension = x.shape[1]
    if architecture == "linear":
        model = nn.Linear(dimension, 1)
    else:
        model = nn.Sequential(nn.Linear(dimension, 64), nn.ReLU(),
                              nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
    model = model.to(device)
    settings = lock["fit"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    model.train()
    for epoch, rows in enumerate(sequence, 1):
        for batch in rows.split(settings["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(x[batch]).flatten(), targets[batch])
            loss.backward()
            optimizer.step()
        if epoch == 1:
            print(f"seed={seed} model={architecture} case={label} epoch=1 training_loss={loss.item():.6f}", flush=True)
    model.eval()
    with torch.inference_mode():
        prediction = (target_mean + target_scale * model(dev).flatten()).clamp(min=0)
    values = prediction.cpu().numpy().astype("<f4", copy=False)
    require(np.isfinite(values).all(), "Nonfinite regression output")
    return values


def estimate(values, paired=False):
    average, sd = mean(values), stdev(values)
    width = T_975_DF4 * sd / sqrt(len(values))
    item = {"seed_values": values, "mean": average, "sample_sd": sd,
            "paired_or_seed_t_95": [average - width, average + width]}
    if paired:
        observed = abs(sum(values))
        item["exact_two_sided_sign_flip_p"] = sum(
            abs(sum(sign * value for sign, value in zip(signs, values, strict=True))) + 1e-12 >= observed
            for signs in product((-1, 1), repeat=len(values))
        ) / (2 ** len(values))
    return item


def aggregate(seed_records, lock):
    arms = ["unchecked", "range_median", "source_corrected"]
    metrics = ["mae", "rmse", "mean_error"]
    values = {}
    for record in seed_records:
        for data in record["cells"]:
            key = (record["seed"], data["architecture"], data["case"])
            require(key not in values, f"Duplicate logical cell {key}")
            values[key] = data["metrics"]
    output = {"by_cell": {}, "contrasts": {}}
    for architecture in lock["architectures"]:
        ordered_labels = ["clean", *[
            f"{rate}_{arm}" for rate in lock["nominal_selected_train_day_percent"][1:] for arm in arms
        ]]
        for label in ordered_labels:
            output["by_cell"][f"{architecture}:{label}"] = {
                metric: estimate([values[seed, architecture, label][metric] for seed in lock["seeds"]])
                for metric in metrics
            }
        for rate in lock["nominal_selected_train_day_percent"][1:]:
            for left, right in [("unchecked", "clean"), ("range_median", "unchecked"), ("source_corrected", "unchecked")]:
                negative = right if right == "clean" else f"{rate}_{right}"
                key = f"{architecture}:{rate}:{left}_minus_{right}"
                output["contrasts"][key] = {
                    metric: estimate([
                        values[seed, architecture, f"{rate}_{left}"][metric] - values[seed, architecture, negative][metric]
                        for seed in lock["seeds"]
                    ], paired=True)
                    for metric in metrics
                }
    return output


def run_seed(root, seed, train, dev, lock, torch, device):
    seed_json = root / f"seed-{seed}.json"
    prediction_path = root / f"seed-{seed}.npz"
    cfg_hash = digest(root / "RUN_CONFIG.json")
    if seed_json.is_file():
        record = object_from(seed_json)
        require(record["seed"] == seed and record["config_sha256"] == cfg_hash
                and digest(prediction_path) == record["predictions_sha256"], "Incompatible or corrupt seed checkpoint")
        print(f"seed={seed} reused sealed predictions", flush=True)
        return record

    rng = np.random.default_rng(seed)
    sequence = [
        torch.as_tensor(rng.permutation(len(train["y"])), device=device)
        for _ in range(lock["fit"]["epochs"])
    ]
    order = day_order(train["dates"], seed)
    cohorts, audits = {}, {}
    for rate in lock["nominal_selected_train_day_percent"][1:]:
        days = order[: len(order) * rate // 100]
        cohorts[rate], audits[str(rate)] = changed_design(train, days)
    predictions = {"development_ids": dev["ids"]}
    rows = []
    for architecture in lock["architectures"]:
        clean_key = f"{architecture}_clean"
        predictions[clean_key] = fit_model(
            architecture, train["x"], dev["x"], train["y"], seed, sequence, lock, torch, device, "clean"
        )
        rows.append({"architecture": architecture, "case": "clean", "selected_day_percent": 0,
                     "fitted": True, "prediction_key": clean_key,
                     "input_sha256": feature_digest(train["x"]), "metrics": evaluation_metrics(predictions[clean_key], dev["y"])})
        for rate, designs in cohorts.items():
            for arm in ["unchecked", "range_median", "source_corrected"]:
                label = f"{rate}_{arm}"
                fit_new = arm != "source_corrected"
                key = f"{architecture}_{label}" if fit_new else clean_key
                if fit_new:
                    predictions[key] = fit_model(
                        architecture, designs[arm], dev["x"], train["y"], seed, sequence, lock, torch, device, label
                    )
                rows.append({"architecture": architecture, "case": label, "fitted": fit_new,
                             "selected_day_percent": rate, "prediction_key": key,
                             "input_sha256": audits[str(rate)]["input_sha256"][arm],
                             "metrics": evaluation_metrics(predictions[key], dev["y"])})
    staging = root / f"seed-{seed}.partial.npz"
    np.savez_compressed(staging, **predictions)
    staging.replace(prediction_path)
    record = {
        "seed": seed, "config_sha256": cfg_hash, "predictions_sha256": digest(prediction_path),
        "development_rows": len(dev["y"]), "actual_fits": len(predictions) - 1,
        "logical_cells": len(rows), "day_audits": audits, "cells": rows,
    }
    commit(seed_json, json_bytes(record))
    print(f"seed={seed} fits={record['actual_fits']} dev_count={record['development_rows']}", flush=True)
    return record


def run(inputs, output):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    require(torch.cuda.is_available(), "The frozen study requires CUDA in Colab")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda:0")
    lock = object_from(LOCK_PATH)
    freeze = frozen_receipt(inputs, lock)
    rows = {
        role: load_model_rows(inputs / f"{role}.csv", lock["header"]["modeling"], lock["partitions"][role])
        for role in ["train", "development"]
    }
    identity = {
        "protocol_sha256": digest(LOCK_PATH), "runner_sha256": digest(Path(__file__)),
        "input_receipt_sha256": digest(inputs / "BIKE_INPUT_RECEIPT.json"),
        "train_development_sha256": {f"{role}.csv": freeze["payloads_sha256"][f"{role}.csv"] for role in rows},
        "device": torch.cuda.get_device_name(device), "torch": str(torch.__version__), "numpy": str(np.__version__),
    }
    run_id = "bike-hourly-" + sha256(json_bytes(identity)).hexdigest()[:16]
    root = output / run_id
    root.mkdir(parents=True, exist_ok=True)
    config = root / "RUN_CONFIG.json"
    if config.is_file():
        require(object_from(config) == identity, "Run ID or environment does not match saved configuration")
    else:
        commit(config, json_bytes(identity))
    print(f"run={run_id} device={identity['device']} train={len(rows['train']['y'])} dev={len(rows['development']['y'])}",
          flush=True)
    records = [run_seed(root, seed, rows["train"], rows["development"], lock, torch, device)
               for seed in lock["seeds"]]
    summary = {
        "status": "finite_predictions_complete", "run_id": run_id, "config_sha256": digest(config),
        "time_utc": datetime.now(timezone.utc).isoformat(),
        "partitions": freeze["partitions"], "seeds": lock["seeds"], "device": identity["device"],
        "reserve_feature_rows_loaded": 0, "reserved_rows_scored": 0,
        "primary_metric": {"contrast": "mlp:20:range_median_minus_unchecked", "metric": "mae"},
        "actual_fits": sum(r["actual_fits"] for r in records),
        "logical_evaluation_cells": sum(r["logical_cells"] for r in records),
        "seed_receipts_sha256": {f"seed-{seed}.json": digest(root / f"seed-{seed}.json") for seed in lock["seeds"]},
        **aggregate(records, lock),
    }
    summary_path = root / "SUMMARY.json"
    if summary_path.is_file():
        previous = object_from(summary_path)
        require(previous == (summary | {"time_utc": previous["time_utc"]}),
                "Sealed summary differs from the existing run")
    else:
        commit(summary_path, json_bytes(summary))
    print(f"Run {run_id} completed {summary['actual_fits']} actual fits and {summary['logical_evaluation_cells']} cells",
          flush=True)
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    run(args.inputs, args.out)
