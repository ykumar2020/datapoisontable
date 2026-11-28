"""Run the five locked benign HAR regeneration trajectories on Colab CUDA."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy as np
from scipy.fft import dct, idct
from scipy.stats import t


ROOT = Path(__file__).resolve().parent
PROTOCOL = ROOT / "PROTOCOL_LOCK.json"
LOCK = json.loads(PROTOCOL.read_bytes())
CONFIG = LOCK["generator"]
KEYS = ("x_train", "y_train", "train_ids", "train_groups", "x_dev", "y_dev", "dev_ids", "dev_groups")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    partial = path.with_suffix(path.suffix + ".partial")
    partial.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    partial.replace(path)


def load_inputs(path, manifest):
    if sha(path) != LOCK["original_input_sha256"] or sha(manifest) != LOCK["original_manifest_sha256"]:
        raise ValueError("HAR payload or manifest differs from the locked cohort")
    with np.load(path, allow_pickle=False) as source:
        if set(source.files) != set(KEYS):
            raise ValueError("HAR model payload must only contain approved train and development arrays")
        data = {key: source[key] for key in KEYS}
    rates = json.loads(manifest.read_text(encoding="utf-8"))["partition_counts"]
    if rates != {"train": 5599, "dev": 1753, "reserve": 2947}:
        raise ValueError("Manifest split counts changed")
    for key, count in [("train", rates["train"]), ("dev", rates["dev"])]:
        block = data[f"x_{key}"]
        if (block.shape != (count, 128, 9) or not np.isfinite(block).all()
                or not np.array_equal(np.unique(data[f"y_{key}"]), np.arange(6))
                or len(np.unique(data[f"{key}_ids"])) != count):
            raise ValueError(f"Invalid {key} windows, labels or IDs")
    for name in ("groups", "ids"):
        if np.intersect1d(data[f"train_{name}"], data[f"dev_{name}"]).size:
            raise ValueError(f"Train/development {name} overlap")
    return data


def basis(windows):
    return dct(windows.astype(np.float64), axis=1, norm="ortho")


def latent(full):
    return full[:, :CONFIG["coefficients"], :].reshape(len(full), -1)


def decode(values):
    coefficients = np.zeros((len(values), CONFIG["bins"], CONFIG["channels"]))
    low = coefficients[:, :CONFIG["coefficients"], :]
    low[:] = values.reshape(low.shape)
    return idct(coefficients, axis=1, norm="ortho").astype(np.float32)


def sample(fit_to, normal):
    covariance = np.cov(fit_to, rowvar=False)
    shrinkage = CONFIG["covariance_shrinkage_to_diagonal"]
    shrunk = (1 - shrinkage) * covariance + shrinkage * np.diag(np.diag(covariance))
    shrunk.flat[::len(shrunk) + 1] += CONFIG["covariance_diagonal_ridge"]
    return normal @ np.linalg.cholesky(shrunk).T + fit_to.mean(axis=0)


def rng(seed, cycle, label, stream):
    return np.random.default_rng(np.random.SeedSequence([seed, cycle, label, stream]))


def trajectories(real, labels, seed):
    previous = {}
    for cycle in LOCK["cycles"]:
        current = {arm: np.empty_like(real) for arm in LOCK["arms"]}
        for label in np.unique(labels):
            index = np.flatnonzero(labels == label)
            original = real[index]
            normal = rng(seed, cycle, label, 91).standard_normal(original.shape)
            current["one_shot"][index] = sample(original, normal)
            if cycle == 1:
                current["recursive"][index] = current["one_shot"][index]
                current["real_anchor_20"][index] = current["one_shot"][index]
                continue
            current["recursive"][index] = sample(previous["recursive"][index], normal)
            anchored = previous["real_anchor_20"][index].copy()
            count = int(CONFIG["replacement_fraction"] * len(index))
            slots = rng(seed, cycle, label, 82).choice(len(index), count, replace=False)
            choices = rng(seed, cycle, label, 83).choice(len(index), count, replace=False)
            anchored[slots] = original[choices]
            current["real_anchor_20"][index] = sample(anchored, normal)
        yield cycle, current
        previous = current


def correlation(values):
    centered = values - values.mean(axis=0)
    normalized = centered / np.maximum(np.linalg.norm(centered, axis=0), 1e-12)
    return normalized.T @ normalized


def lag8(windows):
    start, end = windows[:, :-8].reshape(-1, 9), windows[:, 8:].reshape(-1, 9)
    start = start - start.mean(axis=0)
    end = end - end.mean(axis=0)
    denominator = np.linalg.norm(start, axis=0) * np.linalg.norm(end, axis=0)
    return np.sum(start * end, axis=0) / np.maximum(denominator, 1e-12)


def high_gyro_energy(full):
    gyro = full[:, :, 3:6]
    return float(np.square(gyro[:, CONFIG["coefficients"]:, :]).sum() / np.square(gyro).sum())


def references(real, original, labels):
    output = {}
    for label in np.unique(labels):
        rows = labels == label
        values = original[rows]
        std = np.maximum(values.std(axis=0), 1e-8)
        lo, hi = np.quantile(values, [0.05, 0.95], axis=0)
        output[label] = (values.mean(axis=0), std, correlation(values), lo, hi, lag8(real[rows].astype(np.float64)))
    return output


def diagnostics(windows, full, labels, reference):
    compact = latent(full)
    metrics = []
    off_diagonal = ~np.eye(compact.shape[1], dtype=bool)
    for label, (mean, std, corr, lo, hi, lag) in reference.items():
        selected = labels == label
        values = compact[selected]
        drift = (values.mean(axis=0) - mean) / std
        scale = np.maximum(values.std(axis=0), 1e-8) / std
        current_lag = lag8(windows[selected].astype(np.float64))
        metrics.append([
            np.sqrt(np.square(drift).mean()),
            np.abs(2 * np.log(scale)).mean(),
            np.sqrt(np.square((correlation(values) - corr)[off_diagonal]).mean()),
            np.abs(current_lag - lag).mean(),
            ((values < lo) | (values > hi)).mean(),
        ])
    keys = ("mean_rmse", "log_variance_mae", "corr_rmse", "lag8_mae", "outside_real_90_fraction")
    means = dict(zip(keys, np.mean(metrics, axis=0).tolist()))
    means["gyro_high_band_fraction"] = high_gyro_energy(full)
    return means


def utility(predicted, labels, groups):
    correct = predicted == labels
    conf = np.bincount(6 * labels + predicted, minlength=36).reshape(6, 6)
    f1 = 2 * conf.diagonal() / (conf.sum(axis=0) + conf.sum(axis=1))
    per_group = [correct[groups == group].mean() for group in np.unique(groups)]
    return {"accuracy": float(correct.mean()), "macro_f1": float(f1.mean()),
            "mean_participant_accuracy": float(np.mean(per_group))}


def estimate(observations, paired=False):
    values = np.asarray(observations, dtype=float)
    mean, sd = values.mean(), values.std(ddof=1)
    margin = t.ppf(0.975, len(values) - 1) * sd / np.sqrt(len(values))
    result = {"values": values.tolist(), "mean": float(mean), "sd": float(sd),
              "ci95": [float(mean - margin), float(mean + margin)]}
    if paired:
        signs = list(itertools.product((-1, 1), repeat=len(values)))
        null = np.abs(np.asarray(signs) @ values)
        result["exact_two_sided_p"] = float(np.mean(null + 1e-12 >= abs(values.sum())))
    return result


def summary(seeds):
    metrics = list(seeds[0][0]["utility"]) + list(seeds[0][0]["fidelity"])
    cells = {(item["arm"], item["cycle"]): [] for item in seeds[0]}
    for rows in seeds:
        for row in rows:
            cells[(row["arm"], row["cycle"])].append(row["utility"] | row["fidelity"])
    aggregates = {
        f"{arm}:{cycle}": {key: estimate([row[key] for row in records]) for key in metrics}
        for (arm, cycle), records in cells.items()
    }
    contrasts = {}
    for a, b in [("recursive", "one_shot"), ("real_anchor_20", "recursive")]:
        contrasts[f"{a}_minus_{b}_cycle5"] = {
            key: estimate([x[key] - y[key] for x, y in zip(cells[a, 5], cells[b, 5])], paired=True)
            for key in metrics
        }
    return {"aggregates": aggregates, "primary_contrasts": contrasts,
            "evaluation_cells": sum(map(len, seeds)),
            "distinct_fits": sum(len({row["prediction_key"] for row in records}) for records in seeds)}


def digest_array(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def completed(out, seed):
    seal = out / f"seed-{seed}" / "COMPLETE.json"
    if not seal.is_file():
        return None
    meta = json.loads(seal.read_bytes())
    if meta["seed"] != seed or any(sha(seal.parent / name) != digest for name, digest in meta["sha256"].items()):
        raise ValueError(f"Invalid existing seed {seed} receipt")
    return json.loads((seal.parent / "cells.json").read_bytes())


def run_seed(seed, data, compact, original_fidelity, reference, backend, torch, device):
    records, predictions = [], {}
    x, y = data["x_train"], data["y_train"]
    dev, dev_y, groups = data["x_dev"], data["y_dev"], data["dev_groups"]
    y_device = torch.as_tensor(y, device=device, dtype=torch.long)
    _, dev_tensor = backend.features("har", x, dev)
    dev_tensor = torch.as_tensor(dev_tensor, device=device)

    def record(arm, cycle, windows, fidelity, prediction_key):
        runtime = None
        if prediction_key not in predictions:
            train, _ = backend.features("har", windows, dev[:1])
            logits, runtime = backend.fit(torch, device, "har", LOCK["utility"]["architecture"],
                                         torch.as_tensor(train, device=device), y_device, dev_tensor, 6,
                                         seed, LOCK["utility"]["epochs"], LOCK["utility"]["batch_size"])
            predictions[prediction_key] = logits.argmax(axis=1).astype(np.uint8)
        scores = utility(predictions[prediction_key].astype(int), dev_y, groups)
        records.append({"arm": arm, "cycle": cycle, "sample_sha256": digest_array(windows),
                        "prediction_key": prediction_key, "seconds": runtime,
                        "fidelity": fidelity, "utility": scores})

    record("real", 0, x, original_fidelity, "real")
    for cycle, values in trajectories(compact, y, seed):
        first = None
        for arm in LOCK["arms"]:
            if cycle == 1 and first is not None:
                windows, result = first
            else:
                windows = decode(values[arm])
                result = diagnostics(windows, basis(windows), y, reference)
            if cycle == 1:
                first = windows, result
            key = "one_shot_1" if cycle == 1 else f"{arm}_{cycle}"
            record(arm, cycle, windows, result, key)
        print(f"seed={seed} cycle={cycle} dev_count={len(dev_y)}", flush=True)
    return records, predictions


def run(args):
    import sys

    if sha(args.backend) != LOCK["classifier_source_sha256"]:
        raise ValueError("Pinned utility backend does not match")
    sys.path.insert(0, str(args.backend.resolve().parent))
    import integrity_models as backend

    if Path(backend.__file__).resolve() != args.backend.resolve():
        raise ValueError("Wrong classifier backend imported")
    data = load_inputs(args.input, args.manifest)
    torch, device = backend.get_device("cuda")
    identity = {"protocol_sha256": sha(PROTOCOL), "runner_sha256": sha(Path(__file__)),
                "model_sha256": sha(args.backend), "input_sha256": sha(args.input),
                "device": torch.cuda.get_device_name(device), "torch": torch.__version__,
                "numpy": np.__version__, "python": platform.python_version()}
    args.out.mkdir(parents=True, exist_ok=True)
    config = args.out / "CONFIG.json"
    if config.exists() and json.loads(config.read_bytes()) != identity:
        raise ValueError("Run or compute environment changed. Use a separate versioned directory")
    write_json(config, identity)
    full = basis(data["x_train"])
    compact = latent(full)
    labels = data["y_train"]
    reference = references(data["x_train"], compact, labels)
    fidelity = diagnostics(data["x_train"], full, labels, reference)
    print(f"run={args.out} device={identity['device']} train={len(labels)} dev={len(data['y_dev'])}", flush=True)
    seeds = []
    for seed in LOCK["seeds"]:
        old_rows = completed(args.out, seed)
        if old_rows is not None:
            seeds.append(old_rows)
            continue
        destination = args.out / f"seed-{seed}"
        destination.mkdir(exist_ok=True)
        rows, predictions = run_seed(seed, data, compact, fidelity, reference, backend, torch, device)
        with TemporaryDirectory(dir=args.out) as directory:
            partial = Path(directory)
            write_json(partial / "cells.json", rows)
            np.savez_compressed(partial / "predictions.npz", dev_ids=data["dev_ids"], **predictions)
            hashes = {path.name: sha(path) for path in partial.iterdir()}
            for name in hashes:
                (partial / name).replace(destination / name)
            write_json(destination / "COMPLETE.json", {"seed": seed, "sha256": hashes})
        seeds.append(rows)
    write_json(args.out / "SUMMARY.json",
               summary(seeds) | {"split": LOCK["split"], "seeds": LOCK["seeds"],
                                 "reserved_rows_scored": 0, "runtime": identity,
                                 "train_class_counts": np.bincount(labels).tolist()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "manifest", "backend", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
