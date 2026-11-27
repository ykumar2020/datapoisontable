"""Stage 1 clean cross-modality development fits and independent metric recompute."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import random
import shutil
import sys
import tempfile
import time
import unicodedata
import urllib.request
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone

PROTOCOL = "stage_01_development_v1"
SPLIT_SEED = 150
SEEDS = (150, 151, 152, 153, 154)
SOURCES = {
    "adult": {
        "modality": "tabular",
        "url": "https://archive.ics.uci.edu/static/public/2/adult.zip",
        "record": "https://doi.org/10.24432/C5XW20",
        "citation": "Becker and Kohavi (1996), Adult, UCI Machine Learning Repository",
        "archive_sha256": "7537312dd56c2b98035880805ce99e68183a30ee468aa5329d6df0fbb3cc21bb",
        "member": "adult.data",
        "member_sha256": "5b00264637dbfec36bdeaab5676b0b309ff9eb788d63554ca0a249491c86603d",
        "count": 32561,
        "classes": ["<=50K", ">50K"],
        "baseline": "logistic_onehot",
        "neural": "mlp_onehot",
        "epochs": 6,
    },
    "sms_spam": {
        "modality": "text",
        "url": "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip",
        "record": "https://doi.org/10.24432/C5CC84",
        "citation": "Almeida and Hidalgo (2011), SMS Spam Collection, UCI Machine Learning Repository",
        "archive_sha256": "1587ea43e58e82b14ff1f5425c88e17f8496bfcdb67a583dbff9eefaf9963ce3",
        "member": "SMSSpamCollection",
        "member_sha256": "7d039a24a6083ed9ef0f806ebad56bbb976e3aeb8de05669173bfdc4996c239d",
        "count": 5574,
        "classes": ["ham", "spam"],
        "baseline": "logistic_char_tfidf",
        "neural": "mlp_char_tfidf",
        "epochs": 10,
    },
    "synthetic_control": {
        "modality": "time_series",
        "url": "https://archive.ics.uci.edu/static/public/139/synthetic+control+chart+time+series.zip",
        "record": "https://doi.org/10.24432/C59G75",
        "citation": "Alcock (1999), Synthetic Control Chart Time Series, UCI Machine Learning Repository",
        "archive_sha256": "d9745bca7af9b198e3b52850d3fcb13b36fddf217550f169d34a924f711795c5",
        "member": "synthetic_control.data",
        "member_sha256": "bb716cde4ab0fb4bd512dd90ccc61bf77fc795266b87b786ed273d6ea3fb5a45",
        "count": 600,
        "classes": ["normal", "cyclic", "increasing_trend", "decreasing_trend", "upward_shift", "downward_shift"],
        "baseline": "euclidean_1nn",
        "neural": "cnn1d",
        "epochs": 20,
    },
}
ADULT_NUMERIC = (0, 2, 4, 10, 11, 12)
SEPARATOR = "\t"


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def csv_bytes(rows):
    text = io.StringIO(newline="")
    writer = csv.DictWriter(text, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return text.getvalue().encode("utf-8")


def commit_bytes(destination, data):
    expected = sha(data)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if file_sha(destination) != expected:
            raise ValueError(f"Existing artifact differs: {destination}")
        return expected
    temporary = destination.with_name(destination.name + ".part")
    temporary.write_bytes(data)
    if file_sha(temporary) != expected:
        raise IOError(f"Staged checksum failed: {temporary}")
    temporary.replace(destination)
    if file_sha(destination) != expected:
        raise IOError(f"Committed checksum failed: {destination}")
    return expected


def publish_checkpoint(source, run_dir, epoch):
    destination = run_dir / "checkpoint.pt"
    partial = run_dir / "checkpoint.pt.part"
    expected = file_sha(source)
    shutil.copyfile(source, partial)
    if file_sha(partial) != expected:
        raise IOError(f"Checkpoint copy failed integrity check: {partial}")
    partial.replace(destination)
    if file_sha(destination) != expected:
        raise IOError(f"Published checkpoint failed integrity check: {destination}")
    return {"epoch": epoch, "sha256": expected}


def archive_member(stage, name):
    spec = SOURCES[name]
    archive_path = stage / "inputs" / name / f'{spec["archive_sha256"]}.zip'
    if archive_path.exists():
        archive_data = archive_path.read_bytes()
    else:
        with urllib.request.urlopen(spec["url"], timeout=60) as response:
            archive_data = response.read()
        if sha(archive_data) != spec["archive_sha256"]:
            raise ValueError(f"{name} download does not match the pinned release")
        commit_bytes(archive_path, archive_data)
    if sha(archive_data) != spec["archive_sha256"]:
        raise ValueError(f"{name} Drive archive hash mismatch: {archive_path}")
    with zipfile.ZipFile(io.BytesIO(archive_data)) as archive:
        member = archive.read(spec["member"])
    if sha(member) != spec["member_sha256"]:
        raise ValueError(f"{name} training member hash mismatch")
    return member


def records(name, payload):
    for source_line, raw in enumerate(payload.decode("utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        if name == "adult":
            *values, label = [field.strip() for field in raw.split(",")]
            if len(values) != 14:
                raise ValueError(f"Unexpected column count on Adult line {source_line}")
            group = tuple(values)
            quality = "documented_missing" if "?" in values else "complete_fields"
        elif name == "sms_spam":
            label, values = raw.split(SEPARATOR, 1)
            group = " ".join(unicodedata.normalize("NFKC", values).casefold().split())
            quality = "unstratified"
        else:
            values = tuple(float(value) for value in raw.split())
            if len(values) != 60:
                raise ValueError(f"Unexpected series length on Synthetic Control line {source_line}")
            label = SOURCES[name]["classes"][(source_line - 1) // 100]
            group = values
            quality = "simulated_source"
        if label not in SOURCES[name]["classes"]:
            raise ValueError(f"Unmapped label on {name} line {source_line}")
        yield f"{name}:{source_line}", values, label, group, quality


def make_split(name, payload):
    source_rows = list(records(name, payload))
    if len(source_rows) != SOURCES[name]["count"]:
        raise ValueError(f"{name} source record count drift: {len(source_rows)}")
    by_group = defaultdict(list)
    for row in source_rows:
        by_group[row[3]].append(row)
    excluded = {}
    retained = defaultdict(list)
    for group in by_group.values():
        if len({row[2] for row in group}) > 1:
            excluded.update((row[0], "excluded_conflicting_label") for row in group)
            continue
        kept, *duplicates = group
        retained[kept[2]].append(kept)
        excluded.update((row[0], "excluded_duplicate") for row in duplicates)

    assignments = {}
    rng = random.Random(SPLIT_SEED)
    for label in SOURCES[name]["classes"]:
        eligible = retained[label]
        rng.shuffle(eligible)
        dev_count = len(eligible) // 5
        reserve_count = 0 if name == "adult" else len(eligible) // 5
        if dev_count < 1 or len(eligible) <= dev_count + reserve_count:
            raise ValueError(f"Too few eligible {name} rows for class {label}")
        for index, row in enumerate(eligible):
            partition = "reserve" if index < reserve_count else "development" if index < reserve_count + dev_count else "train"
            assignments[row[0]] = partition
    if set(assignments) & set(excluded) or len(assignments) + len(excluded) != len(source_rows):
        raise ValueError(f"Split coverage or exclusion drift in {name}")
    manifest = []
    partitions = defaultdict(list)
    for row_id, values, label, _, quality in source_rows:
        partition = assignments.get(row_id) or excluded[row_id]
        if partition in {"train", "development"}:
            partitions[partition].append((row_id, values, label, quality))
        manifest.append({"row_id": row_id, "partition": partition,
                         "label": label if partition in {"train", "development"} else "",
                         "quality": quality if partition in {"train", "development"} else ""})
    return partitions, manifest


def register_dataset(stage, name):
    spec = SOURCES[name]
    dataset_dir = stage / "datasets" / name
    member = archive_member(stage, name)
    partitions, manifest = make_split(name, member)
    manifest_hash = commit_bytes(dataset_dir / "split_manifest.csv", csv_bytes(manifest))
    provenance = {
        "protocol": PROTOCOL, "dataset": name, "instance_unit": "whole series" if name == "synthetic_control" else "source row",
        "license": "CC BY 4.0", "source": spec, "split_seed": SPLIT_SEED,
        "total_counts": dict(Counter(row["partition"] for row in manifest)),
        "labeled_counts": {split: dict(Counter(row[2] for row in rows)) for split, rows in partitions.items()},
        "manifest_sha256": manifest_hash,
        "test_reservation": ("Official adult.test ZIP member not opened"
                             if name == "adult" else "Reserved IDs assigned during partition construction; no reserved features supplied to models"),
        "duplicate_rule": ("Group by exact parsed features excluding label; earliest same-label duplicate retained, "
                           "entire conflicting groups excluded. SMS group key uses NFKC, casefold and whitespace normalization."),
    }
    commit_bytes(dataset_dir / "provenance.json", json_bytes(provenance))
    return partitions, provenance


def preprocess(name, partitions):
    import numpy as np
    from sklearn.compose import ColumnTransformer
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    train = [row[1] for row in partitions["train"]]
    dev = [row[1] for row in partitions["development"]]
    if name == "adult":
        categorical = [i for i in range(14) if i not in ADULT_NUMERIC]
        fitted = ColumnTransformer([
            ("numeric", StandardScaler(), list(ADULT_NUMERIC)),
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32), categorical),
        ])
        train_x = fitted.fit_transform(np.asarray(train, dtype=object))
        dev_x = fitted.transform(np.asarray(dev, dtype=object))
    elif name == "sms_spam":
        fitted = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=2, max_features=2048, dtype=np.float32)
        train_x = fitted.fit_transform(train).toarray()
        dev_x = fitted.transform(dev).toarray()
    else:
        # One training-wide scalar transform for whole-series comparisons.
        all_training_points = np.asarray(train, dtype=np.float32)
        center = all_training_points.mean(dtype=np.float64)
        scale = all_training_points.std(dtype=np.float64)
        if scale == 0:
            raise ValueError("Synthetic Control training series have zero pooled variance")
        train_x = (all_training_points - center) / scale
        dev_x = (np.asarray(dev, dtype=np.float32) - center) / scale
    classes = SOURCES[name]["classes"]
    train_y = [classes.index(row[2]) for row in partitions["train"]]
    return (np.ascontiguousarray(train_x, dtype=np.float32), np.asarray(train_y, dtype=np.int64),
            np.ascontiguousarray(dev_x, dtype=np.float32))


def metric_parts(labels, predictions, classes):
    matrix = [[0 for _ in classes] for _ in classes]
    lookup = {label: i for i, label in enumerate(classes)}
    for actual, predicted in zip(labels, predictions, strict=True):
        matrix[lookup[actual]][lookup[predicted]] += 1
    support = [sum(row) for row in matrix]
    hits = sum(matrix[i][i] for i in range(len(classes)))
    f1 = []
    for i, seen in enumerate(support):
        denom = seen + sum(row[i] for row in matrix)
        f1.append(2 * matrix[i][i] / denom if denom else 0.0)
    return {"correct": hits, "total": len(labels), "accuracy": hits / len(labels), "macro_f1": sum(f1) / len(classes),
            "class_support": dict(zip(classes, support)), "confusion_actual_by_predicted": matrix}


def event(run_dir, kind, **fields):
    entry = {"utc": utc(), "event": kind, **fields}
    with (run_dir / "events.jsonl").open("a", encoding="utf-8", newline="\n") as out:
        out.write(json.dumps(entry, sort_keys=True) + "\n")


def classical(name, train_x, train_y, dev_x):
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    estimator = (KNeighborsClassifier(n_neighbors=1, metric="euclidean", n_jobs=1)
                 if name == "synthetic_control" else LogisticRegression(max_iter=500, solver="lbfgs"))
    estimator.fit(train_x, train_y)
    return estimator.predict(dev_x).tolist()


def neural(name, cfg, train_x, train_y, dev_x, run_dir, scratch, device, pause_after_epoch):
    import torch
    from torch import nn

    class SeriesCNN(nn.Module):
        def __init__(self, classes):
            super().__init__()
            self.layers = nn.Sequential(nn.Conv1d(1, 16, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
                                        nn.Conv1d(16, 32, 5, padding=2), nn.ReLU(), nn.Flatten(),
                                        nn.Linear(32 * 30, classes))

        def forward(self, x):
            return self.layers(x.unsqueeze(1))

    seed = cfg["seed"]
    random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats(device)
    classes = len(SOURCES[name]["classes"])
    model = (SeriesCNN(classes) if name == "synthetic_control" else
             nn.Sequential(nn.Linear(train_x.shape[1], 64), nn.ReLU(), nn.Dropout(.2), nn.Linear(64, classes)))
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(1, cfg["epochs"] // 2), gamma=.5)
    train_x = torch.as_tensor(train_x, device=device)
    train_y = torch.as_tensor(train_y, device=device)
    dev_x = torch.as_tensor(dev_x, device=device)
    generator = torch.Generator().manual_seed(seed)
    states = []
    latest = None
    checkpoint = run_dir / "checkpoint.pt"
    if checkpoint.exists():
        # Checkpoints are produced by this versioned runner. Tensor-only load stays enabled.
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["config"] != cfg or state["epoch"] != len(state["learning_curve"]):
            raise ValueError(f"Incompatible checkpoint in {run_dir}")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        random.setstate(state["python_rng"])
        torch.random.set_rng_state(state["torch_rng"])
        generator.set_state(state["shuffle_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        states = state["learning_curve"]
        latest = {"epoch": len(states), "sha256": file_sha(checkpoint)}
        event(run_dir, "resume_verified", **latest)
    run_start = time.perf_counter()
    for epoch in range(len(states) + 1, cfg["epochs"] + 1):
        epoch_start = time.perf_counter()
        model.train()
        total_loss = 0.0
        for indices in torch.randperm(len(train_y), generator=generator).split(128):
            indices = indices.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(train_x[indices]), train_y[indices])
            if not torch.isfinite(loss).item():
                raise FloatingPointError(f"Non-finite training loss at epoch {epoch}")
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(indices)
        scheduler.step()
        states.append({"epoch": epoch, "mean_training_loss": total_loss / len(train_y),
                       "fit_seconds": time.perf_counter() - epoch_start})
        tmp_checkpoint = scratch / f'{run_dir.name}.pt'
        torch.save({"config": cfg, "epoch": epoch, "learning_curve": states, "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "python_rng": random.getstate(), "torch_rng": torch.random.get_rng_state(),
                    "shuffle_rng": generator.get_state(), "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else []},
                   tmp_checkpoint)
        latest = publish_checkpoint(tmp_checkpoint, run_dir, epoch)
        tmp_checkpoint.unlink()
        event(run_dir, "epoch_checkpoint_verified", **latest, fit_seconds=states[-1]["fit_seconds"])
        print(f"{run_dir.name}: epoch {epoch}/{cfg['epochs']} committed", flush=True)
        if pause_after_epoch == epoch and epoch < cfg["epochs"]:
            event(run_dir, "paused_at_verified_checkpoint", **latest)
            return None, states, latest, None
    model.eval()
    with torch.no_grad():
        predictions = model(dev_x).argmax(1).cpu().tolist()
    resource = {"fit_seconds_total": sum(item["fit_seconds"] for item in states),
                "current_invocation_fit_and_io_seconds": time.perf_counter() - run_start,
                "current_invocation_peak_cuda_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None}
    return predictions, states, latest, resource


def run_key(config):
    return f'{config["dataset"]}-{config["model"]}-{sha(json_bytes(config))[:20]}'


def read_completed(run_dir):
    result_path = run_dir / "result.json"
    if not result_path.exists():
        return None
    result = json.loads(result_path.read_text(encoding="utf-8"))
    observed = file_sha(run_dir / "predictions.csv")
    if observed != result["predictions_sha256"]:
        raise ValueError(f"Prediction artifact integrity failure in {run_dir}")
    checkpoint = result["checkpoint"]
    if checkpoint is not None and file_sha(run_dir / "checkpoint.pt") != checkpoint["sha256"]:
        raise ValueError(f"Checkpoint artifact integrity failure in {run_dir}")
    return result


def train_case(stage, scratch, name, config, partitions, arrays, device, pause_after_epoch):
    identity = run_key(config)
    runs_dir = stage / "runs"
    for existing in runs_dir.glob(f'{name}-{config["model"]}-*/config.json'):
        previous = json.loads(existing.read_text(encoding="utf-8"))
        if previous["seed"] == config["seed"] and existing.parent.name != identity:
            raise ValueError(f"Incompatible environment or inputs for the existing case: {existing.parent}")
    run_dir = runs_dir / identity
    run_dir.mkdir(parents=True, exist_ok=True)
    if read_completed(run_dir) is not None:
        return "already_complete"
    lock = run_dir / "active.lock"
    with lock.open("x", encoding="utf-8") as active:
        active.write(json.dumps({"pid": os.getpid(), "utc": utc(), "host": platform.node()}))
    started = utc()
    case_start = time.perf_counter()
    try:
        commit_bytes(run_dir / "config.json", json_bytes(config))
        event(run_dir, "started", config_sha256=sha(json_bytes(config)))
        if config["seed"] is None:
            fit_start = time.perf_counter()
            predictions = classical(name, *arrays)
            curve, checkpoint = [], None
            resource = {"fit_and_prediction_seconds": time.perf_counter() - fit_start}
        else:
            predictions, curve, checkpoint, resource = neural(name, config, *arrays, run_dir, scratch, device, pause_after_epoch)
        if predictions is None:
            return "paused"
        classes = SOURCES[name]["classes"]
        prediction_rows = [{"row_id": row_id, "actual": label, "prediction": classes[prediction], "quality": quality}
                           for (row_id, _, label, quality), prediction in zip(partitions["development"], predictions, strict=True)]
        predictions_sha = commit_bytes(run_dir / "predictions.csv", csv_bytes(prediction_rows))
        result = {"config": config, "run_id": identity, "status": "completed", "start_utc": started,
                  "end_utc": utc(), "last_invocation_seconds": time.perf_counter() - case_start,
                  "resource": resource, "metrics": metric_parts([row["actual"] for row in prediction_rows],
                                                                [row["prediction"] for row in prediction_rows], classes),
                  "learning_curve": curve, "checkpoint": checkpoint, "predictions_sha256": predictions_sha}
        commit_bytes(run_dir / "result.json", json_bytes(result))
        event(run_dir, "completed", result_sha256=file_sha(run_dir / "result.json"))
        print(f'{identity}: {result["metrics"]["correct"]}/{result["metrics"]["total"]}', flush=True)
        return "completed"
    except Exception as exc:
        event(run_dir, "failed", error_type=type(exc).__name__, message=str(exc))
        raise
    finally:
        lock.unlink()


def verify(stage):
    import math
    import statistics

    runs = []
    by_configuration = defaultdict(list)
    for run_dir in sorted((stage / "runs").glob("*")):
        result = read_completed(run_dir)
        if result is None:
            continue
        cfg = result["config"]
        name = cfg["dataset"]
        manifest_path = stage / "datasets" / name / "split_manifest.csv"
        if result["run_id"] != run_key(cfg) or run_dir.name != result["run_id"]:
            raise ValueError(f"Run identity mismatch in {run_dir}")
        if file_sha(manifest_path) != cfg["split_sha256"]:
            raise ValueError(f"Frozen split checksum mismatch in {run_dir}")
        classes = SOURCES[name]["classes"]
        with (run_dir / "predictions.csv").open(encoding="utf-8", newline="") as infile:
            sample = list(csv.DictReader(infile))
        with manifest_path.open(encoding="utf-8", newline="") as infile:
            expected_rows = [(row["row_id"], row["label"], row["quality"]) for row in csv.DictReader(infile)
                             if row["partition"] == "development"]
        if [(row["row_id"], row["actual"], row["quality"]) for row in sample] != expected_rows:
            raise ValueError(f"Development sample membership mismatch in {run_dir}")
        pairs = Counter((row["actual"], row["prediction"]) for row in sample)
        recomputed_n = len(sample)
        recomputed_hits = sum(pairs[label, label] for label in classes)
        scores = []
        for label in classes:
            tp = pairs[label, label]
            fp = sum(pairs[other, label] for other in classes if other != label)
            fn = sum(pairs[label, other] for other in classes if other != label)
            scores.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
        metrics = result["metrics"]
        expected_matrix = [[pairs[actual, predicted] for predicted in classes] for actual in classes]
        expected_support = dict(Counter(row["actual"] for row in sample))
        if (metrics["correct"] != recomputed_hits or metrics["total"] != recomputed_n
                or not math.isclose(metrics["accuracy"], recomputed_hits / recomputed_n)
                or not math.isclose(metrics["macro_f1"], statistics.mean(scores))
                or metrics["confusion_actual_by_predicted"] != expected_matrix or metrics["class_support"] != expected_support):
            raise ValueError(f"Independent metric recheck failed in {run_dir}")
        strata = {quality: {
            "correct": sum(row["actual"] == row["prediction"] for row in sample if row["quality"] == quality),
            "total": sum(row["quality"] == quality for row in sample),
        } for quality in sorted({row["quality"] for row in sample})}
        run = {"id": result["run_id"], "dataset": name, "model": cfg["model"], "seed": cfg["seed"],
               "correct": recomputed_hits, "total": recomputed_n, "accuracy": metrics["accuracy"],
               "macro_f1": metrics["macro_f1"], "quality_strata": strata, "resource": result["resource"]}
        runs.append(run)
        by_configuration[name, cfg["model"], cfg["configuration_family"]].append(run)
    summaries = []
    for (name, model, family), fits in sorted(by_configuration.items()):
        accuracy = [fit["accuracy"] for fit in fits]
        f1 = [fit["macro_f1"] for fit in fits]
        summaries.append({"dataset": name, "model": model, "configuration_family": family, "n": len(fits),
                          "accuracy_mean": statistics.mean(accuracy), "accuracy_sample_std": statistics.stdev(accuracy) if len(fits) > 1 else None,
                          "macro_f1_mean": statistics.mean(f1), "macro_f1_sample_std": statistics.stdev(f1) if len(fits) > 1 else None})
    result = {"verified_runs": runs, "seed_summaries": summaries}
    blob = json_bytes(result)
    destination = stage / "verification" / f"{sha(blob)[:20]}.json"
    commit_bytes(destination, blob)
    print(f"Verified fits: {len(runs)}; {destination}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-root", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, default=Path("/content/aieng-stage-01-scratch"))
    parser.add_argument("--dataset", choices=tuple(SOURCES), nargs="+", default=list(SOURCES))
    parser.add_argument("--mode", choices=("audit", "train", "verify"), default="audit")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--max-new-runs", type=int)
    parser.add_argument("--pause-after-epoch", type=int, help="Stop after the first matching checkpoint to exercise restore")
    args = parser.parse_args()
    if args.max_new_runs is not None and args.max_new_runs < 1:
        parser.error("--max-new-runs must be positive")
    if args.pause_after_epoch is not None and args.pause_after_epoch < 1:
        parser.error("--pause-after-epoch must be positive")
    if args.mode == "verify":
        verify(args.stage_root)
        return
    if args.mode == "audit":
        for name in args.dataset:
            _, provenance = register_dataset(args.stage_root, name)
            print(name, provenance["total_counts"], provenance["manifest_sha256"], flush=True)
        return
    import numpy as np
    import sklearn
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    from threadpoolctl import threadpool_limits

    try:
        import google.colab  # noqa: F401
    except ImportError:
        parser.error("Training must run inside the authorized Colab runtime")
    if not Path("/content").is_dir():
        parser.error("Colab runtime scratch directory was not found")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("Requested CUDA device is unavailable")
    device = torch.device(args.device)
    accelerator = None
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        if "A100" not in props.name:
            parser.error(f"Expected an A100 under the existing plan; Colab allocated {props.name}")
        accelerator = {"name": props.name, "total_memory": props.total_memory, "cuda_version": str(torch.version.cuda)}
    completed = 0
    args.scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="run-", dir=args.scratch) as tmp, threadpool_limits(limits=2):
        for name in args.dataset:
            partitions, provenance = register_dataset(args.stage_root, name)
            arrays = preprocess(name, partitions)
            features = {"train_sha256": sha(arrays[0].tobytes()), "development_sha256": sha(arrays[2].tobytes()),
                        "feature_count": arrays[0].shape[1]}
            spec = SOURCES[name]
            for model, seed in [(spec["baseline"], None), *((spec["neural"], seed) for seed in SEEDS)]:
                family = {"protocol": PROTOCOL, "dataset": name, "model": model, "epochs": spec["epochs"] if seed is not None else 0,
                          "device": args.device, "accelerator": accelerator, "threads": 2,
                          "split_sha256": provenance["manifest_sha256"], "archive_sha256": spec["archive_sha256"],
                          "features": features, "python": platform.python_version(), "numpy": str(np.__version__),
                          "sklearn": str(sklearn.__version__), "torch": str(torch.__version__),
                          "code_sha256": file_sha(Path(__file__))}
                config = {**family, "configuration_family": sha(json_bytes(family)), "seed": seed}
                outcome = train_case(args.stage_root, Path(tmp), name, config, partitions, arrays, device, args.pause_after_epoch)
                if outcome == "paused":
                    verify(args.stage_root)
                    return
                completed += outcome == "completed"
                if args.max_new_runs is not None and completed >= args.max_new_runs:
                    verify(args.stage_root)
                    return
    verify(args.stage_root)


if __name__ == "__main__":
    main()
