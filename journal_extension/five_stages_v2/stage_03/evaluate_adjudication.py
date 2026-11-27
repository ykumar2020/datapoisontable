"""Recompute defensive review metrics from independently adjudicated records."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from math import isfinite
from pathlib import Path
from statistics import mean, stdev


def read_csv(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, mode="rt", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def load_reviews(rows):
    reviews = {}
    for row in rows:
        sample = int(row["sample_id"])
        required = ("reviewer_id", "source_locator", "sampling_stratum", "recorded_label", "decision")
        if sample in reviews or any(not row[key].strip() for key in required):
            raise ValueError(f"Duplicate or incomplete review for sample {sample}")
        if row["decision"] not in {"confirmed_issue", "confirmed_clean", "unresolved"}:
            raise ValueError(f"Invalid decision for sample {sample}")
        if row["source_label"] and row["decision"] != "confirmed_issue":
            raise ValueError(f"Source correction lacks a confirmed issue for sample {sample}")
        raw_minutes = row["active_minutes"].strip()
        minutes = float(raw_minutes) if raw_minutes else None
        if minutes is not None and (not isfinite(minutes) or minutes < 0):
            raise ValueError(f"Invalid review duration for sample {sample}")
        reviews[sample] = {**row, "active_minutes": minutes}
    return reviews


def fraction(num, den):
    return num / den if den else None


def detection(rows, reviews):
    rules = defaultdict(dict)
    for row in rows:
        sample = int(row["sample_id"])
        prior = rules[row["rule"]]
        if sample in prior or row["flagged"] not in {"True", "False"}:
            raise ValueError(f"Invalid screening record for {row['rule']}, sample {sample}")
        prior[sample] = row
    if not rules or len({frozenset(cases) for cases in rules.values()}) != 1:
        raise ValueError("Screening arms must contain the same sample IDs")
    if reviews.keys() - next(iter(rules.values())).keys():
        raise ValueError("Adjudication includes sample IDs outside the screening cohort")

    output = {}
    for name, cases in sorted(rules.items()):
        counts = Counter()
        by_stratum = defaultdict(Counter)
        timed, elapsed = 0, 0.0
        for sample, review in reviews.items():
            case = cases[sample]
            if case["recorded_label"] != review["recorded_label"]:
                raise ValueError(f"Recorded label drift for sample {sample}")
            if review["active_minutes"] is not None:
                timed += 1
                elapsed += review["active_minutes"]
            if review["decision"] == "unresolved":
                counts["unresolved"] += 1
                by_stratum[review["sampling_stratum"]]["unresolved"] += 1
                continue
            issue = review["decision"] == "confirmed_issue"
            flagged = case["flagged"] == "True"
            cell = {(True, True): "tp", (True, False): "fn",
                    (False, True): "fp", (False, False): "tn"}[issue, flagged]
            counts[cell] += 1
            by_stratum[review["sampling_stratum"]][cell] += 1
        tp, fp, tn, fn = (counts[key] for key in ("tp", "fp", "tn", "fn"))
        denominator = tp + fp + tn + fn
        output[name] = {
            "screened": len(cases), "flagged": sum(r["flagged"] == "True" for r in cases.values()),
            "queued": sum(bool(r["queued_rank"]) for r in cases.values()),
            "adjudicated": denominator, "unresolved": counts["unresolved"],
            "tp": tp, "fp": fp, "tn": tn, "fn": fn, "precision": fraction(tp, tp + fp),
            "recall": fraction(tp, tp + fn), "false_alerts_per_1000_reviewed": fraction(1000 * fp, denominator),
            "reviewed_confusion_by_stratum": dict(by_stratum),
            "timed_records": timed, "total_active_review_minutes": elapsed if timed else None,
        }
    amendments = [
        {key: row[key] for key in ("sample_id", "recorded_label", "source_label", "source_locator", "reviewer_id")}
        for row in reviews.values() if row["source_label"] and row["source_label"] != row["recorded_label"]
    ]
    return output, amendments


def prediction_metrics(rows):
    labels = sorted({label for label, _ in rows.values()})
    confusion = Counter(rows.values())
    recalls, f1 = {}, []
    for label in labels:
        tp = confusion[label, label]
        support = sum(n for (actual, _), n in confusion.items() if actual == label)
        predicted = sum(n for (_, prediction), n in confusion.items() if prediction == label)
        recalls[label] = tp / support
        f1.append(2 * tp / (support + predicted))
    correct = sum(confusion[label, label] for label in labels)
    return {"correct": correct, "eligible": len(rows), "accuracy": correct / len(rows),
            "macro_f1": mean(f1), "worst_class_recall": min(recalls.values()), "class_recall": recalls}


def paired_utility(rows):
    predictions = defaultdict(dict)
    for row in rows:
        key = (row["architecture"].strip(), int(row["seed"]), row["arm"].strip())
        if not key[0] or key[2] not in {"original", "reviewed"} or not (row["label"] and row["prediction"]):
            raise ValueError("Utility rows require architecture, seed, arm, label, and prediction")
        sample = int(row["sample_id"])
        if sample in predictions[key]:
            raise ValueError(f"Duplicate prediction for {key}, sample {sample}")
        predictions[key][sample] = (row["label"], row["prediction"])
    if not predictions:
        return {"pairs": [], "by_architecture": {}}
    fixed = None
    pairs = []
    for architecture, seed in sorted({(model, seed) for model, seed, _ in predictions}):
        left = predictions[architecture, seed, "original"]
        right = predictions[architecture, seed, "reviewed"]
        labels = {sample: label for sample, (label, _) in left.items()}
        if not labels or labels != {sample: label for sample, (label, _) in right.items()}:
            raise ValueError(f"Paired sample IDs or labels disagree for {architecture}, seed {seed}")
        fixed = labels if fixed is None else fixed
        classes = set(labels.values())
        if labels != fixed or any(pred not in classes for rows in (left, right) for _, pred in rows.values()):
            raise ValueError("Utility export has cohort drift or unknown predicted classes")
        original, reviewed = prediction_metrics(left), prediction_metrics(right)
        pairs.append({"architecture": architecture, "seed": seed, "original": original, "reviewed": reviewed,
                      "reviewed_minus_original": {key: reviewed[key] - original[key]
                                                  for key in ("accuracy", "macro_f1", "worst_class_recall")}})
    by_architecture = {}
    for architecture in sorted({pair["architecture"] for pair in pairs}):
        group = [pair["reviewed_minus_original"] for pair in pairs if pair["architecture"] == architecture]
        by_architecture[architecture] = {"seed_pairs": len(group), "deltas": {
            key: {"mean": mean(values), "sample_sd": stdev(values) if len(values) > 1 else None}
            for key, values in ((key, [entry[key] for entry in group]) for key in group[0])}}
    return {"pairs": pairs, "by_architecture": by_architecture}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screening", type=Path, required=True)
    parser.add_argument("--reviews", type=Path, required=True)
    parser.add_argument("--paired-predictions", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    reviews = load_reviews(read_csv(args.reviews))
    rules, proposed = detection(read_csv(args.screening), reviews)
    paired = paired_utility(read_csv(args.paired_predictions)) if args.paired_predictions else None
    sources = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in
               (("screening", args.screening), ("reviews", args.reviews), ("paired", args.paired_predictions)) if path}
    output = {"input_sha256": sources, "rules": rules, "source_supported_correction_proposals": proposed,
              "paired_utility": paired, "interpretation": "Descriptive on the reviewed cohort. Preserve sampling design and shared evaluation labels."}
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(output, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
