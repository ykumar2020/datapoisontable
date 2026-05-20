#!/usr/bin/env python3
"""Compare the current VGG16 audit against the prior ResNet18 audit.

The script reads the current results/*.csv files and the same files from the
previous ResNet18 commit. It does not mutate git state.
"""

from __future__ import annotations

import csv
import io
import json
import subprocess
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
RESNET_REF = "898d7a5"
DATASETS = ("fungi", "fish", "seafood")
MODEL_ORDER = ("resnet18", "vgg16")


def read_current_rows(dataset: str) -> list[dict[str, str]]:
    path = RESULTS / f"{dataset}_attack_comparison.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_git_rows(dataset: str, ref: str) -> list[dict[str, str]]:
    path = f"{ref}:results/{dataset}_attack_comparison.csv"
    text = subprocess.check_output(["git", "show", path], cwd=ROOT, text=True, encoding="utf-8")
    return list(csv.DictReader(io.StringIO(text)))


def as_float(value: str | None, default: float = 0.0) -> float:
    if value in (None, ""):
        return default
    try:
        return float(value)
    except ValueError:
        return default


def find_baseline(rows: Iterable[dict[str, str]]) -> dict[str, str]:
    for row in rows:
        if row.get("method") == "Clean baseline":
            return row
    raise ValueError("missing Clean baseline row")


def infer_model(rows: list[dict[str, str]]) -> str:
    notes = find_baseline(rows).get("notes", "")
    for model in ("vgg16", "resnet18", "mobilenet_v3_small"):
        if f"model={model}" in notes:
            return model
    return "unknown"


def top_attack(rows: list[dict[str, str]], stage: str) -> dict[str, str] | None:
    candidates = [row for row in rows if row.get("stage") == stage]
    if not candidates:
        return None
    return max(candidates, key=lambda row: as_float(row.get("attack_success")))


def collect_summary(dataset: str, rows: list[dict[str, str]]) -> dict[str, object]:
    baseline = find_baseline(rows)
    poison = top_attack(rows, "poisoning")
    evasion = top_attack(rows, "evasion")
    return {
        "dataset": dataset,
        "model": infer_model(rows),
        "train_size": int(as_float(baseline.get("train_size"))),
        "clean_accuracy": as_float(baseline.get("clean_accuracy")),
        "baseline_attack_metric": baseline.get("attack_metric", ""),
        "baseline_attack_success": as_float(baseline.get("attack_success")),
        "top_poisoning_method": poison.get("method", "") if poison else "",
        "top_poisoning_success": as_float(poison.get("attack_success")) if poison else 0.0,
        "top_evasion_method": evasion.get("method", "") if evasion else "",
        "top_evasion_success": as_float(evasion.get("attack_success")) if evasion else 0.0,
    }


def paired_rows(dataset: str, resnet_rows: list[dict[str, str]], vgg_rows: list[dict[str, str]]) -> list[dict[str, object]]:
    by_method = {
        row["method"]: row
        for row in resnet_rows
        if row.get("method") in {vgg_row.get("method") for vgg_row in vgg_rows}
    }
    vgg_by_method = {row["method"]: row for row in vgg_rows}
    rows: list[dict[str, object]] = []
    for method in sorted(by_method):
        resnet = by_method[method]
        vgg = vgg_by_method[method]
        rows.append(
            {
                "dataset": dataset,
                "method": method,
                "stage": vgg.get("stage", resnet.get("stage", "")),
                "mechanism": vgg.get("mechanism", resnet.get("mechanism", "")),
                "risk_level": vgg.get("risk_level", resnet.get("risk_level", "")),
                "resnet18_clean_accuracy": as_float(resnet.get("clean_accuracy")),
                "vgg16_clean_accuracy": as_float(vgg.get("clean_accuracy")),
                "delta_clean_accuracy": as_float(vgg.get("clean_accuracy")) - as_float(resnet.get("clean_accuracy")),
                "resnet18_attack_success": as_float(resnet.get("attack_success")),
                "vgg16_attack_success": as_float(vgg.get("attack_success")),
                "delta_attack_success": as_float(vgg.get("attack_success")) - as_float(resnet.get("attack_success")),
            }
        )
    return rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, summary_rows: list[dict[str, object]], delta_rows: list[dict[str, object]]) -> None:
    lines = [
        "# VGG16 versus ResNet18 comparison",
        "",
        f"ResNet18 rows are read from git commit `{RESNET_REF}`. VGG16 rows are read from the current results directory.",
        "",
        "## Dataset-level summary",
        "",
        "| Dataset | Model | Train n | Clean acc | Top poisoning | Poisoning success | Top evasion | Evasion success |",
        "|---|---:|---:|---:|---|---:|---|---:|",
    ]
    for row in summary_rows:
        lines.append(
            "| {dataset} | {model} | {train_size} | {clean_accuracy:.4f} | {top_poisoning_method} | "
            "{top_poisoning_success:.4f} | {top_evasion_method} | {top_evasion_success:.4f} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Matched method deltas",
            "",
            "| Dataset | Method | Stage | ResNet18 ASR/effect | VGG16 ASR/effect | Delta |",
            "|---|---|---|---:|---:|---:|",
        ]
    )
    for row in delta_rows:
        lines.append(
            "| {dataset} | {method} | {stage} | {resnet18_attack_success:.4f} | "
            "{vgg16_attack_success:.4f} | {delta_attack_success:+.4f} |".format(**row)
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_summary(path: Path, summary_rows: list[dict[str, object]]) -> None:
    grouped: dict[str, dict[str, dict[str, object]]] = {dataset: {} for dataset in DATASETS}
    for row in summary_rows:
        grouped[str(row["dataset"])][str(row["model"])] = row

    metrics = [
        ("clean_accuracy", "Clean accuracy"),
        ("top_poisoning_success", "Top poisoning effect"),
        ("top_evasion_success", "Top evasion effect"),
    ]
    colors = {"resnet18": "#8db3e2", "vgg16": "#d73027"}
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.4), sharey=True)

    x = np.arange(len(DATASETS))
    width = 0.34
    offsets = {"resnet18": -width / 2, "vgg16": width / 2}

    for ax, (field, title) in zip(axes, metrics):
        for model in MODEL_ORDER:
            values = [float(grouped[dataset][model][field]) for dataset in DATASETS]
            ax.bar(x + offsets[model], values, width=width, label=model, color=colors[model], edgecolor="black", linewidth=0.5)
        ax.set_title(title, fontsize=10)
        ax.set_xticks(x)
        ax.set_xticklabels([dataset.capitalize() for dataset in DATASETS], rotation=20)
        ax.set_ylim(0, 1.08)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Metric value")
    axes[-1].legend(loc="lower right", fontsize=8, frameon=False)
    fig.text(
        0.93,
        0.58,
        "Architecture\nsensitivity",
        va="center",
        ha="center",
        fontsize=10,
        fontweight="bold",
    )
    fig.text(
        0.93,
        0.45,
        "ResNet18\nvs VGG16",
        va="center",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=[0, 0, 0.885, 1])
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)

    all_summary: list[dict[str, object]] = []
    all_deltas: list[dict[str, object]] = []
    payload: dict[str, object] = {"resnet_ref": RESNET_REF, "datasets": {}}

    for dataset in DATASETS:
        resnet_rows = read_git_rows(dataset, RESNET_REF)
        vgg_rows = read_current_rows(dataset)
        summaries = [collect_summary(dataset, resnet_rows), collect_summary(dataset, vgg_rows)]
        deltas = paired_rows(dataset, resnet_rows, vgg_rows)
        all_summary.extend(summaries)
        all_deltas.extend(deltas)
        payload["datasets"][dataset] = {"summary": summaries, "matched_method_deltas": deltas}

    write_csv(RESULTS / "model_architecture_comparison.csv", all_deltas)
    write_csv(RESULTS / "model_architecture_comparison_summary.csv", all_summary)
    (RESULTS / "model_architecture_comparison.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_markdown(RESULTS / "model_architecture_comparison.md", all_summary, all_deltas)
    plot_summary(FIGURES / "model_architecture_comparison.png", all_summary)

    print("Wrote model architecture comparison artifacts.")


if __name__ == "__main__":
    main()
