#!/usr/bin/env python3
"""Generate supplementary figures from catalog and results CSVs.

Produces five figures that are not created by generate_reporting_artifacts.py:

  figures/catalog_bubble_chart.png         -- stealth vs impact bubble chart
  figures/catalog_family_heatmap.png       -- family × dimension mean-score heatmap
  figures/catalog_risk_tier_by_family.png  -- stacked bar of risk tiers per family
  figures/cross_dataset_asr_heatmap.png    -- attack × dataset ASR heatmap
  figures/architecture_sensitivity.png     -- ResNet18 vs VGG16 delta-ASR bar chart
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "catalog" / "data_poisoning_techniques.csv"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
FIGURES.mkdir(exist_ok=True)

# Risk tier colours match the LaTeX paper
TIER_COLORS = {
    "R1 Extreme": "#1a1a1a",
    "R2 High":    "#D60000",
    "R3 Moderate":"#F47C2C",
    "R4 Low":     "#6aaa3a",
}

FAMILY_LABELS = {
    "A": "Availability /\nOptimization",
    "B": "Backdoor",
    "F": "Federated /\nDistributed",
    "G": "Gradient /\nGenerative",
    "M": "Minimal /\nLabel",
    "O": "Optimized\nClean-label",
    "P": "Preference /\nRLHF",
    "R": "RAG /\nRetrieval",
    "S": "Supply-chain /\nWeb-scale",
    "T": "Targeted\nClean-label",
    "U": "Universal\nPerturbation",
}

DPI = 150


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def read_catalog() -> list[dict]:
    with open(CATALOG, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_results(dataset: str) -> list[dict]:
    p = RESULTS / f"{dataset}_attack_comparison.csv"
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_arch() -> list[dict]:
    p = RESULTS / "model_architecture_comparison.csv"
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------------------
# Figure 1: Bubble chart — stealth vs impact, sized by danger score
# ---------------------------------------------------------------------------

def fig_bubble_chart(rows: list[dict]) -> None:
    rng = np.random.default_rng(42)
    fig, ax = plt.subplots(figsize=(10, 7))

    for row in rows:
        try:
            stealth = float(row["stealth"])
            impact = float(row["impact"])
            danger = float(row["danger_score"])
            tier = row["risk_level"].strip()
        except (ValueError, KeyError):
            continue

        # Jitter prevents all integer-coordinate attacks from stacking
        jx = rng.uniform(-0.28, 0.28)
        jy = rng.uniform(-0.28, 0.28)

        color = TIER_COLORS.get(tier, "#888888")
        size = (danger / 625) * 700 + 60
        ax.scatter(stealth + jx, impact + jy, s=size, color=color, alpha=0.80,
                   edgecolors="white", linewidths=0.7, zorder=3)

        ax.annotate(
            row["id"].strip(),
            (stealth + jx, impact + jy),
            fontsize=6,
            ha="center", va="center",
            color="white" if tier in ("R1 Extreme", "R2 High") else "#111",
            fontweight="bold",
            zorder=4,
        )

    legend_patches = [
        mpatches.Patch(color=c, label=t) for t, c in TIER_COLORS.items()
    ]
    ax.legend(
        handles=legend_patches + [
            mpatches.Patch(color="#aaa", label="bubble area ∝ DangerScore")
        ],
        title="Risk tier",
        fontsize=8, title_fontsize=8, loc="upper left",
    )

    ax.set_xlabel("Stealth (1–5)", fontsize=10)
    ax.set_ylabel("Impact (1–5)", fontsize=10)
    ax.set_title("Data Poisoning Attack Landscape\n"
                 "Stealth × Impact — bubble area ∝ DangerScore", fontsize=11)
    ax.set_xlim(0.5, 5.7)
    ax.set_ylim(0.5, 5.7)
    ax.set_xticks(range(1, 6))
    ax.set_yticks(range(1, 6))
    ax.grid(True, alpha=0.25, linestyle="--")

    fig.tight_layout()
    out = FIGURES / "catalog_bubble_chart.png"
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    print(f"Saved {out.relative_to(ROOT)}")


# ---------------------------------------------------------------------------
# Figure 2: Family × dimension mean-score heatmap
# ---------------------------------------------------------------------------

def fig_family_heatmap(rows: list[dict]) -> None:
    dims = ["impact", "stealth", "scalability", "cost_efficiency"]
    dim_labels = ["Impact", "Stealth", "Scalability", "Cost efficiency"]

    # Collect scores per family
    family_data: dict[str, dict[str, list[float]]] = {}
    for row in rows:
        fam = row["mechanism"].strip() if "mechanism" in row else row["family"].strip()
        if not fam:
            continue
        if fam not in family_data:
            family_data[fam] = {d: [] for d in dims}
        for d in dims:
            try:
                family_data[fam][d].append(float(row[d]))
            except (ValueError, KeyError):
                pass

    families = sorted(family_data.keys())
    matrix = np.array([
        [np.mean(family_data[f][d]) if family_data[f][d] else 0 for d in dims]
        for f in families
    ])

    fig, ax = plt.subplots(figsize=(7, max(4, len(families) * 0.55)))
    im = ax.imshow(matrix, aspect="auto", cmap="YlOrRd", vmin=1, vmax=5)

    ax.set_xticks(range(len(dims)))
    ax.set_xticklabels(dim_labels, fontsize=9)
    ax.set_yticks(range(len(families)))
    ax.set_yticklabels(
        [FAMILY_LABELS.get(f, f) for f in families], fontsize=8
    )
    ax.xaxis.set_ticks_position("top")
    ax.xaxis.set_label_position("top")

    for i in range(len(families)):
        for j in range(len(dims)):
            val = matrix[i, j]
            ax.text(j, i, f"{val:.1f}", ha="center", va="center",
                    fontsize=8.5, fontweight="bold",
                    color="white" if val >= 4.0 else "#333")

    cbar = fig.colorbar(im, ax=ax, shrink=0.6)
    cbar.set_label("Mean score (1–5)", fontsize=9)

    ax.set_title("Attack Family × Risk Dimension\n(mean rubric score across attacks in family)",
                 fontsize=10, pad=14)
    fig.tight_layout()
    out = FIGURES / "catalog_family_heatmap.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out.relative_to(ROOT)}")


# ---------------------------------------------------------------------------
# Figure 3: Stacked bar — risk tier count per mechanism family
# ---------------------------------------------------------------------------

def fig_risk_tier_by_family(rows: list[dict]) -> None:
    tiers_ordered = ["R1 Extreme", "R2 High", "R3 Moderate", "R4 Low"]
    counts: dict[str, dict[str, int]] = {}

    for row in rows:
        # Group by the letter prefix of the attack ID (A, B, T, S, F, R, G, P, …)
        attack_id = row.get("id", "").strip()
        prefix = attack_id[0] if attack_id else ""
        tier = row.get("risk_level", "").strip()
        if not prefix or not tier:
            continue
        if prefix not in counts:
            counts[prefix] = {t: 0 for t in tiers_ordered}
        if tier in counts[prefix]:
            counts[prefix][tier] += 1

    families = sorted(counts.keys())
    x_labels = [FAMILY_LABELS.get(f, f) for f in families]
    bottoms = np.zeros(len(families))
    fig, ax = plt.subplots(figsize=(11, 5))

    for tier in tiers_ordered:
        vals = np.array([counts[f][tier] for f in families], dtype=float)
        bars = ax.bar(
            x_labels, vals, bottom=bottoms,
            color=TIER_COLORS[tier], label=tier,
            edgecolor="white", linewidth=0.5,
        )
        for bar, val, bot in zip(bars, vals, bottoms):
            if val > 0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bot + val / 2,
                    str(int(val)),
                    ha="center", va="center",
                    fontsize=8.5, fontweight="bold",
                    color="white" if tier in ("R1 Extreme", "R2 High") else "#333",
                )
        bottoms += vals

    ax.set_ylabel("Number of attacks", fontsize=10)
    ax.set_title("Risk Tier Distribution by Attack Family", fontsize=12)
    ax.legend(title="Risk tier", fontsize=9, title_fontsize=9,
              bbox_to_anchor=(1.01, 1), loc="upper left")
    ax.tick_params(axis="x", labelsize=8)
    ax.set_ylim(0, bottoms.max() * 1.15)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    fig.tight_layout()
    out = FIGURES / "catalog_risk_tier_by_family.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out.relative_to(ROOT)}")


# ---------------------------------------------------------------------------
# Figure 4: Cross-dataset ASR heatmap (poisoning attacks only, VGG16)
# ---------------------------------------------------------------------------

def fig_cross_dataset_heatmap() -> None:
    datasets = ["fungi", "fish", "seafood"]
    all_data: dict[str, dict[str, float]] = {}

    for ds in datasets:
        try:
            rows = read_results(ds)
        except FileNotFoundError:
            continue
        for row in rows:
            method = row["method"].strip()
            stage = row.get("stage", "").strip()
            if stage == "reference":
                continue
            try:
                asr = float(row["attack_success"])
            except (ValueError, KeyError):
                continue
            if method not in all_data:
                all_data[method] = {}
            all_data[method][ds] = asr

    # Keep only methods that appear in at least two datasets
    methods = sorted(
        [m for m, d in all_data.items() if len(d) >= 2],
        key=lambda m: -sum(all_data[m].values()),
    )

    if not methods:
        print("Cross-dataset heatmap: no data, skipping.")
        return

    matrix = np.array([
        [all_data[m].get(ds, np.nan) for ds in datasets]
        for m in methods
    ])

    fig, ax = plt.subplots(figsize=(5, max(5, len(methods) * 0.38)))
    im = ax.imshow(matrix, aspect="auto", cmap="RdYlGn_r", vmin=0, vmax=1)

    ax.set_xticks(range(len(datasets)))
    ax.set_xticklabels([d.capitalize() for d in datasets], fontsize=10, fontweight="bold")
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels(methods, fontsize=7.5)
    ax.xaxis.set_ticks_position("top")
    ax.xaxis.set_label_position("top")

    for i, m in enumerate(methods):
        for j, ds in enumerate(datasets):
            val = all_data[m].get(ds, None)
            if val is None:
                ax.text(j, i, "—", ha="center", va="center", fontsize=8, color="#999")
            else:
                ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                        fontsize=7.5, fontweight="bold",
                        color="white" if val > 0.65 else "#222")

    cbar = fig.colorbar(im, ax=ax, shrink=0.5)
    cbar.set_label("Attack success rate", fontsize=9)
    ax.set_title("Cross-Dataset Attack Success Rate (VGG16)\n"
                 "Red = high ASR  |  Green = low ASR", fontsize=9, pad=14)

    fig.tight_layout()
    out = FIGURES / "cross_dataset_asr_heatmap.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out.relative_to(ROOT)}")


# ---------------------------------------------------------------------------
# Figure 5: Architecture sensitivity — delta ASR (VGG16 − ResNet18)
# ---------------------------------------------------------------------------

def fig_architecture_sensitivity() -> None:
    try:
        rows = read_arch()
    except FileNotFoundError:
        print("Architecture comparison CSV not found, skipping.")
        return

    # Average delta across datasets per method
    method_deltas: dict[str, list[float]] = {}
    method_stage: dict[str, str] = {}
    for row in rows:
        method = row["method"].strip()
        stage = row.get("stage", "").strip()
        if stage == "reference":
            continue
        try:
            delta = float(row["delta_attack_success"])
        except (ValueError, KeyError):
            continue
        if method not in method_deltas:
            method_deltas[method] = []
            method_stage[method] = stage
        method_deltas[method].append(delta)

    methods = list(method_deltas.keys())
    means = [np.mean(method_deltas[m]) for m in methods]

    # Sort by absolute mean delta
    order = sorted(range(len(methods)), key=lambda i: abs(means[i]), reverse=True)
    methods = [methods[i] for i in order]
    means = [means[i] for i in order]
    stages = [method_stage[m] for m in methods]

    colors = ["#D60000" if s == "poisoning" else "#2166ac" for s in stages]

    fig, ax = plt.subplots(figsize=(7, max(4, len(methods) * 0.38)))
    bars = ax.barh(methods, means, color=colors, alpha=0.85,
                   edgecolor="white", linewidth=0.5)
    ax.axvline(0, color="#333", linewidth=0.8)

    for bar, val in zip(bars, means):
        x = val + (0.015 if val >= 0 else -0.015)
        ax.text(x, bar.get_y() + bar.get_height() / 2,
                f"{val:+.2f}",
                ha="left" if val >= 0 else "right",
                va="center", fontsize=7.5)

    legend_patches = [
        mpatches.Patch(color="#D60000", label="Poisoning"),
        mpatches.Patch(color="#2166ac", label="Evasion"),
    ]
    ax.legend(handles=legend_patches, fontsize=8, loc="lower right")

    ax.set_xlabel("Δ ASR  (VGG16 − ResNet18, averaged across datasets)", fontsize=9)
    ax.set_title("Architecture Sensitivity: Change in Attack Success Rate\n"
                 "Positive = VGG16 is more vulnerable", fontsize=10)
    ax.tick_params(axis="y", labelsize=7.5)
    ax.grid(axis="x", alpha=0.25, linestyle="--")

    fig.tight_layout()
    out = FIGURES / "architecture_sensitivity.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out.relative_to(ROOT)}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    catalog_rows = read_catalog()

    print("Generating extra figures...")
    fig_bubble_chart(catalog_rows)
    fig_family_heatmap(catalog_rows)
    fig_risk_tier_by_family(catalog_rows)
    fig_cross_dataset_heatmap()
    fig_architecture_sensitivity()
    print("Done.")
