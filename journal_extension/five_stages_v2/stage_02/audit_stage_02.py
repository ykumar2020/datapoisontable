"""Reproduce Stage 2 structural and descriptive ranking analyses from the pinned catalog."""
import argparse
import csv
from collections import Counter
from decimal import Decimal
import hashlib
from itertools import combinations, product
import json
from math import prod
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LOCK_PATH = HERE / "POLICY_LOCK.json"
TIERS = ("R1", "R2", "R3", "R4")
CONTEXT_POWERS = (4, 3, 2, 1)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump_csv(path, names, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(names)
        writer.writerows(rows)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def tier(score, boundaries):
    return TIERS[sum(score < boundary for boundary in boundaries)]


def moves(vector):
    for index, original in enumerate(vector):
        for delta in (-1, 1):
            replacement = original + delta
            if 1 <= replacement <= 5:
                yield vector[:index] + (replacement,) + vector[index + 1:]


def structural(vectors, boundaries):
    totals, sensitive = Counter(), Counter()
    permitted = crossed = 0
    stable = []
    for item_id, vector in vectors:
        nominal = tier(prod(vector), boundaries)
        alternatives = list(moves(vector))
        changed = sum(tier(prod(alternative), boundaries) != nominal
                      for alternative in alternatives)
        totals[nominal] += 1
        sensitive[nominal] += bool(changed)
        permitted += len(alternatives)
        crossed += changed
        if not changed:
            stable.append(item_id)
    return totals, sensitive, permitted, crossed, stable


def rank_keys(catalog, seed, recodings):
    keys = {policy: {} for policy in (
        "product", "impact_only", "equal_additive", "context_geometric",
        "deterministic_reference", "random_reference",
        "low_end_spread_product", "high_end_spread_product",
    )}
    low = recodings["low_end_spread_product"]
    high = recodings["high_end_spread_product"]
    for index, (item_id, vector) in enumerate(sorted(catalog)):
        keys["product"][item_id] = prod(vector)
        keys["impact_only"][item_id] = vector[0]
        keys["equal_additive"][item_id] = sum(vector)
        keys["context_geometric"][item_id] = prod(
            value ** power for value, power in zip(vector, CONTEXT_POWERS)
        )
        keys["deterministic_reference"][item_id] = -index
        keys["random_reference"][item_id] = -int(
            hashlib.sha256(f"{seed}:{item_id}".encode()).hexdigest(), 16
        )
        keys["low_end_spread_product"][item_id] = prod(low[value - 1] for value in vector)
        keys["high_end_spread_product"][item_id] = prod(high[value - 1] for value in vector)
    return keys


def comparison(original, alternative):
    counts = Counter()
    for left, right in combinations(sorted(original), 2):
        old, new = original[left] - original[right], alternative[left] - alternative[right]
        if old * new < 0:
            counts["strict_reversal"] += 1
        elif old and not new:
            counts["created_tie"] += 1
        elif not old and new:
            counts["removed_tie"] += 1
        elif not old and not new:
            counts["retained_tie"] += 1
        else:
            counts["strict_agreement"] += 1
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=ROOT / "AIEng_submission" /
                        "github-artifacts" / "catalog" / "data_poisoning_techniques.csv")
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args()
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    if [Decimal(str(value)) * 10 for value in lock["context_geo_weights"]] != list(CONTEXT_POWERS):
        raise ValueError("Policy context weights and exact integer rank key disagree")
    catalog_sha = sha256(args.catalog)
    if catalog_sha != lock["catalog_sha256"]:
        raise ValueError(f"Catalog SHA-256 mismatch: {catalog_sha}")
    boundaries = lock["original_tier_boundaries"]
    rows = read_csv(args.catalog)
    catalog = [(row["id"], tuple(int(row[factor]) for factor in lock["factors_in_order"]))
               for row in rows]
    if len(catalog) != 45 or len({item_id for item_id, _ in catalog}) != 45:
        raise ValueError("Expected 45 unique scored catalog IDs")
    for row, (_, vector) in zip(rows, catalog):
        if not all(value in lock["factor_levels"] for value in vector):
            raise ValueError(f"Invalid ratings: {row['id']}")
        score = prod(vector)
        if int(row["danger_score"]) != score or row["risk_level"].split()[0] != tier(score, boundaries):
            raise ValueError(f"Inherited product or tier mismatch: {row['id']}")
    grid = list(enumerate(product(lock["factor_levels"], repeat=4)))
    totals, sensitive, permitted, crossed, stable = structural(catalog, boundaries)
    grid_totals, grid_sensitive, _, _, _ = structural(grid, boundaries)
    simultaneous = sum(
        any(tier(prod(candidate), boundaries) != tier(prod(vector), boundaries)
            for candidate in product(*(range(max(1, value - 1), min(5, value + 1) + 1)
                                     for value in vector)))
        for _, vector in catalog
    )
    summary = {
        "protocol": lock["protocol"], "policy_lock_sha256": sha256(LOCK_PATH),
        "catalog_sha256": catalog_sha, "catalog_rows": len(catalog),
        "distinct_catalog_vectors": len({vector for _, vector in catalog}),
        "sensitive_catalog_rows": sum(sensitive.values()), "admissible_moves": permitted,
        "tier_changing_moves": crossed, "stable_ids": stable,
        "sensitive_with_simultaneous_changes": simultaneous, "grid_vectors": len(grid),
        "sensitive_grid_vectors": sum(grid_sensitive.values()),
        "prospective_eligible_cases": 0,
        "decision_value_status": "unevaluated: no independent outcomes paired with active review cost",
    }
    expected = (
        summary["sensitive_catalog_rows"], permitted, crossed, len(grid),
        summary["sensitive_grid_vectors"], simultaneous, summary["distinct_catalog_vectors"],
        stable, grid_sensitive["R2"] == grid_totals["R2"], grid_sensitive["R3"] == grid_totals["R3"],
    )
    if expected != (41, 294, 115, 625, 282, 45, 33, ["A04", "A05", "S01", "R02"], True, True):
        raise ValueError(f"Structural reproduction failed: {expected}")

    keys = rank_keys(catalog, lock["random_seed"], lock["ordinal_recodings"])
    summaries = {policy: comparison(keys["product"], ranking)
                 for policy, ranking in keys.items() if policy != "product"}
    for policy, reversals, ties in (
        ("impact_only", 92, 406), ("equal_additive", 4, 66),
        ("low_end_spread_product", 2, 0), ("high_end_spread_product", 68, 13),
    ):
        observed = summaries[policy]
        if (observed["strict_reversal"], observed["created_tie"] + observed["removed_tie"]) != (reversals, ties):
            raise ValueError(f"Archived rank contrast failed: {policy}")
    positions = {policy: {item_id: index for index, item_id in enumerate(
        sorted(scores, key=lambda item_id: (-scores[item_id], item_id)), 1)}
                 for policy, scores in keys.items()}

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    dump_csv(args.out / "tier_sensitivity.csv",
             ("tier", "catalog_total", "catalog_sensitive", "full_grid_total", "full_grid_sensitive"),
             ((name, totals[name], sensitive[name], grid_totals[name], grid_sensitive[name])
              for name in TIERS))
    counts = ("strict_reversal", "created_tie", "removed_tie", "retained_tie", "strict_agreement")
    dump_csv(args.out / "rank_contrasts.csv", ("policy_vs_product", "unordered_pairs", *counts),
             ((policy, sum(values.values()), *(values[name] for name in counts))
              for policy, values in summaries.items()))
    dump_csv(args.out / "case_ranks.csv",
             ("catalog_id", *lock["factors_in_order"], "product_score", "nominal_tier",
              "source_primary_locator", *(f"rank_{name}" for name in positions)),
             ((item_id, *vector, prod(vector), tier(prod(vector), boundaries), row["primary_source"],
               *(ranks[item_id] for ranks in positions.values()))
              for row, (item_id, vector) in zip(rows, catalog)))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
