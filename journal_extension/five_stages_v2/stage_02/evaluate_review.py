"""Evaluate independent ratings and the fixed-budget review policy on documented cases."""

import argparse
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from itertools import combinations
import json
from pathlib import Path
from statistics import median

from audit_stage_02 import rank_keys, read_csv, sha256


def agreement(rows, factors, levels):
    ratings = {factor: defaultdict(dict) for factor in factors}
    seen = set()
    missing = Counter()
    for row in rows:
        case, rater = row["case_id"].strip(), row["rater_id"].strip()
        if not (case and rater and row["source_locator"].strip()):
            raise ValueError("Ratings require case, reviewer, and source identifiers")
        if (case, rater) in seen:
            raise ValueError(f"Duplicate rating for {case} by {rater}")
        seen.add((case, rater))
        for factor in factors:
            value = row[factor].strip()
            if not value:
                missing[factor] += 1
                continue
            if int(value) not in levels or not row[f"{factor}_rationale"].strip():
                raise ValueError(f"Unsupported {factor} rating for {case} by {rater}")
            ratings[factor][rater][case] = int(value)

    output = []
    for factor, by_rater in ratings.items():
        for first, second in combinations(sorted(by_rater), 2):
            left, right = by_rater[first], by_rater[second]
            common = sorted(left.keys() & right.keys())
            if not common:
                continue
            pairs = [(left[case], right[case]) for case in common]
            count = len(pairs)
            a, b = (Counter(values) for values in zip(*pairs))
            observed = sum((x - y) ** 2 for x, y in pairs) / count
            expected = sum((x - y) ** 2 * a[x] * b[y] for x in a for y in b) / count**2
            output.append({"factor": factor, "raters": [first, second], "shared_cases": count,
                           "exact_agreement": sum(x == y for x, y in pairs) / count,
                           "within_one": sum(abs(x - y) <= 1 for x, y in pairs) / count,
                           "quadratic_weighted_kappa": 1 - observed / expected if expected else None})
    return {"rating_rows": len(rows), "missing_factor_rows": dict(missing), "pairs": output}


def eligible_cases(rows, factors, levels):
    by_group = defaultdict(dict)
    excluded = Counter()
    seen = set()
    groups_by_component = {}
    for row in rows:
        case = row["case_id"].strip()
        if not case or case in seen:
            raise ValueError(f"Case ID is missing or repeated: {case!r}")
        seen.add(case)
        if row["held_out"].strip().lower() != "yes":
            excluded["not_attested_held_out"] += 1
            continue
        if row["policy_blinded"].strip().lower() != "yes":
            excluded["not_attested_blinded"] += 1
            continue
        fields = ("group_id", "source_project_group", "mechanism_or_dataset_group",
                  "evidence_locator", "reviewer_id", "confirmed", "active_minutes", *factors)
        if not all(row[key].strip() for key in fields):
            excluded["missing_metadata_rating_outcome_or_cost"] += 1
            continue
        group = row["group_id"].strip()
        for key in ("source_project_group", "mechanism_or_dataset_group"):
            component = (key, row[key].strip())
            if groups_by_component.setdefault(component, group) != group:
                raise ValueError(f"Overlapping source or mechanism spans groups: {component}")
        vector = tuple(int(row[key]) for key in factors)
        if any(value not in levels for value in vector) or row["confirmed"] not in {"0", "1"}:
            raise ValueError(f"Invalid factor rating or outcome for {case}")
        try:
            minutes = Decimal(row["active_minutes"])
        except InvalidOperation as error:
            raise ValueError(f"Invalid review duration for {case}") from error
        if not minutes.is_finite() or minutes <= 0:
            raise ValueError(f"Invalid review duration for {case}")
        by_group[group][case] = (vector, int(row["confirmed"]), minutes)
    return by_group, excluded


def evaluate_prefix(ranking, cases, budget):
    remaining = Decimal(budget)
    confirmed = completed = 0
    partial = Decimal(0)
    for case in ranking:
        if not remaining:
            break
        _, outcome, minutes = cases[case]
        if remaining < minutes:
            partial, remaining = remaining, Decimal(0)
            break
        remaining -= minutes
        confirmed += outcome
        completed += 1
    return {"confirmed": confirmed, "reviews_completed": completed,
            "active_minutes": float(budget - remaining), "partial_minutes": float(partial)}


def decision_value(rows, lock):
    groups, excluded = eligible_cases(rows, lock["factors_in_order"], lock["factor_levels"])
    outputs = []
    seeds = range(lock["random_seed"], lock["random_seed"] + 30)
    for group, cases in sorted(groups.items()):
        catalog = [(case, entry[0]) for case, entry in cases.items()]
        ranking_sets = [rank_keys(catalog, seed, lock["ordinal_recodings"]) for seed in seeds]
        for budget in lock["future_budget_minutes"]:
            metrics = {}
            for policy in ("product", "impact_only", "equal_additive", "context_geometric",
                           "deterministic_reference", "random_reference"):
                selected = ranking_sets if policy == "random_reference" else ranking_sets[:1]
                runs = []
                for ranking in selected:
                    scores = ranking[policy]
                    order = sorted(scores, key=lambda case: (-scores[case], case))
                    runs.append(evaluate_prefix(order, cases, budget))
                baseline = metrics.get("product", {}).get("confirmed", runs[0]["confirmed"])
                for run in runs:
                    run["confirmed_difference_from_product"] = run["confirmed"] - baseline
                    for key in ("reviews_completed", "active_minutes"):
                        run[f"{key}_difference_from_product"] = run[key] - metrics.get("product", run)[key]
                metrics[policy] = runs[0] if len(runs) == 1 else {
                    key: {"median": median(values), "min": min(values), "max": max(values)}
                    for key, values in ((key, [run[key] for run in runs]) for key in runs[0])}
            outputs.append({"group": group, "eligible_cases": len(cases),
                            "budget_minutes": budget, "policies": metrics})
    return {"eligible_cases": sum(map(len, groups.values())), "independent_groups": len(groups),
            "excluded": dict(excluded), "group_budget_results": outputs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ratings", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    policy = Path(__file__).with_name("POLICY_LOCK.json")
    lock = json.loads(policy.read_text(encoding="utf-8"))
    result = {"protocol": lock["protocol"],
              "sha256": {name: sha256(path) for name, path in
                         (("policy", policy), ("ratings", args.ratings), ("cases", args.cases))},
              "rating_agreement": agreement(read_csv(args.ratings), lock["factors_in_order"],
                                            lock["factor_levels"]),
              "budget_comparison": decision_value(read_csv(args.cases), lock),
              "interpretation": "Group-level descriptive comparisons. Inputs require independent audit."}
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
