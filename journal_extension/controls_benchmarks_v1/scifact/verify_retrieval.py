"""Independently reconcile SciFact cohort, snapshots, rankings and paired readouts."""

import argparse
from collections import defaultdict
import csv
import gzip
from itertools import product
import json
from math import fsum, isclose, log2, sqrt
from pathlib import Path
from statistics import stdev

from scifact_source import PROTOCOL, atomic, digest, encoded, inputs


METRICS = ("recall_at_10", "ndcg_at_10", "mrr_at_10", "available_evidence_fraction", "queries_all_evidence_missing")
METHODS = ("bm25", "tfidf_cosine")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def records(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def sha_for_ids(values):
    return digest(",".join(str(i) for i in values).encode("ascii"))


def design(source_ids, config):
    ordered = sorted(source_ids)
    yield (-1, 0, "clean"), (source_ids, set(), [])
    percent = config["verification_budget_pct"]
    capacity = len(ordered) * percent // 100
    for seed in config["seeds"]:
        permutations = {}
        for salt in ("omission", "review"):
            keyed = [(digest(f"scifact-integrity-v1:{salt}:{seed}:{i}".encode()), i) for i in ordered]
            permutations[salt] = [i for _, i in sorted(keyed)]
        for rate in config["omission_rates_pct"]:
            absent = set(permutations["omission"][:len(ordered) * rate // 100])
            observed = source_ids - absent
            release_review = sorted(permutations["review"], key=lambda i: i not in absent)[:capacity]
            uniform = permutations["review"][:capacity]
            yield (seed, rate, "observed"), (observed, absent, [])
            yield (seed, rate, "uniform_review"), (observed.union(absent.intersection(uniform)), absent, uniform)
            yield (seed, rate, "manifest_review"), (observed.union(absent.intersection(release_review)), absent, release_review)


def numerical(rankings, evidence, index, limit):
    sums = [0.0] * 5
    for qid, relevant in evidence.items():
        top = rankings[qid]
        flags = [int(key in relevant) for key in top]
        relevant_count = len(relevant)
        weights = [1 / log2(n + 2) for n in range(limit)]
        sums[0] += sum(flags) / relevant_count
        sums[1] += sum(flags[i] * weights[i] for i in range(len(top))) / sum(weights[:relevant_count])
        sums[2] += 1 / (flags.index(1) + 1) if 1 in flags else 0.0
        matched = len(relevant.intersection(index))
        sums[3] += matched / relevant_count
        sums[4] += int(matched == 0)
    return dict(zip(METRICS, [x / len(evidence) for x in sums[:4]] + [sums[4]], strict=True))


def verify(source, result, protocol=PROTOCOL):
    config = json.loads(protocol.read_bytes())
    canonical, claims, evidence, _ = inputs(source, config, protocol)
    sealed_path = result / "RUN_RECEIPT.json"
    seal = json.loads(sealed_path.read_bytes())
    require(seal["status"] == "completed_pending_independent_verification"
            and seal["protocol_sha256"] == digest(protocol.read_bytes())
            and seal["runner_sha256"] == digest(Path(__file__).with_name("run_retrieval.py").read_bytes())
            and seal["source_receipt_sha256"] == digest((source / "SOURCE_RECEIPT.json").read_bytes()),
            "Run identity mismatch")
    require(seal["matched_seeds"] == config["seeds"] and seal["retrievers"] == list(METHODS)
            and seal["reserved_test_claims_scored"] == 0 and seal["learned_model_fits"] == 0
            and len(evidence) == seal["development_queries_scored"]
            and len(claims) - len(evidence) == seal["development_queries_without_evidence"],
            "Invalid query scope")
    expect_files = {"scores.csv", "paired_contrasts.csv", "rankings.jsonl.gz"}
    require(set(seal["output_sha256"]) == expect_files and all(
        digest((result / name).read_bytes()) == sha for name, sha in seal["output_sha256"].items()), "Output digest mismatch")
    layouts = dict(design(set(canonical), config))
    expect_keys = {(*key, method) for key in layouts for method in METHODS}
    require(len(expect_keys) == seal["protocol_cells"], "Invalid protocol grid")
    got, rank_total = defaultdict(dict), 0
    with gzip.open(result / "rankings.jsonl.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = (row["seed"], row["rate_pct"], row["arm"], row["retriever"])
            q, top = row["query_id"], row["top_ids"]
            require(key in expect_keys and q in evidence and q not in got[key], "Unexpected or duplicated ranking")
            manifest = layouts[key[:3]][0]
            require(len(top) == len(set(top)) == min(len(manifest), config["k"])
                    and all(type(i) is int and i in manifest for i in top), "Ranking includes unexpected documents")
            got[key][q] = top
            rank_total += 1
    require(set(got) == expect_keys and all(set(rows) == set(evidence) for rows in got.values())
            and rank_total == len(expect_keys) * len(evidence) == seal["ranking_rows"], "Incomplete rankings")
    observed_metrics, by_manifest = {}, {}
    for row in records(result / "scores.csv"):
        key = int(row["seed"]), int(row["rate_pct"]), row["arm"], row["retriever"]
        require(key in expect_keys and key not in observed_metrics, "Unexpected score cell")
        visible, missing, reviewed = layouts[key[:3]]
        index_seal = sha_for_ids(sorted(visible))
        count_fields = {"documents": len(visible), "omitted_documents": len(missing), "checked_documents": len(reviewed),
                        "restored_documents": len(visible & missing), "validation_queries": len(evidence)}
        require(all(int(row[k]) == count for k, count in count_fields.items())
                and row["index_ids_sha256"] == index_seal and row["checked_ids_sha256"] == sha_for_ids(reviewed),
                "Incorrect snapshot or review controls")
        reused = by_manifest.setdefault((index_seal, key[3]), got[key])
        require(reused == got[key], "Identical corpus membership produced different rank outputs")
        metrics = numerical(got[key], evidence, visible, config["k"])
        require(all(isclose(float(row[m]), x, abs_tol=1e-12, rel_tol=1e-12) for m, x in metrics.items()),
                "Metric does not agree with archived rankings and relevance")
        observed_metrics[key] = metrics
    require(set(observed_metrics) == expect_keys and len(by_manifest) == len(METHODS) * seal["distinct_index_memberships"],
            "Missing metric cell or snapshot")
    pairs = {"manifest_review_minus_uniform_review": ("manifest_review", "uniform_review"),
             "manifest_review_minus_observed": ("manifest_review", "observed"),
             "observed_minus_clean": ("observed", "clean"), "manifest_review_minus_clean": ("manifest_review", "clean")}
    universe = set(product(METHODS, config["omission_rates_pct"], pairs, METRICS))
    contrasts = set()
    for record in records(result / "paired_contrasts.csv"):
        method, rate, label, metric = (record["retriever"], int(record["rate_pct"]), record["contrast"], record["metric"])
        key = method, rate, label, metric
        require(key in universe and key not in contrasts and int(record["matched_seeds"]) == len(config["seeds"]),
                "Unexpected paired contrast")
        left, right = pairs[label]
        differences = []
        for seed in config["seeds"]:
            old_key = (-1, 0, "clean", method) if right == "clean" else (seed, rate, right, method)
            differences.append(observed_metrics[seed, rate, left, method][metric] - observed_metrics[old_key][metric])
        n = len(differences)
        center, spread = fsum(differences) / n, stdev(differences)
        half = 2.7764451051977996 * spread / sqrt(n)
        extreme = sum(abs(fsum(x * s for x, s in zip(differences, signs, strict=True)) / n) + 1e-12 >= abs(center)
                      for signs in product((-1, 1), repeat=n))
        calculation = (center, spread, center - half, center + half, extreme / (2 ** n))
        fields = ("mean_delta", "sample_sd", "paired_95_lower", "paired_95_upper", "exact_sign_flip_p")
        require(all(isclose(float(record[f]), x, abs_tol=1e-10, rel_tol=1e-10)
                    for f, x in zip(fields, calculation, strict=True)), "Incorrect paired readout")
        contrasts.add(key)
    require(contrasts == universe, "Missing paired contrast")
    independent = {
        "status": "verified_complete", "run_receipt_sha256": digest(sealed_path.read_bytes()),
        "verifier_sha256": digest(Path(__file__).read_bytes()), "development_claims": len(claims),
        "evidence_claims": len(evidence), "ranking_rows": rank_total, "paired_contrasts": len(contrasts),
        "cells": len(expect_keys), "reserved_test_members_opened": 0, "reserved_test_claims_scored": 0,
        "learned_model_fits": 0, "device": seal["device"],
    }
    atomic(result / "INDEPENDENT_VERIFICATION.json", encoded(independent))
    print(json.dumps(independent), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    verify(args.inputs, args.run)
