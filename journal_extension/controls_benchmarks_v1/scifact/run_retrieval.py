"""Run a fixed benign release-reconciliation replay on SciFact development."""

import argparse
from collections import Counter
import csv
import gzip
from itertools import product
import json
from math import log2, sqrt
from pathlib import Path
import platform
import re
from statistics import mean, stdev
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import scipy
from scipy.sparse import csr_matrix

from scifact_source import PROTOCOL, atomic, digest, encoded, inputs


LOCK = json.loads(PROTOCOL.read_bytes())
METHODS = ("bm25", "tfidf_cosine")
REPAIR_ARMS = ("uniform_review", "manifest_review")
METRICS = ("recall_at_10", "ndcg_at_10", "mrr_at_10", "available_evidence_fraction", "queries_all_evidence_missing")


def id_list_digest(ids):
    return digest(",".join(map(str, ids)).encode("ascii"))


def order(source_ids, seed, salt):
    return sorted(source_ids, key=lambda i: (digest(f"scifact-integrity-v1:{salt}:{seed}:{i}".encode()), i))


def snapshot_plan(ids, seed, rate, budget_pct):
    missing_count, budget = len(ids) * rate // 100, len(ids) * budget_pct // 100
    missing = set(order(ids, seed, "omission")[:missing_count])
    review_order = order(ids, seed, "review")
    visible = set(ids) - missing
    preferred = [i for i in review_order if i in missing]
    preferred.extend(i for i in review_order if i in visible)
    selected = {"observed": [], "uniform_review": review_order[:budget], "manifest_review": preferred[:budget]}
    return visible, missing, selected


def source_check(queue, canonical, seals):
    for i in queue:
        if digest(canonical[i][1]) != seals[str(i)]:
            raise ValueError(f"Rejected source verification for ID {i}")


def term_counts(rows, vocabulary, *, add_terms):
    offsets, columns, values = [0], [], []
    for row in rows:
        for term, frequency in row.items():
            if add_terms:
                vocabulary.setdefault(term, len(vocabulary))
            column = vocabulary.get(term)
            if column is not None:
                columns.append(column)
                values.append(frequency)
        offsets.append(len(columns))
    return csr_matrix((np.asarray(values, dtype=np.float64), columns, offsets),
                      shape=(len(offsets) - 1, len(vocabulary)))


def normalize(rows):
    norms = np.sqrt(np.asarray(rows.multiply(rows).sum(axis=1)).ravel())
    factors = np.divide(1.0, norms, out=np.zeros_like(norms), where=norms > 0)
    return rows.multiply(factors[:, None]).tocsr()


class FixedLexicalIndex:
    def __init__(self, documents, queries, config):
        self.config = config
        self.ids = sorted(documents)
        self.locations = {i: pos for pos, i in enumerate(self.ids)}
        self.qids = sorted(queries)
        tokenize = re.compile(config["token_pattern"]).findall
        vocabulary = {}
        docs = (Counter(tokenize(documents[i][0].lower())) for i in self.ids)
        q = (Counter(tokenize(queries[i].lower())) for i in self.qids)
        self.token_counts = term_counts(docs, vocabulary, add_terms=True)
        self.query_counts = term_counts(q, vocabulary, add_terms=False)
        self.docids = np.asarray(self.ids, dtype=np.int64)

    def rank(self, visible):
        positions = [self.locations[i] for i in sorted(visible)]
        ids = self.docids[positions]
        dt = self.token_counts[positions]
        df = np.asarray(dt.getnnz(axis=0))
        length = np.asarray(dt.sum(axis=1)).ravel()
        n = len(positions)
        k = self.config["k"]
        k1, b = (self.config["bm25"][key] for key in ("k1", "b"))
        avg = max(1.0, length.mean())

        # Active dimensions depend only on the documents in this index.
        bm_idf = np.log1p((n - df + 0.5) / (df + 0.5))
        dt_bm = dt.copy()
        row = np.repeat(np.arange(n), np.diff(dt_bm.indptr))
        denominator = dt_bm.data + k1 * (1 - b + b * length[row] / avg)
        dt_bm.data = bm_idf[dt_bm.indices] * dt_bm.data * (k1 + 1) / denominator
        q_bm = self.query_counts.copy()
        q_bm.data[:] = 1
        bm_scores = (q_bm @ dt_bm.T).toarray()

        tf_idf = np.where(df > 0, np.log((n + 1) / (df + 1)) + 1, 0)
        normalized_d = normalize(dt.multiply(tf_idf).tocsr())
        normalized_q = normalize(self.query_counts.multiply(tf_idf).tocsr())
        tfidf_scores = (normalized_q @ normalized_d.T).toarray()

        def leading(scores):
            return {qid: ids[np.lexsort((ids, -row_scores))[:k]].tolist()
                    for qid, row_scores in zip(self.qids, scores, strict=True)}

        return {"bm25": leading(bm_scores), "tfidf_cosine": leading(tfidf_scores)}


def measures(rankings, qrels, visible):
    recall, ndcg, reciprocal, availability = [], [], [], []
    for qid, relevant in qrels.items():
        docs = rankings[qid]
        hits = [place + 1 for place, i in enumerate(docs) if i in relevant]
        recall.append(len(hits) / len(relevant))
        ideal = sum(1 / log2(i + 2) for i in range(min(len(relevant), LOCK["k"])))
        ndcg.append(sum(1 / log2(i + 1) for i in hits) / ideal)
        reciprocal.append(1 / hits[0] if hits else 0)
        availability.append(len(relevant & visible) / len(relevant))
    return dict(zip(METRICS, (mean(recall), mean(ndcg), mean(reciprocal), mean(availability),
                              sum(value == 0 for value in availability)), strict=True))


def statistics(values):
    n = len(values)
    avg, sd = mean(values), stdev(values)
    radius = 2.7764451051977996 * sd / sqrt(n)
    sign_means = [abs(sum(y * s for y, s in zip(values, signs, strict=True)) / n)
                  for signs in product((-1, 1), repeat=n)]
    exact_p = mean(candidate >= abs(avg) - 1e-12 for candidate in sign_means)
    return avg, sd, avg - radius, avg + radius, exact_p


def summaries(rows):
    cells = {(r["retriever"], r["rate_pct"], r["arm"], r["seed"]): r for r in rows}
    for method, rate in product(METHODS, LOCK["omission_rates_pct"]):
        comparisons = (("manifest_review", "uniform_review"), ("manifest_review", "observed"),
                       ("observed", "clean"), ("manifest_review", "clean"))
        for left, right in comparisons:
            for metric in METRICS:
                def value(arm, seed):
                    key = (method, 0, arm, -1) if arm == "clean" else (method, rate, arm, seed)
                    return cells[key][metric]

                delta = [value(left, seed) - value(right, seed) for seed in LOCK["seeds"]]
                avg, sd, lower, upper, p = statistics(delta)
                yield {
                    "retriever": method, "rate_pct": rate, "contrast": f"{left}_minus_{right}",
                    "metric": metric, "matched_seeds": len(delta), "mean_delta": avg,
                    "sample_sd": sd, "paired_95_lower": lower, "paired_95_upper": upper,
                    "exact_sign_flip_p": p,
                }


def csv_out(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(source, out):
    corpus, claims, qrels, receipt = inputs(source, LOCK, PROTOCOL)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "RUN_RECEIPT.json").is_file():
        print("Run already sealed. Proceed to independent verification.", flush=True)
        return
    files = {"scores.csv", "paired_contrasts.csv", "rankings.jsonl.gz", "RUN_RECEIPT.json"}
    if not {p.name for p in out.iterdir()} <= files | {name + ".partial" for name in files}:
        raise ValueError("Unexpected files in the incomplete result directory")
    ids = sorted(corpus)
    identity = digest((source / "SOURCE_RECEIPT.json").read_bytes())
    started = perf_counter()
    index = FixedLexicalIndex(corpus, {i: claims[i] for i in qrels}, LOCK)
    planned = [(-1, 0, "clean", set(ids), set(), [])]
    for seed, rate in product(LOCK["seeds"], LOCK["omission_rates_pct"]):
        visible, missing, selections = snapshot_plan(ids, seed, rate, LOCK["verification_budget_pct"])
        for arm, queue in selections.items():
            source_check(queue, corpus, receipt["source_document_sha256"])
            planned.append((seed, rate, arm, visible | (set(queue) & missing), missing, queue))
    rank_cache, rank_rows, score_rows = {}, [], []
    for seed, rate, arm, visible, missing, queue in planned:
        seal = id_list_digest(sorted(visible))
        if seal not in rank_cache:
            snap_start = perf_counter()
            rankings = index.rank(visible)
            rank_cache[seal] = rankings
            if arm == "clean":
                print(f"Clean {len(visible)} documents, {len(qrels)} evidence claims, CPU sparse retrieval in {perf_counter()-snap_start:.2f}s", flush=True)
        for method, rankings in rank_cache[seal].items():
            base = {"seed": seed, "rate_pct": rate, "arm": arm, "retriever": method}
            score_rows.append({
                **base, "documents": len(visible), "checked_documents": len(queue),
                "omitted_documents": len(missing), "restored_documents": len(missing & visible),
                "validation_queries": len(qrels), "index_ids_sha256": seal,
                "checked_ids_sha256": id_list_digest(queue), **measures(rankings, qrels, visible),
            })
            rank_rows.extend({**base, "query_id": qid, "top_ids": top} for qid, top in rankings.items())
    with TemporaryDirectory(prefix="aieng-scifact-output-") as temp:
        scratch = Path(temp)
        csv_out(scratch / "scores.csv", score_rows)
        csv_out(scratch / "paired_contrasts.csv", list(summaries(score_rows)))
        with (scratch / "rankings.jsonl.gz").open("wb") as stream:
            with gzip.GzipFile(fileobj=stream, filename="", mode="wb", mtime=0) as compressed:
                for row in rank_rows:
                    compressed.write((json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode())
        seals = {}
        for path in scratch.iterdir():
            raw = path.read_bytes()
            seals[path.name] = digest(raw)
            atomic(out / path.name, raw)
    result = {
        "status": "completed_pending_independent_verification", "device": "CPU sparse lexical retrieval",
        "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
        "protocol_sha256": digest(PROTOCOL.read_bytes()),
        "runner_sha256": digest(Path(__file__).read_bytes()), "source_receipt_sha256": identity,
        "matched_seeds": LOCK["seeds"], "retrievers": list(METHODS), "distinct_index_memberships": len(rank_cache),
        "development_queries_scored": len(qrels), "development_queries_without_evidence": len(claims) - len(qrels),
        "reserved_test_claims_scored": 0, "learned_model_fits": 0, "protocol_cells": len(score_rows),
        "ranking_rows": len(rank_rows), "output_sha256": seals, "seconds": perf_counter() - started,
    }
    atomic(out / "RUN_RECEIPT.json", encoded(result))
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.inputs, args.out)
