"""Replay HAR synthetic lineage and independently assess fixed-development predictions."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

import run_regeneration as regen


def require(valid, detail):
    if not valid:
        raise ValueError(detail)


def verify(args):
    data = regen.load_inputs(args.input, args.manifest)
    split = regen.LOCK["split"]
    x, y = data["x_train"], data["y_train"]
    truth, groups = data["y_dev"], data["dev_groups"]
    full = regen.basis(x)
    compact = regen.latent(full)
    reference = regen.references(x, compact, y)
    arm_order = regen.LOCK["arms"]
    keys = [("real", 0), *((arm, cycle) for cycle in regen.LOCK["cycles"] for arm in arm_order)]
    expected_counts = np.bincount(y).tolist()
    summary_path = args.out / "SUMMARY.json"
    observed = json.loads(summary_path.read_bytes())
    config = json.loads((args.out / "CONFIG.json").read_bytes())
    require(observed["runtime"] == config and config["protocol_sha256"] == regen.sha(regen.PROTOCOL)
            and config["runner_sha256"] == regen.sha(Path(regen.__file__))
            and config["input_sha256"] == regen.sha(args.input), "Wrong runtime identity")
    require(observed["split"] == split and observed["seeds"] == regen.LOCK["seeds"]
            and observed["train_class_counts"] == expected_counts and observed["reserved_rows_scored"] == 0,
            "Unexpected cohort or reserve counts")
    verified = []
    for seed in regen.LOCK["seeds"]:
        rows = regen.completed(args.out, seed)
        require(rows is not None and [(r["arm"], r["cycle"]) for r in rows] == keys, "Seed grid incomplete")
        records = {(r["arm"], r["cycle"]): r for r in rows}
        with np.load(args.out / f"seed-{seed}" / "predictions.npz", allow_pickle=False) as payload:
            require(np.array_equal(payload["dev_ids"], data["dev_ids"]), "Wrong ordered development IDs")
            require(set(payload.files) == {"dev_ids"} | {r["prediction_key"] for r in rows}
                    and len(payload.files) == 15, "Expected 14 distinct fits and one ID vector")
            for row in rows:
                result = payload[row["prediction_key"]]
                require(result.shape == (split["development"],) and np.isin(result, np.arange(6)).all(),
                        "Invalid development predictions")
                participant = [accuracy_score(truth[groups == g], result[groups == g]) for g in np.unique(groups)]
                scores = {"accuracy": accuracy_score(truth, result),
                          "macro_f1": f1_score(truth, result, average="macro"),
                          "mean_participant_accuracy": float(np.mean(participant))}
                require(all(abs(scores[name] - row["utility"][name]) < 1e-12 for name in scores),
                        "Reported utility disagrees with saved predictions")

        def compare(row, windows, spectrum):
            require(regen.digest_array(windows) == row["sample_sha256"], "Synthetic waveform replay mismatch")
            result = regen.diagnostics(windows, spectrum, y, reference)
            require(all(abs(result[k] - row["fidelity"][k]) < 1e-10 for k in result),
                    "Fidelity replay mismatch")

        compare(records["real", 0], x, full)
        for cycle, cohort in regen.trajectories(compact, y, seed):
            if cycle == 1:
                first = [records[arm, cycle] for arm in arm_order]
                require(len({r["prediction_key"] for r in first}) == 1
                        and len({r["sample_sha256"] for r in first}) == 1, "First-cycle arms differ")
            for arm in arm_order:
                windows = regen.decode(cohort[arm])
                spectrum = regen.basis(windows)
                require(len(windows) == len(x) and regen.high_gyro_energy(spectrum) < 1e-10,
                        "Synthetic shape or band limit differs")
                compare(records[arm, cycle], windows, spectrum)
        verified.append(rows)

    expected = regen.summary(verified)
    require(all(expected[key] == observed[key] for key in expected), "Derived summaries disagree")
    require(expected["evaluation_cells"] == 80 and expected["distinct_fits"] == 70, "Unexpected completed grid")
    receipt = {"status": "verified_complete", "dataset": "uci_har", "seeds": regen.LOCK["seeds"],
               "evaluation_cells": 80, "distinct_fits": 70, "development_predictions": 70 * split["development"],
               "reserved_records_scored": 0, "independent_utility_reconciliation": "scikit-learn",
               "replayed_generated_cohorts": 75, "device": config["device"],
               "summary_sha256": regen.sha(summary_path)}
    regen.write_json(args.out / "INDEPENDENT_VERIFICATION.json", receipt)
    print(json.dumps(receipt, sort_keys=True), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "manifest", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    verify(parser.parse_args())
