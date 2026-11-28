"""Software checks on artificial records only. This command performs no fit."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from prepare_bike import LOCK_PATH, csv_content, digest, object_from, partition
from run_bike import (HUMIDITY_INDEX, changed_design, day_order, estimate, evaluation_metrics,
                      feature_digest)
from verify_bike import audit_seed


class BikeSyntheticTests(unittest.TestCase):
    def setUp(self):
        self.lock = object_from(LOCK_PATH)

    def test_reserve_has_ids_and_dates_only(self):
        sample = b"instant,dteday,hr,hum,casual,registered,cnt\n1,2011-01-01,2,0.2,3,4,7\n2,2012-01-01,0,0.5,7,5,12\n3,2012-07-01,1,0.3,8,3,11\n"
        for i, role in enumerate(("train", "development", "reserve"), 1):
            bounds = self.lock["partitions"][role]
            bounds.update(rows=1, days=1, first_id=i, last_id=i)
        self.lock["header"]["modeling"] = ["instant", "dteday", "hr", "hum", "cnt"]
        rows, proof = partition(sample, self.lock)
        self.assertEqual(rows["reserve"], [{"instant": "3", "dteday": "2012-07-01"}])
        content = csv_content(self.lock["header"]["modeling"], rows["train"])
        self.assertNotIn(b"casual", content)
        self.assertEqual(proof["development"]["rows"], 1)
        with self.assertRaises(ValueError):
            partition(sample.replace(b"2012-07-01", b"2012-06-30"), self.lock)

    def test_range_may_miss_a_numeric_in_range_unit_mismatch(self):
        values = np.zeros((4, 21), dtype="<f4")
        values[:, HUMIDITY_INDEX] = [0, .01, .22, .98]
        train = {"x": values, "dates": np.asarray(["2011-01-01", "2011-01-01", "2011-01-01", "2011-01-02"]),
                 "humidity_percent": np.asarray([0, 1, 22, 98], dtype="<i2")}
        arms, audit = changed_design(train, ["2011-01-01"])
        self.assertEqual(audit["selected_rows"], 3)
        self.assertEqual(audit["changed_rows"], 2)
        self.assertEqual(audit["range_flags"], 1)
        self.assertEqual(audit["range_missed_changes"], 1)
        self.assertEqual(arms["unchecked"][2, HUMIDITY_INDEX], 22)
        self.assertEqual(audit["input_sha256"]["clean"], audit["input_sha256"]["source_corrected"])

    def test_synthetic_seed_replay_checks_all_heldout_arrays(self):
        dates = np.asarray([f"2011-01-{day:02d}" for day in range(1, 31)])
        values = np.zeros((30, 21), dtype="<f4")
        hundredths = np.arange(25, 55, dtype="<i2")
        values[:, HUMIDITY_INDEX] = hundredths / 100
        train = {"x": values, "dates": dates, "humidity_percent": hundredths}
        dev = {"ids": np.asarray([41, 42, 43]), "y": np.asarray([9, 12, 53])}
        order = day_order(dates, 150)
        self.assertEqual(order, day_order(dates[::-1], 150))
        audit = {str(rate): changed_design(train, order[:len(order) * rate // 100])[1]
                 for rate in (5, 10, 20)}
        predictions = {"development_ids": dev["ids"]}
        cells = []
        for model in self.lock["architectures"]:
            clean_key = f"{model}_clean"
            predictions[clean_key] = np.asarray([11, 23, 40], dtype="<f4")
            cells.append({"architecture": model, "case": "clean", "fitted": True,
                          "selected_day_percent": 0, "prediction_key": clean_key,
                          "input_sha256": feature_digest(values),
                          "metrics": evaluation_metrics(predictions[clean_key], dev["y"])})
            for rate in (5, 10, 20):
                for arm in ("unchecked", "range_median", "source_corrected"):
                    fitted = arm != "source_corrected"
                    case = f"{rate}_{arm}"
                    key = f"{model}_{case}" if fitted else clean_key
                    if fitted:
                        predictions[key] = np.asarray([11 + rate, 23, 40], dtype="<f4")
                    cells.append({"architecture": model, "case": case, "fitted": fitted,
                                  "selected_day_percent": rate, "prediction_key": key,
                                  "input_sha256": audit[str(rate)]["input_sha256"][arm],
                                  "metrics": evaluation_metrics(predictions[key], dev["y"])})
        with TemporaryDirectory() as scratch:
            root = Path(scratch)
            np.savez_compressed(root / "seed-150.npz", **predictions)
            receipt = {"seed": 150, "config_sha256": "fixture", "development_rows": 3, "actual_fits": 14,
                       "logical_cells": 20, "day_audits": audit, "cells": cells,
                       "predictions_sha256": digest(root / "seed-150.npz")}
            self.assertEqual(len(audit_seed(150, receipt, train, dev, root, self.lock, "fixture")), 20)
            cells[0]["metrics"]["rmse"] += 1
            with self.assertRaises(ValueError):
                audit_seed(150, receipt, train, dev, root, self.lock, "fixture")

    def test_five_seed_sign_flip_resolution(self):
        self.assertEqual(estimate([1.0] * 5, paired=True)["exact_two_sided_sign_flip_p"], 0.0625)


if __name__ == "__main__":
    unittest.main()
