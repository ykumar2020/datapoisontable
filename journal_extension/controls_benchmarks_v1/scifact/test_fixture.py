"""Exercise the full workflow on small authored fixtures with no benchmark results."""

from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
from unittest.mock import patch

import run_retrieval as replay
from scifact_source import digest, encoded, prepare
from verify_retrieval import records, verify


def lines(values):
    return b"".join((json.dumps(record) + "\n").encode() for record in values)


def fixture():
    corpus = [
        {"doc_id": 101, "title": "Clock calibration", "abstract": ["clock calibration for optical sensors"]},
        {"doc_id": 102, "title": "Stream flow", "abstract": ["measurement of stream flow"]},
        {"doc_id": 103, "title": "Electric railway", "abstract": ["scheduled electricity use on a railway"]},
    ]
    corpus.extend({"doc_id": n, "title": f"miscellaneous record {n}", "abstract": ["miscellaneous summary"]}
                  for n in range(104, 125))
    questions = [
        {"id": 10, "claim": "clock calibration optical sensors", "evidence": {"101": [{"label": "SUPPORT"}]}},
        {"id": 11, "claim": "measurement stream flow", "evidence": {"102": [{"label": "CONTRADICT"}]}},
        {"id": 12, "claim": "electric railway consumption", "evidence": {"103": [{"label": "SUPPORT"}]}},
        {"id": 13, "claim": "there is no annotated evidence", "evidence": {}},
    ]
    return {
        "corpus.jsonl": lines(corpus), "claims_dev.jsonl": lines(questions),
        "claims_train.jsonl": b"deliberately malformed training member",
        "claims_test.jsonl": b"deliberately malformed reserve member",
    }


def test():
    with TemporaryDirectory(prefix="aieng-scifact-fixture-") as work:
        root = Path(work)
        protocol, source, out, archive = [root / n for n in ("protocol.json", "input", "out", "fixture.tar.gz")]
        config = deepcopy(replay.LOCK)
        with tarfile.open(archive, "w:gz") as bundle:
            for name, raw in fixture().items():
                item = tarfile.TarInfo(f"data/{name}")
                item.size = len(raw)
                bundle.addfile(item, BytesIO(raw))
        actual = archive.read_bytes()
        config.update(source_bytes=len(actual), source_sha256=digest(actual),
                      corpus_rows=24, scoring_expected_queries=3,
                      query_counts_original_splits={"train": 1, "development": 4, "reserved_test": 1})
        protocol.write_bytes(encoded(config))
        prepare(source, archive, protocol)
        assert {x.name for x in source.iterdir()} == {"SOURCE_RECEIPT.json", "claims_dev.jsonl", "corpus.jsonl"}
        with patch.multiple(replay, LOCK=config, PROTOCOL=protocol):
            replay.run(source, out)
        verify(source, out, protocol)
        independent = json.loads((out / "INDEPENDENT_VERIFICATION.json").read_bytes())
        assert independent["ranking_rows"] == 456
        assert independent["paired_contrasts"] == 200
        assert independent["reserved_test_claims_scored"] == 0
        rows = records(out / "scores.csv")
        for row in rows:
            if row["arm"] == "clean" or row["rate_pct"] == "0" or (row["arm"] == "manifest_review" and row["rate_pct"] == "5"):
                assert float(row["mrr_at_10"]) == 1
            if row["arm"] in {"manifest_review", "uniform_review"}:
                assert int(row["checked_documents"]) == 1
        for name in ("scores.csv", "paired_contrasts.csv", "rankings.jsonl.gz"):
            f = out / name
            before = f.read_bytes()
            f.write_bytes(before + b"tampered")
            try:
                verify(source, out, protocol)
            except ValueError as failure:
                assert "digest" in str(failure).lower()
            else:
                raise AssertionError(f"Tampered file unexpectedly verified: {name}")
            f.write_bytes(before)
    print("Fixture checks passed. No official corpus was ranked.", flush=True)


if __name__ == "__main__":
    test()
