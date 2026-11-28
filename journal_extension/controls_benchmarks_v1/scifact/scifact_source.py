"""Prepare only the permitted SciFact release members and seal the retrieval input."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path, PurePosixPath
import tarfile
from urllib.request import Request, urlopen


HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / "PROTOCOL_LOCK.json"


def digest(raw):
    return sha256(raw).hexdigest()


def encoded(value):
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()


def atomic(path, value):
    temp = path.with_name(path.name + ".partial")
    temp.write_bytes(value)
    os.replace(temp, path)


def parsed_corpus(raw):
    corpus = {}
    for line in raw.splitlines(keepends=True):
        if not line.strip():
            continue
        record = json.loads(line)
        identifier = record["doc_id"]
        title, abstracts = record["title"], record["abstract"]
        if (type(identifier) is not int or identifier in corpus or not isinstance(title, str)
                or not isinstance(abstracts, list) or not all(isinstance(x, str) for x in abstracts)):
            raise ValueError("Invalid or duplicate canonical document")
        text = title + "\n" + "\n".join(abstracts)
        if not text.strip():
            raise ValueError(f"Blank title and abstract for ID {identifier}")
        corpus[identifier] = (text, line)
    return corpus


def parsed_dev(raw, known_ids):
    claims, qrels = {}, {}
    for line in raw.splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        identifier = record["id"]
        claim, evidence = record["claim"], record["evidence"]
        if (type(identifier) is not int or identifier in claims or not isinstance(claim, str)
                or not claim.strip() or not isinstance(evidence, dict)):
            raise ValueError("Invalid or duplicate original development claim")
        claims[identifier] = claim
        relevant = set()
        for doc_id, rationales in evidence.items():
            doc_id = int(doc_id)
            if doc_id not in known_ids or not rationales:
                raise ValueError("Unexpected evidence locator")
            labels = {r["label"] for r in rationales}
            if not labels <= {"SUPPORT", "SUPPORTS", "REFUTE", "REFUTES", "CONTRADICT"}:
                raise ValueError(f"Unexpected evidence label {labels}")
            relevant.add(doc_id)
        if relevant:
            qrels[identifier] = relevant
    return claims, qrels


def inputs(out, lock, protocol=PROTOCOL):
    allowed = set(lock["archive_read_allowlist"])
    if {p.name for p in out.iterdir()} != allowed | {"SOURCE_RECEIPT.json"}:
        raise ValueError("Input directory must contain only the two allowed release members and seal")
    receipt = json.loads((out / "SOURCE_RECEIPT.json").read_bytes())
    if receipt["protocol_sha256"] != digest(protocol.read_bytes()) or receipt["archive_sha256"] != lock["source_sha256"]:
        raise ValueError("Input source or protocol changed")
    if set(receipt["permitted_members"]) != allowed or receipt["reserved_test_members_opened"] != 0:
        raise ValueError("Input member allowlist mismatch")
    raw = {name: (out / name).read_bytes() for name in allowed}
    if any(digest(raw[name]) != meta["sha256"] or len(raw[name]) != meta["bytes"]
           for name, meta in receipt["permitted_members"].items()):
        raise ValueError("Release member integrity check failed")
    corpus = parsed_corpus(raw["corpus.jsonl"])
    claims, qrels = parsed_dev(raw["claims_dev.jsonl"], set(corpus))
    record_seals = {str(key): digest(val[1]) for key, val in sorted(corpus.items())}
    if (receipt["documents"] != len(corpus) or receipt["development_claims"] != len(claims)
            or receipt["evidence_claims"] != len(qrels)
            or receipt["source_document_sha256"] != record_seals
            or receipt["scored_claim_ids"] != sorted(qrels)
            or len(corpus) != lock["corpus_rows"]
            or len(claims) != lock["query_counts_original_splits"]["development"]
            or len(qrels) != lock["scoring_expected_queries"]):
        raise ValueError("Frozen cohort or corpus size mismatch")
    return corpus, claims, qrels, receipt


def prepare(out, archive, protocol=PROTOCOL):
    lock = json.loads(protocol.read_bytes())
    if (out / "SOURCE_RECEIPT.json").is_file():
        inputs(out, lock, protocol)
        return
    if archive is None:
        request = Request(lock["source"], headers={"User-Agent": "AIEng licensed benchmark research"})
        with urlopen(request, timeout=90) as response:
            raw = response.read(lock["source_bytes"] + 1)
    else:
        raw = archive.read_bytes()
    if len(raw) != lock["source_bytes"] or digest(raw) != lock["source_sha256"]:
        raise ValueError("Provider archive differs from predeclared byte identity")
    allowed = set(lock["archive_read_allowlist"])
    files = {}
    with tarfile.open(fileobj=BytesIO(raw), mode="r:gz") as bundle:
        for member in bundle:
            name = PurePosixPath(member.name).name
            if name not in allowed:
                continue
            if not member.isfile() or member.size > 20_000_000 or name in files:
                raise ValueError(f"Invalid permitted archive member {member.name}")
            with bundle.extractfile(member) as stream:
                files[name] = stream.read()
    if set(files) != allowed:
        raise ValueError("One or more permitted source members are missing")
    corpus = parsed_corpus(files["corpus.jsonl"])
    claims, qrels = parsed_dev(files["claims_dev.jsonl"], set(corpus))
    if (len(corpus) != lock["corpus_rows"] or len(claims) != lock["query_counts_original_splits"]["development"]
            or len(qrels) != lock["scoring_expected_queries"]):
        raise ValueError("Release counts do not match published split counts")
    out.mkdir(parents=True, exist_ok=True)
    if not {p.name for p in out.iterdir()} <= allowed | {n + ".partial" for n in allowed} | {"SOURCE_RECEIPT.json.partial"}:
        raise ValueError("Unexpected files in the incomplete input directory")
    for name, data in files.items():
        atomic(out / name, data)
    receipt = {
        "status": "source_and_validation_split_locked",
        "protocol_sha256": digest(protocol.read_bytes()),
        "archive_sha256": digest(raw),
        "source": lock["source"],
        "license_url": lock["license"],
        "permitted_members": {name: {"sha256": digest(data), "bytes": len(data)} for name, data in files.items()},
        "documents": len(corpus),
        "development_claims": len(claims),
        "evidence_claims": len(qrels),
        "relevance_pairs": sum(map(len, qrels.values())),
        "scored_claim_ids": sorted(qrels),
        "source_document_sha256": {str(key): digest(val[1]) for key, val in sorted(corpus.items())},
        "train_members_opened": 0,
        "reserved_test_members_opened": 0,
        "reserved_test_claims_scored": 0,
    }
    atomic(out / "SOURCE_RECEIPT.json", encoded(receipt))
    inputs(out, lock, protocol)
    print(json.dumps({k: receipt[k] for k in ("documents", "development_claims", "evidence_claims",
                                              "reserved_test_members_opened")}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--archive", type=Path, help="Optional local byte-identical licensed archive")
    args = parser.parse_args()
    prepare(args.out, args.archive)
