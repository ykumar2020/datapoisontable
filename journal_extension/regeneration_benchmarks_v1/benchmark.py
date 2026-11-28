"""Check sources and prepare locked Seeds or HAR inputs without fitting models."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def check_sources():
    entries = (ROOT / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
    for entry in entries:
        digest, name = entry.split(maxsplit=1)
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or sha(path) != digest:
            raise ValueError(f"Source checksum differs for {name}")
    print(f"Verified {len(entries)} source files.")


def check_inputs(dataset, inputs):
    if dataset == "seeds":
        from seeds.run_seeds import read_locked_inputs

        if sha(inputs / "PROTOCOL_LOCK.json") != sha(ROOT / "seeds/PROTOCOL_LOCK.json"):
            raise ValueError("Seeds input protocol differs from the packaged lock")
        _, split, _ = read_locked_inputs(inputs)
        return {
            "dataset": dataset,
            "partition_counts": {role: len(ids) for role, ids in split.items()},
            "verified_input_hashes": 2,
        }

    from har.run_regeneration import load_inputs
    from har.verify_inputs import verify

    load_inputs(inputs / "har.npz", inputs / "har.manifest.json")
    return verify(inputs, "har")


def prepare(dataset, destination):
    if dataset == "seeds":
        subprocess.run(
            [sys.executable, "-B", str(ROOT / "seeds/prepare_seeds.py"), str(destination)],
            check=True,
        )
        lock = (ROOT / "seeds/PROTOCOL_LOCK.json").read_bytes()
        target = destination / "PROTOCOL_LOCK.json"
        if not target.exists():
            with target.open("xb") as stream:
                stream.write(lock)
    else:
        from har.prepare import prepare as prepare_har

        prepare_har("har", destination, destination.parent / "cache")
    return check_inputs(dataset, destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check-sources")
    prepare_parser = commands.add_parser("prepare")
    prepare_parser.add_argument("dataset", choices=["seeds", "har"])
    prepare_parser.add_argument("--out", type=Path, required=True)
    check_parser = commands.add_parser("check-inputs")
    check_parser.add_argument("dataset", choices=["seeds", "har"])
    check_parser.add_argument("--inputs", type=Path, required=True)
    args = parser.parse_args()

    if args.command == "check-sources":
        check_sources()
        return
    result = (prepare(args.dataset, args.out) if args.command == "prepare"
              else check_inputs(args.dataset, args.inputs))
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
