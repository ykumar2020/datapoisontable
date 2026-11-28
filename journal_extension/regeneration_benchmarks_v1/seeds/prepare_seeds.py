"""Acquire pinned UCI Seeds and write the training/development-only input."""

import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile


SOURCE_URL = "https://archive.ics.uci.edu/static/public/236/seeds.zip"
SOURCE_SHA256 = "5033bd71b24592fa70d9b3cc5be02332dc6d03d0b27e6655e6d553f39afab323"
MEMBER = "seeds_dataset.txt"
MEMBER_SHA256 = "1f3f83c0d8485ae9148061389d19628607e3f5660e3d6f40ec9102fb398bb12f"
SPLIT_NAMESPACE = "aieng-seeds-v1/split-104"


def json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")


def prepare(raw):
    if sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("UCI Seeds ZIP checksum changed")
    with ZipFile(BytesIO(raw)) as archive:
        data = archive.read(MEMBER)
    if sha256(data).hexdigest() != MEMBER_SHA256:
        raise ValueError("UCI Seeds source member checksum changed")
    rows = [line.split() for line in data.decode("ascii").splitlines() if line.strip()]
    counts = Counter(int(row[-1]) for row in rows)
    if any(len(row) != 8 for row in rows) or counts != {1: 70, 2: 70, 3: 70}:
        raise ValueError("UCI Seeds row layout or label totals changed")

    split = {"train": [], "development": [], "reserved_test": []}
    for label in (1, 2, 3):
        ids = [index for index, row in enumerate(rows) if int(row[-1]) == label]
        order = sorted(ids, key=lambda item: sha256(f"{SPLIT_NAMESPACE}/{label}/{item}".encode()).digest())
        split["train"].extend(order[:39])
        split["development"].extend(order[39:56])
        split["reserved_test"].extend(order[56:])
    split = {name: sorted(indices) for name, indices in split.items()}
    payload = {name: [{"sample_id": index, "x": [float(token) for token in rows[index][:7]],
                       "label": int(rows[index][7])} for index in split[name]]
               for name in ("train", "development")}
    return {"split.json": json_bytes(split), "train_dev.json": json_bytes(payload)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    if args.archive:
        raw = args.archive.read_bytes()
    else:
        with urlopen(SOURCE_URL, timeout=30) as response:
            raw = response.read(65536)
    outputs = prepare(raw)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, contents in outputs.items():
        path = args.output / name
        if path.exists():
            if path.read_bytes() != contents:
                raise ValueError(f"Frozen input differs at {path}")
        else:
            with path.open("xb") as stream:
                stream.write(contents)
        print(name, sha256(contents).hexdigest())


if __name__ == "__main__":
    main()
