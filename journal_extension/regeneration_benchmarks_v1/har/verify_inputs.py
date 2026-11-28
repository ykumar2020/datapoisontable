"""Verify split boundaries and the pinned prepared UCI artifacts without fitting."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from unicodedata import normalize

import numpy as np


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def verify(root, name):
    manifest = json.loads((root / f"{name}.manifest.json").read_bytes())
    payload = root / manifest["payload"]["name"]
    check(sha256(payload.read_bytes()).hexdigest() == manifest["payload"]["sha256"], "Payload SHA-256 mismatch")
    with np.load(payload, allow_pickle=False) as archive:
        arrays = dict(archive.items())
    specs = manifest["payload"]["arrays"]
    check(set(arrays) == set(specs), "Array schema differs from the manifest")
    for key, array in arrays.items():
        spec = specs[key]
        envelope = json.dumps([array.dtype.str, array.shape], separators=(",", ":")).encode("ascii")
        check(array.dtype.str == spec["dtype"] and list(array.shape) == spec["shape"], f"Array type or shape changed: {key}")
        check(sha256(envelope + b"\n" + array.tobytes(order="C")).hexdigest() == spec["sha256"], f"Array hash mismatch: {key}")

    partitions = manifest["sample_ids_by_partition"]
    check(set(partitions["train"]).isdisjoint(partitions["dev"]), "Shared train and development IDs")
    for split in ("train", "dev"):
        check(arrays[f"{split}_ids"].tolist() == partitions[split], f"Frozen ID order differs: {split}")
        check(len(set(partitions[split])) == manifest["partition_counts"][split] == len(arrays[f"x_{split}"])
              == len(arrays[f"y_{split}"]), f"Frozen denominator differs: {split}")
        check(set(arrays[f"y_{split}"].tolist()) == {int(k) for k in manifest["label_map"]}, f"Target support differs: {split}")

    if name == "sentiment":
        used = set(partitions["train"]) | set(partitions["dev"])
        check(used.isdisjoint(partitions["reserve"]) and len(partitions["reserve"]) == 593, "Sentiment reserve overlaps modeling records")
        sentences = np.concatenate((arrays["x_train"], arrays["x_dev"]))
        unique = {" ".join(normalize("NFKC", value).casefold().split()) for value in sentences}
        check(len(unique) == len(sentences), "Duplicate sentiment examples exported")
        for split in ("train", "dev"):
            counts = Counter(zip(arrays[f"{split}_domains"].tolist(), arrays[f"y_{split}"].tolist(), strict=True))
            expected = {(entry["domain"], entry["label"]): entry["counts"][split] for entry in manifest["strata"]}
            check(counts == expected, f"Sentiment domain × label counts changed: {split}")
    else:
        train_people = set(arrays["train_groups"].tolist())
        dev_people = set(arrays["dev_groups"].tolist())
        reserve_people = set(manifest["official_reserve_participants_by_complement"])
        check(train_people == set(manifest["train_participants"]) and dev_people == set(manifest["dev_participants"]), "HAR participant lists changed")
        check(train_people.isdisjoint(dev_people) and (train_people | dev_people).isdisjoint(reserve_people), "Shared participant across splits")
        check((len(train_people), len(dev_people), len(reserve_people)) == (16, 5, 9), "HAR participant denominator changed")
        check(all(member.startswith("UCI HAR Dataset/train/") for member in manifest["source_members_sha256"]), "Official non-training member listed")
        for split in ("train", "dev"):
            check(arrays[f"x_{split}"].shape[1:] == (128, 9), f"HAR signal shape changed: {split}")
            check(np.bincount(arrays[f"y_{split}"], minlength=6).tolist() == manifest["class_counts_by_partition"][split], f"HAR class counts changed: {split}")
    return {"dataset": name, "partition_counts": manifest["partition_counts"], "array_count": len(arrays),
            "payload_sha256": manifest["payload"]["sha256"], "result": "verified"}


if __name__ == "__main__":
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
    print(json.dumps([verify(folder, name) for name in ("sentiment", "har")], indent=2))
