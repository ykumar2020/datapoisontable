"""Freeze training and development inputs from the licensed UCI releases."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tempfile
import unicodedata
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np


HERE = Path(__file__).resolve().parent
CACHE = Path(tempfile.gettempdir()) / "aieng-hemn-supergoal-v1-uci"
SOURCES = {
    "sentiment": {
        "name": "Sentiment Labelled Sentences",
        "official_catalog": "https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences",
        "doi": "https://doi.org/10.24432/C57604",
        "license": "CC BY 4.0",
        "attribution": "Kotzias, D. (2015). Sentiment Labelled Sentences [Dataset]. UCI Machine Learning Repository.",
        "paper": "Kotzias, D., Denil, M., de Freitas, N., and Smyth, P. (2015). From Group to Individual Labels using Deep Features. KDD.",
        "url": "https://archive.ics.uci.edu/static/public/331/sentiment%2Blabelled%2Bsentences.zip",
        "archive_sha256": "afc26626d710899948693e1a61405dce197f57ffa719fa1130d346b4cc095343",
    },
    "har": {
        "name": "Human Activity Recognition Using Smartphones",
        "official_catalog": "https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones",
        "doi": "https://doi.org/10.24432/C54S4K",
        "license": "CC BY 4.0",
        "attribution": "Reyes-Ortiz, J., Anguita, D., Ghio, A., Oneto, L., and Parra, X. (2013). Human Activity Recognition Using Smartphones [Dataset]. UCI Machine Learning Repository.",
        "url": "https://archive.ics.uci.edu/static/public/240/human%2Bactivity%2Brecognition%2Busing%2Bsmartphones.zip",
        "archive_sha256": "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031",
        "inner_archive_sha256": "2045e435c955214b38145fb5fa00776c72814f01b203fec405152dac7d5bfeb0",
    },
}
TEXT_MEMBERS = {
    "amazon": "amazon_cells_labelled.txt",
    "imdb": "imdb_labelled.txt",
    "yelp": "yelp_labelled.txt",
}
CHANNELS = tuple(f"{measurement}_{axis}" for measurement in ("body_acc", "body_gyro", "total_acc") for axis in "xyz")
ACTIVITIES = ("WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS", "SITTING", "STANDING", "LAYING")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def fetch(dataset, cache):
    source = SOURCES[dataset]
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"{dataset}.zip"
    if path.exists():
        archive = path.read_bytes()
        require(digest(archive) == source["archive_sha256"], f"Cached archive hash mismatch: {path}")
        return archive
    with urlopen(source["url"], timeout=120) as response:
        archive = response.read()
    require(digest(archive) == source["archive_sha256"], f"Official archive hash mismatch: {dataset}")
    with tempfile.TemporaryDirectory(dir=cache, prefix=".stage-") as temporary:
        staged = Path(temporary) / path.name
        staged.write_bytes(archive)
        staged.replace(path)
    return archive


def array_digests(arrays):
    result = {}
    for name, source in sorted(arrays.items()):
        array = np.ascontiguousarray(source, dtype=source.dtype.newbyteorder("<"))
        identity = json.dumps([array.dtype.str, array.shape], separators=(",", ":")).encode("ascii")
        result[name] = digest(identity + b"\n" + array.tobytes())
    return result


def sentiment(archive):
    raw_rows = []
    member_hashes = {}
    with ZipFile(BytesIO(archive)) as source:
        for domain, filename in TEXT_MEMBERS.items():
            member = f"sentiment labelled sentences/{filename}"
            raw = source.read(member)
            member_hashes[member] = digest(raw)
            counts = Counter()
            for position, line in enumerate(raw.decode("utf-8").split("\n"), 1):
                if not line.strip():
                    continue
                sentence, label = line.rstrip("\r").rsplit("\t", 1)
                target = int(label)
                require(sentence.strip() and target in (0, 1), f"Invalid source record: {domain}:{position}")
                counts[target] += 1
                raw_rows.append((f"{domain}:{position:04d}", domain, target, sentence.strip()))
            require(counts == {0: 500, 1: 500}, f"Class counts changed: {domain}")

    by_text = defaultdict(list)
    for row in raw_rows:
        normalized = " ".join(unicodedata.normalize("NFKC", row[3]).casefold().split())
        by_text[normalized].append(row)

    by_stratum = defaultdict(list)
    dropped = []
    duplicate_groups = conflicting_groups = 0
    for matching in by_text.values():
        duplicate_groups += len(matching) > 1
        if len({row[2] for row in matching}) > 1:
            conflicting_groups += 1
            dropped.extend({"id": row[0], "reason": "conflicting_normalized_duplicate"} for row in matching)
            continue
        retained, *duplicates = matching
        by_stratum[retained[1], retained[2]].append(retained)
        dropped.extend({"id": row[0], "reason": "normalized_duplicate", "retained_id": retained[0]} for row in duplicates)

    partitions = {name: [] for name in ("train", "dev", "reserve")}
    strata = []
    for (domain, label), group in sorted(by_stratum.items()):
        rank = sorted(group, key=lambda row: digest(f"aieng-sentiment-v1/stratum/{domain}/{label}/{row[0]}".encode("ascii")))
        one_fifth = len(rank) // 5
        parts = rank[2 * one_fifth :], rank[:one_fifth], rank[one_fifth : 2 * one_fifth]
        for role, partition in zip(partitions, parts, strict=True):
            partitions[role].extend(partition)
        strata.append({"domain": domain, "label": label, "counts": dict(zip(partitions, map(len, parts), strict=True))})

    arrays, split_ids = {}, {}
    for role, items in partitions.items():
        ids, domains, labels, sentences = zip(*sorted(items), strict=True)
        split_ids[role] = list(ids)
        if role in ("train", "dev"):
            arrays.update({f"x_{role}": np.asarray(sentences, dtype=np.str_), f"y_{role}": np.asarray(labels, dtype="<i8"),
                           f"{role}_ids": np.asarray(ids, dtype=np.str_), f"{role}_domains": np.asarray(domains, dtype=np.str_)})

    union = set().union(*map(set, split_ids.values()))
    require(len(union) == sum(map(len, split_ids.values())) == len(raw_rows) - len(dropped), "Text split coverage or disjointness changed")
    return arrays, {
        "modality": "text",
        "input_contract": "1D NumPy Unicode sentences. No tokenizer, vocabulary or feature transform has been fitted.",
        "source_members_sha256": member_hashes,
        "source_rows": len(raw_rows),
        "label_map": {"0": "negative", "1": "positive"},
        "split_policy": "Rank each website × source label stratum by SHA-256 of aieng-sentiment-v1/stratum/<domain>/<label>/<source_id>. First floor(N/5) development, next floor(N/5) reserved, remainder training. Export source-ID order within each role.",
        "id_definition": "Website and one-based physical line number separated by a colon.",
        "duplicate_policy": "Global NFKC+casefold+whitespace normalization used solely to group exact text variants before splitting. Retain the first occurrence in Amazon/IMDb/Yelp order and source-file order, or remove the entire group if source labels conflict.",
        "duplicate_groups": duplicate_groups,
        "conflicting_duplicate_groups": conflicting_groups,
        "removed_rows": sorted(dropped, key=lambda row: row["id"]),
        "strata": strata,
        "sample_ids_by_partition": split_ids,
        "partition_counts": {role: len(ids) for role, ids in split_ids.items()},
        "reserve_policy": "Source records were decoded to create the label-stratified split. Only opaque source IDs of reserved records are published in the manifest. Reserved text and labels are omitted from the modeling NPZ.",
        "domain_reporting_note": "Amazon, IMDb and Yelp are reporting strata; this split includes all websites in each role and does not establish transfer to an unseen domain.",
    }


def har(archive):
    with ZipFile(BytesIO(archive)) as outer:
        inner = outer.read("UCI HAR Dataset.zip")
    require(digest(inner) == SOURCES["har"]["inner_archive_sha256"], "HAR nested archive hash changed")

    member_hashes = {}
    with ZipFile(BytesIO(inner)) as source:
        def load(member, dtype):
            require(member.startswith("train/"), "Only official training members can be opened")
            path = f"UCI HAR Dataset/{member}"
            raw = source.read(path)
            member_hashes[path] = digest(raw)
            return np.loadtxt(BytesIO(raw), dtype=dtype)

        labels = load("train/y_train.txt", "<i8") - 1
        groups = load("train/subject_train.txt", "<i8")
        measurements = [load(f"train/Inertial Signals/{channel}_train.txt", "<f4") for channel in CHANNELS]

    require(all(item.shape == (7352, 128) for item in measurements), "Unexpected HAR training signal dimensions")
    require(labels.shape == groups.shape == (7352,) and set(np.unique(labels)) == set(range(6)), "Unexpected HAR training labels")
    signals = np.stack(measurements, axis=2)
    require(np.isfinite(signals).all(), "Non-finite HAR training signal")
    participants = set(groups.tolist())
    require(len(participants) == 21 and participants <= set(range(1, 31)), "Unexpected official HAR training participants")
    ranking = sorted(participants, key=lambda person: digest(f"aieng-har-v1/participant/{person}".encode("ascii")))
    development = set(ranking[:5])
    dev_mask = np.isin(groups, sorted(development))
    grouped = {"train": ~dev_mask, "dev": dev_mask}
    ids = np.asarray([f"train:{ix:04d}" for ix in range(1, len(labels) + 1)], dtype=np.str_)
    arrays = {}
    for role, mask in grouped.items():
        require(set(np.unique(labels[mask])) == set(range(6)), f"All HAR classes must appear in {role}")
        arrays.update({f"x_{role}": signals[mask], f"y_{role}": labels[mask], f"{role}_ids": ids[mask], f"{role}_groups": groups[mask]})

    window_hashes = np.asarray([digest(np.ascontiguousarray(row, dtype="<f4").tobytes()) for row in signals])
    cross_split_duplicates = set(window_hashes[dev_mask]) & set(window_hashes[~dev_mask])
    require(not cross_split_duplicates, "Exact HAR signal windows occur on both sides of the subject split")
    return arrays, {
        "modality": "time_series",
        "input_contract": "N × 128 × 9 float32 official preprocessed inertial windows. No standardization has been fitted.",
        "source_members_sha256": member_hashes,
        "source_rows": 10299,
        "official_train_rows_opened": len(labels),
        "label_map": dict(enumerate(ACTIVITIES)),
        "channel_order": CHANNELS,
        "split_policy": "Rank the 21 official training participants by SHA-256 of aieng-har-v1/participant/<participant_id>. Hold the first five participants out for development and use the remaining 16 for training. Export official source-row order within each role.",
        "id_definition": "One-based row number in the official train partition, prefixed by train:.",
        "train_participants": sorted(participants - development),
        "dev_participants": sorted(development),
        "official_reserve_participants_by_complement": sorted(set(range(1, 31)) - participants),
        "sample_ids_by_partition": {role: ids[mask].tolist() for role, mask in grouped.items()},
        "partition_counts": {**{role: int(mask.sum()) for role, mask in grouped.items()}, "reserve": 10299 - len(labels)},
        "class_counts_by_partition": {role: np.bincount(labels[mask], minlength=6).tolist() for role, mask in grouped.items()},
        "exact_duplicate_windows_in_official_train": len(window_hashes) - len(set(window_hashes)),
        "exact_window_hashes_crossing_development_split": len(cross_split_duplicates),
        "reserve_policy": "The official test partition remains reserved. No official test member of the nested ZIP was opened. Test features, labels and row IDs are absent from the modeling input.",
        "dependence_note": "The source windows overlap by half and repeated windows from one participant are dependent. Groups are available for leakage-safe OOF fitting and participant-level reporting.",
    }


def prepare(dataset, output, cache):
    arrays, design = {"sentiment": sentiment, "har": har}[dataset](fetch(dataset, cache))
    payload = output / f"{dataset}.npz"
    manifest = output / f"{dataset}.manifest.json"
    output.mkdir(parents=True, exist_ok=True)
    expected = array_digests(arrays)
    if not payload.exists():
        with tempfile.TemporaryDirectory(dir=output, prefix=".stage-") as temporary:
            staged = Path(temporary) / payload.name
            np.savez_compressed(staged, **arrays)
            staged.replace(payload)
    with np.load(payload, allow_pickle=False) as artifact:
        require(array_digests(dict(artifact.items())) == expected, f"Prepared input differs from frozen design: {payload}")
    record = {
        "schema": "aieng-frozen-train-development-npz-v1",
        "source": SOURCES[dataset],
        "changes": "Parsing, label indexing where needed, fixed partitioning and detector-agnostic metadata. Source values remain otherwise intact except stripping outer whitespace in sentiment text.",
        **design,
        "payload": {"name": payload.name, "sha256": digest(payload.read_bytes()), "bytes": payload.stat().st_size,
                    "arrays": {name: {"dtype": value.dtype.str, "shape": list(value.shape), "sha256": expected[name]}
                               for name, value in sorted(arrays.items())}},
    }
    encoded = json.dumps(record, sort_keys=True, ensure_ascii=False, indent=2) + "\n"
    if manifest.exists():
        require(manifest.read_text(encoding="utf-8") == encoded, f"Archived manifest differs from verified design: {manifest}")
    else:
        with tempfile.TemporaryDirectory(dir=output, prefix=".stage-") as temporary:
            staged = Path(temporary) / manifest.name
            staged.write_text(encoded, encoding="utf-8", newline="\n")
            staged.replace(manifest)
    print(json.dumps({"dataset": dataset, "verified_payload": payload.name, "partition_counts": design["partition_counts"],
                      "bytes": payload.stat().st_size, "sha256": record["payload"]["sha256"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("sentiment", "har", "all"), default="all")
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--output", type=Path, default=HERE)
    options = parser.parse_args()
    selected = SOURCES if options.dataset == "all" else (options.dataset,)
    for dataset in selected:
        prepare(dataset, options.output, options.cache)


if __name__ == "__main__":
    main()
