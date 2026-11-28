"""Freeze the official UCI Bike Sharing hourly input partitions."""

import argparse
import csv
from datetime import date
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile


HERE = Path(__file__).resolve().parent
LOCK_PATH = HERE / "PROTOCOL_LOCK.json"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def object_from(path):
    return json.loads(path.read_text(encoding="utf-8"))


def json_bytes(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def commit(path, payload):
    part = path.with_suffix(path.suffix + ".partial")
    part.write_bytes(payload)
    part.replace(path)


def source_release(path, lock):
    if path is None:
        request = Request(lock["source"]["archive"], headers={"User-Agent": "AIEng reproducibility benchmark/1.0"})
        with urlopen(request, timeout=60) as response:
            blob = response.read(2_000_000)
    else:
        blob = path.read_bytes()
    if sha256(blob).hexdigest() != lock["source"]["archive_sha256"]:
        raise ValueError("Official archive SHA-256 mismatch")
    with ZipFile(BytesIO(blob)) as bundle:
        hourly = bundle.read("hour.csv")
    if sha256(hourly).hexdigest() != lock["source"]["hourly_csv_sha256"]:
        raise ValueError("Official hour.csv SHA-256 mismatch")
    return hourly


def csv_content(fields, rows):
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def partition(hourly, lock):
    receipt = {}
    all_ids = []
    role_rows = {role: [] for role in lock["partitions"]}
    reader = csv.DictReader(StringIO(hourly.decode("utf-8-sig"), newline=""))
    for row in reader:
        identifier = int(row["instant"])
        day = date.fromisoformat(row["dteday"]).isoformat()
        if all_ids and identifier != all_ids[-1] + 1:
            raise ValueError("Source record IDs do not form a consecutive sequence")
        all_ids.append(identifier)
        if day < lock["partitions"]["development"]["start"]:
            role = "train"
        elif day < lock["partitions"]["reserve"]["start"]:
            role = "development"
        else:
            role = "reserve"
        limits = lock["partitions"][role]
        if not limits["start"] <= day < limits["stop_exclusive"]:
            raise ValueError("Source record is outside the frozen chronology")
        header_role = "reserve" if role == "reserve" else "modeling"
        role_rows[role].append({key: row[key] for key in lock["header"][header_role]})
    for role, rows in role_rows.items():
        bounds = lock["partitions"][role]
        dates = [row["dteday"] for row in rows]
        ids = [int(row["instant"]) for row in rows]
        if not dates or dates != sorted(dates):
            raise ValueError(f"Nonchronological or empty {role} partition")
        if (len(rows), len(set(dates)), ids[0], ids[-1]) != (
            bounds["rows"], bounds["days"], bounds["first_id"], bounds["last_id"]
        ):
            raise ValueError(f"Counts or identifier bounds changed for {role}")
        if role != "reserve":
            hour_keys = [(row["dteday"], int(row["hr"])) for row in rows]
            if len(set(hour_keys)) != len(rows) or hour_keys != sorted(hour_keys):
                raise ValueError("Repeated or unordered source hour")
        receipt[role] = {
            "dates": [dates[0], dates[-1]],
            "rows": len(rows),
            "days": len(set(dates)),
            "first_id": ids[0],
            "last_id": ids[-1],
        }
    return role_rows, receipt


def frozen_receipt(root, lock):
    receipt_path = root / "BIKE_INPUT_RECEIPT.json"
    receipt = object_from(receipt_path)
    names = {"train.csv", "development.csv", "reserve_ids.csv"}
    if (
        receipt["study"] != lock["study"]
        or receipt["protocol_sha256"] != digest(LOCK_PATH)
        or receipt["preparation_sha256"] != digest(Path(__file__))
        or set(receipt["payloads_sha256"]) != names
        or receipt["source_archive_sha256"] != lock["source"]["archive_sha256"]
        or receipt["source_hourly_csv_sha256"] != lock["source"]["hourly_csv_sha256"]
        or receipt["reserve_predictor_columns"] != []
        or receipt["reserve_target_columns"] != []
        or any(digest(root / name) != hash_value for name, hash_value in receipt["payloads_sha256"].items())
    ):
        raise ValueError("Invalid immutable partition receipt")
    return receipt


def prepare(root, archive):
    lock = object_from(LOCK_PATH)
    if (root / "BIKE_INPUT_RECEIPT.json").is_file():
        return frozen_receipt(root, lock)
    root.mkdir(parents=True, exist_ok=True)
    role_rows, split = partition(source_release(archive, lock), lock)
    outputs = {
        "train.csv": csv_content(lock["header"]["modeling"], role_rows["train"]),
        "development.csv": csv_content(lock["header"]["modeling"], role_rows["development"]),
        "reserve_ids.csv": csv_content(lock["header"]["reserve"], role_rows["reserve"]),
    }
    for name, content in outputs.items():
        commit(root / name, content)
    result = {
        "study": lock["study"],
        "protocol_sha256": digest(LOCK_PATH),
        "preparation_sha256": digest(Path(__file__)),
        "source_archive_sha256": lock["source"]["archive_sha256"],
        "source_hourly_csv_sha256": lock["source"]["hourly_csv_sha256"],
        "partitions": split,
        "payloads_sha256": {name: sha256(payload).hexdigest() for name, payload in outputs.items()},
        "reserve_predictor_columns": [],
        "reserve_target_columns": [],
    }
    commit(root / "BIKE_INPUT_RECEIPT.json", json_bytes(result))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--local-official-archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.out, args.local_official_archive), sort_keys=True), flush=True)
