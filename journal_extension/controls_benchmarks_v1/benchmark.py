"""Run the Bike Sharing and SciFact reproducibility commands."""

import argparse
from pathlib import Path
from subprocess import run
import sys


ROOT = Path(__file__).resolve().parent
STUDIES = {
    "bike": {
        "fixtures": "test_bike_fixture.py",
        "prepare": "prepare_bike.py",
        "archive_option": "--local-official-archive",
        "run": "run_bike.py",
        "verify": "verify_bike.py",
    },
    "scifact": {
        "fixtures": "test_fixture.py",
        "prepare": "scifact_source.py",
        "archive_option": "--archive",
        "run": "run_retrieval.py",
        "verify": "verify_retrieval.py",
    },
}


def commands():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)

    fixtures = actions.add_parser("fixtures", help="Test using artificial data and stored fixture predictions")
    fixtures.add_argument("study", choices=("all", *STUDIES), nargs="?", default="all")

    prepare = actions.add_parser("prepare", help="Validate the official archive and prepare the prescribed splits")
    prepare.add_argument("study", choices=STUDIES)
    prepare.add_argument("--out", type=Path, required=True)
    prepare.add_argument("--archive", type=Path, help="Local copy of the exact official archive")

    execute = actions.add_parser("run", help="Train Bike models or run SciFact lexical retrieval")
    execute.add_argument("study", choices=STUDIES)
    execute.add_argument("--inputs", type=Path, required=True)
    execute.add_argument("--out", type=Path, required=True)

    verify = actions.add_parser("verify", help="Independently verify a completed run and write its receipt")
    verify.add_argument("study", choices=STUDIES)
    verify.add_argument("--inputs", type=Path, required=True)
    verify.add_argument("--run", type=Path, required=True)
    return parser


def main():
    args = commands().parse_args()
    selected = STUDIES if args.study == "all" else (args.study,)
    for study in selected:
        action = args.action
        spec = STUDIES[study]
        invocation = [sys.executable, "-B", "-u", str(ROOT / study / spec[action])]
        if action == "prepare":
            invocation.extend(("--out", str(args.out)))
            if args.archive is not None:
                invocation.extend((spec["archive_option"], str(args.archive)))
        elif action == "run":
            invocation.extend(("--inputs", str(args.inputs), "--out", str(args.out)))
        elif action == "verify":
            invocation.extend(("--inputs", str(args.inputs), "--run", str(args.run)))
        outcome = run(invocation, check=False)
        if outcome.returncode:
            return outcome.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
