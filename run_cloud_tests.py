"""Run the Amplify AE / Toshiba SQBM+ tests with tokens read from the local key file.

    python run_cloud_tests.py --check     # offline: find the keys, build and convert, send nothing
    python run_cloud_tests.py             # first contact: 2 instances of N=10, 1 s per job (8 jobs)
    python run_cloud_tests.py --full      # all N=10/15/20 instances, 2 s per job (96 jobs)

Tokens are read from ../secret_keys/fixstartsamplify (or --keys), placed in the
environment of this process only, and never printed. Extra arguments are passed
on to pilot_ising.py and override the defaults above.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PREFIXES = {"AE/": "AMPLIFY_AE_TOKEN", "SQBM+2/": "SQBM_TOKEN"}  # "SE/" (Scheduling Engine) is not used here


def load_keys(path: Path) -> list[str]:
    if not path.is_file():
        raise SystemExit(f"key file not found: {path}  (use --keys PATH)")
    found = []
    for line in path.read_text(encoding="utf-8").splitlines():
        match = re.search(r"[A-Za-z0-9/_+\-]{30,}", line)
        if not match:
            continue
        token = match.group()
        for prefix, variable in PREFIXES.items():
            if token.startswith(prefix):
                os.environ[variable] = token
                found.append(variable)
    return found


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                allow_abbrev=False)
    p.add_argument("--keys", default=str(ROOT.parent / "secret_keys" / "fixstartsamplify"))
    p.add_argument("--check", action="store_true")
    p.add_argument("--full", action="store_true")
    args, extra = p.parse_known_args()

    found = load_keys(Path(args.keys).expanduser())
    print("keys found:", ", ".join(found) or "none")
    missing = [v for v in PREFIXES.values() if v not in found]
    if missing:
        raise SystemExit("missing in the key file: " + ", ".join(missing))

    if args.full:
        options = ["--solvers", "ae", "sqbm", "--sizes", "10", "15", "20", "--time-ms", "2000"]
    else:
        options = ["--solvers", "ae", "ae-qubo", "sqbm", "sqbm-qplib", "--sizes", "10",
                   "--limit", "2", "--time-ms", "1000"]
    if args.check:
        options += ["--dry-run"]

    import pilot_ising
    sys.argv = ["pilot_ising.py", *options, *extra]
    pilot_ising.main()


if __name__ == "__main__":
    main()
