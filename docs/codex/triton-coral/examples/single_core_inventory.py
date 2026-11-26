"""List pinned triton.language exports and their registered core0 test cases."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def make_inventory(commit, exports, mappings):
    names = set(exports)
    unknown = sorted(mappings.keys() - names)
    if unknown:
        raise ValueError("registered API missing from pinned frontend: " + ", ".join(unknown))
    return {
        "scope": "frontend-inventory",
        "triton_commit": commit,
        "apis": [
            {"name": name, "case_ids": mappings.get(name, []),
             "status": "registered" if name in mappings else "pending"}
            for name in sorted(names)
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True, help="Triton checkout for the active Python")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    repo = args.repo.resolve()

    import triton.language as tl

    source = (repo / "python/triton/language/__init__.py").resolve()
    if Path(tl.__file__).resolve() != source:
        raise ValueError(f"Python imported {tl.__file__}, expected {source}")
    commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    unchanged = subprocess.run(["git", "-C", str(repo), "diff", "--quiet", commit, "--",
                                "python/triton/language"], check=False)
    if unchanged.returncode:
        raise ValueError("cannot verify pinned language sources against " + commit)
    plan = json.loads((HERE / "coverage_config.json").read_text(encoding="utf-8"))
    report = make_inventory(commit, tl.__all__, plan["single_core_api_cases"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    registered = sum(api["status"] == "registered" for api in report["apis"])
    print(f"FRONTEND INVENTORY: {registered}/{len(report['apis'])} names have registered core0 cases")


if __name__ == "__main__":
    try:
        main()
    except (ImportError, KeyError, OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"FAIL: {error}")
