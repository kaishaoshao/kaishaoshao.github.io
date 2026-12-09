"""Validate Triton Coral tutorial Markdown links, anchors, and coverage config."""

import json
from pathlib import Path
import re

from abi import CAPACITY, FRAME_SIZE
from access import select_cases
from suite import cases, coverage_case_ids

HERE = Path(__file__).resolve().parent


def markdown_prose(path):
    text = path.read_text(encoding="utf-8")
    if len(re.findall(r"^\s*```", text, re.M)) % 2:
        raise ValueError("unbalanced Markdown fences: " + str(path))
    return re.sub(r"```[\s\S]*?```", "", text)


def check_links(path):
    prose = re.sub(r"`[^`\n]*`", "", markdown_prose(path))
    for target in re.findall(r"\]\(([^)]+)\)", prose):
        if re.match(r"[a-z]+://", target):
            continue
        name, _, anchor = target.partition("#")
        destination = path.parent / name if name else path
        if not destination.exists():
            raise ValueError(f"broken relative link in {path.name}: {target}")
        if destination.is_dir() and not (destination / "README.md").exists():
            raise ValueError(f"directory link missing README.md in {path.name}: {target}")
        if anchor and destination.suffix == ".md":
            headings = re.findall(r"^#{1,6} (.+)$", markdown_prose(destination), re.M)
            anchors = {re.sub(r"[^\w\s-]", "", heading.lower()).replace(" ", "-") for heading in headings}
            if anchor not in anchors:
                raise ValueError(f"broken heading link in {path.name}: {target}")


def validate_docs(folder=HERE.parent):
    config = json.loads((folder / "examples" / "coverage_config.json").read_text(encoding="utf-8"))
    catalog = {case["id"]: case for case in cases()}
    gate = select_cases(catalog.values(), "S9", cumulative=True)
    if any(case["core_mask"] != 1 or "dma" in case["features"] for case in gate):
        raise ValueError("single-core coverage includes physical multi-core or tier DMA")
    gate_ids = {case["id"] for case in gate}
    coverage = {row[0]: coverage_case_ids(row) for row in config["single_core_coverage"]}
    pending = config["single_core_pending"]
    if len(coverage) != len(config["single_core_coverage"]) or set(coverage) != set(pending):
        raise ValueError("G9 pending coverage does not match the required rows")
    for name, required in coverage.items():
        if not set(required) <= gate_ids:
            raise ValueError("coverage case unavailable at single-core exit: " + name)
        if (not isinstance(pending[name], list) or
                any(not isinstance(item, str) or not item.strip() for item in pending[name])):
            raise ValueError("invalid pending list for coverage row: " + name)
    for api, case_ids in config["single_core_api_cases"].items():
        if not case_ids or not set(case_ids) <= gate_ids:
            raise ValueError("unknown single-core API case mapping: " + api)
    if set(CAPACITY) != {2, 3} or set(FRAME_SIZE) != {2, 3}:
        raise ValueError("unexpected ABI versions")

    md_files = [path for path in (folder / "README.md", folder / "setup.md") if path.exists()]
    md_files += sorted((folder / "tutorials").rglob("*.md"))
    for path in md_files:
        check_links(path)
    for extra in (folder.parent / "README.md", folder.parent / "AGENTS.md"):
        if extra.exists():
            check_links(extra)
    return {
        "docs": len(md_files),
        "cases": len(catalog),
        "coverage_rows": len(coverage),
        "consistent": True,
    }


if __name__ == "__main__":
    print(json.dumps(validate_docs(), ensure_ascii=False))
