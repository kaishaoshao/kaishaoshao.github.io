#!/usr/bin/env python3
"""Check tutorial structure, invariants, and inputs, without claiming compiler support."""

import ast
from pathlib import Path
import re
import unicodedata
from urllib.parse import unquote


ROOT = Path(__file__).resolve().parent.parent
CHAPTERS = ROOT / "chapters"
FENCED_CODE = re.compile(
    r"^([ ]{0,3})```([^\n]*)\n(.*?)^\1```[ \t]*$", re.M | re.S
)
LABEL = re.compile(r"\[(L(\d{2})\.(\d+))[^\]]*\]\(([^)]+)\)")
BARE_LESSON = re.compile(r"\bL(\d{2})\.(\d+)\b")
RETIRED = {"architecture.md", "design.md", "plan.md", "tasks.md"}
RETIRED_MENTION = re.compile(r"\b(?:architecture|design|plan|tasks)\.md\b|`design`")

CHAPTER_COUNT = 10
STAGES = ["L%02d" % index for index in range(CHAPTER_COUNT)]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def code_blocks(text):
    return [(language, body) for _, language, body in FENCED_CODE.findall(text)]


def anchors(path):
    text = FENCED_CODE.sub("", path.read_text(encoding="utf-8"))
    result = set(re.findall(r'<a\s+(?:id|name)="([^"]+)"', text))
    counts = {}
    for heading in re.findall(r"^#{1,6}\s+(.+?)\s*#*$", text, re.M):
        slug = "".join(
            char for char in heading.lower()
            if char in " _-" or unicodedata.category(char)[0] in "LN"
        ).replace(" ", "-")
        count = counts.get(slug, 0)
        result.add(slug if count == 0 else f"{slug}-{count}")
        counts[slug] = count + 1
    return result


def footer_targets(path):
    footer = path.read_text(encoding="utf-8").strip().splitlines()[-1]
    links = re.findall(r"\]\(([^)]+)\)", footer)
    return [(path.parent / link.split("#", 1)[0]).resolve() for link in links]


def check_book():
    cover = ROOT / "tutorial.md"
    contents = cover.read_text(encoding="utf-8").split("## 全书目录", 1)[1].split("## 序章", 1)[0]
    chapter_links = re.findall(r"^### \[(第 (\d+) 章 [^\]]+)\]\((chapters/[^)]+\.md)\)", contents, re.M)
    require(chapter_links, "no chapter links in the book table of contents")
    require(len(chapter_links) == CHAPTER_COUNT,
            f"expected {CHAPTER_COUNT} chapters, found {len(chapter_links)}")

    chapters = []
    lessons = []
    all_pages = []
    for position, (title, chapter_no, target) in enumerate(chapter_links):
        require(int(chapter_no) == position, f"chapter number out of order: {title}")
        index = ROOT / target
        require(index.name == "README.md", f"chapter index must be README.md: {index}")
        require(re.match(rf"^{position:02d}-", index.parent.name),
                f"chapter directory must be numbered {position:02d}: {index.parent.name}")
        index_text = index.read_text(encoding="utf-8")
        require(index_text.startswith(f"# {title}\n"), f"chapter title mismatch: {index}")
        chapter_contents = index_text.split("## 本章目录\n", 1)[1].split("\n## ", 1)[0]
        lesson_links = re.findall(r"^- \[([^\]]+)\]\(([^)]+)\)$", chapter_contents, re.M)
        require(lesson_links, f"no lessons in the chapter table of contents: {index}")
        chapters.append(index)
        all_pages.append(index)
        numbering = []
        for label, relative in lesson_links:
            page = (index.parent / relative).resolve()
            require(page.read_text(encoding="utf-8").startswith(f"# {label}\n"),
                    f"lesson title mismatch: {page}")
            lessons.append((page, index))
            all_pages.append(page)
            identifier = re.match(r"L(\d{2})\.(\d+) ", label)
            require(identifier, f"lesson label must start with Lxx.y: {label}")
            require(int(identifier[1]) == position, f"lesson ID must match chapter number: {label}")
            numbering.append(int(identifier[2]))
        require(numbering == list(range(1, len(numbering) + 1)),
                f"lesson numbers must start at 1 and be contiguous in {index}")

    cover_links = [(ROOT / path) for path in re.findall(r"\]\((chapters/[^)]+\.md)\)", contents)]
    require(cover_links == all_pages, "book table of contents out of order")
    require(len(all_pages) == len(set(all_pages)) and set(all_pages) == set(CHAPTERS.rglob("*.md")),
            "all chapter and lesson files must appear once in the book")

    for position, index in enumerate(chapters):
        following = [chapters[position + 1]] if position + 1 < len(chapters) else []
        previous = [chapters[position - 1]] if position else []
        require(footer_targets(index) == [*previous, cover, *following],
                f"incorrect chapter navigation: {index}")
    for position, (page, index) in enumerate(lessons):
        previous = lessons[position - 1][0] if position else cover
        following = lessons[position + 1][0] if position + 1 < len(lessons) else cover
        require(footer_targets(page) == [previous, index, following],
                f"incorrect lesson navigation: {page}")
    return chapters, lessons


def check_labels_and_prose(lessons):
    """Verify inline Lxx.y links, bare Lxx.y IDs, retired doc mentions, and section hygiene."""
    where = {}
    valid_ids = set()
    for page, index in lessons:
        chapter = int(index.parent.name[:2])
        step = int(page.name[:2])
        where[page.resolve()] = (chapter, step)
        valid_ids.add((chapter, step))

    for path in [*sorted(CHAPTERS.rglob("*.md")), *sorted(ROOT.glob("*.md"))]:
        here = path.parent
        raw = path.read_text(encoding="utf-8")
        prose = FENCED_CODE.sub("", raw)

        for label, chapter, step, target in LABEL.findall(prose):
            name = target.partition("#")[0]
            if not name:
                continue
            destination = (here / name).resolve()
            if destination not in where:
                continue
            actual = where[destination]
            require((int(chapter), int(step)) == actual,
                    f"label {label} points at L%02d.%d: {path.relative_to(ROOT)}" % actual)

        for chapter, step in BARE_LESSON.findall(prose):
            require((int(chapter), int(step)) in valid_ids,
                    f"non-existent lesson L{chapter}.{step} referenced in {path.relative_to(ROOT)}")

        if path.name != "AGENTS.md":
            require(not RETIRED_MENTION.search(prose),
                    f"retired document mentioned in {path.relative_to(ROOT)}")

        if path.resolve() in where:
            headings = [h.strip() for h in re.findall(r"^##\s+(.+?)\s*$", prose, re.M)]
            duplicates = sorted({h for h in headings if headings.count(h) > 1})
            require(not duplicates,
                    f"duplicate H2 headings {duplicates} in {path.relative_to(ROOT)}")
            require(headings, f"lesson has no H2 sections: {path.relative_to(ROOT)}")
            require("反例" in prose,
                    f"lesson missing 反例 discussion: {path.relative_to(ROOT)}")


def check_orphan_examples():
    """Every file under examples/ must be mentioned in docs or by a sibling file."""
    docs = [*ROOT.glob("*.md"), *CHAPTERS.rglob("*.md")]
    blob = "\n".join(path.read_text(encoding="utf-8") for path in docs)
    for path in sorted((ROOT / "examples").rglob("*")):
        if not path.is_file() or path.name == "README.md":
            continue
        if "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        rel = path.relative_to(ROOT).as_posix()
        if rel in blob or path.name in blob:
            continue
        siblings = "\n".join(
            other.read_text(encoding="utf-8", errors="replace")
            for other in path.parent.glob("*") if other.is_file() and other != path)
        require(path.name in siblings, f"orphan example file: {rel}")


def check_handoffs(chapters, lessons):
    """Each chapter except the last must hand off to the next chapter's first lesson."""
    for position, index in enumerate(chapters[:-1]):
        pages = [page for page, owner in lessons if owner == index]
        require(pages, f"chapter has no lessons: {index}")
        last = pages[-1]
        next_dir = chapters[position + 1].parent.name
        require(f"](../{next_dir}/" in last.read_text(encoding="utf-8"),
                f"missing handoff to {next_dir} at end of {last.name}")


def main():
    documents = [*sorted(ROOT.glob("*.md")), *sorted(CHAPTERS.rglob("*.md")), ROOT.parent / "README.md"]
    link_count = 0
    for path in documents:
        text = path.read_text(encoding="utf-8")
        prose = FENCED_CODE.sub("", text)
        require(not re.search(r"^[ ]{0,3}```", prose, re.M),
                f"unbalanced fences: {path}")
        prose_lines = prose.split("\n")
        for index, line in enumerate(prose_lines):
            if line.strip() != "---" or index == 0:
                continue
            previous = prose_lines[index - 1]
            require(not previous.strip() or previous.lstrip().startswith(("#", "|", ">", "-", "*")),
                    f"'---' needs a blank line before it: {path.relative_to(ROOT)}")
        for target in re.findall(r"\]\(([^)]+)\)", FENCED_CODE.sub("", text)):
            if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", target):
                continue
            name, _, anchor = unquote(target).partition("#")
            if ROOT in path.parents:
                require(name.rsplit("/", 1)[-1] not in RETIRED,
                        f"retired page referenced: {path.name}: {target}")
            destination = (path.parent / name).resolve() if name else path
            require(destination.exists(), f"missing link: {path.name}: {target}")
            if anchor and destination.suffix == ".md":
                require(anchor in anchors(destination), f"missing anchor: {path.name}: {target}")
            link_count += 1

    chapters, lessons = check_book()
    check_orphan_examples()
    check_handoffs(chapters, lessons)
    check_labels_and_prose(lessons)

    cover = (ROOT / "tutorial.md").read_text(encoding="utf-8")
    for stage in STAGES:
        require(stage in cover, f"tutorial must mention stage {stage}")

    l01 = next(index for index in chapters if index.parent.name.startswith("01-")).parent
    l01_text = "\n".join(path.read_text(encoding="utf-8") for path in sorted(l01.glob("*.md")))
    displayed = [body for language, body in code_blocks(l01_text) if language == "cpp"]
    fixture = (ROOT / "examples/l01/attributes.hip").read_text(encoding="utf-8").strip()
    require(displayed and displayed[0].strip() == fixture, "attributes.hip and displayed source differ")
    require("plain_host" in fixture, "attributes.hip must include a plain host function for specificity")
    for language, command in code_blocks(l01_text):
        if language == "bash" and "-target-abi lp64d" in command:
            require("-target-feature +d" in command, "lp64d observation must enable D")
    require("-march=rv64imafd" not in l01_text, "standard baseline must not silently enable A")

    l01_fixtures = {path.name for path in (ROOT / "examples/l01").glob("*.hip")}
    require(l01_fixtures == {"attributes.hip", "device_syntax_probe.hip", "illegal-host-call.hip",
                             "illegal-device-call.hip", "launch-ast.hip"}, "unexpected L01 fixture set")
    l03_fixtures = {path.name for path in (ROOT / "examples/l03").iterdir() if path.is_file()}
    require(l03_fixtures == {"store42.hip", "check_store42.S", "kernel_wrapper.cpp",
                             "host_store42.cpp", "build-00.sh", "run-sim.sh"},
            "unexpected L03 fixture set")
    expected_companion = [
        "examples/include/hip/hip_runtime.h",
        "examples/include/vortex-device-cxx/cstddef",
        "examples/include/vortex-device-cxx/cstdint",
        "examples/include/vortex_hip_device_runtime.h",
        "examples/include/vortex_fatbin_format.h",
        "examples/l02/xvortex-mc.s",
        "examples/l02/xvortex-intrinsics.ll",
        "examples/l04/divergence-diamond.ll",
        "examples/l04/divergence-nested-ipdom.ll",
        "examples/l04/divergence-loop-break.ll",
        "examples/l05/split-bundle.mir",
        "examples/l05/noinline-device-call.ll",
        "examples/l05/select-fp-zicond.ll",
        "examples/l06/shared-lmem.ll",
        "examples/l06/barrier-order.ll",
        "examples/l06/atomics-dual.ll",
        "examples/l06/warp-vote.ll",
        "examples/l06/build_simt_libm.sh",
        "examples/l07/CMakeLists.txt",
        "examples/l07/hip_vortex.cpp",
        "examples/l07/pack_vxfatbin.py",
        "examples/l07/test_runtime_unit.cpp",
        "examples/l07/vecadd_e2e.hip",
        "examples/l08/debug_pipeline.sh",
        "examples/l08/trace_correlate.py",
        "examples/l09/run_suite.py",
        "examples/verify_frontends.py",
    ]
    for rel in expected_companion:
        require((ROOT / rel).is_file(), f"missing companion example file: {rel}")
    for path in sorted((ROOT / "examples").rglob("*.py")):
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

    print(f"PASS: {len(documents)} documents, {link_count} local links/anchors")
    print(f"PASS: {len(chapters)} chapters, {len(lessons)} lessons, chapter == directory == stage")
    print("PASS: inline/bare Lxx.y labels, retired doc guard, unique headings, and 反例 coverage")
    print("PASS: no orphan example files; every chapter hands off to the next")
    print("PASS: L01-L09 companion fixtures, D/ABI observation options, Python syntax")
    print("Scope: static document/input checks; no compiler build or GPU execution.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, IndexError) as error:
        raise SystemExit(f"FAIL: {error}")
