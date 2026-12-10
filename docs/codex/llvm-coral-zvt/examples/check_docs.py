"""Validate relative links, anchors and fences in the LLVM Coral Zvt tutorial."""

import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def prose(path):
    text = path.read_text(encoding="utf-8")
    if len(re.findall(r"^\s*```", text, re.M)) % 2:
        raise ValueError("unbalanced fences: " + str(path))
    return re.sub(r"```[\s\S]*?```", "", text)


def anchors(path):
    out = set()
    for heading in re.findall(r"^#{1,6} (.+)$", prose(path), re.M):
        out.add(re.sub(r"[^\w\s-]", "", heading.lower()).replace(" ", "-"))
    return out


def validate():
    files = [ROOT / "README.md", ROOT / "tutorial.md", ROOT / "build.md"]
    files += sorted((ROOT / "chapters").rglob("*.md"))
    for path in files:
        body = re.sub(r"`[^`\n]*`", "", prose(path))
        for target in re.findall(r"\]\(([^)]+)\)", body):
            if re.match(r"[a-z]+://", target):
                continue
            name, _, anchor = target.partition("#")
            dest = path.parent / name if name else path
            if not dest.exists():
                raise ValueError(f"broken link in {path.name}: {target}")
            if anchor and dest.suffix == ".md" and anchor not in anchors(dest):
                raise ValueError(f"broken anchor in {path.name}: {target}")
    return {"docs": len(files), "consistent": True}


if __name__ == "__main__":
    print(json.dumps(validate(), ensure_ascii=False))
