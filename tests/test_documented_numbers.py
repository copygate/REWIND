"""The numbers the documents state about this tree are the tree's numbers.

Three of them were wrong on 31 December 2026, all in the same way: a sentence was written when it was true and the
tree moved underneath it. README.md said nineteen tests where there are twenty-four, docs/DESIGN.md said fifteen, and
both README.md and docs/PROVENANCE.md quoted 2,282 lines where the provenance script counts 2,595. Each is checkable
in one command and each was false, which is the failure this repository exists to avoid in its own prose.

The check is "if you state it, it has to be right". A document that drops the sentence has nothing to check and this
test passes, so the guard does not force a rewording; it only stops a stated number from going stale.
"""
import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def provenance_module():
    spec = importlib.util.spec_from_file_location("provenance_check", ROOT / "scripts" / "provenance_check.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def stated(pattern, text):
    match = re.search(pattern, text)
    return None if match is None else match.groups()


def test_the_stated_test_count_is_the_collected_test_count():
    collected = sum(len(re.findall(r"^def test_", path.read_text(), re.M))
                    for path in sorted((ROOT / "tests").glob("*.py")))
    assert collected > 0
    for name in ("README.md", "docs/DESIGN.md"):
        found = stated(r"(\d+) tests", (ROOT / name).read_text())
        if found is None:
            continue
        assert int(found[0]) == collected, (
            f"{name} says {found[0]} tests and this tree has {collected}. The sentence was true when it was written; "
            f"update it rather than leaving a number a reader can check and find wrong.")


def test_the_stated_provenance_counts_are_the_counts_the_script_computes():
    script = provenance_module()
    files = [path for path in sorted(ROOT.rglob("*.py"))
             if ".git" not in path.parts and path.name != "provenance_check.py"]
    lines = sum(len(script.normalise(path, 12)) for path in files)
    readme = (ROOT / "README.md").read_text()
    provenance = (ROOT / "docs" / "PROVENANCE.md").read_text()
    stated_lines = stated(r"\(([\d,]+) lines here\)", readme)
    if stated_lines is not None:
        assert int(stated_lines[0].replace(",", "")) == lines, (
            f"README.md says {stated_lines[0]} normalised lines here and scripts/provenance_check.py counts {lines}")
    stated_files = stated(r"(\d+) files and ([\d,]+) lines here", provenance)
    if stated_files is not None:
        assert int(stated_files[0]) == len(files), f"PROVENANCE.md says {stated_files[0]} files and there are {len(files)}"
        assert int(stated_files[1].replace(",", "")) == lines, (
            f"PROVENANCE.md says {stated_files[1]} lines and the script counts {lines}")


def test_every_document_a_file_points_at_exists():
    """A docstring that sends a reader to a file which is not in the tree is a claim with nothing behind it.

    Two were: the MAPE docstring in `src/utils/util.py` cited a "mape-definition" note and `src/module/REWIND.py`
    cited a "repeat-gate-design" note for the falsifier. Neither file has ever been in this repository.
    """
    pattern = re.compile(r"docs/[A-Za-z0-9._-]+\.md")
    missing = []
    for path in sorted(list(ROOT.rglob("*.py")) + list(ROOT.rglob("*.md"))):
        if ".git" in path.parts:
            continue
        for reference in set(pattern.findall(path.read_text())):
            if not (ROOT / reference).exists():
                missing.append(f"{path.relative_to(ROOT)} -> {reference}")
    assert not missing, "documents cited but not present:\n" + "\n".join(sorted(set(missing)))
