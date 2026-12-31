"""No line of the authors' code is in this repository, and the test says so rather than the README.

Three checks, all of them mechanical:

1. no directory named `vendor` anywhere: a copy of someone else's code inside our tree looks like ours until someone
   opens the directory, which is the worst kind of provenance;
2. every import out of `src/module/` resolves to the standard library, torch, numpy or this repository — anything else is
   either a dependency we did not declare or somebody else's module;
3. no module under `src/module/` points at the authors' repository, by URL or by path.

The claim "the code is ours" is the repository's central claim. A claim without a test is a hope.
"""
import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "src" / "module"

ALLOWED = {"torch", "numpy", "math", "dataclasses", "typing", "functools", "itertools", "collections", "warnings",
           "__future__", "model", "util", "engine", "artifacts", "report", "train", "pre_process_data", "oracle_tilt"}
# The layout move: the code lives in two packages under src/ now, so those are the names an import out of it uses.
ALLOWED = ALLOWED | {"module", "utils", "main"}


def module_imports(path):
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name.split(".")[0], node.lineno
        elif isinstance(node, ast.ImportFrom):
            if node.level:                      # a relative import stays inside this repository
                continue
            if node.module:
                yield node.module.split(".")[0], node.lineno


def test_no_vendor_directory():
    found_directories = [str(p) for p in ROOT.rglob("vendor") if p.is_dir() and ".git" not in p.parts]
    print(f"[provenance] vendor directories: {found_directories}")
    assert not found_directories, f"a vendored directory is back: {found_directories}. This repository's claim is that the code is ours."


def test_every_import_from_the_model_is_declared():
    offenders = []
    for path in MODEL.glob("*.py"):
        for module_name, line_number in module_imports(path):
            if module_name not in ALLOWED:
                offenders.append(f"{path.name}:{line_number} imports {module_name!r}")
    print(f"[provenance] imports checked: {len(list(MODEL.glob('*.py')))} modules, offenders {offenders}")
    assert not offenders, ("an import out of src/module/ is neither the standard library, torch, numpy nor ours: "
                           + "; ".join(offenders))


def test_the_model_does_not_point_at_anyone_elses_repository():
    forbidden_references = ("SYLan2019", "github.com/SYLan", "DSTFGCN.git", "site-packages/DSTFGCN")
    hits = []
    for path in list(MODEL.rglob("*.py")) + [ROOT / "README.md"]:
        contents = path.read_text()
        for reference in forbidden_references:
            if reference in contents and path.name != "PROVENANCE.md":
                hits.append(f"{path.name}: {reference}")
    print(f"[provenance] references to the authors' repository in code: {hits}")
    assert not hits, f"a module points at the authors' repository: {hits}"
