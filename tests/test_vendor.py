"""The backbone has not drifted from the pin.

The pin is per class, not per file, because the layout split moved the classes between modules: PROVENANCE.json
records the sha256 of each class's source as it stood before the split, and this test re-extracts every class from
model/*.py and compares. It fails on an edit to the model, which is the point: the backbone is the published
architecture, and a change to it is a change to what the paper describes.
"""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "model"


def _class_hashes(path):
    src = path.read_text()
    tree = ast.parse(src)
    lines = src.splitlines(keepends=True)
    return {n.name: hashlib.sha256("".join(lines[n.lineno - 1: n.end_lineno]).encode()).hexdigest()
            for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))}


def test_every_backbone_class_matches_the_pin():
    pin = json.loads((MODEL / "PROVENANCE.json").read_text())["classes"]
    found = {}
    for path in MODEL.glob("*.py"):
        if path.name in ("__init__.py", "ReGFormer.py"):
            continue
        found.update(_class_hashes(path))
    missing = sorted(set(pin) - set(found))
    drifted = {name: (pin[name], found[name]) for name in pin if name in found and found[name] != pin[name]}
    print(f"[vendor] pinned {len(pin)} classes, found {len(found)}, missing {missing}, drifted {sorted(drifted)}")
    assert not missing, f"a pinned class is gone: {missing}"
    assert not drifted, (f"drifted from the pin: {sorted(drifted)}. A change to the backbone is a change to the model "
                         f"the paper describes, not a refactor.")
