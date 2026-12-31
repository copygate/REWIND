"""The rename changed names and nothing else, and this file is the proof.

`tests/rename_structure_before.json` holds every `.py` file of this repository
as it was before the identifiers were rewritten: the source parsed with `ast`
and every identifier replaced by one placeholder (names, arguments, function
and class names, attribute names, keyword names, import aliases, `global`
names, exception names), everything else left as it was. Operators, constants,
literal values, argument order, defaults, decorators, docstrings and the
structure of every statement are therefore still in it.

This test re-derives that text from the tree as it stands and compares. A
difference means the rewrite changed something a rename is not allowed to
touch: a default, a constant, an expression, an argument order, a docstring,
a removed line. It cannot be satisfied by editing the baseline, because the
baseline is the pre-rename tree and the whole claim is that the two agree.

Three string literals are part of the rename rather than data, because they
spell an attribute name that `getattr()` reaches: `"cfg"`, `"recent_rate"`,
`"fitted"` and `"last"`. They normalise together with the attribute names
they stand for, and `tests/README-rename.md` records the four sites.
"""
import ast
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BASELINE = Path(__file__).with_name("rename_structure_before.json")
# This checker and the provenance script postdate the rename, so they have no baseline to be compared with. Any
# file added later belongs in this set, with the reason; the test still fails on a file that disappeared.
SKIP = {"tests/test_rename_preserves_structure.py", "scripts/provenance_check.py"}

# Added by a later commit, not by the rename. Named one by one, with the commit that added it, so the
# file-set check keeps catching anything the rename itself might have added or dropped.
ADDED_AFTER_THE_RENAME = {"data/download.py"}          # the data commit: the array fetcher and checker

# both spellings normalise to the same placeholder: the string is a name, not data
STRING_ATTR_NAMES = {
    "cfg": "config",
    "recent_rate": "recent_match_rate",
    "fitted": "buffers_fitted",
    "last": "last_diagnostics",
}
STRING_ATTR_RENAMES = set(STRING_ATTR_NAMES) | set(STRING_ATTR_NAMES.values())


def normalize(source):
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            node.id = "_NAME"
        elif isinstance(node, ast.arg):
            node.arg = "_ARG"
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            node.name = "_FUNC"
        elif isinstance(node, ast.ClassDef):
            node.name = "_CLASS"
        elif isinstance(node, ast.Attribute):
            node.attr = "_ATTR"
        elif isinstance(node, ast.keyword):
            if node.arg is not None:
                node.arg = "_KW"
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                alias.name = "_IMPORT"
                if alias.asname is not None:
                    alias.asname = "_ALIAS"
        elif isinstance(node, ast.alias):
            if node.asname is not None:
                node.asname = "_ALIAS"
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            node.names = ["_SCOPE"] * len(node.names)
        elif isinstance(node, ast.ExceptHandler):
            if node.name:
                node.name = "_EXC"
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value in STRING_ATTR_RENAMES:
                node.value = "_STRING_ATTR"
    return ast.unparse(tree)


def files_now():
    return {str(p.relative_to(ROOT)) for p in sorted(ROOT.rglob("*.py"))
            if ".git" not in p.parts and str(p.relative_to(ROOT)) not in SKIP}


def test_the_file_set_is_the_one_that_was_renamed():
    baseline = json.loads(BASELINE.read_text())
    missing = sorted(set(baseline) - files_now())
    added = sorted(files_now() - set(baseline) - ADDED_AFTER_THE_RENAME)
    print(f"[rename] files in the baseline {len(baseline)}, now {len(files_now())}, missing {missing}, added {added}")
    assert not missing, f"these files disappeared in the rename: {missing}"
    assert not added, f"these files are new since the rename: {added}"


def test_every_file_has_the_same_structure_as_before_the_rename():
    baseline = json.loads(BASELINE.read_text())
    differing = {}
    for name, before in sorted(baseline.items()):
        after = normalize((ROOT / name).read_text(encoding="utf-8"))
        if after != before:
            differing[name] = (before, after)
    print(f"[rename] {len(baseline) - len(differing)} of {len(baseline)} files identical once identifiers are placeholders")
    if differing:
        for name, (before, after) in differing.items():
            print(f"\n--- {name} ---")
            import difflib
            print("".join(difflib.unified_diff(before.splitlines(True), after.splitlines(True), n=1))[:4000])
    assert not differing, ("the rewrite changed something other than identifiers in: " + ", ".join(sorted(differing)))
