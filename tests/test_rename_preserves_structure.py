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

Two things about the comparison, both of them forced by later commits and both
of them visible in this file rather than hidden in a regenerated baseline.

**The baseline is keyed by path and matched by basename.** Its paths are the
paths the files had when they were renamed (`train.py`, `model/REWIND.py`,
`util.py`); the tree has since moved into `src/` (`src/main.py`,
`src/module/REWIND.py`, `src/utils/util.py`). Keying by path would report every
moved file as missing and every new path as added, which says nothing about the
rename. A file's content does not depend on where it sits, so each baseline
entry is matched to the file that now carries its basename. That is only sound
while a basename is unique in the tree, so `files_now` fails if one collides:
with two `__init__.py` files there would be no way to say which one a baseline
entry meant. (That is why `src/utils/` is a namespace package.)

**The layout move is undone, by the patterns below, before the comparison.**
A move into packages cannot leave the files byte-identical: an import of `util`
becomes an import of `utils.util`, `from model.X import Y` becomes
`from module.X import Y`, and the usage lines in the docstrings name the file's
new path. Those are the only differences the move is allowed to make, so they
are declared here as patterns and applied backwards to the file as it stands.
Anything the move changed that is not declared here still fails the test, and a
pattern that matches nothing in the tree fails it too, so this list cannot go
stale without the suite saying so.
"""
import ast
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE = Path(__file__).with_name("rename_structure_before.json")
# This checker and the provenance script postdate the rename, so they have no baseline to be compared with. Any
# file added later belongs in this set, with the reason; the test still fails on a file that disappeared.
SKIP = {"test_rename_preserves_structure.py", "provenance_check.py"}

# Added by later commits, not by the rename. Named one by one, with the commit that added it, so the
# file-set check keeps catching anything the rename itself might have added or dropped.
ADDED_AFTER_THE_RENAME = {"download.py",         # the data commit: the array fetcher and checker
                           "test_end_to_end.py",      # the integration test: the chain from array to verdict
                           "test_smoke_and_report_refusals.py"}  # the refusals the falsifier needed after the audit

# both spellings normalise to the same placeholder: the string is a name, not data
STRING_ATTR_NAMES = {
    "cfg": "config",
    "recent_rate": "recent_match_rate",
    "fitted": "buffers_fitted",
    "last": "last_diagnostics",
}
STRING_ATTR_RENAMES = set(STRING_ATTR_NAMES) | set(STRING_ATTR_NAMES.values())

# The layout move, applied backwards: current spelling -> the spelling the baseline recorded. Each pattern must
# match at least once in the tree, and the ones that cannot be expressed as a rewrite are removed per file below.
UNDO_THE_MOVE = (
    (r"\bfrom utils import (\w+)", r"import \1"),          # a submodule of the package was a top-level module
    (r"\bfrom utils\.(\w+) import", r"from \1 import"),    # a symbol out of one of those modules
    (r"\bfrom module\.", "from model."),                   # model/ is now the package module/
    (r"\bfrom main import", "from train import"),          # train.py is now the entry point src/main.py
    (r"\bimport main as", "import train as"),
    (r"src/utils/(\w+)\.py", r"\1.py"),                    # the usage lines in the module docstrings
    (r"src/main\.py", "train.py"),
    (r"src/module/", "model/"),
    (r'ROOT / "src" / "module"', 'ROOT / "model"'),
)
# The move also renamed the entry point: `train.py` is `src/main.py`, the name the layout gives it.
RENAMED_BY_THE_MOVE = {"train.py": "main.py"}
# Lines the move added, by basename: code that did not exist before it and cannot be rewritten into the baseline.
ADDED_BY_THE_MOVE = {
    # run as a script from the repository root, `python src/utils/report.py` has src/ on its path; as a module it
    # does not need this. The same two lines are in oracle_tilt.py, which also had to start importing sys and Path.
    "report.py": ('if __package__ in (None, ""):            # run as a script: put src/ on the path so the package imports resolve\n'
                  '    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))\n\n',),
    "oracle_tilt.py": ("import sys\n", "from pathlib import Path\n",
                       'if __package__ in (None, ""):            # run as a script: put src/ on the path so the package imports resolve\n'
                       '    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))\n\n'),
    # the two packages the code now lives in, added to the import whitelist on their own line rather than by
    # rewriting the line the baseline holds
    "test_no_borrowed_code.py": ('ALLOWED = ALLOWED | {"module", "utils", "main"}\n',),
}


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


def unmove(source, basename):
    """The file as the rename left it: the layout move's declared edits taken back out."""
    for added in ADDED_BY_THE_MOVE.get(basename, ()):
        source = source.replace(added, "", 1)
    for pattern, replacement in UNDO_THE_MOVE:
        source = re.sub(pattern, replacement, source)
    return source


def files_now():
    """{basename: path relative to the root}, for every `.py` file that is not this checker or the script."""
    found = {}
    for path in sorted(ROOT.rglob("*.py")):
        if ".git" in path.parts:
            continue
        if path.name in SKIP:
            continue
        relative = str(path.relative_to(ROOT))
        assert path.name not in found, (
            f"two files share the basename {path.name!r} ({found[path.name]} and {relative}); the baseline is "
            "matched by basename, so the mapping would be ambiguous")
        found[path.name] = relative
    return found


def baseline_by_basename():
    """{basename now: (path in the baseline, baseline text)}, with the one file the move renamed mapped forward."""
    entries = {}
    for name, body in json.loads(BASELINE.read_text()).items():
        basename = Path(name).name
        entries[RENAMED_BY_THE_MOVE.get(basename, basename)] = (name, body)
    return entries


def test_the_file_set_is_the_one_that_was_renamed():
    baseline = baseline_by_basename()
    now = files_now()
    missing = sorted(set(baseline) - set(now))
    added = sorted(set(now) - set(baseline) - ADDED_AFTER_THE_RENAME)
    print(f"[rename] files in the baseline {len(baseline)}, now {len(now)}, missing {missing}, added {added}")
    assert not missing, f"these files disappeared in the rename: {missing}"
    assert not added, f"these files are new since the rename: {added}"


def test_every_file_has_the_same_structure_as_before_the_rename():
    baseline = baseline_by_basename()
    now = files_now()
    sources = {basename: (ROOT / now[basename]).read_text(encoding="utf-8") for basename in baseline}
    for pattern, _ in UNDO_THE_MOVE:
        hits = sum(len(re.findall(pattern, source)) for source in sources.values())
        assert hits, f"the layout-move pattern {pattern!r} matches nothing, so it is stale: remove it or fix it"
    differing = {}
    for basename, (before_path, before) in sorted(baseline.items()):
        after = normalize(unmove(sources[basename], basename))
        if after != before:
            differing[f"{before_path} -> {now[basename]}"] = (before, after)
    print(f"[rename] {len(baseline) - len(differing)} of {len(baseline)} files identical once identifiers are placeholders")
    if differing:
        for name, (before, after) in differing.items():
            print(f"\n--- {name} ---")
            import difflib
            print("".join(difflib.unified_diff(before.splitlines(True), after.splitlines(True), n=1))[:4000])
    assert not differing, ("the rewrite changed something other than identifiers in: " + ", ".join(sorted(differing)))
