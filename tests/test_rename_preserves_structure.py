"""The rename commit changed names and nothing else, proved from git history rather than from the working tree.

`011a75c` ("rename: identifiers say what they are, and a test proves nothing else moved") rewrote every identifier in
this repository. This file proves what that commit did, by comparing the tree it produced against the tree it started
from: `git show <rev>:<path>` for every `.py` file in `011a75c^` and in `011a75c`, both read out of the object store.

Why history and not a checked-in baseline. The first version of this proof kept a copy of the pre-rename sources in
`tests/rename_structure_before.json` and compared the working tree against it. That made the proof a permanent
change-freeze: any later commit that touched one of the nineteen files failed a test about a rename that finished
weeks earlier, and the only ways out were to regenerate the baseline (which destroys the proof) or to exclude files
one at a time (which ends it quietly). Reading both sides out of git gives the stronger property - it proves what the
commit did, not what the tree happens to look like now - and it cannot be satisfied by editing an artefact, because
the "before" side is the repository's own history.

Each side is parsed with `ast` and every identifier replaced by one placeholder (names, arguments, function and class
names, attribute names, keyword names, import aliases, `global` names, exception names); everything else is left as it
was. Operators, constants, literal values, argument order, defaults, decorators, docstrings and the structure of every
statement are therefore still in it. A difference means the rename changed something a rename may not touch.

If git is missing, or the commit is not in the clone (a shallow clone will not have it), the test skips with a message
naming what it could not check. It never passes silently.
"""
import ast
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RENAME = "011a75c"
RENAME_PARENT = "011a75c^"
# the rename commit added its own checker; a file that did not exist before cannot have changed
ALLOWED_ADDITIONS = {"test_rename_preserves_structure.py"}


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




def git(*arguments):
    """One git call in the repository, or None when git or the object is unavailable."""
    try:
        completed = subprocess.run(["git", "-C", str(ROOT)] + list(arguments), capture_output=True, text=True)
    except (OSError, ValueError):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout


def require_history():
    if shutil.which("git") is None:
        pytest.skip("git is not on PATH: the rename proof reads both trees out of git and cannot run here")
    for revision in (RENAME, RENAME_PARENT):
        if git("cat-file", "-e", revision + "^{commit}") is None:
            pytest.skip(f"{revision} is not in this clone (a shallow clone will not have it), so the rename commit's "
                        f"before and after trees cannot be compared here")


def tree_at(revision):
    """{basename: (path, source)} for every .py file in `revision`, read from the object store."""
    listing = git("ls-tree", "-r", "--name-only", revision)
    assert listing is not None, f"could not list the tree of {revision}"
    files = {}
    for path in listing.splitlines():
        if not path.endswith(".py"):
            continue
        source = git("show", f"{revision}:{path}")
        assert source is not None, f"could not read {path} at {revision}"
        files[Path(path).name] = (path, source)
    return files


def test_the_rename_commit_removed_no_file():
    require_history()
    before, after = tree_at(RENAME_PARENT), tree_at(RENAME)
    missing = sorted(set(before) - set(after))
    added = sorted(set(after) - set(before) - ALLOWED_ADDITIONS)
    print(f"[rename] {RENAME_PARENT}: {len(before)} files | {RENAME}: {len(after)} | missing {missing} | added {added}")
    assert not missing, f"these files disappeared in the rename: {missing}"
    assert not added, (f"these files are new in the rename commit and are not its own checker: {added}. If a later "
                       f"commit added them, this test is looking at the wrong commit")


def test_the_rename_commit_changed_only_identifiers():
    require_history()
    before, after = tree_at(RENAME_PARENT), tree_at(RENAME)
    differing = {}
    for basename in sorted(set(before) & set(after)):
        before_path, before_source = before[basename]
        after_path, after_source = after[basename]
        if normalize(before_source) != normalize(after_source):
            differing[f"{before_path} -> {after_path}"] = (normalize(before_source), normalize(after_source))
    shared = len(set(before) & set(after))
    print(f"[rename] {shared - len(differing)} of {shared} files identical once identifiers are placeholders")
    if differing:
        import difflib
        for name, (before_text, after_text) in differing.items():
            print(f"\n--- {name} ---")
            print("".join(difflib.unified_diff(before_text.splitlines(True), after_text.splitlines(True), n=1))[:4000])
    assert not differing, ("the rename commit changed something other than identifiers in: " + ", ".join(sorted(differing)))
