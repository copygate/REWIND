#!/usr/bin/env python3
"""Compare this repository with the released implementation, line by line.

The claim this checks is the one in `docs/PROVENANCE.md`: the code in `model/` is ours, written from the paper, and no
line of the authors' release is in it. `tests/test_no_borrowed_code.py` checks the structural part of that claim (no
vendored directory, no import edge, no reference to their repository). This script checks the textual part, which no
test inside the repository can check without a copy of the release.

    python3 scripts/provenance_check.py --upstream /path/to/DSTFGCN
    python3 scripts/provenance_check.py --fetch

Both sides are normalised the same way before comparison, deliberately crudely and always in the direction that
*finds more* overlap rather than less: comments are cut at the first `#`, whitespace inside a line is collapsed, blank
lines are dropped, and lines shorter than `--min-length` characters are dropped because a two-token fragment is not
evidence of anything.

A shared line is not automatically a copied line. Every implementation of a paper uses the same library calls, the
same `super().__init__()`, the same training-loop skeleton. So a short, explicit list of those lines is whitelisted
here, in the open, and every line that is shared and *not* in the list makes the check fail. The list is the whole
of what is excused: if a reader disagrees with one entry, they can delete it and the check will report that line.
"""
import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM_URL = "https://github.com/SYLan2019/DSTFGCN.git"

# Lines that any implementation of this architecture, in this language, would contain: library imports, the
# PyTorch module boilerplate, the four statements of a training step, and the entry-point guard. Nothing here is
# specific to this paper's method. Everything else that matches is reported as a finding.
BOILERPLATE = {
    "import numpy as np",
    "import torch",
    "import torch.nn as nn",
    "from torch import nn",
    "import torch.optim as optim",
    "import argparse",
    "import json",
    "import math",
    "import os",
    "import pickle",
    "import sys",
    "import time",
    "super().__init__()",
    "self.optimizer.zero_grad()",
    "self.optimizer.step()",
    "loss.backward()",
    "model.train()",
    "model.eval()",
    "self.model.train()",
    "self.model.eval()",
    'if __name__ == "__main__":',
    "raise SystemExit(main())",
}


def normalise(path, min_length):
    """Every line of one file that is long enough to be evidence, normalised as the module docstring describes."""
    lines = []
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = " ".join(raw.split("#", 1)[0].split())
        if len(line) >= min_length:
            lines.append(line)
    return lines


def collect(root, min_length, exclude=()):
    """{normalised line: [(file, ...)]} for every .py file under root."""
    table = {}
    for path in sorted(root.rglob("*.py")):
        if ".git" in path.parts or any(str(path).startswith(str(e)) for e in exclude):
            continue
        for line in normalise(path, min_length):
            table.setdefault(line, []).append(str(path.relative_to(root)))
    return table


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--upstream", default=None, help="a clone of the authors' release")
    parser.add_argument("--fetch", action="store_true", help=f"clone {UPSTREAM_URL} into a temporary directory")
    parser.add_argument("--min-length", type=int, default=12, help="ignore normalised lines shorter than this")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    args = parser.parse_args(argv)

    if not args.upstream and not args.fetch:
        parser.error("give --upstream PATH or --fetch")
    temp = None
    upstream = Path(args.upstream) if args.upstream else None
    if upstream is None:
        temp = tempfile.TemporaryDirectory()
        target = Path(temp.name) / "upstream"
        subprocess.run(["git", "clone", "--depth", "1", "-q", UPSTREAM_URL, str(target)], check=True)
        upstream = target
    if not upstream.is_dir():
        parser.error(f"{upstream} is not a directory")

    theirs = collect(upstream, args.min_length)
    ours = collect(ROOT, args.min_length, exclude=(ROOT / "scripts" / "provenance_check.py",))
    shared = sorted(set(theirs) & set(ours))

    excused = [line for line in shared if line in BOILERPLATE]
    findings = [line for line in shared if line not in BOILERPLATE]

    their_files = sorted(p.relative_to(upstream) for p in upstream.rglob("*.py") if ".git" not in p.parts)
    our_files = sorted(p.relative_to(ROOT) for p in ROOT.rglob("*.py")
                       if ".git" not in p.parts and p.name != "provenance_check.py")
    their_lines = sum(len(normalise(upstream / f, args.min_length)) for f in their_files)
    our_lines = sum(len(normalise(ROOT / f, args.min_length)) for f in our_files)

    if args.json:
        import json as _json
        print(_json.dumps({"upstream_files": len(their_files), "our_files": len(our_files),
                           "upstream_lines": their_lines, "our_lines": our_lines,
                           "shared_lines": len(shared), "excused": len(excused), "findings": len(findings),
                           "finding_lines": [{"line": l, "upstream": theirs[l], "ours": ours[l]} for l in findings]},
                          indent=1))
    else:
        print(f"upstream: {upstream}  ({len(their_files)} .py files, {their_lines} normalised lines)")
        print(f"this repository:      ({len(our_files)} .py files, {our_lines} normalised lines)")
        print(f"lines on both sides: {len(shared)}  ({len(excused)} whitelisted boilerplate, {len(findings)} findings)")
        for line in shared:
            mark = "excused " if line in BOILERPLATE else "FINDING "
            print(f"  {mark}{line!r}")
            print(f"          upstream: {', '.join(theirs[line])}")
            print(f"          here:     {', '.join(ours[line])}")
        if findings:
            print(f"\n{len(findings)} shared line(s) are not whitelisted boilerplate: the claim is not met as stated.")
        else:
            print("\nevery shared line is whitelisted boilerplate: no line of the release is in this repository.")

    if temp is not None:
        temp.cleanup()
    return 1 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
