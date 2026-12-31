"""The vendored backbone has not drifted from the pin.

The pin is the sha256 of every vendored file, recorded in PROVENANCE.json. If the upstream tree is on disk (set
REGFORMER_UPSTREAM to the measurement repository), the copy is also compared to it byte for byte, which catches
divergence in either direction rather than only local edits.
"""
import hashlib
import json
import os
from pathlib import Path

VENDOR = Path(__file__).resolve().parents[1] / "src" / "regformer" / "vendor"


def test_every_vendored_file_matches_the_pin():
    manifest = json.loads((VENDOR / "PROVENANCE.json").read_text())
    for name, digest in manifest["files"].items():
        got = hashlib.sha256((VENDOR / "dstfgcn" / name).read_bytes()).hexdigest()
        assert got == digest, (f"{name} drifted from the pin: {got} != {digest}. If the change is intended, it is a "
                              f"change to the model, and the paper's description of the backbone has to change with it.")


def test_the_copy_matches_the_upstream_tree_when_it_is_available():
    upstream = os.environ.get("REGFORMER_UPSTREAM")
    if not upstream:
        print("[vendor] upstream not on disk: hash pin checked, byte comparison skipped")
        return
    src = Path(upstream) / "src" / "excalr" / "models" / "backbone"
    for name in json.loads((VENDOR / "PROVENANCE.json").read_text())["files"]:
        assert (VENDOR / "dstfgcn" / name).read_bytes() == (src / name).read_bytes(), f"{name} differs from upstream"
