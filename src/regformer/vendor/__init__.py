"""Code this repository depends on, vendored and pinned.

`dstfgcn/` is our implementation of the published backbone, copied byte for byte from the measurement repository.
PROVENANCE.json records where it came from and the sha256 of every file; tests/test_vendor.py fails if the copy
drifts from that record, or from the upstream tree when the upstream tree is available.
"""
