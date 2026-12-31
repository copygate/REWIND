"""Fetch, verify and repair the PeMS arrays and graphs this repository reads.

Every file under `data/` is covered by `data/SHA256SUMS`. All eight are shipped in the repository, so a clone needs no
download at all: this script exists to prove a file is intact, and to put it back if it is not, on a machine with no
account, no cloud drive and no credentials.

    python data/download.py                      verify every shipped file against the manifest
    python data/download.py --fetch              download whatever is missing or wrong, then verify
    python data/download.py --dataset PEMS07     verify one dataset (array plus its graph)
    python data/download.py --list               print the manifest and the pinned URLs

Exit status is 0 only when every file it was asked about matches its SHA-256. A mismatch prints the expected and the
actual digest, deletes the file it wrote, and exits 1, so a corrupted array can never be mistaken for a good one.

The URLs are pinned to a commit, not to a branch: a mirror that moves cannot change what this script produces.
"""
import argparse
import hashlib
import os
import sys
import urllib.request

ASTGNN = "https://raw.githubusercontent.com/guoshnBJTU/ASTGNN/9c2e19b98c4cedf1f35214d8789685b6381b3aad/data"
DSTFGCN = "https://raw.githubusercontent.com/SYLan2019/DSTFGCN/85d8659ad04782611356a1a959dcbca07025a3b1/data"

# path inside data/ -> (bytes, sha256, url)
MANIFEST = {
    "PEMS03/PEMS03.npz": (15800415,
                          "34859517425eded66a0014db63de54b95d0428c38890741a1710ed4d3b043de8",
                          f"{ASTGNN}/PEMS03/PEMS03.npz"),
    "PEMS04/PEMS04.npz": (32956284,
                          "95a3c9b720fffdb85f0330d09bfab41b0b3cad0ca86c0d7d5f3accacb4ac999a",
                          f"{ASTGNN}/PEMS04/PEMS04.npz"),
    "PEMS07/PEMS07.npz": (43705518,
                          "a07887e610aa986276209bc9384d14ed7858fdcad1ded67f53dca19eb828600b",
                          f"{ASTGNN}/PEMS07/PEMS07.npz"),
    "PEMS08/PEMS08.npz": (18525419,
                          "e1d03ce74e9fb79149e6e7c37c680214822c4a285baa2f42278cacabcd25c075",
                          f"{ASTGNN}/PEMS08/PEMS08.npz"),
    "graph/adj_O3.pkl": (512828,
                         "7a488531ced63d599549709e0590b56b42f4e22e201f726d2a3a45dbab889398",
                         f"{DSTFGCN}/graph/adj_O3.pkl"),
    "graph/adj_O4.pkl": (377168,
                         "9f1e90882e1442400a9ea2df7ab3e1f56d415bc4ddc32c9ea348fc8b092a475b",
                         f"{DSTFGCN}/graph/adj_O4.pkl"),
    "graph/adj_O7.pkl": (3118928,
                         "bcc9eba36daf723409bd4f7478a9682de4b4612932bd81432462bdfafe593752",
                         f"{DSTFGCN}/graph/adj_O7.pkl"),
    "graph/adj_O8.pkl": (115769,
                         "c1f172389c653b3c0b7e46247533255e6a2b446b2f5ea513ddb834641b833ba6",
                         f"{DSTFGCN}/graph/adj_O8.pkl"),
}

DATASETS = ("PEMS03", "PEMS04", "PEMS07", "PEMS08")


def sha256_of(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def wanted(dataset):
    """The manifest entries for one dataset: its array and its adjacency."""
    if dataset not in DATASETS:
        raise SystemExit(f"unknown dataset {dataset!r}; one of {', '.join(DATASETS)}")
    suffix = str(int(dataset[-2:]))
    return [k for k in MANIFEST if k.startswith(f"{dataset}/") or k == f"graph/adj_O{suffix}.pkl"]


def verify(root, keys):
    """Check each file against the manifest. Returns (ok, bad)."""
    ok, bad = [], []
    for key in keys:
        size, digest, _ = MANIFEST[key]
        path = os.path.join(root, key)
        if not os.path.exists(path):
            print(f"MISSING  {key}")
            bad.append(key)
            continue
        actual = sha256_of(path)
        if actual != digest:
            print(f"MISMATCH {key}\n         expected {digest}\n         actual   {actual}")
            bad.append(key)
            continue
        if os.path.getsize(path) != size:
            print(f"SIZE     {key}  expected {size} bytes, found {os.path.getsize(path)}")
            bad.append(key)
            continue
        print(f"OK       {key}  {size:,} bytes  {digest[:16]}...")
        ok.append(key)
    return ok, bad


def fetch_one(root, key):
    """Download one file, verify it, and only then let it take its place. Returns True on success."""
    size, digest, url = MANIFEST[key]
    path = os.path.join(root, key)
    partial = path + ".part"
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    print(f"GET      {key}  <- {url}")
    request = urllib.request.Request(url, headers={"User-Agent": "rewind-data/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=120) as response, open(partial, "wb") as out:
            while True:
                block = response.read(1 << 20)
                if not block:
                    break
                out.write(block)
    except Exception as exc:                                   # network, 404, timeout
        if os.path.exists(partial):
            os.remove(partial)
        print(f"FAILED   {key}  {exc}")
        return False

    actual = sha256_of(partial)
    if actual != digest or os.path.getsize(partial) != size:
        os.remove(partial)
        print(f"MISMATCH {key}\n         expected {digest} ({size:,} bytes)\n"
              f"         actual   {actual} ({os.path.getsize(path) if os.path.exists(path) else 0:,} bytes)")
        print("         the download was deleted; nothing was written into data/")
        return False
    os.replace(partial, path)
    print(f"WROTE    {key}  {size:,} bytes  {digest[:16]}...")
    return True


def main(argv=None):
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description="Verify, fetch or repair the PeMS files under data/.")
    ap.add_argument("--root", default=here, help="the data/ folder to work in (default: this script's folder)")
    ap.add_argument("--dataset", default=None, help="one of PEMS03, PEMS04, PEMS07, PEMS08 (default: all)")
    ap.add_argument("--fetch", action="store_true", help="download files that are missing or do not match")
    ap.add_argument("--force", action="store_true", help="with --fetch, re-download even a file that matches")
    ap.add_argument("--list", action="store_true", help="print the manifest and exit")
    a = ap.parse_args(argv)

    keys = wanted(a.dataset) if a.dataset else list(MANIFEST)

    if a.list:
        for key in keys:
            size, digest, url = MANIFEST[key]
            print(f"{key}\t{size}\t{digest}\t{url}")
        return 0

    if a.fetch:
        for key in keys:
            path = os.path.join(a.root, key)
            intact = (os.path.exists(path) and sha256_of(path) == MANIFEST[key][1]
                      and os.path.getsize(path) == MANIFEST[key][0])
            if intact and not a.force:
                print(f"SKIP     {key}  already correct")
                continue
            if not fetch_one(a.root, key):
                return 1

    _, bad = verify(a.root, keys)
    if bad:
        print(f"\n{len(bad)} of {len(keys)} file(s) do not match data/SHA256SUMS: {', '.join(bad)}")
        if not a.fetch:
            print("Run `python data/download.py --fetch` to put them back.")
        return 1
    print(f"\nall {len(keys)} file(s) match data/SHA256SUMS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
