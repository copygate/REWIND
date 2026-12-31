# data

The four PeMS benchmarks this repository is built on ship here, with the graph each config names. Nothing has to be
downloaded to run the code, and nothing here is ours: these are Caltrans PeMS measurements, redistributed for
reproducibility only (see "What this data is, and is not" below).

```
data/PEMS03/PEMS03.npz    data/graph/adj_O3.pkl
data/PEMS04/PEMS04.npz    data/graph/adj_O4.pkl
data/PEMS07/PEMS07.npz    data/graph/adj_O7.pkl
data/PEMS08/PEMS08.npz    data/graph/adj_O8.pkl
```

110 MiB in total (115,211,329 bytes); the largest file is `PEMS07.npz` at 43,705,518 bytes, under GitHub's 100 MB
per-file limit, which is why all four are real files here rather than a download step. Every one of the eight is
listed in `SHA256SUMS`:

```bash
python data/download.py            # check all eight; exits 0 only if every digest matches
python data/download.py --list     # the manifest: size, digest and the pinned URL of each file
python data/download.py --fetch    # put back anything missing or wrong, then check it again
sha256sum -c data/SHA256SUMS       # the same check, with sha256sum (run it from the repository root)
```

`download.py` uses only the standard library, needs no account and no cloud drive, and pins each URL to a commit
rather than a branch, so a mirror that moves cannot change what it produces. A mismatch prints the expected and the
actual digest, deletes the file it wrote, and exits non-zero.

## The arrays

One array per file, under the key `data`, shape `(steps, nodes, channels)`, `float64`, on a 5-minute grid.

| file | shape | steps / 288 | span the source paper documents | zero cells in channel 0 |
|---|---|---|---|---|
| `PEMS03.npz` | (26208, 358, 1) | 91.0 days | 1 Sep – 30 Nov 2018 | 0.67% |
| `PEMS04.npz` | (16992, 307, 3) | 59.0 days | 1 Jan – 28 Feb 2018 | 1.59% |
| `PEMS07.npz` | (28224, 883, 1) | 98.0 days | 1 May – 31 Aug 2017 | 0.45% |
| `PEMS08.npz` | (17856, 170, 3) | 62.0 days | 1 Jul – 31 Aug 2016 | 0.35% |

Channel 0 is five-minute flow, the only channel any arm in this repository reads. PEMS04 and PEMS08 carry two more
channels (occupancy and speed); PEMS03 and PEMS07 carry flow alone, which is why `config/` gives them `input_dim: 1`
as well. No file carries a timestamp array: the calendar is anchored to the span above and checked against the step
count, which divides exactly by 288.

A zero is a missing measurement, not a flow of zero. This repository feeds zeros as they are and excludes them from
the loss and from every metric (`util.masked_mae`, `util.masked_rmse`), so the percentages above are the share of
cells that no arm is scored on.

## The graphs

Each pickle is a three-item list whose third item is the `(nodes, nodes)` adjacency, `float32`, symmetric, binary, with
a zero diagonal. These are the connectivity graphs released with the published repository, built from the distance
tables `<dataset>.csv` (`from,to,cost`: an edge becomes 1 in both directions):

| file | shape | non-zero entries |
|---|---|---|
| `graph/adj_O3.pkl` | (358, 358) | 1,092 |
| `graph/adj_O4.pkl` | (307, 307) | 680 |
| `graph/adj_O7.pkl` | (883, 883) | 1,732 |
| `graph/adj_O8.pkl` | (170, 170) | 548 |

## Where each file came from

The arrays are the release that this line of work has always read. Two of them are byte-identical to the copies in
the authors' own repository, and PEMS07 is byte-identical across two independent mirrors, so the bytes here are the
canonical ones and not a re-export:

| file | source, pinned | sha256 |
|---|---|---|
| `PEMS03.npz` | ASTGNN `guoshnBJTU/ASTGNN` @ `9c2e19b`, `data/PEMS03/PEMS03.npz` | `34859517…` |
| `PEMS04.npz` | ASTGNN `guoshnBJTU/ASTGNN` @ `9c2e19b`, `data/PEMS04/PEMS04.npz` | `95a3c9b7…` |
| `PEMS07.npz` | ASTGNN `guoshnBJTU/ASTGNN` @ `9c2e19b`, `data/PEMS07/PEMS07.npz` | `a07887e6…` |
| `PEMS08.npz` | ASTGNN `guoshnBJTU/ASTGNN` @ `9c2e19b`, `data/PEMS08/PEMS08.npz` | `e1d03ce7…` |
| `graph/adj_O{3,4,7,8}.pkl` | DSTFGCN `SYLan2019/DSTFGCN` @ `85d8659`, `data/graph/` | see `SHA256SUMS` |

Three checks, all reproducible with `python data/download.py --list`:

* `PEMS08.npz` and `PEMS04.npz` are byte-identical to `SYLan2019/DSTFGCN` @ `85d8659` `data/PEMS08/PEMS08.npz` and to
  the ASTGCN release `Davidham3/ASTGCN` `data/PEMS04/pems04.npz` respectively; these are the exact bytes the runs in
  this project were made on.
* `PEMS03.npz` is byte-identical between the ASTGNN mirror and the authors' repository.
* `PEMS07.npz` is byte-identical between two mirrors that do not share an upload: `guoshnBJTU/ASTGNN` and
  `DrownFish19/CorrSTN` @ `297df5c`.

To rebuild the same bytes by hand, from a clean checkout:

```bash
git clone https://github.com/guoshnBJTU/ASTGNN /tmp/ASTGNN
git -C /tmp/ASTGNN checkout 9c2e19b98c4cedf1f35214d8789685b6381b3aad
cp /tmp/ASTGNN/data/PEMS08/PEMS08.npz data/PEMS08/PEMS08.npz
sha256sum data/PEMS08/PEMS08.npz                  # expect e1d03ce7…

git clone https://github.com/SYLan2019/DSTFGCN /tmp/DSTFGCN
git -C /tmp/DSTFGCN checkout 85d8659ad04782611356a1a959dcbca07025a3b1
cp /tmp/DSTFGCN/data/graph/adj_O8.pkl data/graph/adj_O8.pkl
```

The authors' repository in turn points at Baidu Yun
(`https://pan.baidu.com/s/17Gx55aVhqMpAePet4g0tkg?pwd=gfwy`, access code `gfwy`) as its upstream distribution. The
arrays are also mirrored on Zenodo (`10.5281/zenodo.7816008`) and in most of the PeMS literature; those mirrors are
not what these digests were taken from.

## What this data is, and is not

* It is **Caltrans PeMS** data, collected on California freeways and published by Caltrans as a public record. It is
  not ours, we did not collect it, and this repository claims no rights over it.
* It is **redistributed here for reproducibility only**: so that `git clone` gives a reader the same bytes the paper's
  numbers are computed on, instead of a set of instructions that may resolve to something else next year.
* `LICENSE` (MIT) covers the **code**, not these files. If you redistribute them, keep this section with them and
  credit Caltrans.
* Nothing in `data/` is derived from a model's output. The split files below are the only derived files, and they are
  not committed.

## Derived files (not in git)

`src/utils/pre_process_data.py` writes these, and `.gitignore` keeps them out of the repository:

```
data/<dataset>/train.npz   x (n, 12, nodes, 1), y (n, 12, nodes, 1), index (n,)
data/<dataset>/val.npz
data/<dataset>/test.npz
data/<dataset>/scaler.json the training mean and standard deviation
```

```bash
python src/utils/pre_process_data.py --dataset PEMS08 --config config/PEMS08.json
```

Measured on this tree, one dataset at a time:

| dataset | train / val / test windows | train scaler (mean / std) |
|---|---|---|
| PEMS03 | 15,701 / 5,219 / 5,219 | 181.326340 / 144.401627 |
| PEMS04 | 10,172 / 3,375 / 3,376 | 207.141739 / 156.460663 |
| PEMS07 | 16,911 / 5,622 / 5,622 | 309.475946 / 189.508265 |
| PEMS08 | 10,690 / 3,548 / 3,549 | 229.999603 / 145.598770 |

The three split files are float32 and, for PEMS07, about 1.4 GB each before compression. `src/utils/pre_process_data.py` builds
them with `np.stack`, which holds the window list and the stacked array at the same time, so PEMS07 needs roughly
3 GB of free memory to build; a laptop with 8 GB is fine, a 2 GB container is not.
