# Data

`python experiments/download_data.py` fills this folder (or `$KIRCH_DATA`, or `--root DIR`):

| Folder | Contents | Source |
|:--|:--|:--|
| `vision/` | CIFAR-10, SVHN and Fashion-MNIST in the torchvision layout | `torchvision.datasets(..., download=True)` |
| `matpower/` | `case57.m`, `case118.m`, `case300.m` (IEEE test systems) | the MATPOWER repository |
| `cache/` | image patches, extracted by `run_gmrf.py` on its first run | — |

The other planted models (Les Misérables, karate club, grid, nearest-neighbour graph, complete graph, barbell) are
built by networkx and need no download. The figures and tables of the paper need no data: they read `results/`.
