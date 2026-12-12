"""Download the data of the experiments into <root> (default: $KIRCH_DATA, else data/ at the repository root).

  <root>/vision/     CIFAR-10, SVHN and Fashion-MNIST (and MNIST with --mnist) in the torchvision layout, from their
                     official sources through torchvision.datasets(..., download=True)
  <root>/matpower/   case57.m, case118.m and case300.m (IEEE test systems) from the MATPOWER repository

The graphs of the other teacher problems (Les Miserables, karate club, grid, nearest-neighbour graph, K30, barbell)
are built by networkx and need no download. run_gmrf.py extracts the image patches on its first run and caches them in
<root>/cache.

usage: python experiments/download_data.py [--root DIR] [--only vision|matpower] [--mnist]
"""
import argparse
import hashlib
import os
import urllib.request

from common import data_root

MATPOWER_URL = 'https://raw.githubusercontent.com/MATPOWER/matpower/master/data/case{}.m'
# MD5 sums of the case files used in the paper (MATPOWER case format version 2)
MATPOWER_MD5 = {'57': '64a4a09df212af5b86f17f7fd85ca06a', '118': '6f6d21eddb1bf5e5be0d20bd799d3518',
                '300': '836d4431037e11060eef517b32673d67'}


def vision(root, mnist=False):
    from torchvision import datasets
    d = os.path.join(root, 'vision')
    for train in (True, False):
        datasets.CIFAR10(d, train=train, download=True)
        datasets.SVHN(d, split='train' if train else 'test', download=True)
        datasets.FashionMNIST(d, train=train, download=True)
        if mnist:
            datasets.MNIST(d, train=train, download=True)


def matpower(root):
    d = os.path.join(root, 'matpower')
    os.makedirs(d, exist_ok=True)
    for k, md5 in MATPOWER_MD5.items():
        path = os.path.join(d, f'case{k}.m')
        if not os.path.exists(path):
            urllib.request.urlretrieve(MATPOWER_URL.format(k), path)
        got = hashlib.md5(open(path, 'rb').read()).hexdigest()
        note = 'identical to the file used in the paper' if got == md5 else f'differs from the file used in the paper (md5 {md5})'
        print(f'case{k}.m: {note}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', default=None, help='data folder (default: $KIRCH_DATA, else data/)')
    ap.add_argument('--only', choices=['vision', 'matpower'], default=None)
    ap.add_argument('--mnist', action='store_true', help='also download MNIST (not used in the paper)')
    a = ap.parse_args()
    root = data_root(a.root)
    if a.only in (None, 'matpower'):
        matpower(root)
    if a.only in (None, 'vision'):
        vision(root, a.mnist)
    print('data in', os.path.abspath(root))


if __name__ == '__main__':
    main()
