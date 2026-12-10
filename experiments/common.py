"""Paths shared by the experiment scripts.

Data folder (datasets, MATPOWER cases, patch cache): the --data_root argument of a script, else the environment
variable KIRCH_DATA, else data/ at the repository root. Run folder (result files, job lists, logs): the --root
argument, else KIRCH_RUNS, else runs/ at the repository root.

Importing this module also makes the package importable when it is not installed, by adding src/ to sys.path.
"""
import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

try:
    import variogramadam  # noqa: F401
except ImportError:          # not installed: use the source tree
    sys.path.insert(0, os.path.join(REPO, 'src'))


def data_root(path=None):
    """Folder of the datasets: the argument, else $KIRCH_DATA, else data/ at the repository root."""
    return path or os.environ.get('KIRCH_DATA') or os.path.join(REPO, 'data')


def runs_root(path=None):
    """Folder of the result files: the argument, else $KIRCH_RUNS, else runs/ at the repository root."""
    return path or os.environ.get('KIRCH_RUNS') or os.path.join(REPO, 'runs')
