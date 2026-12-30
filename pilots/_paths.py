"""Portable path setup, imported first by every script in this directory.

The scripts were written to be run from the repository root and use the literal relative paths
"pilots/..." (code and saved outputs) and, originally, "data/..." (the public datasets). This
module keeps that behaviour without requiring a particular working directory or data location:

* the process changes directory to the repository root, so "pilots/out/<name>" resolves inside
  the repository wherever a script is started from;
* DATA is the dataset directory: the DATA_DIR environment variable if it is set (absolute, or
  relative to the directory the script was started from), otherwise <repository>/data.
  It must contain the sub-directories written by data/fetch.py (arlbench/, risk_arlbench/, ...).
"""
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.abspath(os.environ.get("DATA_DIR") or os.path.join(REPO, "data"))
os.environ["DATA_DIR"] = DATA      # worker processes start in REPO and must see the same absolute path
os.chdir(REPO)


def need_data(manifest=None):
    """Stop before any saved output is opened if the datasets are missing. Called by scripts that read them."""
    for m in [manifest] if manifest else ["MANIFEST.rl1.sha256", "MANIFEST.rl2.sha256"]:
        for line in open(os.path.join(REPO, "data", m)):
            rel = line.split()[1]
            if not os.path.exists(os.path.join(DATA, rel)):
                raise SystemExit(f"missing data file {rel}\nRun: python data/fetch.py{' --raw' if manifest else ''}   (or set DATA_DIR)")


def need_hporl():
    if not os.path.isdir(os.path.join(DATA, "hpo_rl_bench", "data_hpo_rl_bench")):
        raise SystemExit("HPO-RL-Bench is not in the data directory (about 80 GB; see docs/reproducing.md, Data)")
