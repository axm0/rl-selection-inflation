"""File list for RL-2 (Risk-aware ARLBench): the processed CSVs, de-duplicated by content.

The release has 22 processed files. Two are byte-identical (ppo_minigrid_door_key.csv and ppo_xland_door_key.csv;
the paper lists only the xland one, so the minigrid copy is dropped), and two are constant (dqn_minigrid_door_key,
dqn_xland_door_key: every configuration scores zero; each script skips constant landscapes itself). That leaves 19,
the number of algorithm-environment pairs the paper reports.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
import glob, hashlib


def rl2_files(root=_paths.DATA + "/risk_arlbench/dataset"):
    seen, out = {}, []
    files = sorted((g for g in glob.glob(root + "/*.csv") if not g.endswith("_raw.csv")), key=lambda g: ("minigrid" in g.rsplit("/", 1)[-1], g))
    for f in files:
        h = hashlib.md5(open(f, "rb").read()).hexdigest()
        if h in seen:
            continue
        seen[h] = f; out.append(f)
    return sorted(out)


if __name__ == "__main__":
    fs = rl2_files(); print(len(fs)); print("\n".join(fs))
