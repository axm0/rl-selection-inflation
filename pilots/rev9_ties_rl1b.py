"""Exact ties kept as their own outcome for the RL-1b layout (6 non-truth, 4 truth seeds).

pilots/rev8b_ties.py did this for the layouts RL-2 and RL-1 (pilots/out/rev8b_ties_rl2.json, rev8b_ties_rl1.json) and
was never run for RL-1b, the only RL-1 layout that has fresh seeds at three seeds per configuration. This runner calls
rev8b_ties.main() unchanged for RL-1b and only redirects its output to pilots/out/rev9_ties_rl1b.{json,log}. Nothing
existing is edited. The searches use the generators of rev8_pairs.py (seed 83), so the winners are the repetitions of
pilots/out/rev8_pairs_rl1b.json; rev8b_ties.main() checks that the tie rates reproduce the saved ones exactly.

Run from the project root:  python -I pilots/rev9_ties_rl1b.py
CPU only, one process.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
if __name__ == "__main__": _paths.need_data()
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, "pilots")
sys.argv = [sys.argv[0], "RL-1b"]
import rev8b_ties as t

assert t.LAYOUT == "RL-1b" and t.NPOOL == 6 and t.SEED == 83
t.OUT = "pilots/out/rev9_ties_rl1b"

if __name__ == "__main__":
    t.main()
