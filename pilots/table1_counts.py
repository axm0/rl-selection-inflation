"""Table 1: the counts of the two datasets, from the raw files.

    python -I pilots/table1_counts.py        (a few seconds; needs ARLBench and Risk-Aware ARLBench, see data/fetch.py)

Loads both datasets with the loader every analysis script uses (rev6_common.load) and prints, for each, the number
of landscapes (algorithm-environment combinations), of environments, of landscapes per algorithm, the numbers of
configurations and of seeds, and the number of recorded training runs (configurations x seeds, summed over
landscapes). Prints only; nothing is written. verify/verify_paper.py checks the same counts (ids T1.* and
ABS.scale.*).

Risk-Aware ARLBench ships 22 files. rl2_files.py drops one of two byte-identical files and returns 21; the loader
then drops the two landscapes in which every configuration scores zero, which leaves the 19 of the paper.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
if __name__ == "__main__": _paths.need_data()
import rev6_common as c6
from rl2_files import rl2_files

if __name__ == "__main__":
    total = 0; nl = 0
    for coll, name in (("RL-1", "ARLBench"), ("RL-2", "Risk-Aware ARLBench")):
        L = c6.load(coll); algs = {}
        for n, env, Y in L: algs[c6.algo_of(coll, n).upper()] = algs.get(c6.algo_of(coll, n).upper(), 0) + 1
        C = sorted({Y.shape[0] for n, env, Y in L}); S = sorted({Y.shape[1] for n, env, Y in L}); runs = sum(Y.shape[0] * Y.shape[1] for n, env, Y in L)
        total += runs; nl += len(L)
        print(f"{name}: {len(L)} landscapes in {len({env for n, env, Y in L})} environments ({', '.join(f'{a} {algs[a]}' for a in sorted(algs, key=lambda a: -algs[a]))}); "
              f"configurations {C[0] if len(C) == 1 else f'{C[0]} to {C[-1]}'}; seeds {', '.join(map(str, S))}; recorded training runs {runs:,}")
    print(f"Both: {nl} landscapes, {total:,} recorded training runs")
    print(f"Risk-Aware ARLBench files after dropping the byte-identical copy: {len(rl2_files())} (the loader drops the two all-zero landscapes)")
