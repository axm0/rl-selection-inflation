# Read-only check: are exact ties between different configurations more frequent
# when the two runs share a seed label (RL-1) or list position (RL-2)?
import sys, glob, os, json
import numpy as np, pandas as pd

def tie_rates(X, drop_mode=False):
    """X: configs x seeds. Returns same-seed tie rate, cross-seed tie rate, counts."""
    X = np.asarray(X, float)
    if drop_mode:
        v = X[np.isfinite(X)]
        vals, cnt = np.unique(v, return_counts=True)
        mode = vals[cnt.argmax()]
        X = np.where(X == mode, np.nan, X)
        # also drop the extremes (ceiling/floor)
        X = np.where((X == np.nanmax(X)) | (X == np.nanmin(X)), np.nan, X)
    C, S = X.shape
    same_eq = same_n = 0
    cross_eq = cross_n = 0
    for s in range(S):
        a = X[:, s]
        fa = np.isfinite(a)
        for s2 in range(S):
            b = X[:, s2]
            fb = np.isfinite(b)
            eq = (a[:, None] == b[None, :])
            valid = fa[:, None] & fb[None, :]
            np.fill_diagonal(eq, False); np.fill_diagonal(valid, False)  # A != B only
            if s == s2:
                same_eq += eq.sum() // 2; same_n += valid.sum() // 2
            elif s < s2:
                cross_eq += eq.sum(); cross_n += valid.sum()
    return same_eq, same_n, cross_eq, cross_n

base = sys.argv[1]
out = {}
print("== RL-1 (seed column), first checkpoint and final checkpoint")
for f in sorted(glob.glob(os.path.join(base, 'arlbench/landscapes/*.csv'))):
    d = pd.read_csv(f)
    steps = sorted(d.training_steps.unique())
    name = os.path.basename(f)[:-4]
    row = {}
    for lab, st in (('first', steps[0]), ('final', steps[-1])):
        X = d[d.training_steps == st].pivot(index='config_id', columns='seed', values='performance').values
        for dm in (False, True):
            se, sn, ce, cn = tie_rates(X, dm)
            row[f'{lab}_{"nomode" if dm else "all"}'] = (int(se), int(sn), int(ce), int(cn))
    out[name] = row
    def fmt(t):
        se, sn, ce, cn = t
        return f"same {se}/{sn}={se/max(sn,1):.5f} cross {ce}/{cn}={ce/max(cn,1):.5f} ratio {(se/max(sn,1))/max(ce/max(cn,1),1e-12):.1f}"
    print(f"{name:40s} first[all] {fmt(row['first_all'])} | first[no mode/extremes] {fmt(row['first_nomode'])}")
    print(f"{'':40s} final[all] {fmt(row['final_all'])} | final[no mode/extremes] {fmt(row['final_nomode'])}")

print("== RL-2 (list position), final returns")
for f in sorted(glob.glob(os.path.join(base, 'risk_arlbench/dataset/*.csv'))):
    d = pd.read_csv(f)
    name = os.path.basename(f)[:-4]
    X = np.array([np.array(s.strip('[]').replace('\n', ' ').split(','), float) for s in d.performance])
    row = {}
    for dm in (False, True):
        se, sn, ce, cn = tie_rates(X, dm)
        row['nomode' if dm else 'all'] = (int(se), int(sn), int(ce), int(cn))
    out['rl2_' + name] = row
    def fmt(t):
        se, sn, ce, cn = t
        return f"same {se}/{sn}={se/max(sn,1):.6f} cross {ce}/{cn}={ce/max(cn,1):.6f} ratio {(se/max(sn,1))/max(ce/max(cn,1),1e-12):.2f}"
    print(f"{name:36s} shape {X.shape} [all] {fmt(row['all'])} | [no mode/extremes] {fmt(row['nomode'])}")
json.dump(out, open(sys.argv[2], 'w'), indent=1)
