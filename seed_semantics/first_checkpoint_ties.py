# Written for the release (the count it reproduces was first made interactively and not saved).
# For one RL-1 landscape at its first checkpoint: per seed, how many of the configurations share one exact return,
# and whether those are the configurations that have not yet made an update (learning_starts above the checkpoint).
#   python seed_semantics/first_checkpoint_ties.py DATA_DIR [landscape] > seed_semantics/first_checkpoint_ties.log
# Writes seed_semantics/first_checkpoint_ties.json next to this file. Reads data only. Needs numpy and pandas.
import json, os, sys
import numpy as np, pandas as pd

base = sys.argv[1]; name = sys.argv[2] if len(sys.argv) > 2 else "cc_pendulum_sac"
d = pd.read_csv(os.path.join(base, "arlbench", "landscapes", name + ".csv"))
steps = sorted(d.training_steps.unique()); first = d[d.training_steps == steps[0]]
out = {"landscape": name, "first_checkpoint_steps": float(steps[0]), "configurations": int(first.config_id.nunique()), "seeds": {}}
print(f"{name}: first checkpoint at {steps[0]:g} steps, {out['configurations']} configurations, seeds {sorted(int(s) for s in first.seed.unique())}")
ls = [c for c in d.columns if c.endswith("learning_starts")]
for s in sorted(first.seed.unique()):
    f = first[first.seed == s]; v = f.performance.values; u, c = np.unique(v[np.isfinite(v)], return_counts=True); mode = u[c.argmax()]; tied = f[f.performance == mode]
    row = {"modal_return": float(mode), "configurations_with_it": int(c.max()), "second_largest_group": int(np.sort(c)[-2]) if len(c) > 1 else 0}
    if ls:
        late = set(f[f[ls[0]] > steps[0]].config_id); row["configurations_with_learning_starts_above_the_checkpoint"] = len(late); row["tied_set_equals_that_set"] = bool(set(tied.config_id) == late)
    out["seeds"][str(int(s))] = row
    print(f"   seed {int(s)}: {row['configurations_with_it']} of {out['configurations']} configurations share the return {mode:.8f}; next largest group {row['second_largest_group']}" + (f"; configurations with {ls[0]} above {steps[0]:g}: {row['configurations_with_learning_starts_above_the_checkpoint']}, the same set: {row['tied_set_equals_that_set']}" if ls else ""))
counts = sorted({r["configurations_with_it"] for r in out["seeds"].values()}); modes = {r["modal_return"] for r in out["seeds"].values()}
out["counts_over_seeds"] = counts; out["distinct_modal_returns_over_seeds"] = len(modes)
print(f"   count over seeds: {counts}; distinct shared returns over the {len(out['seeds'])} seeds: {len(modes)}")
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "first_checkpoint_ties.json"), "w"), indent=1)
