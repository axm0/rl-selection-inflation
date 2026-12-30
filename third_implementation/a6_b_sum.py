import json, math, sys
import numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import a6_core as co
ROOT = __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))
D = json.load(open(f"{ROOT}/third_implementation/a6_b_s1.json"))
T = {"RL-3": json.load(open(f"{ROOT}/pilots/out/rev7_inflation_rl3.json"))["summary"], "RL-1": json.load(open(f"{ROOT}/pilots/out/rev7_inflation_rl12.json"))["summary"]}
T["RL-2"] = T["RL-1"]
for coll in ("RL-3", "RL-1", "RL-2"):
    L = D[coll]; env = [r["env"] for r in L]; print(f"\n== {coll}: {len(L)} landscapes, {len(set(env))} environments")
    for k in (4, 8, 16):
        for n in (3, 5):
            own = np.array([r[f"{k}|{n}"]["own"] for r in L]); z = np.array([r[f"{k}|{n}"]["zero"] for r in L]); b = np.array([r[f"{k}|{n}"]["own_b"] for r in L])
            mr = np.array([r[f"{k}|{n}"]["meanratio_finite"] for r in L])
            mc = float(np.median(b, 0).std(ddof=1) / math.sqrt(b.shape[1])); ci = co.cluster_boot(own, env)
            key = f"{'RL-3:main' if coll == 'RL-3' else coll}|own|k{k}_n{n}"; t = T[coll].get(key, {})
            print(f"best of {k} on {n}: here {np.median(own):.3f} (mc {mc:.3f}) [{ci[1]:.2f}, {ci[2]:.2f}]; main {t.get('own_se_median', [float('nan')])[0]:.3f}; flagged here {int((z > 0.05).sum())} main {t.get('flagged')}; unflagged median here {np.median(own[z <= 0.05]):.3f} main {t.get('own_se_median_unflagged', float('nan')):.3f}"
                  f" | zero-s.e. share above 25% in {int((z > 0.25).sum())}, above 50% in {int((z > 0.5).sum())} | alt (mean of d/se over searches with se > 0), median {np.nanmedian(mr):.3f}")
    if coll == "RL-3":
        a = np.array([r["name"].split("|")[0] for r in L]); C = np.array([r["C"] for r in L]); own = np.array([r["16|3"]["own"] for r in L]); z = np.array([r["16|3"]["zero"] for r in L])
        for g in ("DQN", "PPO", "SAC"): print(f"   {g}: {int((a == g).sum())} landscapes; with 106-108 configurations {int(((a == g) & (C < 200)).sum())}; best of 16 on 3: median {np.median(own[a == g]):.2f}, flagged {int((z[a == g] > 0.05).sum())}")
        at = C < 200; print(f"   Atari (C < 200): {int(at.sum())} landscapes median {np.median(own[at]):.2f}; non-Atari {int((~at).sum())} median {np.median(own[~at]):.2f}")
