import json, math, sys
import numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import a6_core as co
ROOT = __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))); S = ROOT + "/third_implementation"
floor = sys.argv[1] if len(sys.argv) > 1 else "own"
TH = {"RL-2": json.load(open(ROOT + "/pilots/out/rev8_pairs_rl2.json")), "RL-1": json.load(open(ROOT + "/pilots/out/rev8_pairs_rl1.json")), "rl1b": json.load(open(ROOT + "/pilots/out/rev8_pairs_rl1b.json"))}
pc = lambda x: "%.1f" % (100 * x)


def med_mc(D, envs, key):
    """median over environments and its Monte Carlo s.e. (parametric: redraw each environment's value from N(value, mcse), 2000 times)."""
    v = np.array([D[e]["cells"][key][0] for e in envs]); s = np.array([D[e]["cells"][key][1] for e in envs]); rng = np.random.default_rng(3)
    sim = np.median(v[None, :] + s[None, :] * rng.standard_normal((2000, len(v))), 1); return float(np.median(v)), float(sim.std()), v


def fit_inv_sqrt(ms, ys):
    """least squares y = a + b / sqrt(m); returns a (the m -> infinity value) and b."""
    X = np.column_stack([np.ones(len(ms)), 1 / np.sqrt(np.array(ms, float))]); a, b = np.linalg.lstsq(X, np.array(ys, float), rcond=None)[0]; return float(a), float(b)


for lay in ("RL-2", "RL-1", "rl1b"):
    try: D = json.load(open(f"{S}/a6_pairs_{lay}_{floor}_s1.json"))
    except FileNotFoundError: continue
    envs = sorted(D); T = TH[lay]["pairs"]; assert sorted(T) == envs, (sorted(T), envs)
    print(f"\n================ {lay} (floor: {floor}): {len(envs)} environments")
    if lay != "rl1b": print("pairs:", "; ".join(f"{e}: {D[e]['A']} v {D[e]['B']}" + ("" if (D[e]['A'], D[e]['B']) == (T[e]['A'], T[e]['B']) else " [MAIN DIFFERS]") for e in envs))
    ns = (3,) if lay == "rl1b" else (3, 5); MS = {"RL-1": (1, 2, 3, 5), "rl1b": (1, 2, 4), "RL-2": (1, 2, 3, 5, 10, 20, 30)}[lay]
    print("\n(f) equal searches: wrong ranking %, median over environments (MC s.e. of the median) [env bootstrap]; main beside")
    for n in ns:
        for k in (4, 8, 16):
            pre = f"eq|{k}|{k}|{n}|"; m, s, v = med_mc(D, envs, pre + "flip_naive"); ci = co.cluster_boot(v, envs); tv = np.array([T[e]["cells"][f"AB|{k}|{k}|{n}"]["flip_naive"][0] for e in envs])
            line = f"best of {k} on {n}: naive here {pc(m)} ({100 * s:.2f}) [{pc(ci[1])}, {pc(ci[2])}] main {pc(np.median(tv))}; mean here {pc(v.mean())} main {pc(tv.mean())}; max per-env |here - main| {100 * np.abs(v - tv).max():.2f} pts"
            if pre + "flip_fresh" in D[envs[0]]["cells"]:
                mf, sf, vf = med_mc(D, envs, pre + "flip_fresh"); tf = np.array([T[e]["cells"][f"AB|{k}|{k}|{n}"]["flip_fresh"][0] for e in envs]); line += f" | fresh here {pc(mf)} ({100 * sf:.2f}) main {pc(np.median(tf))}; naive - fresh median {100 * np.median(v - vf):+.2f} pts, mean {100 * np.mean(v - vf):+.2f} pts"
            sw, ssw, vsw = med_mc(D, envs, pre + "sigwrong_naive"); tsw = np.array([T[e]["cells"][f"AB|{k}|{k}|{n}"]["sigwrong_naive"][0] for e in envs]); _, _, vst = med_mc(D, envs, pre + "sigwrong_naive_strict")
            line += f" | sig & wrong: here {100 * sw:.2f} ({100 * ssw:.3f}) max {100 * vsw.max():.2f}, main {100 * np.median(tsw):.2f} max {100 * tsw.max():.2f}; zero-variance tests never significant: median {100 * np.median(vst):.2f} max {100 * vst.max():.2f}"
            print(line)
    print("\n   truth noise: the same naive rankings scored against a truth of m seeds (median over environments, %); a + b / sqrt(m) fitted to the per-environment MEAN curve")
    for n in ns:
        for k in (4, 16):
            pre = f"eq|{k}|{k}|{n}|"; ms = [m for m in MS if pre + f"flip_naive_T{m}" in D[envs[0]]["cells"]]
            cur = {m: np.array([D[e]["cells"][pre + f"flip_naive_T{m}"][0] for e in envs]) for m in ms}; line = f"best of {k} on {n}: " + ", ".join(f"m={m}: {pc(np.median(cur[m]))} (mean {pc(cur[m].mean())})" for m in ms)
            if pre + "flip_naive_Text" in D[envs[0]]["cells"]:
                ve = np.array([D[e]["cells"][pre + "flip_naive_Text"][0] for e in envs]); line += f"; extended truth: {pc(np.median(ve))} (mean {pc(ve.mean())})"
            hd = np.array([D[e]["cells"][pre + "halves_disagree"][0] for e in envs]); th = np.array([T[e]["cells"][f"AB|{k}|{k}|{n}"]["floor"][0] for e in envs])
            # per-environment extrapolation, then the median
            ex = np.array([fit_inv_sqrt(ms, [cur[m][i] for m in ms])[0] for i in range(len(envs))]); a_mean, b_mean = fit_inv_sqrt(ms, [cur[m].mean() for m in ms])
            line += f" | halves of the truth disagree (main 'floor'): here {pc(np.median(hd))} main {pc(np.median(th))} | extrapolated to a noise-free truth: median of per-environment fits {pc(np.median(np.clip(ex, 0, 1)))}, fit to the mean curve {pc(a_mean)} (truth-noise part at the full truth: {100 * b_mean / math.sqrt(ms[-1]):.1f} pts of the mean)"
            if lay == "RL-2":
                a5, b5 = fit_inv_sqrt([1, 2, 3, 5], [cur[m].mean() for m in (1, 2, 3, 5)]); line += f" | check of the extrapolation: fitted on m <= 5 only it gives {pc(a5)} for the mean; measured at m = 30: {pc(cur[30].mean())}"
            print("  ", line)
    if lay == "rl1b": continue
    print("\n(g) unequal searches 16 v 4: mean over the 2 x environments scenarios, % (MC s.e.) [env bootstrap]; main beside")
    for n in ns:
        sc = [(e, o) for e in envs for o in ("AB", "BA")]; cl = [e for e, o in sc]
        def col(name): return np.array([D[e]["cells"][f"{o}|16|4|{n}|{name}"][0] for e, o in sc]), np.array([D[e]["cells"][f"{o}|16|4|{n}|{name}"][1] for e, o in sc])
        def tcol(name): return np.array([T[e]["cells"][f"{o}|16|4|{n}"][name][0] for e, o in sc])
        wn, swn = col("win_naive"); wt, swt = col("win_true"); fw, sfw = col("falsewin_naive"); mcs = lambda s: 100 * math.sqrt((s ** 2).sum()) / len(s)
        cn = co.cluster_boot(wn, cl, stat=np.mean); ct = co.cluster_boot(wt, cl, stat=np.mean)
        line = f"n = {n}: reported ahead here {pc(wn.mean())} ({mcs(swn):.2f}) [{pc(cn[1])}, {pc(cn[2])}] main {pc(tcol('win_naive').mean())}; truly ahead here {pc(wt.mean())} ({mcs(swt):.2f}) [{pc(ct[1])}, {pc(ct[2])}] main {pc(tcol('win_true').mean())}; reported ahead but truly behind here {pc(fw.mean())} main {pc(tcol('falsewin_naive').mean())}"
        if f"AB|16|4|{n}|win_fresh" in D[envs[0]]["cells"]: line += f"; fresh ahead here {pc(col('win_fresh')[0].mean())} main {pc(tcol('win_fresh').mean())}; falsewin fresh here {pc(col('falsewin_fresh')[0].mean())}"
        print(line)
        ms = [m for m in MS if f"AB|16|4|{n}|win_true_T{m}" in D[envs[0]]["cells"]]; cur = {m: col(f"win_true_T{m}")[0].mean() for m in ms}; a, b = fit_inv_sqrt(ms, [cur[m] for m in ms])
        fwc = {m: col(f"falsewin_naive_T{m}")[0].mean() for m in ms}; af, bf = fit_inv_sqrt(ms, [fwc[m] for m in ms])
        line = "   truly ahead against a truth of m seeds: " + ", ".join(f"m={m}: {pc(cur[m])}" for m in ms)
        if f"AB|16|4|{n}|win_true_Text" in D[envs[0]]["cells"]: line += f"; extended truth {pc(col('win_true_Text')[0].mean())}"
        print(line + f" | extrapolated to a noise-free truth {pc(a)}; 'reported ahead, truly behind': " + ", ".join(f"m={m}: {pc(fwc[m])}" for m in ms) + f" -> {pc(af)}")
        # median instead of mean; and unweighted over orientations
        print(f"   medians over scenarios: reported {pc(np.median(wn))}, truly {pc(np.median(wt))}; scenarios with reported - true > 2 MCSE: {int((wn - wt > 2 * np.hypot(swn, swt)).sum())} of {len(sc)}; < -2 MCSE: {int((wn - wt < -2 * np.hypot(swn, swt)).sum())}")
