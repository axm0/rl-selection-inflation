import json, sys, math
import numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import a6_core as co
main = json.load(open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))) + "/pilots/out/rev7_narrow.json"))["summary"]
for tag, coll, ns in (("rl1", "RL-1", (3,)), ("rl2", "RL-2", (3, 5)), ("rl2_p25", "RL-2", (3, 5))):
    try: L = json.load(open(__import__("os").path.dirname(__import__("os").path.abspath(__file__)) + f"/a6_a_{tag}_s1.json"))
    except FileNotFoundError: continue
    env = [r["env"] for r in L]; print(f"\n== {tag}: {len(L)} landscapes")
    for n in ns:
        for k in (4, 8, 16):
            g = lambda p, a: np.array([r[f"{p}|{k}|{n}"][a] for r in L], float); gb = lambda p, a: np.array([r[f"{p}|{k}|{n}"][a] for r in L], float)
            oa, oq = g("all", "own"), g("quarter", "own"); sa, sq = g("all", "share_ceiling"), g("quarter", "share_ceiling")
            ba, bq = gb("all", "own_b"), gb("quarter", "own_b"); sba, sbq = gb("all", "sc_b"), gb("quarter", "sc_b")
            mc = lambda b: float(np.median(b, 0).std(ddof=1) / math.sqrt(b.shape[1]))
            rb = np.median(bq, 0) / np.median(ba, 0); mcr = float(rb.std(ddof=1) / math.sqrt(len(rb)))
            ci = co.cluster_boot(np.arange(len(L)), env, stat=lambda ix: np.median(oq[ix.astype(int)]) / np.median(oa[ix.astype(int)]))
            dif = oq - oa; fin = np.isfinite(dif)
            t = main.get(f"{coll}|quarter|k{k}_n{n}", {}); ta = main.get(f"{coll}|all|k{k}_n{n}", {})
            tq = t.get("own_se_median", [float('nan')])[0]; tal = ta.get("own_se_median", [float('nan')])[0]
            print(f"k{k} n{n}: own s.e. all {np.median(oa):.3f} (mc {mc(ba):.3f}) quarter {np.median(oq):.3f} (mc {mc(bq):.3f}) | ratio of medians {np.median(oq)/np.median(oa):.2f} (mc {mcr:.2f}) env-boot [{ci[1]:.2f}, {ci[2]:.2f}] | main {tal:.2f} -> {tq:.2f} ratio {tq/tal:.2f}"
                  f" | larger in {int((dif[fin] > 0).sum())}/{int(fin.sum())}, median per-landscape ratio {np.median((oq/oa)[fin]):.2f}"
                  f" | share of ceiling (nominal s.e.) all {np.median(sa):.3f} quarter {np.median(sq):.3f} (mc {mc(sbq):.3f}; main {t.get('share_ceiling_median',[float('nan')])[0]:.3f}); max landscape {np.max(sq):.2f}, landscapes above 0.5: {int((sq > 0.5).sum())}, above 0.6: {int((sq>0.6).sum())}"
                  f" | own s.e. / e_k: quarter {np.median(oq)/co.emax(k):.2f}; landscapes with own-s.e. inflation above e_k: {int((oq > co.emax(k)).sum())} | flagged(q) {int((g('quarter','zero')>0.05).sum())}")
