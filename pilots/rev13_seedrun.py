"""Run one analysis script of this repository in a single process, optionally with every random stream shifted.

    python -I -B pilots/rev13_seedrun.py OFFSET path/to/script.py [the script's own arguments]

OFFSET 0   the script runs with its own seeds. The only change is that multiprocessing.Pool is replaced by an
           in-process pool, so that exactly one process works; the output equals that of the script started directly.
OFFSET k   (k = 1, 2, ...) every call numpy.random.default_rng(seed) in the script and in the modules it imports
           becomes default_rng([*seed, 977000 + k]): the same analysis with independent random streams (seed draws,
           tie keys, bootstrap resamples). Output file names do not change, so run it in a copy of the repository.

The Monte Carlo standard errors printed in the paper are standard deviations over such
replicate runs (pilots/rev13_replicates.py collects them), and docs/rerun_log.md records the end-to-end regeneration
that used OFFSET 0.
"""
import os, runpy, sys

off = int(sys.argv[1]); script = os.path.abspath(sys.argv[2]); sys.argv = [script] + sys.argv[3:]
import multiprocessing
import numpy as np


class _InProcessPool:
    def __init__(self, *a, **k): pass
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def map(self, f, it, chunksize=None): return [f(x) for x in it]
    def imap(self, f, it, chunksize=None): return (f(x) for x in it)
    imap_unordered = imap
    def starmap(self, f, it, chunksize=None): return [f(*x) for x in it]
    def close(self): pass
    def join(self): pass
    def terminate(self): pass


multiprocessing.Pool = _InProcessPool
if off:
    _orig = np.random.default_rng

    def _shifted(seed=None, *a, **k):
        # libraries (scipy) pass generators, bit generators or seed sequences through default_rng: leave those alone
        if isinstance(seed, (np.random.Generator, np.random.BitGenerator, np.random.SeedSequence)): return _orig(seed, *a, **k)
        if seed is None:
            import traceback
            f = traceback.extract_stack(limit=2)[0]
            sys.stderr.write(f"rev13_seedrun: unseeded generator requested at {f.filename}:{f.lineno}\n")
            return _orig(seed, *a, **k)
        s = [int(x) for x in (seed if isinstance(seed, (list, tuple, np.ndarray)) else [seed])]
        return _orig(s + [977000 + off], *a, **k)

    np.random.default_rng = _shifted
sys.path.insert(0, os.path.dirname(script))
runpy.run_path(script, run_name="__main__")
