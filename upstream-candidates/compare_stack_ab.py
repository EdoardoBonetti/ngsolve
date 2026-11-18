"""compare_stack_ab: table of bench_stack_ab.py results, old build against new build.

Purpose: per size, the time of each hot path on both builds and the largest relative difference of the raw vectors
(solution, smoothed vector, matrix-free apply, eigenvalues, singular values).
Run:  python3 compare_stack_ab.py [old new]       (the NGS_VARIANT labels, default old new)
Correct: max rel. differences at round-off (≲1e-12), time ratios near 1.
"""
import json, sys
import numpy as np
from common import RESULTS

A, B = (sys.argv[1:3] if len(sys.argv) > 2 else ("old", "new"))
KEYS = ["assemble", "mg_cg", "smooth_patches", "mf_apply", "sparse_apply", "eigh400", "svd2000x300"]
for f in sorted(RESULTS.glob(f"stack_ab_n*_{A}.json")):
    tag = f.name[: -len(f"_{A}.json")]
    fb = RESULTS / f"{tag}_{B}.json"
    if not fb.exists():
        continue
    ja, jb = json.loads(f.read_text()), json.loads(fb.read_text())
    da, db = ja["data"], jb["data"]
    print(f"\n{tag}: {da['ndof']} dofs, {ja['threads']} threads, {ja['machine']}; "
          f"{A} {ja['ngsolve_version']} ({ja['wall_s']:.1f} s), {B} {jb['ngsolve_version']} ({jb['wall_s']:.1f} s)")
    print(f"  {'path':16s} {A + ' [s]':>10s} {B + ' [s]':>10s} {'ratio':>7s}")
    for k in KEYS:
        ta, tb = da.get(k + "_s"), db.get(k + "_s")
        if ta is not None and tb is not None:
            print(f"  {k:16s} {ta:10.4f} {tb:10.4f} {tb / ta:7.2f}")
    for k in ["mg_cg_iterations", "mg_cg_residual", "mf_vs_sparse_rel", "mf_constd", "mf_error"]:
        if k in da or k in db:
            print(f"  {k:16s} {A}: {da.get(k)}  {B}: {db.get(k)}")
    ra, rb = np.load(RESULTS / f"{tag}_{A}.npz"), np.load(RESULTS / f"{tag}_{B}.npz")
    for k in ra.files:
        if k in rb.files:
            x, y = ra[k], rb[k]
            print(f"  max rel diff {k:8s} {np.abs(x - y).max() / max(np.abs(x).max(), 1e-300):.2e}")
