"""bench_dense_kernels: NGSolve's dense kernels (ngbla) against the system BLAS/LAPACK, by size and by load.

Purpose: categorise where ngbla's own dense product is slower than BLAS dgemm, and how the dense inverse behaves when
several are computed at once, as in the static condensation of an assembly loop (comp/bilinearform.cpp: one
CalcInverse and three products per element, all elements in parallel). Found on a 7-field space-time HDG system
(n_i = 1183 interior, n_o = 364 coupling unknowns per quad at order 12), where the product is the expensive part.
Operations, for n = 16 ... 2048 (square) and the element shape 1183 x 1183 x 364:
    product   C = A B        bla.Matrix * bla.Matrix (ngbla NgGEMM)      against numpy A @ B (BLAS dgemm)
    inverse   A^-1           bla.Matrix.I (CalcInverse: LAPACK from n = 100) against numpy.linalg.inv (getrf + getri)
    lusolve   A^-1 B         numpy.linalg.solve (getrf + getrs), the alternative to the explicit inverse (BLAS only)
Each operation runs in k processes at once (k = 1 and --procs), every process with ONE thread for BLAS and NGSolve,
for --seconds each; reported: operations per second summed over the processes, GFlop/s (2 n^2 m for a product,
2 n^3 for an inverse, 2/3 n^3 + 2 n^2 m for lusolve) and the scaling k -> throughput.
The numpy calls are the baseline being measured against, hence their NGS-GAP tags.
Run (Mac):     source env.sh fork; python3 bench_dense_kernels.py --procs 8
Run (server):  NGS_MACHINE=tensor python3 bench_dense_kernels.py --procs 16
Out: results/dense_kernels_<variant>.json (per row: op, lib, n, m, k, ops_per_s, gflops) and a table on screen.
Correct: for one process the two libraries give the same product and inverse to 1e-10 relative (checked per size).
"""
import argparse, os, time
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NGS_NUM_THREADS"):
    os.environ[v] = "1"                       # one thread per process: the element loop is the parallel level
import multiprocessing as mp
import numpy as np


def flops(op, n, m):
    return {"product": 2.0 * n * n * m, "inverse": 2.0 * n ** 3, "lusolve": 2.0 / 3 * n ** 3 + 2.0 * n * n * m}[op]


def make(op, lib, n, m, seed):
    from ngsolve import bla
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n, n)) + n * np.eye(n); B = rng.standard_normal((n, m))
    if lib == "ngbla":
        Am, Bm = bla.Matrix(A.copy()), bla.Matrix(B.copy())
        return {"product": lambda: Am * Bm, "inverse": lambda: Am.I}[op], A, B
    return {"product": lambda: A @ B,                         # NGS-GAP: ngs-dense-gemm (numpy baseline)
            "inverse": lambda: np.linalg.inv(A),              # NGS-GAP: ngs-dense-gemm (numpy baseline)
            "lusolve": lambda: np.linalg.solve(A, B)}[op], A, B   # NGS-GAP: ngs-dense-gemm (numpy baseline)


def work(op, lib, n, m, seconds, q):
    f, _, _ = make(op, lib, n, m, os.getpid())
    f(); t0 = time.perf_counter(); c = 0
    while time.perf_counter() - t0 < seconds or c < 3:
        f(); c += 1
    q.put(c / (time.perf_counter() - t0))


def throughput(op, lib, n, m, k, seconds):
    q = mp.Queue(); ps = [mp.Process(target=work, args=(op, lib, n, m, seconds, q)) for _ in range(k)]
    [p.start() for p in ps]; r = sum(q.get() for _ in ps); [p.join() for p in ps]
    return r


if __name__ == "__main__":
    mp.set_start_method("spawn")
    from common import save
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[16, 32, 64, 128, 256, 512, 1024, 2048])
    ap.add_argument("--procs", type=int, default=8, help="processes at once for the loaded measurement")
    ap.add_argument("--seconds", type=float, default=1.0)
    a = ap.parse_args()
    t0 = time.perf_counter()
    shapes = [(n, n) for n in a.sizes] + [(1183, 364)]
    agree = {}
    for n, m in shapes:                       # same results from both libraries (one process)
        fp, A, B = make("product", "ngbla", n, m, 0); fq, _, _ = make("product", "blas", n, m, 0)
        fi, _, _ = make("inverse", "ngbla", n, m, 0); fj, _, _ = make("inverse", "blas", n, m, 0)
        P = fq(); I = fj()
        agree[f"{n}x{m}"] = [float(np.abs(np.asarray(fp().NumPy()) - P).max() / np.abs(P).max()),
                             float(np.abs(np.asarray(fi().NumPy()) - I).max() / np.abs(I).max())]
    rows = []
    print(f"{'op':8s} {'n':>5s} {'m':>5s} {'k':>3s} | {'ngbla ops/s':>12s} {'GF/s':>7s} | {'blas ops/s':>12s} {'GF/s':>7s} | blas/ngbla")
    for op in ("product", "inverse", "lusolve"):
        for n, m in shapes:
            for k in (1, a.procs):
                r = {}
                for lib in (("ngbla", "blas") if op != "lusolve" else ("blas",)):
                    r[lib] = throughput(op, lib, n, m, k, a.seconds)
                    rows.append(dict(op=op, lib=lib, n=n, m=m, k=k, ops_per_s=r[lib], gflops=r[lib] * flops(op, n, m) / 1e9))
                g = lambda lib: r[lib] * flops(op, n, m) / 1e9 if lib in r else float("nan")
                print(f"{op:8s} {n:5d} {m:5d} {k:3d} | {r.get('ngbla', float('nan')):12.1f} {g('ngbla'):7.1f} | {r['blas']:12.1f} {g('blas'):7.1f} | "
                      f"{r['blas'] / r['ngbla'] if 'ngbla' in r else float('nan'):6.2f}", flush=True)
    try:
        import io, contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            np.show_config()
        blas = [l.strip() for l in buf.getvalue().splitlines() if "name:" in l or "openblas configuration" in l][:4]
    except Exception:
        blas = []
    save("dense_kernels", dict(rows=rows, agreement_rel=agree, numpy=np.__version__, numpy_blas=blas, procs=a.procs,
                               seconds=a.seconds, note="one thread per process; k processes at once"), t0, a.procs)
