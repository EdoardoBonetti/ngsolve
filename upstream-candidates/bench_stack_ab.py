"""bench_stack_ab: the hot paths of the research chats, timed and checked on two NGSolve builds (A/B of a stack update).

Purpose: after merging upstream into the fork, show that the new build gives the same numbers as the old one (to
round-off) and is not slower, on: assembly, the multigrid-preconditioned CG solve, block Gauss-Seidel Smooth with
`patches`, the matrix-free BTDTB apply (mf=MFOpts()), and the dense bla Eigh / SVD.
Problem: -Δu + u = 1 on the unit cube, H1 order 2, homogeneous Dirichlet on all faces, nested meshes
(unit_cube maxh=0.3, refined --nref times).
Run:  NGS_VARIANT=old|new python3 bench_stack_ab.py --nref 0..4 [--threads 8]   (nref 4: ~1.2e6 dofs)
      (old: PYTHONPATH/DYLD_LIBRARY_PATH/NETGENDIR at the old prefix, see ab_stack.sh)
Writes results/stack_ab_n<nref>_<variant>.json (times, dofs, norms, provenance) and the raw vectors as
results/stack_ab_n<nref>_<variant>.npz (local only), which compare_stack_ab.py compares.
Correct: every vector of new equals old to ~1e-12 relative, the CG iteration counts agree, times within noise.
"""
import argparse, time
import numpy as np
from common import save, RESULTS
from ngsolve import *
from ngsolve.bla import Matrix
from netgen.csg import unit_cube

p = argparse.ArgumentParser()
p.add_argument("--nref", type=int, default=0)
p.add_argument("--threads", type=int, default=8)
p.add_argument("--reps", type=int, default=5)
args = p.parse_args()
t_start = time.perf_counter()
SetNumThreads(args.threads)
out, raw = {"nref": args.nref, "order": 2}, {}


def timed(key, fn, reps=1):
    ts = []
    for _ in range(reps):
        t = time.perf_counter(); r = fn(); ts.append(time.perf_counter() - t)
    out[key + "_s"] = min(ts)
    return r


with TaskManager():
    mesh = Mesh(unit_cube.GenerateMesh(maxh=0.3))
    fes = H1(mesh, order=2, dirichlet=".*")
    u, v = fes.TnT()
    a = BilinearForm(grad(u) * grad(v) * dx + u * v * dx)
    pre = Preconditioner(a, "multigrid")
    f = LinearForm(1 * v * dx)
    a.Assemble()
    for _ in range(args.nref):
        mesh.Refine()
        fes.Update()
        a.Assemble()
    f.Assemble()
    out["ndof"] = fes.ndof
    out["ne"] = mesh.ne

    # assembly of the same form, without the preconditioner, on the finest mesh
    a2 = BilinearForm(grad(u) * grad(v) * dx + u * v * dx)
    timed("assemble", a2.Assemble, args.reps)

    # multigrid-preconditioned CG
    gfu = GridFunction(fes)
    its = []
    def solve():
        gfu.vec[:] = 0
        its.clear()
        return solvers.CG(mat=a.mat, pre=pre.mat, rhs=f.vec, sol=gfu.vec, tol=1e-10, maxsteps=200, printrates=False,
                          callback=lambda k, r: its.append(k))
    timed("mg_cg", solve)
    r = f.vec.CreateVector(); r.data = f.vec - a.mat * gfu.vec
    proj = Projector(fes.FreeDofs(), True)                  # residual on the free dofs only
    r.data = proj * r; rf = f.vec.CreateVector(); rf.data = proj * f.vec
    out["mg_cg_residual"] = Norm(r) / Norm(rf)
    out["mg_cg_iterations"] = len(its)
    raw["u"] = gfu.vec.FV().NumPy().copy()

    # block Gauss-Seidel on vertex patches, every second block (patches)
    blocks = fes.CreateSmoothingBlocks(blocktype="vertexpatch")
    bj = a2.mat.CreateBlockSmoother(blocks)
    nb = len(blocks)
    patches = BitArray(nb); patches.Clear()
    for i in range(0, nb, 2):
        patches.Set(i)
    out["nblocks"] = nb
    xs = f.vec.CreateVector()
    def smooth():
        xs[:] = 0
        bj.Smooth(xs, f.vec, 2, patches)
        bj.SmoothBack(xs, f.vec, 2, patches)
    timed("smooth_patches", smooth, args.reps)
    raw["smooth"] = xs.FV().NumPy().copy()

    # matrix-free BTDTB apply against the assembled matrix
    try:
        from ngsolve.comp import MFOpts
        amf = BilinearForm(grad(u) * grad(v) * dx + u * v * dx, mf=MFOpts()).Assemble()
        xr = a2.mat.CreateColVector(); xr.SetRandom(1)
        y0 = a2.mat.CreateColVector(); y1 = a2.mat.CreateColVector()
        y0.data = a2.mat * xr
        def mfapply():
            y1.data = amf.mat * xr
        timed("mf_apply", mfapply, args.reps)
        timed("sparse_apply", lambda: y0.__setattr__("data", a2.mat * xr), args.reps)
        out["mf_info"] = str(amf.mat.GetOperatorInfo()).split("\n")[0][:120]
        out["mf_constd"] = "constD" in str(amf.mat.GetOperatorInfo())
        d = y1.CreateVector(); d.data = y1 - y0
        out["mf_vs_sparse_rel"] = Norm(d) / Norm(y0)
        raw["mf"] = y1.FV().NumPy().copy()
    except Exception as e:
        out["mf_error"] = f"{type(e).__name__}: {e}"[:200]

# dense bla factorizations (fixed matrices, independent of nref)
rng = np.random.default_rng(0)
n = 400
B = rng.standard_normal((n, n)); S = Matrix(B + B.T)
lam, V = timed("eigh400", lambda: S.Eigh(), args.reps)
raw["eigh"] = np.asarray(lam).copy()
A = Matrix(rng.standard_normal((2000, 300)))
U, s, Vh = timed("svd2000x300", lambda: A.SVD(), args.reps)
raw["svd"] = np.asarray(s).copy()

res = save(f"stack_ab_n{args.nref}", out, t_start, args.threads)
np.savez(RESULTS / f"{res['name']}_{res['variant']}.npz", **raw)   # name carries NGS_TAG (round)
