"""keep_internal_operators: with BilinearForm(condense=True, keep_internal=False), the members harmonic_extension,
harmonic_extension_trans and inner_solve segfault when applied (NGSolve 6.2.2608-427-gf3288d37f, Mac), although the flag
doc says the local matrices are "recomputed on demand"; ComputeInternal works. Found 2026-11-13 (KG ngs-bug-keep-internal-operators).
Run: python3 keep_internal_operators.py KEEP STEP   (KEEP 0|1; STEP het|he|is|ci)
Correct (after a fix): every STEP prints "... ok" for KEEP 0 as for KEEP 1, or a Python exception instead of a crash."""
import sys
from ngsolve import *
from netgen.geom2d import unit_square
mesh = Mesh(unit_square.GenerateMesh(maxh=0.2))
V = L2(mesh, order=3); F = FacetFESpace(mesh, order=3, dirichlet=".*"); X = V * F
(u, uh), (v, vh) = X.TnT(); n = specialcf.normal(2); h = specialcf.mesh_size
dS = dx(element_boundary=True)
keep = bool(int(sys.argv[1])); step = sys.argv[2]
a = BilinearForm(X, condense=True, keep_internal=keep)
a += grad(u) * grad(v) * dx + (-grad(u) * n * (v - vh) - grad(v) * n * (u - uh) + 10 * 4 ** 2 / h * (u - uh) * (v - vh)) * dS
f = LinearForm(1 * v * dx).Assemble(); a.Assemble()
gf = GridFunction(X); r = f.vec.CreateVector(); r.data = f.vec
print("assembled", flush=True)
if step in ("het", "all"):
    r.data += a.harmonic_extension_trans * r; print("harmonic_extension_trans ok", flush=True)
gf.vec.data = a.mat.Inverse(X.FreeDofs(True)) * r; print("trace solve ok", flush=True)
if step in ("he", "all"):
    gf.vec.data += a.harmonic_extension * gf.vec; print("harmonic_extension ok", flush=True)
if step in ("is", "all"):
    gf.vec.data += a.inner_solve * r; print("inner_solve ok", flush=True)
if step == "ci":
    a.ComputeInternal(gf.vec, f.vec); print("ComputeInternal ok", flush=True)
print("L2 norm", Norm(gf.vec))
