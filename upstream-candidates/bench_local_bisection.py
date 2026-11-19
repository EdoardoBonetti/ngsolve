"""bench_local_bisection: per-level cost of netgen mesh.Refine() on a 3D graded hierarchy, and a fingerprint of the
refined mesh and its topology for comparing two netgen builds.

Purpose: netgen's bisection should cost O(#changed elements) per level (branch feature-local-bisection). The run
times every Refine() and records the netgen timer deltas (Bisect, MarkHangingTets, copy tets, Topology::Update and its
parts) per level; --fingerprint also stores, per level, a hash of the element vertex lists, the parent elements, the
parent vertices, the edge and face vertex lists and the element-to-edge/face numbers (and the arrays of the last
level), so that the old and the new code can be compared level by level (compare with --compare A.npz B.npz).

Hierarchy (a graded AFEM-like hierarchy towards a vertex singularity): structured (-1/2,1/2)^3 tet mesh
(MakeStructured3DMesh, n^3 cubes of 6 tets, octant materials), u uniform levels, then graded levels that bisect every
element with a vertex within 2 h of the origin, h = largest edge of the elements at the origin; stop when h stalls.
An H1 P1 space (autoupdate) is kept, as in the AFEM loop.

Command:
  MEMCAP=12G CORES=8 saferun python3 bench_local_bisection.py --depth 45 --threads 8 [--fingerprint fp.npz]
  python3 bench_local_bisection.py --compare old.npz new.npz
Correct: --compare reports every level equal (elements, parents, edges, faces, element edges/faces).
Writes results/local_bisection_L<depth>_u<u><tag>_<variant>.json (common.py provenance: wall time, peak memory,
machine label, threads, command, commit; per-level times and timer deltas).
"""
import argparse
import hashlib
import os
import sys
import time

import numpy as np


def graded_marks(ng, kind, h_prev):
    els = ng.Elements3D().NumPy()
    if kind == "u":
        return np.ones(len(els), dtype=bool), h_prev
    pts = np.asarray(ng.Coordinates())
    nodes = els["nodes"][:, :4].astype(np.int64) - 1
    dv = np.linalg.norm(pts, axis=1)[nodes].min(axis=1)
    X = pts[nodes[np.flatnonzero(dv < 1e-14)]]
    h = np.max(np.linalg.norm(X[:, :, None, :] - X[:, None, :, :], axis=3), axis=(1, 2)).max()
    if h < 1e-14 or (h_prev is not None and h > 0.75 * h_prev):
        return None, h
    return dv <= 2.0 * h, h


def make_mesh(n):
    from ngsolve import Mesh
    from ngsolve.meshes import MakeStructured3DMesh
    mesh = MakeStructured3DMesh(hexes=False, nx=n, ny=n, nz=n)
    ng = mesh.ngmesh
    els = ng.Elements3D().NumPy()
    pts = np.asarray(ng.Coordinates())
    cen = pts[els["nodes"][:, :4].astype(np.int64) - 1].mean(axis=1)
    els["index"][:] = 1 + ((cen[:, 0] > .5) * 1 + (cen[:, 1] > .5) * 2 + (cen[:, 2] > .5) * 4).astype(np.int32)
    for i in range(8):
        ng.SetMaterial(i + 1, f"b{i}")
    c = ng.Coordinates()
    c -= 0.5
    c[np.abs(c) < 1e-12] = 0.0
    return Mesh(ng)


def fingerprint(mesh):
    """Arrays describing the mesh, its multilevel parents and its topology (edge/face numbering included)."""
    from ngsolve import VOL, BND
    ng = mesh.ngmesh
    e3 = ng.Elements3D().NumPy()
    e2 = ng.Elements2D().NumPy()
    fp = dict(
        els=e3["nodes"][:, :4].astype(np.int32), elidx=e3["index"].astype(np.int32),
        sels=e2["nodes"][:, :3].astype(np.int32), selidx=e2["index"].astype(np.int32),
        segs=np.asarray(ng._getSegments(), dtype=np.int32),
        parents=np.asarray(ng.parentelements, dtype=np.int64),
        sparents=np.asarray(ng.parentsurfaceelements, dtype=np.int64),
        pts=np.asarray(ng.Coordinates()).copy(),
        edges=np.asarray(ng._getWireframe(), dtype=np.int32),
        pverts=np.array([mesh.GetParentVertices(v) for v in range(mesh.nv)], dtype=np.int32),
        faces=np.array([[v.nr for v in f.vertices] + [-1] * (4 - len(f.vertices)) for f in mesh.faces], dtype=np.int32),
        eledges=np.array([[e.nr for e in el.edges] for el in mesh.Elements(VOL)], dtype=np.int32),
        elfaces=np.array([[f.nr for f in el.faces] for el in mesh.Elements(VOL)], dtype=np.int32),
        seledges=np.array([[e.nr for e in el.edges] for el in mesh.Elements(BND)], dtype=np.int32),
        selfaces=np.array([[f.nr for f in el.faces] for el in mesh.Elements(BND)], dtype=np.int32),
    )
    return fp


def digest(fp):
    return {k: hashlib.sha1(np.ascontiguousarray(v).tobytes()).hexdigest()[:16] for k, v in fp.items()}


def compare(fa, fb):
    A, B = np.load(fa, allow_pickle=True), np.load(fb, allow_pickle=True)
    da, db = A["digests"].tolist(), B["digests"].tolist()
    ok = True
    for lev, (a, b) in enumerate(zip(da, db)):
        diff = [k for k in a if a[k] != b.get(k)]
        print(f"level {lev:2d}: {'equal' if not diff else 'DIFFER: ' + ', '.join(diff)}")
        ok &= not diff
    if len(da) != len(db):
        print("different number of levels", len(da), len(db)); ok = False
    print("ALL EQUAL" if ok else "NOT EQUAL")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--depth", type=int, default=45)
    ap.add_argument("--uniform", type=int, default=0)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--threads", type=int, default=int(os.environ.get("NGS_NUM_THREADS", "4")))
    ap.add_argument("--fingerprint", default="")
    ap.add_argument("--no-fes", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--compare", nargs=2)
    args = ap.parse_args()
    if args.compare:
        sys.exit(0 if compare(*args.compare) else 1)

    import ngsolve
    from ngsolve import H1, SetNumThreads, TaskManager
    import json
    from common import RESULTS, build_info, peak_mem_mb, public, script_commit
    t_start = time.perf_counter()
    SetNumThreads(args.threads)
    ngsolve.ngsglobals.msg_level = 0
    name = f"local_bisection_L{args.depth}_u{args.uniform}{args.tag}"
    metrics = {}
    with TaskManager():
        mesh = make_mesh(args.n)
        ng = mesh.ngmesh
        fes = None if args.no_fes else H1(mesh, order=1, autoupdate=True)
        levels, digests, h, last_fp = [], [], None, None
        for step, kind in enumerate(["u"] * args.uniform + ["g"] * args.depth):
            mask, h = graded_marks(ng, kind, h)
            if mask is None:
                metrics["stop"] = dict(step=step, h=float(h))
                break
            ng.Elements3D().NumPy()["refine"][:] = mask
            ne0 = mesh.ne
            tb = {x["name"]: x["time"] for x in ngsolve.Timers()}
            t = time.perf_counter(); mesh.Refine(); dt = time.perf_counter() - t
            ta = {x["name"]: x["time"] for x in ngsolve.Timers()}
            td = {k: v - tb.get(k, 0.0) for k, v in ta.items() if v - tb.get(k, 0.0) > 1e-5}
            row = dict(level=step, kind=kind, marked=int(mask.sum()), ne_before=ne0, ne=mesh.ne, nv=mesh.nv,
                       ndof=fes.ndof if fes else None, t_refine=dt, timers=td)
            levels.append(row)
            print(f"L{step:2d} ne {mesh.ne:9d} marked {row['marked']:7d} new {mesh.ne - ne0:7d} | refine {dt:.4f} "
                  f"netgen {td.get('MeshAccess::Refine netgen', 0):.4f} bisect {td.get('Bisect', 0):.4f} "
                  f"topo {td.get('Topology::Update', 0):.4f}", flush=True)
            if args.fingerprint:
                last_fp = fingerprint(mesh)
                digests.append(digest(last_fp))
        names = sorted({k for r in levels for k in r["timers"]})
        tot = {k: float(sum(r["timers"].get(k, 0.0) for r in levels)) for k in names}
        tot["t_refine"] = float(sum(r["t_refine"] for r in levels))
        metrics.update(levels=levels, totals=tot, unknowns=levels[-1]["ndof"], ne=levels[-1]["ne"])
        print("totals (s):", {k: round(v, 3) for k, v in sorted(tot.items(), key=lambda kv: -kv[1]) if v > 0.01})
        if args.fingerprint:
            np.savez_compressed(args.fingerprint, digests=np.array(digests, dtype=object), **last_fp)
            metrics["fingerprint"] = public(os.path.abspath(args.fingerprint))
    out = {"name": name, **build_info(), "params": vars(args), "data": metrics,
           "wall_s": time.perf_counter() - t_start, "peak_mem_mb": peak_mem_mb(),
           "machine": os.environ.get("NGS_MACHINE", "mac"), "threads": args.threads, "cpu_count": os.cpu_count(),
           "command": public(" ".join([sys.executable.split("/")[-1]] + sys.argv)),
           "script_commit": script_commit(), "date": time.strftime("%Y-%m-%d %H:%M:%S")}
    RESULTS.mkdir(exist_ok=True)
    f = RESULTS / f"{name}_{out['variant']}.json"
    f.write_text(json.dumps(out, indent=1))
    print(f"wall {out['wall_s']:.1f} s, peak {out['peak_mem_mb']:.0f} MB ->", public(str(f)))


if __name__ == "__main__":
    main()
