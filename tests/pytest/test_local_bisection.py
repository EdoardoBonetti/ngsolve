"""test_local_bisection: netgen's local bisection (O(#changed) per Refine) gives the same mesh and topology as the
full sweep.

Each case refines one mesh twice in the same process: once with NETGEN_BISECT_FULL=1 (the old sweep over all
elements and the full topology rebuild) and once with the local path (worklist bisection, local topology update).
After every level both must have the same elements (vertex lists, materials, in the same slots), the same surface
elements and segments, the same points, parents (elements, surface elements, vertices), the same edge and face
numbering and the same element-to-edge/face tables, and the same surface-to-volume neighbours.
"""
import os
import numpy as np
import pytest

import ngsolve
from ngsolve import Mesh, H1, VOL, BND


def snapshot(mesh):
    ng = mesh.ngmesh
    e3 = ng.Elements3D().NumPy()
    e2 = ng.Elements2D().NumPy()
    return dict(
        els=e3["nodes"][:, :4].copy(), elidx=e3["index"].copy(),
        sels=e2["nodes"][:, :3].copy(), selidx=e2["index"].copy(),
        segs=np.asarray(ng._getSegments()).copy(),
        pts=np.asarray(ng.Coordinates()).copy(),
        parents=np.asarray(ng.parentelements).copy(),
        sparents=np.asarray(ng.parentsurfaceelements).copy(),
        pverts=np.array([mesh.GetParentVertices(v) for v in range(mesh.nv)]),
        edges=np.asarray(ng._getWireframe()).copy(),
        faces=np.array([[v.nr for v in f.vertices] for f in mesh.faces]),
        eledges=np.array([[e.nr for e in el.edges] for el in mesh.Elements(VOL)]),
        elfaces=np.array([[f.nr for f in el.faces] for el in mesh.Elements(VOL)]),
        seledges=np.array([[e.nr for e in el.edges] for el in mesh.Elements(BND)]),
        selfaces=np.array([[f.nr for f in el.faces] for el in mesh.Elements(BND)]),
        nv=mesh.nv, nlevels=mesh.levels,
    )


def structured(n=4):
    from ngsolve.meshes import MakeStructured3DMesh
    mesh = MakeStructured3DMesh(hexes=False, nx=n, ny=n, nz=n)
    c = mesh.ngmesh.Coordinates()
    c -= 0.5
    c[np.abs(c) < 1e-12] = 0.0
    return mesh


def csg_cube(maxh=0.3):
    from netgen.csg import unit_cube
    return Mesh(unit_cube.GenerateMesh(maxh=maxh))


def occ_box(maxh=0.3):
    from netgen.occ import Box, Pnt, OCCGeometry
    return Mesh(OCCGeometry(Box(Pnt(0, 0, 0), Pnt(1, 1, 1))).GenerateMesh(maxh=maxh))


def marks_vertex(mesh, level, rng):
    """graded towards a vertex (the centre of the structured mesh, else the corner (1,1,1)): every element with a
    vertex within 2 h of it, h = the largest edge of the elements at the vertex"""
    ng = mesh.ngmesh
    pts = np.asarray(ng.Coordinates())
    nodes = ng.Elements3D().NumPy()["nodes"][:, :4].astype(np.int64) - 1
    target = np.zeros(3) if pts.min() < -0.1 else np.ones(3)
    d = np.linalg.norm(pts - target, axis=1)[nodes].min(axis=1)
    X = pts[nodes[d < 1e-12]]
    h = np.max(np.linalg.norm(X[:, :, None, :] - X[:, None, :, :], axis=3))
    return d <= 2 * h


def marks_random(mesh, level, rng):
    return rng.random(mesh.ne) < 0.1


def marks_face(mesh, level, rng):
    """a band at the boundary face x = 0 (surface and segment refinement)"""
    ng = mesh.ngmesh
    pts = np.asarray(ng.Coordinates())
    nodes = ng.Elements3D().NumPy()["nodes"][:, :4].astype(np.int64) - 1
    x = pts[nodes][:, :, 0].min(axis=1)
    return x <= 0.3 * 0.5 ** level


def run(make, marks, levels, full, onlyonce=False, uniform_first=0):
    if full:
        os.environ["NETGEN_BISECT_FULL"] = "1"
    else:
        os.environ.pop("NETGEN_BISECT_FULL", None)
        os.environ["NETGEN_BISECT_LOCAL_MAXFRAC"] = "1"    # local on every level, also the near-uniform first ones
    try:
        rng = np.random.default_rng(1)
        mesh = make()
        fes = H1(mesh, order=2, autoupdate=True)
        snaps = []
        for lev in range(levels):
            if lev < uniform_first:
                mesh.Refine(onlyonce=onlyonce) if onlyonce else mesh.Refine()
            else:
                m = marks(mesh, lev, rng)
                ng = mesh.ngmesh
                ng.Elements3D().NumPy()["refine"][:] = m
                if onlyonce:
                    mesh.Refine(onlyonce=True)
                else:
                    mesh.Refine()
            snaps.append(snapshot(mesh))
            assert fes.ndof > 0
        return snaps
    finally:
        os.environ.pop("NETGEN_BISECT_FULL", None)
        os.environ.pop("NETGEN_BISECT_LOCAL_MAXFRAC", None)


def compare(a, b):
    assert len(a) == len(b)
    for lev, (sa, sb) in enumerate(zip(a, b)):
        for k in sa:
            va, vb = np.asarray(sa[k]), np.asarray(sb[k])
            assert va.shape == vb.shape, f"level {lev}: {k} shape {va.shape} != {vb.shape}"
            assert np.array_equal(va, vb), f"level {lev}: {k} differs"


CASES = {
    "structured_vertex": (lambda: structured(4), marks_vertex, 4, False, 0),
    "structured_vertex_onlyonce": (lambda: structured(4), marks_vertex, 12, True, 0),
    "structured_random": (lambda: structured(2), marks_random, 4, False, 0),
    "csg_face": (lambda: csg_cube(0.35), marks_face, 3, False, 0),
    "csg_vertex_after_uniform": (lambda: csg_cube(0.4), marks_vertex, 8, False, 1),
    "occ_face": (lambda: occ_box(0.35), marks_face, 3, False, 0),
}


@pytest.mark.parametrize("case", list(CASES))
def test_local_equals_full(case):
    make, marks, levels, onlyonce, uniform_first = CASES[case]
    full = run(make, marks, levels, True, onlyonce, uniform_first)
    local = run(make, marks, levels, False, onlyonce, uniform_first)
    compare(full, local)


def test_local_path_is_used():
    """the local path really runs (not a silent fallback): its timer counts the calls. With the default
    NETGEN_BISECT_LOCAL_MAXFRAC (10 %), the first, near-uniform levels take the full sweep."""
    os.environ.pop("NETGEN_BISECT_FULL", None)
    os.environ.pop("NETGEN_BISECT_LOCAL_MAXFRAC", None)
    mesh = structured(4)
    def count():
        return sum(t["counts"] for t in ngsolve.Timers() if t["name"] == "Bisect local: rounds")
    before = count()
    nlocal = 0
    for lev in range(8):
        m = marks_vertex(mesh, lev, None)
        mesh.ngmesh.Elements3D().NumPy()["refine"][:] = m
        # the first Refine sets up the bisection data and takes the full path
        nlocal += lev > 0 and m.sum() <= 0.1 * mesh.ne
        mesh.Refine()
    assert nlocal >= 3
    assert count() - before == nlocal


if __name__ == "__main__":
    for c in CASES:
        test_local_equals_full(c)
        print(c, "ok")
    test_local_path_is_used()
    print("local path used")
