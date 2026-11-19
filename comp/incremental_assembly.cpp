/*
  Incremental assembly after a mesh refinement (BilinearForm::AssembleIncremental).

  After a refinement only the elements in a small region change. The matrix rows of the dofs of the
  changed elements are rebuilt from the element matrices of every element touching them (the "ring");
  every other row is copied from the previous matrix (ReplaceRows, one memcpy per block of untouched
  rows). Rows of untouched dofs do not change: every element touching such a dof is unchanged, and so
  is its element matrix, as long as the integrand did not change and unchanged elements keep their
  dofs (H1 order 1 under netgen's bisection: dof = vertex, old vertices keep their numbers).

  The changed elements come from netgen's multilevel parent array: the refinement appends the second
  child of every bisected element and records the slot it was bisected from, the slot keeps the first
  child, and unchanged elements keep their slots. So the changed elements are the appended ones and
  the slots < ne_old that are a parent of an appended one, an O(#changed) loop.

  Cost per call: O(#changed) element matrices and row merges, plus O(ndof) for the row pointers and
  one memcpy of the copied entries.
*/

#include "bilinearform.hpp"
#include "gridfunction.hpp"
#include "h1hofespace.hpp"
#include <symbolicintegrator.hpp>

namespace ngcomp
{

  void BilinearForm :: RecordIncrementalState ()
  {
    incr_state.nlevels = ma->GetNLevels();
    incr_state.ne = ma->GetNE(VOL);
    incr_state.nv = ma->GetNV();
    incr_state.ndof = fespace->GetNDof();
    if (mats.Size() && mats.Last())
      incr_state.mat = mats.Last();
    else
      incr_state.mat.reset();
  }


  void BilinearForm :: InstallAssembledMatrix (shared_ptr<BaseMatrix> mat)
  {
    if (!multilevel || low_order_bilinear_form)
      for (auto & m : mats)
        m.reset();
    mats.SetSize (ma->GetNLevels());
    mats.Last() = mat;
    graph_timestamp = GetNextTimeStamp();
  }


  string BilinearForm :: IncrementalAssemblyUnsupported (bool check_coefficients) const
  {
    if (nonassemble) return "nonassemble form";
    if (diagonal) return "diagonal form";
    if (geom_free || matrix_free_bdb || nonlinear_matrix_free_bdb || matfree_opts)
      return "matrix-free or geom_free form";
    if (low_order_bilinear_form) return "form with a low-order bilinear form";
    if (eliminate_internal || eliminate_hidden || keep_internal) return "static condensation";
    if (galerkin) return "galerkin projection";
    if (print || printelmat || elmat_ev) return "printing of element matrices";
    if (eps_regularization != 0) return "eps regularization";
    if (unuseddiag != 0) return "unuseddiag";
    if (delete_zero_elements) return "delete_zero_elements";
    if (specialelements.Size() || se_groups.Size()) return "special elements";
    if (preconditioners.Size())
      return "registered preconditioners (they need every element matrix)";
    if (MixedSpaces()) return "different trial and test spaces";
    if (fespace->IsParallel()) return "MPI-parallel space";
    if (fespace->UsesDGCoupling()) return "dgjumps (the graph couples facet neighbours)";
    if (VB_parts[BND].Size() || VB_parts[BBND].Size() || VB_parts[BBBND].Size())
      return "boundary integrators (only VOL integrators so far)";
    if (facetwise_skeleton_parts[VOL].Size() || facetwise_skeleton_parts[BND].Size() ||
        elementwise_skeleton_parts.Size())
      return "skeleton integrators";
    if (!VB_parts[VOL].Size()) return "no VOL integrator";
    if (ma->GetDeformation()) return "mesh deformation";

    for (auto & bfi : VB_parts[VOL])
      {
        auto sbfi = dynamic_pointer_cast<SymbolicBilinearFormIntegrator> (bfi);
        if (!sbfi) return "integrator '" + bfi->Name() + "' is not symbolic";
        if (sbfi->ElementVB() != VOL) return "element-boundary integrator";
        if (bfi->GetDeformation()) return "integrator with a deformation";
        if (check_coefficients)
          {
            string what;
            sbfi->GetIntegrandCF()->TraverseTree ([&] (CoefficientFunction & cf)
              {
                if (dynamic_cast<GridFunctionCoefficientFunction*> (&cf))
                  what = "GridFunction";
                else if (dynamic_cast<ParameterCoefficientFunction<double>*> (&cf) ||
                         dynamic_cast<ParameterCoefficientFunction<Complex>*> (&cf))
                  what = "Parameter";
              });
            if (what.size())
              return "the integrand holds a " + what + ", which may have changed since the last assembly "
                "(pass check_coefficients=False if it did not change on the unchanged elements)";
          }
      }

    // dof numbering: the dofs of unchanged elements must keep their numbers. Scalar H1 of order 1 has
    // dof = vertex; spaces of higher order renumber edge/face dofs on refinement (needs a dof map).
    if (!dynamic_pointer_cast<H1HighOrderFESpace> (fespace) || fespace->GetOrder() != 1 ||
        fespace->GetDimension() != 1)
      return "the space is not scalar H1 of order 1 (other spaces renumber their dofs on refinement)";
    return "";
  }


  void BilinearForm :: AssembleIncremental (LocalHeap & lh, optional<FlatArray<int>> changed,
                                            bool check_coefficients, double max_fraction)
  {
    double t0 = WallTime();
    incr_info = IncrementalInfo();
    incr_info.reason = "not implemented for this form type";
    ReAssemble (lh);
    RecordIncrementalState();
    incr_info.t_total = WallTime()-t0;
  }



  template <class SCAL>
  void S_BilinearForm<SCAL> ::
  CalcElementMatrices (VorB vb, FlatArray<int> elnrs, LocalHeap & clh,
                       const std::function<void(size_t, FlatArray<DofId>, FlatMatrix<SCAL>, LocalHeap&)> & func)
  {
    static Timer t("BilinearForm::CalcElementMatrices"); RegionTimer reg(t);
    auto & fes = *fespace;
    ParallelForRange (elnrs.Size(), [&] (IntRange r)
      {
        LocalHeap lh = clh.Split();
        for (auto i : r)
          {
            HeapReset hr(lh);
            ElementId ei(vb, elnrs[i]);
            if (!fes.DefinedOn (vb, ma->GetElIndex(ei))) continue;
            FESpace::Element el(fes, ei, lh);
            FlatArray<DofId> dnums = el.GetDofs();
            const FiniteElement & fel = fes.GetFE (el, lh);
            const ElementTransformation & eltrans = ma->GetTrafo (el, lh);
            int n = fel.GetNDof() * fes.GetDimension();
            FlatMatrix<SCAL> sum_elmat(n, lh);
            bool has_integrator = false;
            bool done = false;
            while (!done)            // as DoAssemble: retry without SIMD when an integrator asks for it
              {
                done = true;
                sum_elmat = 0;
                bool symmetric_so_far = true;
                for (auto & bfip : VB_parts[vb])
                  {
                    const BilinearFormIntegrator & bfi = *bfip;
                    if (!bfi.DefinedOn (el.GetIndex())) continue;
                    if (!bfi.DefinedOnElement (el.Nr())) continue;
                    has_integrator = true;
                    try
                      {
                        auto & mapped_trafo = eltrans.AddDeformation (bfi.GetDeformation().get(), lh);
                        bfi.CalcElementMatrixAdd (fel, mapped_trafo, sum_elmat, symmetric_so_far, lh);
                      }
                    catch (ExceptionNOSIMD & e)
                      {
                        done = false;
                      }
                  }
              }
            if (!has_integrator) continue;
            auto hmat = ToElementDofs (fes, el, Trans(sum_elmat), lh);
            auto gmat = ToElementDofs (fes, el, Trans(hmat), lh);
            func (i, dnums, gmat, lh);
          }
      }, TasksPerThread(4));
  }



  template <class SCAL>
  void S_BilinearForm<SCAL> ::
  AssembleIncremental (LocalHeap & clh, optional<FlatArray<int>> changed_in, bool check_coefficients,
                       double max_fraction)
  {
    static Timer t("BilinearForm::AssembleIncremental"); RegionTimer reg(t);
    static Timer tid("BilinearForm::AssembleIncremental identify");
    static Timer tel("BilinearForm::AssembleIncremental elmats");
    static Timer trowstimer("BilinearForm::AssembleIncremental rows");
    static Timer tmat("BilinearForm::AssembleIncremental matrix");

    double t0 = WallTime();
    incr_info = IncrementalInfo();
    auto full = [&] (string reason)
    {
      incr_info.incremental = false;
      incr_info.reason = reason;
      ReAssemble (clh);
      RecordIncrementalState();
      incr_info.t_total = WallTime()-t0;
    };

    string why = IncrementalAssemblyUnsupported (check_coefficients);
    if (why.size()) return full (why);
    if (incr_state.nlevels < 0 || !mats.Size() || !mats.Last()) return full ("first assembly");
    shared_ptr<BaseMatrix> oldmat_base = mats.Last();
    if (incr_state.mat.lock() != oldmat_base)
      return full ("the matrix was assembled or replaced outside AssembleIncremental");

    int nlevels = ma->GetNLevels();
    size_t ne = ma->GetNE(VOL), nv = ma->GetNV(), ndof = fespace->GetNDof();
    if (nlevels == incr_state.nlevels && !changed_in)
      {
        if (ne == incr_state.ne && nv == incr_state.nv && ndof == incr_state.ndof)
          {                                   // nothing changed since the last call
            incr_info.incremental = true;
            incr_info.t_total = WallTime()-t0;
            return;
          }
        return full ("the mesh changed without a new level");
      }
    if (nlevels != incr_state.nlevels+1)
      return full ("not exactly one refinement since the last assembly (levels " +
                   ToString(incr_state.nlevels) + " -> " + ToString(nlevels) + ")");
    if (mats.Size() != size_t(incr_state.nlevels))
      return full ("unexpected matrix hierarchy");
    auto oldmat = dynamic_pointer_cast<SparseMatrix<SCAL>> (oldmat_base);
    if (!oldmat) return full ("the matrix is not a scalar SparseMatrix");
    if (oldmat->Height() != incr_state.ndof || oldmat->Width() != incr_state.ndof)
      return full ("the matrix size does not match the recorded space");
    if (ndof != nv || incr_state.ndof != incr_state.nv)
      return full ("the dofs are not the vertices");
    if (ne < incr_state.ne || nv < incr_state.nv)
      return full ("the mesh lost elements or vertices");
    bool symmetric_storage = SymmetricStorage();
    if (symmetric_storage != (dynamic_pointer_cast<SparseMatrixSymmetric<SCAL>> (oldmat) != nullptr))
      return full ("the storage of the matrix does not match the form");

    // ---- the changed elements, the rebuilt rows and the ring
    tid.Start();
    size_t ne_old = incr_state.ne;
    if (incr_elmark.Size() < ne)
      {
        size_t old = incr_elmark.Size();
        incr_elmark.SetSize (ne);
        incr_elmark.Range(old, ne) = 0;
      }
    if (incr_vmark.Size() < nv)
      {
        size_t old = incr_vmark.Size();
        incr_vmark.SetSize (nv);
        incr_vmark.Range(old, nv) = 0;
      }
    if (incr_rowmap.Size() < ndof)
      {
        size_t old = incr_rowmap.Size();
        incr_rowmap.SetSize (ndof);
        incr_rowmap.Range(old, ndof) = -1;
      }

    Array<int> children;
    if (changed_in)
      {
        for (int e : *changed_in)
          {
            if (e < 0 || size_t(e) >= ne)
              throw Exception ("AssembleIncremental: changed element " + ToString(e) + " is not an element of "
                               "the mesh (0 <= e < " + ToString(ne) + ")");
            if (!incr_elmark[e]) { incr_elmark[e] = 1; children.Append(e); }
          }
        for (int e : children) incr_elmark[e] = 0;
      }
    else
      {
        // netgen's multilevel parent array: element i >= ne_old was appended by this refinement and
        // bisected from slot parent(i) < i; slots < ne_old that are a parent changed their content
        children.SetAllocSize (2*(ne-ne_old));
        for (size_t i = ne_old; i < ne; i++)
          {
            int p = ma->GetParentElement (ElementId(VOL, i)).Nr();
            if (p < 0 || size_t(p) >= i)
              {
                tid.Stop();
                return full ("netgen's parent array does not describe this refinement (element " + ToString(i) +
                             " has parent " + ToString(p) + ")");
              }
            children.Append (i);
            if (size_t(p) < ne_old && !incr_elmark[p]) { incr_elmark[p] = 1; children.Append(p); }
          }
        for (int e : children) incr_elmark[e] = 0;
      }
    incr_info.changed = children.Size();      // order: as found (deterministic), no sort needed

    // rebuilt rows: the dofs of the changed elements
    Array<int> trows;
    Array<int> tverts;
    {
      Array<DofId> dnums;
      for (int e : children)
        {
          ElementId ei(VOL, e);
          fespace->GetDofNrs (ei, dnums);
          for (auto d : dnums)
            if (IsRegularDof(d) && incr_rowmap[d] == -1)
              {
                incr_rowmap[d] = -2;
                trows.Append (d);
              }
          for (auto v : ma->GetElement(ei).Vertices())
            if (!incr_vmark[v]) { incr_vmark[v] = 1; tverts.Append(v); }
        }
    }
    QuickSort (trows);
    for (size_t k = 0; k < trows.Size(); k++)
      incr_rowmap[trows[k]] = k;
    for (int v : tverts) incr_vmark[v] = 0;

    // ring: every element with a vertex of a changed element (contains every element with a rebuilt dof)
    Array<int> ring;
    for (int v : tverts)
      for (int e : ma->GetVertexElements (v, VOL))
        if (!incr_elmark[e]) { incr_elmark[e] = 1; ring.Append(e); }
    for (int e : ring) incr_elmark[e] = 0;    // ring order: as found (deterministic), no sort needed
    incr_info.ring = ring.Size();
    incr_info.touched_rows = trows.Size();
    tid.Stop();
    if (ring.Size() > max_fraction * ne)
      {
        for (int d : trows) incr_rowmap[d] = -1;
        size_t nch = incr_info.changed, nring = ring.Size();
        full ("the elements to recompute (" + ToString(nring) + ") are more than max_fraction = " +
              ToString(max_fraction) + " of all " + ToString(ne) + " elements: the full assembly is cheaper");
        incr_info.changed = nch;
        incr_info.ring = nring;
        return;
      }
    incr_info.t_identify = WallTime()-t0;

    // ---- element matrices of the ring, stored with their dofs
    double t1 = WallTime();
    tel.Start();
    size_t nring = ring.Size();
    Array<int> nd(nring);
    ParallelForRange (nring, [&] (IntRange r)
      {
        Array<DofId> dnums;
        for (auto i : r)
          {
            fespace->GetDofNrs (ElementId(VOL, ring[i]), dnums);
            nd[i] = dnums.Size();
          }
      });
    Array<size_t> doff(nring+1), moff(nring+1);
    doff[0] = moff[0] = 0;
    for (size_t i = 0; i < nring; i++)
      {
        doff[i+1] = doff[i] + nd[i];
        moff[i+1] = moff[i] + size_t(nd[i])*nd[i];
      }
    Array<DofId> rdofs(doff[nring]);
    Array<SCAL> rmats(moff[nring]);
    Array<char> has_mat(nring);
    has_mat = 0;
    CalcElementMatrices (VOL, ring, clh, [&] (size_t i, FlatArray<DofId> dnums, FlatMatrix<SCAL> elmat, LocalHeap &)
      {
        if (dnums.Size() != size_t(nd[i]) || elmat.Height() != dnums.Size() || elmat.Width() != dnums.Size())
          throw Exception ("AssembleIncremental: element " + ToString(ring[i]) + " has " + ToString(dnums.Size()) +
                           " dofs and a " + ToString(elmat.Height()) + " x " + ToString(elmat.Width()) +
                           " matrix, expected " + ToString(nd[i]) + " (vector-valued spaces are not supported)");
        rdofs.Range(doff[i], doff[i+1]) = dnums;
        FlatMatrix<SCAL> (nd[i], nd[i], &rmats[moff[i]]) = elmat;
        has_mat[i] = 1;
      });
    tel.Stop();
    incr_info.t_elmats = WallTime()-t1;

    // ---- the rebuilt rows: (element, local row) pairs per row, then sorted by column and summed
    double t2 = WallTime();
    RegionTimer rrows(trowstimer);
    size_t nrows = trows.Size();
    constexpr int SHIFT = 16;      // code = ring index << SHIFT | local row
    TableCreator<size_t> creator(nrows);
    for ( ; !creator.Done(); creator++)
      ParallelForRange (nring, [&] (IntRange r)
        {
          for (auto i : r)
            {
              if (!has_mat[i]) continue;
              for (int a = 0; a < nd[i]; a++)
                {
                  DofId d = rdofs[doff[i]+a];
                  if (IsRegularDof(d) && incr_rowmap[d] >= 0)
                    creator.Add (incr_rowmap[d], (size_t(i) << SHIFT) | size_t(a));
                }
            }
        });
    Table<size_t> rowsources = creator.MoveTable();

    // raw entries per row (upper bound of the merged count)
    Array<size_t> rawoff(nrows+1);
    rawoff[0] = 0;
    for (size_t k = 0; k < nrows; k++)
      {
        size_t cnt = 0;
        for (size_t code : rowsources[k])
          cnt += nd[code >> SHIFT];
        rawoff[k+1] = rawoff[k] + cnt;
      }
    Array<int> rawcols(rawoff[nrows]);
    Array<SCAL> rawvals(rawoff[nrows]);
    Array<int> rowcnt(nrows);

    ParallelForRange (nrows, [&] (IntRange r)
      {
        // (column, ring index) is unique per row: sorting by it fixes the summation order (deterministic)
        struct Entry { int col; int src; SCAL val; };
        Array<Entry> ents;
        for (auto k : r)
          {
            int row = trows[k];
            ents.SetSize0();
            for (size_t code : rowsources[k])
              {
                size_t i = code >> SHIFT;
                int a = code & ((size_t(1) << SHIFT) - 1);
                const DofId * dofs = &rdofs[doff[i]];
                const SCAL * mrow = &rmats[moff[i] + size_t(a)*nd[i]];
                for (int b = 0; b < nd[i]; b++)
                  {
                    DofId c = dofs[b];
                    if (!IsRegularDof(c)) continue;
                    if (symmetric_storage && c > row) continue;
                    ents.Append (Entry{ int(c), int(i), mrow[b] });
                  }
              }
            QuickSort (ents, [] (const Entry & x, const Entry & y)
              {
                return x.col < y.col || (x.col == y.col && x.src < y.src);
              });
            size_t out = rawoff[k], cnt = 0;
            for (auto & e : ents)
              {
                if (cnt > 0 && rawcols[out+cnt-1] == e.col)
                  rawvals[out+cnt-1] += e.val;
                else
                  {
                    rawcols[out+cnt] = e.col;
                    rawvals[out+cnt] = e.val;
                    cnt++;
                  }
              }
            rowcnt[k] = cnt;
          }
      }, TasksPerThread(4));

    Table<int> newcols(rowcnt);
    Table<SCAL> newvals(rowcnt);
    ParallelForRange (nrows, [&] (IntRange r)
      {
        for (auto k : r)
          {
            newcols[k] = rawcols.Range(rawoff[k], rawoff[k]+rowcnt[k]);
            newvals[k] = rawvals.Range(rawoff[k], rawoff[k]+rowcnt[k]);
          }
      });
    for (int d : trows) incr_rowmap[d] = -1;
    incr_info.entries = newcols.AsArray().Size();
    incr_info.t_rows = WallTime()-t2;

    // ---- the new matrix: rebuilt rows plus the copied rows of the old matrix
    double t3 = WallTime();
    {
      RegionTimer rmat(tmat);
      auto newmat = ReplaceRows (*oldmat, ndof, ndof, trows, newcols, newvals);
      oldmat_base = nullptr;
      oldmat = nullptr;
      InstallAssembledMatrix (newmat);
    }
    this->timestamp = ++global_timestamp;
    RecordIncrementalState();
    incr_info.t_matrix = WallTime()-t3;
    incr_info.incremental = true;
    incr_info.t_total = WallTime()-t0;
  }

  template void S_BilinearForm<double>::CalcElementMatrices (VorB, FlatArray<int>, LocalHeap &,
    const std::function<void(size_t, FlatArray<DofId>, FlatMatrix<double>, LocalHeap&)> &);
  template void S_BilinearForm<Complex>::CalcElementMatrices (VorB, FlatArray<int>, LocalHeap &,
    const std::function<void(size_t, FlatArray<DofId>, FlatMatrix<Complex>, LocalHeap&)> &);
  template void S_BilinearForm<float>::CalcElementMatrices (VorB, FlatArray<int>, LocalHeap &,
    const std::function<void(size_t, FlatArray<DofId>, FlatMatrix<float>, LocalHeap&)> &);
  template void S_BilinearForm<float>::AssembleIncremental (LocalHeap &, optional<FlatArray<int>>, bool, double);
  template void S_BilinearForm<double>::AssembleIncremental (LocalHeap &, optional<FlatArray<int>>, bool, double);
  template void S_BilinearForm<Complex>::AssembleIncremental (LocalHeap &, optional<FlatArray<int>>, bool, double);
}
