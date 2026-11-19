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
  // func(i, out) for i < n, in parallel; out is a task-local array, the results are concatenated
  // (their order may change from run to run)
  template <typename F>
  static Array<int> ParallelCollect (size_t n, F func)
  {
    int ntasks = (n < 2048) ? 1 : 4*TaskManager::GetNumThreads();
    Array<Array<int>> parts(ntasks);
    ParallelJob ([&] (const TaskInfo & ti)
      {
        auto r = Range(n).Split (ti.task_nr, ti.ntasks);
        for (auto i : r)
          func (i, parts[ti.task_nr]);
      }, ntasks);
    size_t tot = 0;
    for (auto & p : parts) tot += p.Size();
    Array<int> res(tot);
    size_t pos = 0;
    for (auto & p : parts)
      {
        res.Range(pos, pos+p.Size()) = p;
        pos += p.Size();
      }
    return res;
  }

  // as ParallelCollect, with two outputs
  template <typename F>
  static tuple<Array<int>,Array<int>> ParallelCollect2 (size_t n, F func)
  {
    int ntasks = (n < 2048) ? 1 : 4*TaskManager::GetNumThreads();
    Array<Array<int>> parts1(ntasks), parts2(ntasks);
    ParallelJob ([&] (const TaskInfo & ti)
      {
        auto r = Range(n).Split (ti.task_nr, ti.ntasks);
        for (auto i : r)
          func (i, parts1[ti.task_nr], parts2[ti.task_nr]);
      }, ntasks);
    auto concat = [] (Array<Array<int>> & parts)
    {
      size_t tot = 0;
      for (auto & p : parts) tot += p.Size();
      Array<int> res(tot);
      size_t pos = 0;
      for (auto & p : parts)
        {
          res.Range(pos, pos+p.Size()) = p;
          pos += p.Size();
        }
      return res;
    };
    return { concat(parts1), concat(parts2) };
  }

  // claim a marker: true for the one caller that changes it from 'from' to 'to'
  inline bool Claim (int & mark, int from, int to)
  {
    return AsAtomic(mark).compare_exchange_strong (from, to);
  }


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
    static Timer tid_children("BilinearForm::AssembleIncremental identify children");
    static Timer tid_rows("BilinearForm::AssembleIncremental identify rows+vertices");
    static Timer tid_ring("BilinearForm::AssembleIncremental identify ring");
    static Timer trows_table("BilinearForm::AssembleIncremental rows table");
    static Timer trows_merge("BilinearForm::AssembleIncremental rows merge");
    static Timer trows_copy("BilinearForm::AssembleIncremental rows copy");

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

    tid_children.Start();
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
                tid_children.Stop();
                return full ("netgen's parent array does not describe this refinement (element " + ToString(i) +
                             " has parent " + ToString(p) + ")");
              }
            children.Append (i);
            if (size_t(p) < ne_old && !incr_elmark[p]) { incr_elmark[p] = 1; children.Append(p); }
          }
        for (int e : children) incr_elmark[e] = 0;
      }
    incr_info.changed = children.Size();      // order: as found (deterministic), no sort needed
    tid_children.Stop();
    if (children.Size() > max_fraction * ne)   // the ring contains the changed elements: decide before building it
      {
        tid.Stop();
        size_t nch = children.Size();
        full ("the changed elements (" + ToString(nch) + ") are more than max_fraction = " + ToString(max_fraction) +
              " of all " + ToString(ne) + " elements: the full assembly is cheaper");
        incr_info.changed = nch;
        return;
      }
    tid_rows.Start();

    // rebuilt rows: the dofs of the changed elements; and their vertices (parallel, atomic claims)
    auto [trows, tverts] = ParallelCollect2 (children.Size(), [&] (size_t j, Array<int> & outd, Array<int> & outv)
      {
        ElementId ei(VOL, children[j]);
        ArrayMem<DofId,64> dnums;
        fespace->GetDofNrs (ei, dnums);
        for (auto d : dnums)
          if (IsRegularDof(d) && Claim (incr_rowmap[d], -1, -2))
            outd.Append (d);
        for (auto v : ma->GetElement(ei).Vertices())
          if (Claim (incr_vmark[v], 0, 1))
            outv.Append (v);
      });
    QuickSort (trows);
    ParallelForRange (trows.Size(), [&] (IntRange r)
      {
        for (auto k : r) incr_rowmap[trows[k]] = k;
      });
    ParallelForRange (tverts.Size(), [&] (IntRange r)
      {
        for (auto k : r) incr_vmark[tverts[k]] = 0;
      });

    tid_rows.Stop();
    tid_ring.Start();
    // ring: every element with a vertex of a changed element (contains every element with a rebuilt dof);
    // its order does not matter, the row sums are ordered by element number
    Array<int> ring = ParallelCollect (tverts.Size(), [&] (size_t j, Array<int> & out)
      {
        for (int e : ma->GetVertexElements (tverts[j], VOL))
          if (Claim (incr_elmark[e], 0, 1))
            out.Append (e);
      });
    ParallelForRange (ring.Size(), [&] (IntRange r)
      {
        for (auto k : r) incr_elmark[ring[k]] = 0;
      });
    tid_ring.Stop();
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
    trows_table.Start();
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
    trows_table.Stop();
    trows_merge.Start();

    // per row: the sources in element-number order (fixes the summation order), the columns gathered with a
    // per-thread position map (persistent, reset after each row), then the few unique columns sorted
    {
      int nthreads = TaskManager::GetMaxThreads();
      if (incr_colpos.Size() < size_t(nthreads))
        incr_colpos.SetSize (nthreads);
    }
    ParallelForRange (nrows, [&] (IntRange r)
      {
        auto & pos = incr_colpos[TaskManager::GetThreadId()];
        if (pos.Size() < ndof)
          {
            size_t old = pos.Size();
            pos.SetSize (ndof);
            pos.Range(old, ndof) = -1;
          }
        for (auto k : r)
          {
            int row = trows[k];
            FlatArray<size_t> src = rowsources[k];
            QuickSort (src, [&] (size_t x, size_t y)
              {
                int ex = ring[x >> SHIFT], ey = ring[y >> SHIFT];
                return ex < ey || (ex == ey && x < y);
              });
            int * cols = &rawcols[rawoff[k]];
            SCAL * vals = &rawvals[rawoff[k]];
            int cnt = 0;
            for (size_t code : src)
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
                    int & p = pos[c];
                    if (p < 0)
                      {
                        p = cnt;
                        cols[cnt] = c;
                        vals[cnt] = mrow[b];
                        cnt++;
                      }
                    else
                      vals[p] += mrow[b];
                  }
              }
            for (int j = 0; j < cnt; j++)
              pos[cols[j]] = -1;
            for (int j = 1; j < cnt; j++)       // insertion sort of the unique columns (a few dozen)
              {
                int c = cols[j];
                SCAL v = vals[j];
                int l = j-1;
                while (l >= 0 && cols[l] > c)
                  {
                    cols[l+1] = cols[l];
                    vals[l+1] = vals[l];
                    l--;
                  }
                cols[l+1] = c;
                vals[l+1] = v;
              }
            rowcnt[k] = cnt;
          }
      }, TasksPerThread(4));

    trows_merge.Stop();
    trows_copy.Start();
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
    trows_copy.Stop();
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
