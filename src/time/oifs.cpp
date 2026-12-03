#include "time/oifs.hpp"

#include "mfem/general/reducers.hpp"
#include "time/multistep_coeffs.hpp"
#include "util/profiler.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

// The boundary-data kernels must be compiled by nvcc in a CUDA build, or they
// run on the host while the data is on the device: see the nvcc TU list in
// src/CMakeLists.txt.
#if defined(MFEM_USE_CUDA) && !defined(__CUDACC__)
#error "oifs.cpp must be compiled by nvcc -- see the nvcc TU list in src/CMakeLists.txt"
#endif

namespace incns
{

using namespace mfem;

// Device kernels live in free functions in a NAMED namespace: nvcc rejects
// extended lambdas in private members.
namespace oifsbc
{

// vals[j] = s_e(j) g(j), times the weight: the separable data on the imposed
// dofs (fac: the entries' factors; entry: each dof's entry, a whole number).
void ScaleShapes(const Vector& fac, const Vector& shape, const Vector& entry,
                 const double w, Vector& vals)
{
   const int n = shape.Size();
   vals.SetSize(n);
   const auto F = fac.Read();
   const auto G = shape.Read();
   const auto E = entry.Read();
   auto U = vals.Write();
   mfem::forall(n, [ = ] MFEM_HOST_DEVICE(int j)
   {
      const double u = F[static_cast<int>(E[j])] * G[j];
      U[j] = u * w;
   });
}

// vals[j] += s_e(j) g(j): a further term of separable data (no weight yet).
void AddScaledShapes(const Vector& fac, const Vector& shape,
                     const Vector& entry, Vector& vals)
{
   const int n = shape.Size();
   const auto F = fac.Read();
   const auto G = shape.Read();
   const auto E = entry.Read();
   auto U = vals.ReadWrite();
   mfem::forall(n, [ = ] MFEM_HOST_DEVICE(int j)
   {
      U[j] += F[static_cast<int>(E[j])] * G[j];
   });
}

// flag[idx[j]] = 1 (duplicates write the same value).
void SetFlags(const Array<int>& idx, Vector& flag)
{
   const auto I = idx.Read();
   auto F = flag.ReadWrite();
   mfem::forall(idx.Size(), [ = ] MFEM_HOST_DEVICE(int j) { F[I[j]] = 1.0; });
}

// a * b and a + b rounded as written: nvcc contracts a * b + c into an FMA by
// default, and the classification must decide every node as the host loop
// did (the CPU build compiles these lines without contraction).
MFEM_HOST_DEVICE inline double MulRn(const double a, const double b)
{
#if defined(__CUDA_ARCH__)
   return __dmul_rn(a, b);
#else
   return a * b;
#endif
}

MFEM_HOST_DEVICE inline double AddRn(const double a, const double b)
{
#if defined(__CUDA_ARCH__)
   return __dadd_rn(a, b);
#else
   return a + b;
#endif
}

// The wind's gathered value j: G[j] = -1-v reads -W[v], as GetSubVector.
MFEM_HOST_DEVICE inline double NodeWind(const double* W, const int* G,
                                        const int j)
{
   const int v = G[j];
   return v >= 0 ? W[v] : -W[-1 - v];
}

// The largest |w| over the boundary nodes (dim gathered values each), from
// 0: a maximum, the same in any order.
double MaxNodeWind(const Vector& w, const Array<int>& vdofs, const int dim,
                   Array<double>& workspace)
{
   const int n = vdofs.Size() / dim;
   const auto W = w.Read();
   const auto G = vdofs.Read();
   double m = 0.0;
   mfem::reduce(n, m, [ = ] MFEM_HOST_DEVICE(int i, double & r)
   {
      double ww = 0.0;
      for (int d = 0; d < dim; ++d)
      {
         const double wd = NodeWind(W, G, i * dim + d);
         ww = AddRn(ww, MulRn(wd, wd));
      }
      r = fmax(r, sqrt(ww));
   }, MaxReducer<double> {}, true, workspace);
   return m;
}

// flag[v] = 1 for the dim local vdofs of each boundary node whose outward
// normal wind w.n is at most thr |n| (duplicates write the same value).
void FlagNodes(const Vector& w, const Array<int>& vdofs, const Vector& nor,
               const int dim, const double thr, Vector& flag)
{
   const int n = vdofs.Size() / dim;
   const auto W = w.Read();
   const auto G = vdofs.Read();
   const auto N = nor.Read();
   auto F = flag.ReadWrite();
   mfem::forall(n, [ = ] MFEM_HOST_DEVICE(int i)
   {
      double wn = 0.0, nn = 0.0;
      for (int d = 0; d < dim; ++d)
      {
         const int j = i * dim + d;
         wn = AddRn(wn, MulRn(NodeWind(W, G, j), N[j]));
         nn = AddRn(nn, MulRn(N[j], N[j]));
      }
      if (wn <= MulRn(thr, sqrt(nn)))
      {
         for (int d = 0; d < dim; ++d)
         {
            const int v = G[i * dim + d];
            F[v >= 0 ? v : -1 - v] = 1.0;
         }
      }
   });
}

} // namespace oifsbc

OifsAdvector::OifsAdvector(MixedSpaces& spaces, const RuleBook& rules,
                           BoundaryConditions& bc, double sub_cfl,
                           Operator& mass, const Vector& mass_diag,
                           ElementScratch* scratch,
                           const Vector* mass_diag_inv, bool on_the_fly)
   : spaces_(spaces), rules_(rules), bc_(bc), sub_cfl_(sub_cfl), mass_(mass)
{
   MFEM_VERIFY(sub_cfl > 0.0, "oifs: the substep CFL number must be positive");
   ParFiniteElementSpace& V = spaces_.Velocity();
   MFEM_VERIFY(V.GetOrdering() == Ordering::byNODES, "oifs: the velocity "
               "space must be ordered byNODES (component blocks)");
   dim_ = V.GetMesh()->Dimension();
   sfes_ = std::make_unique<ParFiniteElementSpace>(V.GetParMesh(), V.FEColl());
   n_s_ = sfes_->GetTrueVSize();
   MFEM_VERIFY(dim_ * n_s_ == V.GetTrueVSize(), "oifs: the scalar companion "
               "space does not match the velocity space's components");

   SetupMass(mass_diag, mass_diag_inv);
   cfl_ = std::make_unique<ConvectiveCfl>(V, rules_);
   if (dim_ == 3)
   {
      const IntegrationRule& ir = rules_.Get(Geometry::CUBE, 3 * spaces_.OrderU());
      if (OifsConvection::Supported(V, ir))
      {
         combo_ = std::make_unique<OifsConvection>(V, ir, scratch, on_the_fly,
                  /*self_only=*/false,
                  spaces_.VelocityProlongation());
      }
   }
   // Host-only: the projections run on the host (MFEM's boundary loop), and
   // only values on the Dirichlet dofs travel to the device.
   bd_ = std::make_unique<ParGridFunction>(&V);
   bd_->UseDevice(false);
   for (Vector* v : {&bd_vals_, &bd_static_, &bd_shape_, &bd_entry_})
   {
      v->UseDevice(true);
   }
   bd_fac_.UseDevice(true);
   tmp_s_.SetSize(n_s_);
   tmp_s_.UseDevice(true);
   for (Vector* v : {&k1_, &k2_, &k3_, &k4_, &y_})
   {
      v->SetSize(V.GetTrueVSize());
      v->UseDevice(true);
   }
}

void OifsAdvector::Rhs(double s, const Vector& phi, Vector& dphi)
{
   INCNS_PROFILE("oifs::rhs");
   const std::vector<double> w = LagrangeWeights(s, times_ext_);
   if (combo_)
   {
      // dphi = -sum_l w_l C(u_l) phi, every component, one kernel.
      std::vector<double> mw(w.size());
      for (std::size_t l = 0; l < w.size(); ++l) { mw[l] = -w[l]; }
      combo_->Mult(mw, phi, dphi);
   }
   else
   {
      dphi = 0.0;
      for (int c = 0; c < dim_; ++c)
      {
         Vector phi_c, dphi_c;
         phi_c.MakeRef(const_cast<Vector&>(phi), c * n_s_, n_s_);
         dphi_c.MakeRef(dphi, c * n_s_, n_s_);
         // MFEM's alias protocol (device memory): the aliases start from their
         // bases' valid location, and the base learns of the alias's writes.
         phi_c.SyncMemory(phi);
         dphi_c.SyncMemory(dphi);
         for (int l = 0; l < n_ext_; ++l)
         {
            conv_op_[l]->Mult(phi_c, tmp_s_);
            dphi_c.Add(-w[l], tmp_s_);
         }
         dphi_c.SyncAliasMemory(dphi);
      }
   }
   // The FULL inverse, imposed rows included, then the imposed rates
   // dropped (SetDirichlet sets those values). The BDF step's right-hand
   // side M phi then reads M^{-1} N(u) on every row to first order -- the
   // boundary rows get it from OifsBoundaryValues -- which is IMEX's N(u).
   // Holding the imposed increments at zero inside a constrained solve
   // instead couples their (different) values into the interior rows through
   // M's off-diagonals: measured 3.6e-4 from IMEX with the consistent mass
   // (nse_mms_test OifsMatchesImexWithEitherMass2D). Identical for a
   // diagonal M.
   MassInverse(dphi, dphi);
   dphi.SetSubVector(imposed_, 0.0);
}

void OifsAdvector::SetupMass(const Vector& mass_diag,
                             const Vector* mass_diag_inv)
{
   // The BDF step's mass M, inverted exactly (see the class comment). Whether
   // M is diagonal is measured here, never assumed from the options.
   ParFiniteElementSpace& V = spaces_.Velocity();
   const int n = V.GetTrueVSize();
   MFEM_VERIFY(mass_.Height() == n && mass_.Width() == n &&
               mass_diag.Size() == n, "oifs: the mass must act on the "
               "velocity true dofs");
   // Its diagonal is needed only here: the check below and the inverse (the
   // Jacobi smoother keeps its own reciprocal), so no copy is kept.
   {
      const double* d = mass_diag.HostRead(); // setup only
      for (int i = 0; i < n; ++i)
      {
         MFEM_VERIFY(d[i] > 0.0, "oifs: the mass diagonal must be positive");
      }
   }
   // The reciprocal: the operator's when it keeps one (a diagonal mass; the
   // same IEEE quotients), else computed here.
   if (mass_diag_inv)
   {
      MFEM_VERIFY(mass_diag_inv->Size() == n, "oifs: the reciprocal mass "
                  "diagonal must act on the velocity true dofs");
      inv_ = mass_diag_inv;
   }
   else
   {
      inv_mass_diag_.SetSize(n);
      inv_mass_diag_.UseDevice(true);
      const double* d = mass_diag.HostRead();
      double* id = inv_mass_diag_.HostWrite();
      for (int i = 0; i < n; ++i) { id[i] = 1.0 / d[i]; }
      inv_ = &inv_mass_diag_;
   }
   mass_rhs_.SetSize(n);
   mass_rhs_.UseDevice(true);

   const MPI_Comm comm = V.GetComm();
   auto norm = [comm](const Vector & v)
   {
      return std::sqrt(InnerProduct(comm, v, v));
   };
   // A deterministic test vector without zeros.
   Vector z(n), mz(n), r(n);
   z.UseDevice(true);
   mz.UseDevice(true);
   r.UseDevice(true);
   {
      double* zh = z.HostWrite();
      const int rank = V.GetMyRank();
      for (int i = 0; i < n; ++i)
      {
         zh[i] = 1.0 + 0.5 * std::sin(0.7 * (i + 1) + 1.3 * rank);
      }
   }
   mass_.Mult(z, mz);
   r = z;
   r *= mass_diag;
   r -= mz;
   mass_diagonal_ = norm(r) <= 1e-13 * norm(mz);

   if (!mass_diagonal_)
   {
      // SetOperator before SetPreconditioner: MFEM forwards SetOperator to
      // the PC, which would rebuild the Jacobi diagonal.
      mass_jacobi_ = std::make_unique<OperatorJacobiSmoother>(mass_diag,
                     no_dofs_);
      mass_cg_ = std::make_unique<CGSolver>(comm);
      mass_cg_->SetOperator(mass_);
      mass_cg_->SetPreconditioner(*mass_jacobi_);
      mass_cg_->SetRelTol(1e-13);
      mass_cg_->SetAbsTol(0.0);
      mass_cg_->SetMaxIter(500);
      mass_cg_->SetPrintLevel(-1);
      mass_cg_->iterative_mode = false;
   }

   // The check (human 2026-10-10: error out if the substeps' mass and the
   // BDF step's are not the same): M^{-1} (M z) must give z back.
   MassInverse(mz, r);
   r -= z;
   const double mismatch = norm(r) / norm(z);
   MFEM_VERIFY(mismatch <= (mass_diagonal_ ? 1e-12 : 1e-9),
               "oifs: the substeps' mass inverse does not reproduce the BDF "
               "step's mass (relative mismatch " << mismatch << "); OIFS "
               "would converge to M M_sub^-1 N(u) instead of N(u)");
}

void OifsAdvector::MassInverse(const Vector& g, Vector& nodal)
{
   if (mass_diagonal_)
   {
      if (&nodal != &g) { nodal = g; }
      nodal *= *inv_; // element-wise: M^{-1}
      return;
   }
   mass_rhs_ = g; // g and nodal may alias
   mass_cg_->Mult(mass_rhs_, nodal);
   MFEM_VERIFY(mass_cg_->GetConverged(), "oifs: the mass solve did not "
               "converge (" << mass_cg_->GetNumIterations() << " iterations)");
   mass_iterations_ += mass_cg_->GetNumIterations();
}

void OifsAdvector::CacheBoundaryNodes()
{
   ParFiniteElementSpace& V = spaces_.Velocity();
   ParMesh& mesh = *V.GetParMesh();
   bnode_vdofs_.clear();
   bnode_normals_.clear();
   bnode_be_.clear();
   bnode_k_.clear();
   bnode_nodal_ = true;
   Array<int> vdofs;
   Vector nor(dim_), x(dim_), c(dim_);
   for (int be = 0; be < mesh.GetNBE(); ++be)
   {
      const FiniteElement* fe = V.GetBE(be);
      if (!dynamic_cast<const NodalFiniteElement*>(fe)) { bnode_nodal_ = false; }
      const IntegrationRule& nodes = fe->GetNodes();
      const int nd = fe->GetDof();
      V.GetBdrElementVDofs(be, vdofs);
      ElementTransformation* T = mesh.GetBdrElementTransformation(be);
      int el = -1, info = 0;
      mesh.GetBdrElementAdjacentElement(be, el, info);
      mesh.GetElementCenter(el, c);
      for (int k = 0; k < nd; ++k)
      {
         const IntegrationPoint& ip = nodes.IntPoint(k);
         T->SetIntPoint(&ip);
         T->Transform(ip, x);
         CalcOrtho(T->Jacobian(), nor);
         x -= c;
         if (nor * x < 0.0) { nor.Neg(); } // outward, whatever the orientation
         for (int d = 0; d < dim_; ++d)
         {
            bnode_vdofs_.push_back(vdofs[k + d * nd]);
            bnode_normals_.push_back(nor(d));
         }
         bnode_be_.push_back(be);
         bnode_k_.push_back(k);
      }
   }
   bnode_gather_.SetSize(static_cast<int>(bnode_vdofs_.size()));
   int* g = bnode_gather_.HostWrite();
   for (std::size_t i = 0; i < bnode_vdofs_.size(); ++i) { g[i] = bnode_vdofs_[i]; }
   bnode_gather_.GetMemory().UseDevice(true);
   bnode_nor_.SetSize(static_cast<int>(bnode_normals_.size()));
   double* nh = bnode_nor_.HostWrite();
   for (std::size_t i = 0; i < bnode_normals_.size(); ++i) { nh[i] = bnode_normals_[i]; }
   bnode_nor_.UseDevice(true);
   bnode_seq_ = V.GetSequence();
}

void OifsAdvector::CacheEssentialLocalDofs()
{
   ParFiniteElementSpace& V = spaces_.Velocity();
   TrueDofLocalDofs(V, bc_.EssentialTrueDofs(), ess_ldof_);
   ess_seq_ = V.GetSequence();
}

void OifsAdvector::EssentialValues(const Vector& x, Vector& vals) const
{
   // A copy, as GetTrueDofs on one rank (the sum of R's single product
   // elsewhere: the same values, a zero's sign aside).
   const double* xh = x.HostRead();
   vals.SetSize(static_cast<int>(ess_ldof_.size()));
   double* v = vals.HostWrite();
   for (std::size_t k = 0; k < ess_ldof_.size(); ++k) { v[k] = xh[ess_ldof_[k]]; }
}

void OifsAdvector::FlagBoundaryNodesHost(const ParGridFunction& w,
      Vector& flag)
{
   ParFiniteElementSpace& V = spaces_.Velocity();
   ParMesh& mesh = *V.GetParMesh();
   const int n_nodes = static_cast<int>(bnode_be_.size());
   // The wind at every boundary node, evaluated through its element (on
   // the host; nodal elements take FlagBoundaryNodesDevice).
   bnode_w_.resize(static_cast<std::size_t>(n_nodes) * dim_);
   double w_max = 0.0;
   {
      Vector wv(dim_);
      ElementTransformation* T = nullptr;
      for (int i = 0; i < n_nodes; ++i)
      {
         double* wi = &bnode_w_[i * dim_];
         const int be = bnode_be_[i];
         if (T == nullptr || be != bnode_be_[i - 1])
         {
            T = mesh.GetBdrElementTransformation(be);
         }
         const IntegrationPoint& ip =
            V.GetBE(be)->GetNodes().IntPoint(bnode_k_[i]);
         T->SetIntPoint(&ip);
         w.GetVectorValue(*T, ip, wv);
         for (int d = 0; d < dim_; ++d) { wi[d] = wv(d); }
         double ww = 0.0;
         for (int d = 0; d < dim_; ++d) { ww += wi[d] * wi[d]; }
         w_max = std::max(w_max, std::sqrt(ww));
      }
   }
   MPI_Allreduce(MPI_IN_PLACE, &w_max, 1, MPI_DOUBLE, MPI_MAX, V.GetComm());
   // Free (outflow) only where the outward normal velocity is more than
   // roundoff of the boundary's largest wind; everything else, a no-slip wall
   // included, is imposed. (Until 2026-10-15 the test was relative to the
   // node's own |w|, with w evaluated through the element: on a wall that w
   // is roundoff, and its sign decided whether the node was imposed.)
   std::vector<int> flagged;
   for (int i = 0; i < n_nodes; ++i)
   {
      const int* v = &bnode_vdofs_[i * dim_];
      const double* wi = &bnode_w_[i * dim_];
      const double* nor = &bnode_normals_[i * dim_];
      double wn = 0.0, nn = 0.0;
      for (int d = 0; d < dim_; ++d)
      {
         wn += wi[d] * nor[d];
         nn += nor[d] * nor[d];
      }
      if (wn <= 1e-10 * w_max * std::sqrt(nn))
      {
         for (int d = 0; d < dim_; ++d)
         {
            flagged.push_back(v[d] >= 0 ? v[d] : -1 - v[d]);
         }
      }
   }
   // The flagged local dofs as a device list (scratch).
   flag_idx_.SetSize(static_cast<int>(flagged.size()));
   {
      int* fi = flag_idx_.HostWrite();
      for (std::size_t j = 0; j < flagged.size(); ++j) { fi[j] = flagged[j]; }
   }
   flag_idx_.GetMemory().UseDevice(true);
   oifsbc::SetFlags(flag_idx_, flag);
}

void OifsAdvector::FlagBoundaryNodesDevice(const ParGridFunction& w,
      Vector& flag)
{
   // The host path's test on the same values, node for node: the wind read
   // through the gather inside the kernels, its largest |w| reduced on the
   // device; nothing comes to the host.
   double w_max = oifsbc::MaxNodeWind(w, bnode_gather_, dim_, max_workspace_);
   MPI_Allreduce(MPI_IN_PLACE, &w_max, 1, MPI_DOUBLE, MPI_MAX,
                 spaces_.Velocity().GetComm());
   oifsbc::FlagNodes(w, bnode_gather_, bnode_nor_, dim_, 1e-10 * w_max, flag);
}

void OifsAdvector::ClassifyBoundary(const ParGridFunction& w)
{
   ParFiniteElementSpace& V = spaces_.Velocity();
   if (bnode_seq_ != V.GetSequence()) { CacheBoundaryNodes(); }
   // The flags as a local vector on the device (transient: nothing of it
   // stays allocated), summed over the ranks sharing a dof -- any rank's
   // inflow counts -- and read back on the Dirichlet dofs only.
   const Array<int>& ess = bc_.EssentialTrueDofs();
   Vector fe;
   fe.UseDevice(true);
   {
      INCNS_PROFILE("oifs::classify_flags");
      ParGridFunction flag(&V);
      flag = 0.0;
      if (bnode_nodal_) { FlagBoundaryNodesDevice(w, flag); }
      else { FlagBoundaryNodesHost(w, flag); }
      Vector ft(V.GetTrueVSize());
      ft.UseDevice(true);
      flag.ParallelAssemble(ft);
      ft.GetSubVector(ess, fe);
   }
   INCNS_PROFILE("oifs::classify_lists");
   const double* f = fe.HostRead();
   const int* e = ess.HostRead();
   std::vector<int> list, pos;
   for (int k = 0; k < ess.Size(); ++k)
   {
      if (f[k] > 0.0)
      {
         list.push_back(e[k]);
         pos.push_back(k);
      }
   }
   // Device-usable lists: Get/SetSubVector pick host or device from the
   // index array, and a host one would drag phi back to the host at every
   // RK stage. Rebuilt through an explicit host write (never Append onto a
   // possibly device-valid buffer).
   imposed_.SetSize(static_cast<int>(list.size()));
   imposed_pos_.SetSize(static_cast<int>(pos.size()));
   int* d = imposed_.HostWrite();
   int* p = imposed_pos_.HostWrite();
   for (std::size_t k = 0; k < list.size(); ++k)
   {
      d[k] = list[k];
      p[k] = pos[k];
   }
   imposed_.GetMemory().UseDevice(true);
   imposed_pos_.GetMemory().UseDevice(true);
}

void OifsAdvector::SetDirichlet(double s, double weight, Vector& phi)
{
   INCNS_PROFILE("oifs::dirichlet");
   if (bd_static_valid_)
   {
      // The data does not change over this window: no projection (a host
      // pass over the whole local vector at every RK stage). bd_static_valid_
      // is the same on every rank (StaticDirichlet reduces it).
      if (imposed_.Size() > 0 && bd_zero_) { phi.SetSubVector(imposed_, 0.0); }
      else if (imposed_.Size() > 0)
      {
         bd_vals_ = bd_static_;
         bd_vals_ *= weight;
         phi.SetSubVector(imposed_, bd_vals_);
      }
      return;
   }
   if (bd_sep_)
   {
      // Separable data: the projected shapes scaled by their entries' time
      // factors, on the device -- s_e(s) g, then the weight, as the projected
      // data would be (with one term exactly where s_e = 1). No projection,
      // no collective.
      const int ne = bc_.NumDirichlet();
      bd_fac_.SetSize(ne);
      double* fh = bd_fac_.HostWrite();
      for (int e = 0; e < ne; ++e) { fh[e] = bc_.DirichletFactor(e, s); }
      if (bd_more_shape_.empty())
      {
         oifsbc::ScaleShapes(bd_fac_, bd_shape_, bd_entry_, weight, bd_vals_);
      }
      else
      {
         // A sum of terms (the perturbed pipe inflow): the first as above
         // without the weight, the others added, then the weight.
         oifsbc::ScaleShapes(bd_fac_, bd_shape_, bd_entry_, 1.0, bd_vals_);
         for (std::size_t m = 0; m < bd_more_shape_.size(); ++m)
         {
            fh = bd_fac_.HostWrite();
            for (int e = 0; e < ne; ++e)
            {
               fh[e] = bc_.DirichletFactor(e, static_cast<int>(m) + 1, s);
            }
            oifsbc::AddScaledShapes(bd_fac_, bd_more_shape_[m], bd_entry_,
                                    bd_vals_);
         }
         bd_vals_ *= weight;
      }
      phi.SetSubVector(imposed_, bd_vals_);
      return;
   }
   // Every rank takes the same path (the projection may communicate).
   DirichletValues(s, bd_vals_);
   bd_vals_ *= weight;
   phi.SetSubVector(imposed_, bd_vals_);
}

void OifsAdvector::DirichletValues(double s, Vector& vals)
{
   bc_.SetTime(s);
   *bd_ = 0.0; // host-only
   bc_.ProjectDirichlet(*bd_);
   // The imposed true dofs' values, as GetTrueDofs gives them (EssentialValues).
   const double* b = bd_->HostRead();
   vals.SetSize(static_cast<int>(imposed_ldof_.size()));
   double* v = vals.HostWrite();
   for (std::size_t j = 0; j < imposed_ldof_.size(); ++j) { v[j] = b[imposed_ldof_[j]]; }
}

bool OifsAdvector::StaticDirichlet(double s0, double s1, Vector& vals)
{
   // Three times, the middle one irregular (a periodic signal is unlikely to
   // repeat there); equal values at all three mean time-independent data.
   Vector mid, end;
   DirichletValues(s0, vals);
   DirichletValues(s0 + 0.37 * (s1 - s0), mid);
   DirichletValues(s1, end);
   double diff = 0.0;
   if (vals.Size() > 0)
   {
      mid -= vals;
      end -= vals;
      diff = std::max(mid.Normlinf(), end.Normlinf());
   }
   MPI_Allreduce(MPI_IN_PLACE, &diff, 1, MPI_DOUBLE, MPI_MAX,
                 spaces_.Velocity().GetComm());
   return diff == 0.0;
}

void OifsAdvector::Advect(const std::vector<double>& c,
                          const std::deque<Vector>& hist,
                          const std::deque<double>& times, double t_new,
                          int ext, Vector& phi)
{
   // The advecting velocity: the newest `ext` history levels (borrowed).
   const int n = std::max(1, std::min<int>(ext, static_cast<int>(hist.size())));
   std::vector<const Vector*> wind(n);
   for (int l = 0; l < n; ++l) { wind[l] = &hist[l]; }
   const std::vector<double> wind_times(times.begin(), times.begin() + n);
   AdvectImpl(wind, wind_times, c, hist, times, t_new, phi, true);
}

void OifsAdvector::AdvectWith(const std::deque<Vector>& wind,
                              const std::vector<double>& wind_times,
                              const std::vector<double>& c,
                              const std::deque<Vector>& hist,
                              const std::deque<double>& times, double t_new,
                              Vector& phi)
{
   std::vector<const Vector*> w(wind.size());
   for (std::size_t l = 0; l < wind.size(); ++l) { w[l] = &wind[l]; }
   AdvectImpl(w, wind_times, c, hist, times, t_new, phi, false);
}

void OifsAdvector::AdvectImpl(const std::vector<const Vector*>& wind,
                              const std::vector<double>& wind_times,
                              const std::vector<double>& c,
                              const std::deque<Vector>& hist,
                              const std::deque<double>& times, double t_new,
                              Vector& phi, bool history_winds)
{
   const int k = static_cast<int>(c.size()) - 1;
   MFEM_VERIFY(k >= 1 && static_cast<int>(hist.size()) >= k,
               "oifs: need at least as many fields as weights");
   MFEM_VERIFY(!wind.empty() && wind.size() == wind_times.size(),
               "oifs: wind and wind_times must match and be non-empty");
   ParFiniteElementSpace& V = spaces_.Velocity();
   const double t_bc = t_new;

   n_ext_ = static_cast<int>(wind.size());
   times_ext_ = wind_times;
   const Geometry::Type geom = (dim_ == 3) ? Geometry::CUBE : Geometry::SQUARE;
   const IntegrationRule& ir = rules_.Get(geom, 3 * spaces_.OrderU());
   double rate = 0.0;
   vel_.resize(n_ext_);
   vel_coef_.resize(n_ext_);
   conv_.resize(n_ext_);
   conv_op_.resize(n_ext_);
   Array<int> none;
   for (int l = 0; l < n_ext_; ++l)
   {
      if (!vel_[l]) { vel_[l] = std::make_unique<ParGridFunction>(&V); }
      vel_[l]->SetFromTrueDofs(*wind[l]);
   }
   {
      INCNS_PROFILE("oifs::rate");
      std::vector<const ParGridFunction*> us(n_ext_);
      for (int l = 0; l < n_ext_; ++l) { us[l] = vel_[l].get(); }
      // History winds: each level's rate once in its lifetime (the step
      // choice usually computed the newest already); otherwise all of them,
      // with one evaluation of the Jacobians.
      rate = history_winds ? cfl_->MaxRateAt(us, wind_times) : cfl_->MaxRate(us);
      RequireFiniteRate(rate, times.front());
   }
   for (int l = 0; l < n_ext_; ++l)
   {
      INCNS_PROFILE("oifs::setup");
      if (combo_)
      {
         combo_->SetWind(l, *vel_[l]);
         continue;
      }
      // New forms at every step: re-assembling them in place instead (same
      // coefficient, new wind) changed the OIFS MMS results and crashed
      // nondeterministically (2026-10-15; cause not found).
      vel_coef_[l] = std::make_unique<VectorGridFunctionCoefficient>(vel_[l].get());
      conv_[l] = std::make_unique<ParBilinearForm>(sfes_.get());
      auto* ci = new ConvectionIntegrator(*vel_coef_[l], 1.0); // (w.grad u, v)
      ci->SetIntRule(&ir);
      conv_[l]->AddDomainIntegrator(ci);
      conv_[l]->SetAssemblyLevel(AssemblyLevel::PARTIAL);
      conv_[l]->Assemble();
      conv_[l]->FormSystemMatrix(none, conv_op_[l]);
   }

   {
      INCNS_PROFILE("oifs::classify");
      const Array<int>& ess = bc_.EssentialTrueDofs();
      if (ess_seq_ != V.GetSequence()) { CacheEssentialLocalDofs(); }
      // Both the same on every rank (the coefficients' types).
      const bool constant = bc_.DirichletIsConstant();
      const bool separable = !constant && bc_.DirichletIsSeparable();
      if (constant && bd_const_seq_ != V.GetSequence())
      {
         // Constant data (no-slip walls): projected once per space, on the
         // host; only its values on the Dirichlet dofs are kept.
         *bd_ = 0.0;
         bc_.ProjectDirichlet(*bd_);
         EssentialValues(*bd_, bd_const_ess_);
         double m = (bd_const_ess_.Size() > 0) ? bd_const_ess_.Normlinf() : 0.0;
         MPI_Allreduce(MPI_IN_PLACE, &m, 1, MPI_DOUBLE, MPI_MAX, V.GetComm());
         bd_const_zero_ = (m == 0.0);
         bd_const_seq_ = V.GetSequence();
      }
      // Zero data and a wind that is zero on every Dirichlet dof (the history
      // satisfies the data): ClassifyBoundary would impose them all, so skip
      // its host loop.
      bool all_imposed = false;
      if (constant && bd_const_zero_)
      {
         Vector& we = ess_scratch_;
         we.UseDevice(true);
         wind[0]->GetSubVector(ess, we);
         double m = (we.Size() > 0) ? we.Normlinf() : 0.0;
         MPI_Allreduce(MPI_IN_PLACE, &m, 1, MPI_DOUBLE, MPI_MAX, V.GetComm());
         all_imposed = (m == 0.0);
      }
      if (all_imposed)
      {
         imposed_.SetSize(ess.Size());
         imposed_pos_.SetSize(ess.Size());
         const int* e = ess.HostRead();
         int* d = imposed_.HostWrite();
         int* p = imposed_pos_.HostWrite();
         for (int i = 0; i < ess.Size(); ++i)
         {
            d[i] = e[i];
            p[i] = i;
         }
         imposed_.GetMemory().UseDevice(true);
         imposed_pos_.GetMemory().UseDevice(true);
      }
      else
      {
         ClassifyBoundary(*vel_[0]); // the newest wind decides in/outflow
      }
      // Data that does not change over the window (no-slip walls): the
      // substeps reuse it instead of projecting it at every stage; separable
      // data: they scale its shapes.
      bd_sep_ = false;
      if (constant)
      {
         bd_const_ess_.GetSubVector(imposed_pos_, bd_static_);
         bd_static_valid_ = true;
      }
      else if (separable)
      {
         // Separable data (the deck's velocity conditions, u_D = s(t) g):
         // the shapes projected once per space (BoundaryConditions), scaled
         // at every stage (SetDirichlet).
         bc_.EssentialShapes().GetSubVector(imposed_pos_, bd_shape_);
         bc_.EssentialEntries().GetSubVector(imposed_pos_, bd_entry_);
         // Further terms (a sum of separable terms): their shapes as well.
         bd_more_shape_.resize(bc_.NumDirichletTerms() - 1);
         for (std::size_t m = 0; m < bd_more_shape_.size(); ++m)
         {
            bd_more_shape_[m].UseDevice(true);
            const Vector& g = bc_.EssentialShapes(static_cast<int>(m) + 1);
            g.GetSubVector(imposed_pos_, bd_more_shape_[m]);
         }
         bd_static_valid_ = false;
         bd_sep_ = true;
      }
      else
      {
         const int* p = imposed_pos_.HostRead();
         imposed_ldof_.resize(imposed_pos_.Size());
         for (int j = 0; j < imposed_pos_.Size(); ++j)
         {
            imposed_ldof_[j] = ess_ldof_[p[j]];
         }
         bd_static_valid_ = StaticDirichlet(times[k - 1], t_new, bd_static_);
      }
      bd_zero_ = false;
      if (bd_static_valid_)
      {
         double m = (bd_static_.Size() > 0) ? bd_static_.Normlinf() : 0.0;
         MPI_Allreduce(MPI_IN_PLACE, &m, 1, MPI_DOUBLE, MPI_MAX, V.GetComm());
         bd_zero_ = (m == 0.0);
      }
   }

   // One combined field, oldest level first.
   phi.SetSize(V.GetTrueVSize());
   phi.UseDevice(true);
   phi.Set(c[k], hist[k - 1]);
   double weight = c[k];
   double s = times[k - 1];
   SetDirichlet(s, weight, phi);
   last_substeps_ = 0;
   for (int j = k; j >= 1; --j)
   {
      const double s_end = (j > 1) ? times[j - 2] : t_new;
      const double span = s_end - s;
      const int n = std::max(1,
                             static_cast<int>(std::ceil(span * rate / sub_cfl_ - 1e-12)));
      const double h = span / n;
      for (int q = 0; q < n; ++q)
      {
         const double s0 = s + q * h;
         Rhs(s0, phi, k1_);
         add(phi, 0.5 * h, k1_, y_);
         SetDirichlet(s0 + 0.5 * h, weight, y_);
         Rhs(s0 + 0.5 * h, y_, k2_);
         add(phi, 0.5 * h, k2_, y_);
         SetDirichlet(s0 + 0.5 * h, weight, y_);
         Rhs(s0 + 0.5 * h, y_, k3_);
         add(phi, h, k3_, y_);
         SetDirichlet(s0 + h, weight, y_);
         Rhs(s0 + h, y_, k4_);
         phi.Add(h / 6.0, k1_);
         phi.Add(h / 3.0, k2_);
         phi.Add(h / 3.0, k3_);
         phi.Add(h / 6.0, k4_);
         SetDirichlet(s0 + h, weight, phi);
      }
      last_substeps_ += n;
      s = s_end;
      if (j > 1)
      {
         // The next level joins at its own time (it satisfies the boundary
         // data there, so the boundary values stay weight * u_D).
         phi.Add(c[j - 1], hist[j - 2]);
         weight += c[j - 1];
      }
   }
   bc_.SetTime(t_bc);
}

} // namespace incns
