// Deck boundary conditions and geometries (bc/boundary_names,
// bc/deck_boundary, MakeCaseMesh's geometry switch):
//  B1 box faces resolve by name; a walled-box deck that leaves a face
//     uncovered, or selects one twice, is reported (the face named); a
//     complete one is clean;
//  B2 the cylinder geometries: MakeCaseMesh builds them, their boundary names
//     map to the documented attributes (body / cylinder = 4), every attribute
//     is real;
//  B3 a deck-given velocity (type velocity, value) is imposed: a lid-driven
//     cavity's lid velocity after a step is the deck's value;
//  B4 a deck-given velocity is separable in time, u_D = s(t) g(x): on the DFG
//     2D channel (the 2D-3 sine inflow, walls and cylinder no-slip) the time
//     factors times the projected shapes reproduce the projected data on
//     every Dirichlet dof -- bit for bit where s = 1, to roundoff during the
//     sine (the projection averages s g where shapes are averaged) -- and so
//     does the cached path the Stokes step takes;
//  B5 the pipe profile (profile: pipe): Poiseuille flow along a tilted axis
//     (2 u_mean on the axis, zero at the wall, the flux u_mean pi R^2 by
//     polar quadrature), its perturbation carries no net flux at any time,
//     is bounded by eps u_mean sqrt(K), changes the field and follows its
//     seed; on a box the unperturbed profile is one separable term and the
//     perturbed one a sum of them (the parabola and one per mode);
//  B6 that sum: the projected shapes times their time factors reproduce the
//     projected data on every Dirichlet dof to roundoff, during the ramp and
//     after it, and so does the cached path the Stokes step takes;
//  B7 a tabulated mean profile (mean_profile): the table's values in
//     proportion, linear between its rows, zero at the wall, scaled to the
//     flux u_mean pi R^2; still one separable term;
//  B8 synthetic turbulence (turbulence_intensity): no net flux at any time,
//     alone and with the perturbation and a tabulated mean; zero at the wall;
//     all three velocity components; the RMS over time of each component
//     near the target profile (the trace within 10 %), also from a table;
//     the seed's; two separable terms per mode, whose projected shapes times
//     their factors reproduce the projected data, as in B6.

#include <gtest/gtest.h>

#include "bc/boundary_names.hpp"
#include "bc/deck_boundary.hpp"
#include "config/initial_conditions.hpp"
#include "config/parameters.hpp"
#include "mesh/case_mesh.hpp"
#include "solver/case.hpp"
#include "spaces/mixed_spaces.hpp"
#include "mfem.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

using namespace mfem;

namespace
{
const char* kWalledBox =
   "equation: navier_stokes\n"
   "physics:\n  Re: 10\n"
   "mesh:\n  dim: 2\n  elements: [3, 3]\n  lengths: [1, 1]\n  periodic: [false, false]\n"
   "time:\n  dt: 0.01\n  t_final: 0.02\n  step_control: fixed\n";

bool AnyContains(const std::vector<std::string>& v, const std::string& s)
{
   for (const std::string& x : v)
   {
      if (x.find(s) != std::string::npos) { return true; }
   }
   return false;
}
} // namespace

TEST(DeckBoundary, B1_BoxCoverage)
{
   const incns::Parameters missing = incns::Parameters::LoadYAMLString(
                                        std::string(kWalledBox) +
                                        "boundary_conditions:\n"
                                        "  - {select: [xmin, xmax, ymin], type: no_slip}\n");
   auto mesh = incns::MakeCaseMesh(missing);
   EXPECT_EQ(incns::AllBoundaryAttributes(missing, *mesh).size(), 4u);
   {
      incns::DeckBoundaryConditions d(missing, *mesh);
      const std::vector<std::string> pr = d.CoverageProblems();
      EXPECT_TRUE(AnyContains(pr, "'ymax'")
                  && AnyContains(pr, "no boundary condition"))
            << (pr.empty() ? std::string("(no problems)") : pr[0]);
   }
   const incns::Parameters twice = incns::Parameters::LoadYAMLString(
                                      std::string(kWalledBox) +
                                      "boundary_conditions:\n"
                                      "  - {select: all, type: no_slip}\n"
                                      "  - {select: [ymax], type: velocity, value: [1, 0]}\n");
   {
      incns::DeckBoundaryConditions d(twice, *mesh);
      EXPECT_TRUE(AnyContains(d.CoverageProblems(), "selected by 2 groups"));
   }
   const incns::Parameters ok = incns::Parameters::LoadYAMLString(
                                   std::string(kWalledBox) +
                                   "boundary_conditions:\n"
                                   "  - {select: [ymax], type: velocity, value: [1, 0]}\n"
                                   "  - {select: [xmin, xmax, ymin], type: no_slip}\n");
   incns::DeckBoundaryConditions d(ok, *mesh);
   EXPECT_TRUE(d.CoverageProblems().empty());
}

TEST(DeckBoundary, B2_CylinderGeometries)
{
   {
      const incns::Parameters p = incns::Parameters::LoadYAMLString(
                                     "equation: navier_stokes\nphysics:\n  Re: 100\n"
                                     "mesh:\n  dim: 2\n  geometry: square_cylinder\n"
                                     "  square_cylinder: {n_face: 2, far_ratio: 1.5, "
                                     "wake_h: 1.0, wake_end: 25.0}\n");
      auto mesh = incns::MakeCaseMesh(p);
      EXPECT_EQ(mesh->bdr_attributes.Max(), 4);
      EXPECT_EQ(incns::NamedBoundaryAttribute(p, *mesh, "inflow"), 1);
      EXPECT_EQ(incns::NamedBoundaryAttribute(p, *mesh, "body"), 4);
      EXPECT_EQ(incns::AllBoundaryAttributes(p, *mesh),
                (std::vector<int> {1, 2, 3, 4}));
   }
   {
      const incns::Parameters p = incns::Parameters::LoadYAMLString(
                                     "equation: navier_stokes\nphysics:\n  nu: 0.001\n"
                                     "mesh:\n  dim: 2\n  geometry: cylinder_channel\n");
      auto mesh = incns::MakeCaseMesh(p);
      EXPECT_EQ(mesh->GetGlobalNE(), 208); // the DFG base mesh
      EXPECT_EQ(incns::NamedBoundaryAttribute(p, *mesh, "cylinder"), 4);
      EXPECT_EQ(incns::NamedBoundaryAttribute(p, *mesh, "body"), 4);
      EXPECT_EQ(incns::NamedBoundaryAttribute(p, *mesh, "walls"), 3);
   }
}

TEST(DeckBoundary, B3_DeckVelocityIsImposed)
{
   const incns::Parameters p = incns::Parameters::LoadYAMLString(
                                  std::string(kWalledBox) +
                                  "boundary_conditions:\n"
                                  "  - {select: [ymax], type: velocity, value: [0.7, 0]}\n"
                                  "  - {select: [xmin, xmax, ymin], type: no_slip}\n");
   auto mesh = incns::MakeCaseMesh(p);
   incns::Case flow(*mesh, p);
   flow.Step();
   // The velocity at the middle of the lid (y = 1) and of the floor (y = 0).
   ParGridFunction& u = flow.Velocity();
   DenseMatrix pts(2, 2);
   pts(0, 0) = 0.5;
   pts(1, 0) = 1.0;
   pts(0, 1) = 0.5;
   pts(1, 1) = 0.0;
   Array<int> elems;
   Array<IntegrationPoint> ips;
   mesh->FindPoints(pts, elems, ips, false);
   double v[4] = {0.0, 0.0, 0.0, 0.0}; // lid u, floor u, found lid, found floor
   Vector uv(2);
   for (int k = 0; k < 2; ++k)
   {
      if (elems[k] < 0) { continue; }
      u.GetVectorValue(elems[k], ips[k], uv);
      v[k] = uv(0);
      v[2 + k] = 1.0;
   }
   MPI_Allreduce(MPI_IN_PLACE, v, 4, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
   ASSERT_GT(v[2], 0.0);
   ASSERT_GT(v[3], 0.0);
   EXPECT_NEAR(v[0] / v[2], 0.7, 1e-12);
   EXPECT_NEAR(v[1] / v[3], 0.0, 1e-12);
}

TEST(DeckBoundary, B4_DeckVelocityIsSeparable)
{
   const incns::Parameters p = incns::Parameters::LoadYAMLString(
                                  "equation: navier_stokes\nphysics:\n  nu: 0.001\n"
                                  "mesh:\n  dim: 2\n  geometry: cylinder_channel\n"
                                  "boundary_conditions:\n"
                                  "  - {select: [inflow], type: velocity, profile: parabolic, "
                                  "u_max: 1.5, height: 0.41, time_profile: sine, time_scale: 8.0}\n"
                                  "  - {select: [walls, cylinder], type: no_slip}\n"
                                  "  - {select: [outflow], type: outflow}\n");
   auto mesh = incns::MakeCaseMesh(p);
   incns::MixedSpaces spaces(*mesh, 3, 2);
   ParFiniteElementSpace& V = spaces.Velocity();
   incns::BoundaryConditions bc(V);
   incns::DeckBoundaryConditions deck(p, *mesh);
   deck.Apply(bc, nullptr, true);
   ASSERT_TRUE(bc.DirichletIsSeparable());
   EXPECT_FALSE(bc.DirichletIsConstant());
   EXPECT_EQ(bc.NumDirichlet(), 3); // inflow, walls, cylinder

   ParGridFunction g(&V), entry(&V), u(&V);
   g = 0.0;
   entry = -1.0;
   bc.ProjectDirichletShapes(g, entry);
   Vector gt, et, ut;
   g.GetTrueDofs(gt);
   entry.GetTrueDofs(et);
   const Array<int>& ess = bc.EssentialTrueDofs();
   // t = 4: s = sin(pi / 2) = 1 exactly; t = 1.3: s = 0.49.
   for (double t : {4.0, 1.3})
   {
      bc.SetTime(t);
      u = 0.0;
      bc.ProjectDirichlet(u);
      u.GetTrueDofs(ut);
      const double* G = gt.HostRead();
      const double* E = et.HostRead();
      const double* U = ut.HostRead();
      double v[3] = {0.0, 0.0, 0.0}; // max |u|, max |s g - u|, dofs differing
      int bad_entry = 0;
      for (int i : ess)
      {
         const int e = static_cast<int>(E[i]);
         if (e < 0 || e >= bc.NumDirichlet() || E[i] != e) { ++bad_entry; continue; }
         const double d = std::abs(bc.DirichletFactor(e, t) * G[i] - U[i]);
         v[0] = std::max(v[0], std::abs(U[i]));
         v[1] = std::max(v[1], d);
         if (d != 0.0) { v[2] += 1.0; }
      }
      MPI_Allreduce(MPI_IN_PLACE, v, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
      MPI_Allreduce(MPI_IN_PLACE, &v[2], 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
      MPI_Allreduce(MPI_IN_PLACE, &bad_entry, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
      if (Mpi::Root())
      {
         mfem::out << "[deck B4] t " << t << ": max |u_D| " << v[0]
                   << ", max |s g - u_D| " << v[1] << " (" << v[2]
                   << " dofs differ)\n";
      }
      EXPECT_EQ(bad_entry, 0);
      EXPECT_GT(v[0], 0.5);
      if (t == 4.0) { EXPECT_EQ(v[1], 0.0); }
      else { EXPECT_LE(v[1], 2e-15 * v[0]); }
      // The cached path the Stokes step takes (SeparableEssentialValues):
      // the same values.
      Vector sv;
      bc.SeparableEssentialValues(sv);
      const double* SV = sv.HostRead();
      const int* ED = ess.HostRead();
      double dmax = 0.0;
      for (int k = 0; k < ess.Size(); ++k)
      {
         dmax = std::max(dmax, std::abs(SV[k] - U[ED[k]]));
      }
      MPI_Allreduce(MPI_IN_PLACE, &dmax, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
      if (t == 4.0) { EXPECT_EQ(dmax, 0.0); }
      else { EXPECT_LE(dmax, 2e-15 * v[0]); }
   }
}

namespace
{
// The flux of a pipe inflow through its cross-section at time t, by polar
// quadrature of its axial component: Gauss rules on each piece of the radius
// between @a breaks (over the radius), the trapezoid rule on nth angles.
double PipeFlux(const incns::BcSpec& s, const incns::PipeInflow& pipe, double t,
                const std::vector<double>& breaks, int nth)
{
   const IntegrationRule& ir = IntRules.Get(Geometry::SEGMENT, 21);
   double a[3];
   const double n = std::sqrt(s.axis[0] * s.axis[0] + s.axis[1] * s.axis[1] +
                              s.axis[2] * s.axis[2]);
   for (int d = 0; d < 3; ++d) { a[d] = s.axis[d] / n; }
   // Any orthonormal basis of the cross-section will do.
   double e1[3] = {a[1], -a[0], 0.0};
   double m = std::sqrt(e1[0] * e1[0] + e1[1] * e1[1]);
   if (m == 0.0) { e1[0] = 1.0; m = 1.0; }
   for (double& c : e1) { c /= m; }
   const double e2[3] = {a[1]* e1[2] - a[2]* e1[1], a[2]* e1[0] - a[0]* e1[2],
                         a[0]* e1[1] - a[1]* e1[0]
                        };
   Vector x(3), u(3);
   double flux = 0.0;
   for (std::size_t b = 1; b < breaks.size(); ++b)
   {
      const double h = (breaks[b] - breaks[b - 1]) * s.radius;
      for (int i = 0; i < ir.GetNPoints(); ++i)
      {
         const double r = breaks[b - 1] * s.radius + ir.IntPoint(i).x * h;
         for (int j = 0; j < nth; ++j)
         {
            const double th = 2.0 * M_PI * j / nth;
            for (int d = 0; d < 3; ++d)
            {
               x(d) = s.center[d] +
                      r * (std::cos(th) * e1[d] + std::sin(th) * e2[d]);
            }
            pipe.Velocity(x, t, u);
            const double ua = u(0) * a[0] + u(1) * a[1] + u(2) * a[2];
            flux += ir.IntPoint(i).weight * h * (2.0 * M_PI / nth) * r * ua;
         }
      }
   }
   return flux;
}

// The same for the parabola and its perturbation (exact for their
// polynomial-times-trigonometric form with one piece and 32 angles).
double PipeFlux(const incns::BcSpec& s, double t)
{
   return PipeFlux(s, incns::PipeInflow(s), t, {0.0, 1.0}, 32);
}

// A deck's Dirichlet data as a sum of separable terms on a box (B6, B8): the
// inflow is the deck's first group, four walls follow. The shapes projected
// once and scaled by their time factors give the data that a projection at
// that time gives, to roundoff, during the ramp (to t = 2) and after it; the
// further terms are in it, the walls take no part in them, and the cached
// path the Stokes step takes gives the same values.
void ExpectSumOfSeparableTerms(const std::string& deck, int expected_terms,
                               const char* tag)
{
   const incns::Parameters p = incns::Parameters::LoadYAMLString(deck);
   auto mesh = incns::MakeCaseMesh(p);
   incns::MixedSpaces spaces(*mesh, 3, 2);
   ParFiniteElementSpace& V = spaces.Velocity();
   incns::BoundaryConditions bc(V);
   incns::DeckBoundaryConditions db(p, *mesh);
   db.Apply(bc, nullptr, true);
   ASSERT_TRUE(bc.DirichletIsSeparable());
   const int terms = bc.NumDirichletTerms();
   ASSERT_EQ(terms, expected_terms);
   ASSERT_EQ(bc.NumDirichlet(), 5); // the inflow and four walls
   // The walls: constants, with no further terms.
   for (int e = 1; e < 5; ++e)
   {
      EXPECT_EQ(bc.DirichletFactor(e, 0, 0.7), 1.0);
      for (int m = 1; m < terms; ++m)
      {
         EXPECT_EQ(bc.DirichletFactor(e, m, 0.7), 0.0);
      }
   }
   // The ramp is over at t = 2: the mean's factor is 1 from there.
   EXPECT_EQ(bc.DirichletFactor(0, 0, 2.5), 1.0);
   EXPECT_LT(bc.DirichletFactor(0, 0, 0.4), 0.2);

   // Every term's shapes and the entries, as true-dof vectors.
   std::vector<Vector> gt(terms);
   Vector et, ut;
   ParGridFunction g(&V), entry(&V), u(&V);
   for (int m = 0; m < terms; ++m)
   {
      g = 0.0;
      entry = -1.0;
      bc.ProjectDirichletShapes(g, entry, m);
      g.GetTrueDofs(gt[m]);
      if (m == 0) { entry.GetTrueDofs(et); }
   }
   const Array<int>& ess = bc.EssentialTrueDofs();
   for (double t : {0.4, 1.3, 2.5, 7.9})
   {
      bc.SetTime(t);
      u = 0.0;
      bc.ProjectDirichlet(u);
      u.GetTrueDofs(ut);
      const double* E = et.HostRead();
      const double* U = ut.HostRead();
      // max |u_D|, max |sum - u_D|, max |mean term - u_D|
      double v[3] = {0.0, 0.0, 0.0};
      int bad_entry = 0;
      for (int i : ess)
      {
         const int e = static_cast<int>(E[i]);
         if (e < 0 || e >= bc.NumDirichlet() || E[i] != e) { ++bad_entry; continue; }
         double sum = 0.0;
         for (int m = 0; m < terms; ++m)
         {
            sum += bc.DirichletFactor(e, m, t) * gt[m].HostRead()[i];
         }
         const double first = bc.DirichletFactor(e, 0, t) * gt[0].HostRead()[i];
         v[0] = std::max(v[0], std::abs(U[i]));
         v[1] = std::max(v[1], std::abs(sum - U[i]));
         v[2] = std::max(v[2], std::abs(first - U[i]));
      }
      MPI_Allreduce(MPI_IN_PLACE, v, 3, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
      MPI_Allreduce(MPI_IN_PLACE, &bad_entry, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
      // The cached path (SeparableEssentialValues).
      Vector sv;
      bc.SeparableEssentialValues(sv);
      ASSERT_EQ(sv.Size(), ess.Size());
      const double* SV = sv.HostRead();
      const int* ED = ess.HostRead();
      double dmax = 0.0;
      for (int k = 0; k < ess.Size(); ++k)
      {
         dmax = std::max(dmax, std::abs(SV[k] - U[ED[k]]));
      }
      MPI_Allreduce(MPI_IN_PLACE, &dmax, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
      if (Mpi::Root())
      {
         mfem::out << "[deck " << tag << "] t " << t << ": max |u_D| " << v[0]
                   << ", max |sum of terms - u_D| " << v[1]
                   << ", cached path " << dmax
                   << ", the further terms' part " << v[2] << "\n";
      }
      EXPECT_EQ(bad_entry, 0);
      EXPECT_GT(v[0], 0.01);
      EXPECT_LE(v[1], 1e-13 * v[0]);
      EXPECT_LE(dmax, 1e-13 * v[0]);
      // The further terms are in the data: the mean's term alone is not it.
      EXPECT_GT(v[2], 1e-3 * v[0]);
   }
}
} // namespace

TEST(DeckBoundary, B5_PipeProfile)
{
   const std::string box =
      "equation: navier_stokes\nphysics:\n  nu: 0.01\n"
      "mesh:\n  dim: 3\n  elements: [3, 3, 3]\n  lengths: [1, 1, 1]\n"
      "  periodic: [false, false, false]\n";
   auto deck = [&](const std::string & extra)
   {
      return incns::Parameters::LoadYAMLString(
                box + "boundary_conditions:\n"
                "  - {select: [zmin], type: velocity, profile: pipe, u_mean: 0.3, "
                "radius: 0.5, center: [0.5, 0.5, 0.0], axis: [0.3, -0.2, 1.0]" +
                extra + "}\n"
                "  - {select: [xmin, xmax, ymin, ymax], type: no_slip}\n"
                "  - {select: [zmax], type: outflow}\n");
   };
   const incns::Parameters plain = deck("");
   const incns::Parameters pert = deck(", perturbation: 0.1, "
                                       "perturbation_frequency: 2.0, "
                                       "perturbation_seed: 7");
   const incns::BcSpec& s0 = plain.boundary_conditions[0];
   const incns::BcSpec& s1 = pert.boundary_conditions[0];
   ASSERT_EQ(s0.profile, incns::BcProfile::Pipe);
   EXPECT_EQ(s1.perturbation, 0.1);
   EXPECT_EQ(s1.perturbation_seed, 7);

   // The axis and the wall.
   const double an = std::sqrt(0.09 + 0.04 + 1.0);
   const double a[3] = {0.3 / an, -0.2 / an, 1.0 / an};
   Vector x(3), u(3), v(3);
   x(0) = 0.5 + 2.0 * a[0];
   x(1) = 0.5 + 2.0 * a[1];
   x(2) = 2.0 * a[2];
   incns::PipeVelocity(s0, x, 0.0, u);
   for (int d = 0; d < 3; ++d) { EXPECT_NEAR(u(d), 0.6 * a[d], 1e-15); }
   // A point at r = R: a unit vector orthogonal to a.
   const double q[3] = {a[2], 0.0, -a[0]};
   const double qn = std::sqrt(q[0] * q[0] + q[2] * q[2]);
   for (int d = 0; d < 3; ++d) { x(d) = (d < 2 ? 0.5 : 0.0) + 0.5 * q[d] / qn; }
   incns::PipeVelocity(s1, x, 0.37, u);
   EXPECT_LE(u.Normlinf(), 1e-15);

   // The flux, with and without the perturbation, at several times.
   const double exact = 0.3 * M_PI * 0.25;
   EXPECT_NEAR(PipeFlux(s0, 0.0), exact, 1e-13);
   for (double t : {0.0, 0.11, 0.73, 5.2})
   {
      EXPECT_NEAR(PipeFlux(s1, t), exact, 1e-13) << "t = " << t;
   }

   // The perturbation: bounded, present, and the seed's.
   incns::BcSpec s2 = s1;
   s2.perturbation_seed = 8;
   const double bound = 0.1 * 0.3 * std::sqrt(double(
                           incns::kPipePerturbationModes));
   double dmax = 0.0, seed_diff = 0.0;
   for (int k = 0; k < 200; ++k)
   {
      const double r = 0.45 * (k % 10) / 9.0, th = 0.7 * k, t = 0.013 * k;
      x(0) = 0.5 + r * std::cos(th);
      x(1) = 0.5 + r * std::sin(th);
      x(2) = 0.0;
      incns::PipeVelocity(s0, x, t, u);
      incns::PipeVelocity(s1, x, t, v);
      v -= u;
      EXPECT_LE(v.Normlinf(), bound);
      dmax = std::max(dmax, v.Normlinf());
      Vector w(3);
      incns::PipeVelocity(s1, x, t, u);
      incns::PipeVelocity(s2, x, t, w);
      w -= u;
      seed_diff = std::max(seed_diff, w.Normlinf());
      incns::PipeVelocity(s1, x, t, w);
      w -= u;
      EXPECT_EQ(w.Normlinf(), 0.0); // deterministic
   }
   EXPECT_GT(dmax, 0.1 * 0.3 * 0.2);
   EXPECT_GT(seed_diff, 0.1 * 0.3 * 0.1);

   // Separable either way: one term without the perturbation, the parabola
   // and one term per mode with it.
   for (const incns::Parameters* p : {&plain, &pert})
   {
      auto mesh = incns::MakeCaseMesh(*p);
      incns::MixedSpaces spaces(*mesh, 2, 1);
      incns::BoundaryConditions bc(spaces.Velocity());
      incns::DeckBoundaryConditions db(*p, *mesh);
      db.Apply(bc, nullptr, true);
      EXPECT_TRUE(bc.DirichletIsSeparable());
      EXPECT_FALSE(bc.DirichletIsConstant());
      EXPECT_EQ(bc.NumDirichletTerms(),
                p == &plain ? 1 : 1 + incns::kPipePerturbationModes);
   }
}

// B6 the perturbed pipe inflow as a sum of separable terms: the shapes
// projected once and scaled by their time factors give the data that a
// projection at that time gives, to roundoff, during the ramp and after it.
// The perturbation is in it, the walls take no part in the further terms, and
// the cached path the Stokes step takes gives the same values.
TEST(DeckBoundary, B6_PerturbedPipeIsASumOfSeparableTerms)
{
   const std::string deck =
      "equation: navier_stokes\nphysics:\n  nu: 0.01\n"
      "mesh:\n  dim: 3\n  elements: [3, 3, 3]\n  lengths: [1, 1, 1]\n"
      "  periodic: [false, false, false]\n"
      "boundary_conditions:\n"
      "  - {select: [zmin], type: velocity, profile: pipe, u_mean: 0.3, "
      "radius: 0.5, center: [0.5, 0.5, 0.0], axis: [0.3, -0.2, 1.0], "
      "perturbation: 0.1, perturbation_frequency: 2.0, perturbation_seed: 7, "
      "time_profile: ramp, time_scale: 2.0}\n"
      "  - {select: [xmin, xmax, ymin, ymax], type: no_slip}\n"
      "  - {select: [zmax], type: outflow}\n";
   ExpectSumOfSeparableTerms(deck, 1 + incns::kPipePerturbationModes, "B6");
}

// B7 a tabulated mean profile: a blunt one, in the table's proportions,
// linear between its rows, scaled to the parabola's flux.
TEST(DeckBoundary, B7_PipeMeanProfileFromATable)
{
   const std::string deck =
      "equation: navier_stokes\nphysics:\n  nu: 0.01\n"
      "mesh:\n  dim: 3\n  elements: [3, 3, 3]\n  lengths: [1, 1, 1]\n"
      "  periodic: [false, false, false]\n"
      "boundary_conditions:\n"
      "  - {select: [zmin], type: velocity, profile: pipe, u_mean: 0.3, "
      "radius: 0.5, center: [0.5, 0.5, 0.0], axis: [0.3, -0.2, 1.0], "
      "mean_profile: [[0.0, 2.0], [0.5, 1.9], [0.8, 1.4], [0.95, 0.6], "
      "[1.0, 0.0]]}\n"
      "  - {select: [xmin, xmax, ymin, ymax], type: no_slip}\n"
      "  - {select: [zmax], type: outflow}\n";
   const incns::Parameters p = incns::Parameters::LoadYAMLString(deck);
   const incns::BcSpec& s = p.boundary_conditions[0];
   ASSERT_EQ(s.mean_profile.size(), 5u);
   const incns::PipeInflow pipe(s);
   EXPECT_EQ(pipe.NumTerms(), 1);
   EXPECT_EQ(pipe.TurbulenceRms(0.3), 0.0);

   // The table's own flux int_0^1 v 2 rho d rho, piece by piece (Simpson's
   // rule is exact for a quadratic).
   double table_flux = 0.0;
   for (std::size_t i = 1; i < s.mean_profile.size(); ++i)
   {
      const double r0 = s.mean_profile[i - 1][0], r1 = s.mean_profile[i][0];
      const double v0 = s.mean_profile[i - 1][1], v1 = s.mean_profile[i][1];
      const double rm = 0.5 * (r0 + r1), vm = 0.5 * (v0 + v1);
      table_flux += (r1 - r0) / 6.0 * 2.0 * (r0 * v0 + 4.0 * rm * vm + r1 * v1);
   }
   const double scale = 0.3 / table_flux;
   // The rows, the middle of each piece, and the wall.
   for (std::size_t i = 0; i < s.mean_profile.size(); ++i)
   {
      EXPECT_NEAR(pipe.MeanAxial(s.mean_profile[i][0]),
                  scale * s.mean_profile[i][1], 1e-15);
      if (i > 0)
      {
         const double rm = 0.5 * (s.mean_profile[i - 1][0] + s.mean_profile[i][0]);
         const double vm = 0.5 * (s.mean_profile[i - 1][1] + s.mean_profile[i][1]);
         EXPECT_NEAR(pipe.MeanAxial(rm), scale * vm, 1e-15);
      }
   }
   EXPECT_EQ(pipe.MeanAxial(1.0), 0.0);
   EXPECT_EQ(pipe.MeanAxial(1.3), 0.0);
   // Blunter than the parabola of the same flux.
   EXPECT_LT(pipe.MeanAxial(0.0), 2.0 * 0.3);

   // Along the axis, and the flux through the cross-section.
   const double an = std::sqrt(0.09 + 0.04 + 1.0);
   const double a[3] = {0.3 / an, -0.2 / an, 1.0 / an};
   Vector x(3), u(3);
   x(0) = 0.5 + 2.0 * a[0];
   x(1) = 0.5 + 2.0 * a[1];
   x(2) = 2.0 * a[2];
   pipe.Velocity(x, 0.4, u);
   for (int d = 0; d < 3; ++d) { EXPECT_NEAR(u(d), scale * 2.0 * a[d], 1e-15); }
   const double flux = PipeFlux(s, pipe, 0.4, {0.0, 0.5, 0.8, 0.95, 1.0}, 32);
   EXPECT_NEAR(flux, 0.3 * M_PI * 0.25, 1e-13);
   if (Mpi::Root())
   {
      mfem::out << "[deck B7] tabulated mean: on the axis "
                << pipe.MeanAxial(0.0) << " (parabola 0.6), flux " << flux
                << " (u_mean pi R^2 " << 0.3 * M_PI * 0.25 << ")\n";
   }

   // One separable term, as the parabola is.
   auto mesh = incns::MakeCaseMesh(p);
   incns::MixedSpaces spaces(*mesh, 2, 1);
   incns::BoundaryConditions bc(spaces.Velocity());
   incns::DeckBoundaryConditions db(p, *mesh);
   db.Apply(bc, nullptr, true);
   EXPECT_TRUE(bc.DirichletIsSeparable());
   EXPECT_EQ(bc.NumDirichletTerms(), 1);
}

// B8 synthetic turbulence on the pipe inflow.
TEST(DeckBoundary, B8_PipeSyntheticTurbulence)
{
   const std::string box =
      "equation: navier_stokes\nphysics:\n  nu: 0.01\n"
      "mesh:\n  dim: 3\n  elements: [3, 3, 3]\n  lengths: [1, 1, 1]\n"
      "  periodic: [false, false, false]\n";
   auto deck = [&](const std::string & axis, const std::string & extra)
   {
      return box + "boundary_conditions:\n"
             "  - {select: [zmin], type: velocity, profile: pipe, u_mean: 0.3, "
             "radius: 0.5, center: [0.5, 0.5, 0.0], axis: " + axis + extra +
             "}\n"
             "  - {select: [xmin, xmax, ymin, ymax], type: no_slip}\n"
             "  - {select: [zmax], type: outflow}\n";
   };
   const std::string turb = ", turbulence_intensity: 0.1, "
                            "turbulence_length: 0.2, turbulence_modes: 16, "
                            "turbulence_seed: 3";
   const std::string tilted = "[0.3, -0.2, 1.0]", straight = "[0.0, 0.0, 1.0]";
   const double exact = 0.3 * M_PI * 0.25;
   // The radius in eight pieces of 11 Gauss points and 96 angles: the modes'
   // wave numbers reach about 10 / R here.
   std::vector<double> eighths;
   for (int i = 0; i <= 8; ++i) { eighths.push_back(i / 8.0); }

   // No net flux at any time: alone, ...
   {
      const incns::Parameters p =
         incns::Parameters::LoadYAMLString(deck(tilted, turb));
      const incns::BcSpec& s = p.boundary_conditions[0];
      EXPECT_EQ(s.turbulence_intensity, 0.1);
      EXPECT_EQ(s.turbulence_modes, 16);
      const incns::PipeInflow pipe(s);
      EXPECT_EQ(pipe.NumTerms(), 1 + 2 * 16);
      EXPECT_EQ(pipe.TurbulenceRms(0.0), 0.1 * 0.3);
      EXPECT_NEAR(pipe.TurbulenceRms(0.5), 0.1 * 0.3 * (1.0 - 1.0 / 256.0),
                  1e-16);
      EXPECT_EQ(pipe.TurbulenceRms(1.0), 0.0);
      for (double t : {0.0, 0.11, 0.73, 5.2, 41.0})
      {
         EXPECT_NEAR(PipeFlux(s, pipe, t, eighths, 96), exact, 1e-13)
               << "t = " << t;
      }
      // Zero at the wall and outside it.
      const double an = std::sqrt(0.09 + 0.04 + 1.0);
      const double a[3] = {0.3 / an, -0.2 / an, 1.0 / an};
      const double q[3] = {a[2], 0.0, -a[0]};
      const double qn = std::sqrt(q[0] * q[0] + q[2] * q[2]);
      Vector x(3), u(3);
      for (double f : {1.0, 1.2})
      {
         for (int d = 0; d < 3; ++d)
         {
            x(d) = (d < 2 ? 0.5 : 0.0) + f * 0.5 * q[d] / qn;
         }
         pipe.Velocity(x, 0.37, u);
         EXPECT_LE(u.Normlinf(), 1e-15);
      }
   }
   // ... and with the perturbation and a tabulated mean and intensity.
   {
      const incns::Parameters p = incns::Parameters::LoadYAMLString(
                                     deck(tilted,
                                          ", perturbation: 0.1, "
                                          "perturbation_frequency: 2.0, "
                                          "mean_profile: [[0.0, 2.0], [0.5, 1.9], "
                                          "[0.75, 1.4], [1.0, 0.0]], "
                                          "turbulence_intensity: [[0.0, 0.04], "
                                          "[0.5, 0.06], [0.75, 0.12], [1.0, 0.0]], "
                                          "turbulence_modes: 8"));
      const incns::BcSpec& s = p.boundary_conditions[0];
      ASSERT_EQ(s.turbulence_profile.size(), 4u);
      const incns::PipeInflow pipe(s);
      EXPECT_EQ(pipe.NumTerms(), 1 + incns::kPipePerturbationModes + 2 * 8);
      EXPECT_NEAR(pipe.TurbulenceRms(0.625), 0.09 * 0.3, 1e-16);
      for (double t : {0.0, 0.73, 5.2})
      {
         EXPECT_NEAR(PipeFlux(s, pipe, t, eighths, 96), exact, 1e-13)
               << "t = " << t;
      }
   }

   // Statistics over time, the axis along z (the cross-section is then the
   // x-y plane): every component's RMS near the target, their trace nearer
   // (the directions of the 16 modes share the energy unevenly between the
   // components; a multiple of the profile is taken off the axial one for
   // the flux). Samples 0.37 L / u_mean apart.
   const incns::Parameters ps =
      incns::Parameters::LoadYAMLString(deck(straight, turb));
   const incns::BcSpec& s1 = ps.boundary_conditions[0];
   const incns::PipeInflow pipe(s1);
   incns::BcSpec s2 = s1;
   s2.turbulence_seed = 4;
   const incns::PipeInflow other(s2);
   const double pts[3][2] = {{0.0, 0.0}, {0.2, 0.1}, {-0.1, 0.3}};
   const int ns = 4000;
   const double dt = 0.37 * 0.2 / 0.3;
   Vector x(3), u(3), w(3);
   x(2) = 0.0;
   double seed_diff = 0.0;
   for (const auto& pt : pts)
   {
      x(0) = 0.5 + pt[0];
      x(1) = 0.5 + pt[1];
      const double rho = std::sqrt(pt[0] * pt[0] + pt[1] * pt[1]) / 0.5;
      const double target = pipe.TurbulenceRms(rho);
      const double mean = pipe.MeanAxial(rho);
      double sq[3] = {0.0, 0.0, 0.0};
      for (int i = 0; i < ns; ++i)
      {
         pipe.Velocity(x, i * dt, u);
         u(2) -= mean;
         for (int d = 0; d < 3; ++d) { sq[d] += u(d) * u(d) / ns; }
         if (i < 50)
         {
            other.Velocity(x, i * dt, w);
            w(2) -= mean;
            w -= u;
            seed_diff = std::max(seed_diff, w.Normlinf());
            pipe.Velocity(x, i * dt, w); // deterministic
            w(2) -= mean;
            w -= u;
            EXPECT_EQ(w.Normlinf(), 0.0);
         }
      }
      const double trace = std::sqrt((sq[0] + sq[1] + sq[2]) / 3.0);
      if (Mpi::Root())
      {
         mfem::out << "[deck B8] rho " << rho << ": RMS over the target "
                   << std::sqrt(sq[0]) / target << " " << std::sqrt(sq[1]) / target
                   << " " << std::sqrt(sq[2]) / target << ", trace "
                   << trace / target << "\n";
      }
      for (int d = 0; d < 3; ++d)
      {
         EXPECT_GT(std::sqrt(sq[d]), 0.6 * target);
         EXPECT_LT(std::sqrt(sq[d]), 1.4 * target);
      }
      EXPECT_GT(trace, 0.9 * target);
      EXPECT_LT(trace, 1.1 * target);
   }
   EXPECT_GT(seed_diff, 0.1 * 0.3 * 0.1);

   // A sum of separable terms: the mean and two terms per mode.
   ExpectSumOfSeparableTerms(deck(tilted, turb + ", time_profile: ramp, "
                                  "time_scale: 2.0"), 1 + 2 * 16, "B8");
}
