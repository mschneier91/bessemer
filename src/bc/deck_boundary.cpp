#include "bc/deck_boundary.hpp"

#include "bc/boundary_names.hpp"

#include <algorithm>
#include <cmath>
#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <vector>

namespace incns
{

using namespace mfem;

namespace
{
// s(t) of a deck-given boundary velocity.
double TimeFactor(const BcSpec& s, double t)
{
   switch (s.time_profile)
   {
      case BcTimeProfile::Constant: return 1.0;
      case BcTimeProfile::Ramp:
      {
         if (t >= s.time_scale) { return 1.0; }
         const double r = std::sin(0.5 * M_PI * t / s.time_scale);
         return r * r;
      }
      case BcTimeProfile::Sine: return std::sin(M_PI * t / s.time_scale);
   }
   return 1.0;
}

// 8-point Gauss-Legendre rule on [-1, 1] (exact to degree 15), for the
// integrals over the pipe's radius below: analytic profiles, not finite
// element forms.
const double kGauss8X[8] =
{
   -0.96028985649753629, -0.79666647741362684, -0.52553240991632899,
   -0.18343464249564981, 0.18343464249564981, 0.52553240991632899,
   0.79666647741362684, 0.96028985649753629
};
const double kGauss8W[8] =
{
   0.10122853629037618, 0.22238103445337445, 0.31370664587788738,
   0.36268378337836199, 0.36268378337836199, 0.31370664587788738,
   0.22238103445337445, 0.10122853629037618
};

// A table of (rho, value) rows at rho in [0, 1]: linear between the rows.
double TableValue(const std::vector<std::array<double, 2>>& t, double rho)
{
   if (rho <= t.front()[0]) { return t.front()[1]; }
   for (std::size_t i = 1; i < t.size(); ++i)
   {
      if (rho <= t[i][0])
      {
         const double f = (rho - t[i - 1][0]) / (t[i][0] - t[i - 1][0]);
         return t[i - 1][1] + f * (t[i][1] - t[i - 1][1]);
      }
   }
   return t.back()[1];
}

// A 64-bit linear congruential generator (Knuth's MMIX constants): the same
// sequence on every rank and platform.
struct Lcg
{
   std::uint64_t state;
   // Uniform in [0, 1).
   double Next()
   {
      state = state * 6364136223846793005ull + 1442695040888963407ull;
      return static_cast<double>(state >> 11) * (1.0 / 9007199254740992.0);
   }
   // Standard normal (Box-Muller).
   double Normal()
   {
      const double u1 = 1.0 - Next(); // (0, 1]
      const double u2 = Next();
      return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * M_PI * u2);
   }
};

// u = sc g(x) of a deck-given boundary velocity, sc multiplied first (as the
// data always was): sc = 1 gives the shape g bit for bit.
void Profile(const BcSpec& spec, int dim, const Vector& x, double sc, Vector& u)
{
   u = 0.0;
   if (spec.profile == BcProfile::Constant)
   {
      for (int d = 0; d < dim; ++d) { u(d) = sc * spec.value[d]; }
   }
   else if (spec.profile == BcProfile::Pipe)
   {
      MFEM_ABORT("deck boundary: the pipe profile is built as a PipeInflow");
   }
   else
   {
      const double h = spec.height, y = x(1);
      u(0) = sc * 4.0 * spec.u_max * y * (h - y) / (h * h);
      if (dim == 3)
      {
         // The DFG 3D inflow: a product of parabolas in y and z.
         const double w = (spec.width > 0.0) ? spec.width : h;
         u(0) *= 4.0 * x(2) * (w - x(2)) / (w * w);
      }
   }
}
} // namespace

PipeInflow::PipeInflow(const BcSpec& spec)
   : spec_(spec)
{
   MFEM_VERIFY(spec.profile == BcProfile::Pipe, "PipeInflow: not a pipe");
   const BcSpec& s = spec_;
   const double n = std::sqrt(s.axis[0] * s.axis[0] + s.axis[1] * s.axis[1] +
                              s.axis[2] * s.axis[2]);
   for (int d = 0; d < 3; ++d) { a_[d] = s.axis[d] / n; }
   // e1: the coordinate direction least aligned with a, made orthogonal.
   int c = 0;
   for (int d = 1; d < 3; ++d)
   {
      if (std::abs(a_[d]) < std::abs(a_[c])) { c = d; }
   }
   double e[3] = {0.0, 0.0, 0.0};
   e[c] = 1.0;
   double dot = a_[c];
   double m = 0.0;
   for (int d = 0; d < 3; ++d)
   {
      e1_[d] = e[d] - dot * a_[d];
      m += e1_[d] * e1_[d];
   }
   m = std::sqrt(m);
   for (int d = 0; d < 3; ++d) { e1_[d] /= m; }
   e2_[0] = a_[1] * e1_[2] - a_[2] * e1_[1];
   e2_[1] = a_[2] * e1_[0] - a_[0] * e1_[2];
   e2_[2] = a_[0] * e1_[1] - a_[1] * e1_[0];
   // The perturbation's phases.
   Lcg rng{0x9E3779B97F4A7C15ull ^
           static_cast<std::uint64_t>(s.perturbation_seed)};
   for (int k = 0; k < kPipePerturbationModes; ++k)
   {
      phi_[k] = 2.0 * M_PI * rng.Next();
      psi_[k] = 2.0 * M_PI * rng.Next();
   }
   // A tabulated mean: scaled to the flux u_mean pi R^2, the table's own
   // int_0^1 v(rho) 2 rho d rho taken exactly, piece by piece.
   if (!s.mean_profile.empty())
   {
      double flux = 0.0;
      for (std::size_t i = 1; i < s.mean_profile.size(); ++i)
      {
         const double r0 = s.mean_profile[i - 1][0], r1 = s.mean_profile[i][0];
         const double v0 = s.mean_profile[i - 1][1], v1 = s.mean_profile[i][1];
         const double slope = (v1 - v0) / (r1 - r0);
         flux += v0 * (r1 * r1 - r0 * r0) +
                 slope * (2.0 * (r1 * r1 * r1 - r0 * r0 * r0) / 3.0 -
                          r0 * (r1 * r1 - r0 * r0));
      }
      MFEM_VERIFY(flux > 0.0, "PipeInflow: mean_profile has no flux");
      mean_scale_ = s.u_mean / flux;
   }
   if (s.turbulence_intensity > 0.0 || !s.turbulence_profile.empty())
   {
      BuildTurbulence();
   }
}

void PipeInflow::BuildTurbulence()
{
   const BcSpec& s = spec_;
   const int N = s.turbulence_modes;
   const double L = (s.turbulence_length > 0.0) ? s.turbulence_length
                    : 0.25 * s.radius;
   mode_amp_ = std::sqrt(6.0 / N);
   modes_.resize(N);
   Lcg rng{0xD1B54A32D192ED03ull ^
           static_cast<std::uint64_t>(s.turbulence_seed)};
   for (Mode& md : modes_)
   {
      // The wave vector, normal with standard deviation 1 / L per component.
      const double k[3] = {rng.Normal() / L, rng.Normal() / L, rng.Normal() / L};
      const double kn = std::sqrt(k[0] * k[0] + k[1] * k[1] + k[2] * k[2]);
      // The velocity's direction: a random unit vector orthogonal to k (the
      // plane wave is then divergence-free).
      double sn = 0.0;
      bool found = false;
      while (!found)
      {
         const double z[3] = {rng.Normal(), rng.Normal(), rng.Normal()};
         const double zn = std::sqrt(z[0] * z[0] + z[1] * z[1] + z[2] * z[2]);
         md.sigma[0] = k[1] * z[2] - k[2] * z[1];
         md.sigma[1] = k[2] * z[0] - k[0] * z[2];
         md.sigma[2] = k[0] * z[1] - k[1] * z[0];
         sn = std::sqrt(md.sigma[0] * md.sigma[0] + md.sigma[1] * md.sigma[1] +
                        md.sigma[2] * md.sigma[2]);
         // Not (nearly) parallel to k.
         found = sn > 1e-6 * kn * zn;
      }
      for (double& v : md.sigma) { v /= sn; }
      md.k1 = k[0];
      md.k2 = k[1];
      md.omega = s.u_mean * k[2];
      md.phase = 2.0 * M_PI * rng.Next();
      md.flux_cos = 0.0;
      md.flux_sin = 0.0;
   }
   // The pieces of [0, 1] on which the RMS profile A is smooth.
   std::vector<double> breaks = {0.0, 1.0};
   if (!s.turbulence_profile.empty())
   {
      breaks.clear();
      for (const auto& row : s.turbulence_profile) { breaks.push_back(row[0]); }
   }
   // int A rho d rho d theta over the unit disc (R^2 cancels below).
   auto radial = [&](double kappa, const std::function<void(double, double)>& f)
   {
      // f(rho, weight) over composite 8-point Gauss rules: sub-intervals of
      // less than one radian of kappa rho, and no longer than 1 / 8.
      for (std::size_t i = 1; i < breaks.size(); ++i)
      {
         const double r0 = breaks[i - 1], r1 = breaks[i];
         const int nsub = static_cast<int>(std::ceil((r1 - r0) * (kappa + 8.0)));
         const double h = (r1 - r0) / nsub;
         for (int j = 0; j < nsub; ++j)
         {
            for (int q = 0; q < 8; ++q)
            {
               const double rho = r0 + h * (j + 0.5 * (1.0 + kGauss8X[q]));
               f(rho, 0.5 * h * kGauss8W[q]);
            }
         }
      }
   };
   double area = 0.0;
   radial(0.0, [&](double rho, double w)
   {
      area += 2.0 * M_PI * w * rho * TurbulenceRms(rho);
   });
   MFEM_VERIFY(area > 0.0, "PipeInflow: the turbulence's RMS profile is zero");
   // Each term's axial flux over that integral: what is removed, as a
   // multiple of A. The azimuthal sums are trapezoid rules (exact up to
   // Bessel orders beyond their size).
   for (Mode& md : modes_)
   {
      const double kappa = std::sqrt(md.k1 * md.k1 + md.k2 * md.k2) * s.radius;
      const int nth = 2 * static_cast<int>(std::ceil(kappa)) + 48;
      double fc = 0.0, fs = 0.0;
      radial(kappa, [&](double rho, double w)
      {
         double sc = 0.0, ss = 0.0;
         for (int j = 0; j < nth; ++j)
         {
            const double th = 2.0 * M_PI * j / nth;
            const double arg = s.radius * rho * (md.k1 * std::cos(th) +
                                                 md.k2 * std::sin(th)) + md.phase;
            sc += std::cos(arg);
            ss += std::sin(arg);
         }
         const double wa = w * rho * TurbulenceRms(rho) * (2.0 * M_PI / nth);
         fc += wa * sc;
         fs += wa * ss;
      });
      md.flux_cos = mode_amp_ * md.sigma[2] * fc / area;
      md.flux_sin = mode_amp_ * md.sigma[2] * fs / area;
   }
}

void PipeInflow::Polar(const Vector& x, double& p1, double& p2, double& rho,
                       double& theta) const
{
   double r[3], ra = 0.0;
   for (int d = 0; d < 3; ++d)
   {
      r[d] = x(d) - spec_.center[d];
      ra += r[d] * a_[d];
   }
   p1 = 0.0;
   p2 = 0.0;
   for (int d = 0; d < 3; ++d)
   {
      const double q = r[d] - ra * a_[d];
      p1 += q * e1_[d];
      p2 += q * e2_[d];
   }
   rho = std::sqrt(p1 * p1 + p2 * p2) / spec_.radius;
   theta = std::atan2(p2, p1);
}

double PipeInflow::MeanAxial(double rho) const
{
   if (rho >= 1.0) { return 0.0; }
   if (spec_.mean_profile.empty())
   {
      return 2.0 * spec_.u_mean * (1.0 - rho * rho);
   }
   return mean_scale_ * TableValue(spec_.mean_profile, rho);
}

double PipeInflow::TurbulenceRms(double rho) const
{
   if (rho >= 1.0) { return 0.0; }
   if (!spec_.turbulence_profile.empty())
   {
      return spec_.u_mean * TableValue(spec_.turbulence_profile, rho);
   }
   const double r2 = rho * rho, r4 = r2 * r2;
   return spec_.u_mean * spec_.turbulence_intensity * (1.0 - r4 * r4);
}

// Mode k of the perturbation at (rho, theta), rho < 1: its shape in space,
// with the amplitude. Its factor in time is PerturbationFactor.
double PipeInflow::PerturbationShape(int k, double rho, double theta) const
{
   const BcSpec& s = spec_;
   const int K = kPipePerturbationModes;
   const double w = 1.0 - rho * rho;
   const double amp = s.perturbation * s.u_mean / std::sqrt(double(K));
   const int mk = 1 + k % 3;
   // rho^m (1 - rho^2) peaks at rho^2 = m / (m + 2).
   const double r2 = double(mk) / (mk + 2.0);
   const double peak = std::pow(r2, 0.5 * mk) * (1.0 - r2);
   const double shape = std::pow(rho, mk) * w / peak;
   return amp * shape * std::cos(mk * theta + phi_[k]);
}

double PipeInflow::PerturbationFactor(int k, double t) const
{
   const double fk = (k + 1.0) * spec_.perturbation_frequency /
                     kPipePerturbationModes;
   return std::sin(2.0 * M_PI * fk * t + psi_[k]);
}

void PipeInflow::ModeShape(int n, bool sine, double p1, double p2, double rho,
                           double v[3]) const
{
   const Mode& md = modes_[n];
   const double A = TurbulenceRms(rho);
   const double arg = md.k1 * p1 + md.k2 * p2 + md.phase;
   const double wave = mode_amp_ * (sine ? std::sin(arg) : std::cos(arg));
   v[0] = A * wave * md.sigma[0];
   v[1] = A * wave * md.sigma[1];
   v[2] = A * (wave * md.sigma[2] - (sine ? md.flux_sin : md.flux_cos));
}

void PipeInflow::Shape(int m, const Vector& x, Vector& u) const
{
   MFEM_ASSERT(m >= 0 && m < NumTerms(), "PipeInflow: term out of range");
   u.SetSize(3);
   u = 0.0;
   double p1, p2, rho, theta;
   Polar(x, p1, p2, rho, theta);
   if (rho >= 1.0) { return; }
   const int np = NumPerturbationTerms();
   if (m <= np)
   {
      const double ua = (m == 0) ? MeanAxial(rho)
                        : PerturbationShape(m - 1, rho, theta);
      for (int d = 0; d < 3; ++d) { u(d) = ua * a_[d]; }
      return;
   }
   const int j = m - 1 - np;
   double v[3];
   ModeShape(j / 2, j % 2 == 1, p1, p2, rho, v);
   for (int d = 0; d < 3; ++d)
   {
      u(d) = v[0] * e1_[d] + v[1] * e2_[d] + v[2] * a_[d];
   }
}

double PipeInflow::Factor(int m, double t) const
{
   MFEM_ASSERT(m >= 0 && m < NumTerms(), "PipeInflow: term out of range");
   if (m == 0) { return 1.0; }
   const int np = NumPerturbationTerms();
   if (m <= np) { return PerturbationFactor(m - 1, t); }
   const int j = m - 1 - np;
   const double wt = modes_[j / 2].omega * t;
   return (j % 2 == 1) ? std::sin(wt) : std::cos(wt);
}

void PipeInflow::Velocity(const Vector& x, double t, Vector& u) const
{
   u.SetSize(3);
   u = 0.0;
   double p1, p2, rho, theta;
   Polar(x, p1, p2, rho, theta);
   if (rho >= 1.0) { return; }
   // The mean and the perturbation: axial.
   double ua = MeanAxial(rho);
   if (spec_.perturbation > 0.0)
   {
      for (int k = 0; k < kPipePerturbationModes; ++k)
      {
         ua += PerturbationShape(k, rho, theta) * PerturbationFactor(k, t);
      }
   }
   for (int d = 0; d < 3; ++d) { u(d) = ua * a_[d]; }
   // The turbulence, term by term as Shape() and Factor() give it.
   for (int n = 0; n < NumModes(); ++n)
   {
      const double wt = modes_[n].omega * t;
      double vc[3], vs[3];
      ModeShape(n, false, p1, p2, rho, vc);
      ModeShape(n, true, p1, p2, rho, vs);
      const double c = std::cos(wt), sn = std::sin(wt);
      for (int d = 0; d < 3; ++d)
      {
         u(d) += c * (vc[0] * e1_[d] + vc[1] * e2_[d] + vc[2] * a_[d]);
         u(d) += sn * (vs[0] * e1_[d] + vs[1] * e2_[d] + vs[2] * a_[d]);
      }
   }
}

void PipeVelocity(const BcSpec& spec, const Vector& x, double t, Vector& u)
{
   PipeInflow(spec).Velocity(x, t, u);
}

DeckBoundaryConditions::DeckBoundaryConditions(const Parameters& p,
      ParMesh& mesh)
   : params_(p)
{
   real_ = AllBoundaryAttributes(p, mesh);
   for (const std::string& n : BoundaryNames(p))
   {
      attr_name_[NamedBoundaryAttribute(p, mesh, n)] = n;
   }
   for (const BcSpec& s : p.boundary_conditions)
   {
      std::vector<int> a;
      if (s.select_all) { a = real_; }
      else
      {
         a = s.attributes;
         for (const std::string& name : s.faces)
         {
            a.push_back(NamedBoundaryAttribute(p, mesh, name));
         }
      }
      attrs_.push_back(a);
   }
}

std::vector<std::string> DeckBoundaryConditions::CoverageProblems() const
{
   std::map<int, int> count;
   for (const auto& a : attrs_)
   {
      for (int x : a) { ++count[x]; }
   }
   std::vector<std::string> out;
   const std::vector<std::string> names = BoundaryNames(params_);
   auto label = [&](int attr)
   {
      const auto it = attr_name_.find(attr);
      return (it != attr_name_.end() ? "boundary '" + it->second + "' (attribute "
              : std::string("(attribute ")) + std::to_string(attr) + ")";
   };
   for (int attr : real_)
   {
      if (!count.count(attr))
      {
         out.push_back(label(attr) + " has no boundary condition");
      }
      else if (count[attr] > 1)
      {
         out.push_back(label(attr) + " is selected by " +
                       std::to_string(count[attr]) + " groups");
      }
   }
   if (!out.empty())
   {
      std::string n;
      for (const std::string& s : names) { n += (n.empty() ? "" : ", ") + s; }
      out.push_back("(boundary names here: " + n + ")");
   }
   return out;
}

void DeckBoundaryConditions::Apply(BoundaryConditions& bc,
                                   const FieldLookup& field,
                                   bool require_coverage,
                                   VectorCoefficient* mesh_velocity,
                                   Coefficient* robin_alpha,
                                   double robin_alpha_max)
{
   if (require_coverage)
   {
      const std::vector<std::string> problems = CoverageProblems();
      if (!problems.empty())
      {
         std::string msg;
         for (const std::string& s : problems) { msg += "\n  " + s; }
         MFEM_ABORT("boundary_conditions: every real boundary needs exactly one "
                    "group:" << msg);
      }
   }
   const int dim = params_.mesh.dim;
   for (std::size_t g = 0; g < params_.boundary_conditions.size(); ++g)
   {
      const BcSpec& s = params_.boundary_conditions[g];
      switch (s.type)
      {
         case BcType::Outflow:
            for (int a : attrs_[g]) { bc.AddOutflow(a); }
            break;
         case BcType::NoSlip:
            if (!s.motion.empty())
            {
               // A moving wall: u = w (the fluid sticks to the moving mesh).
               MFEM_VERIFY(mesh_velocity, "boundary_conditions: the no_slip "
                           "group " << g << " moves, but no mesh velocity is "
                           "given (the case's mesh does not move?)");
               for (int a : attrs_[g]) { bc.AddVelocityDirichlet(a, *mesh_velocity); }
               break;
            }
            for (int a : attrs_[g]) { bc.AddNoSlip(a); }
            break;
         case BcType::Interface:
            // The wetted surface moves with the solid: u = w, imposed
            // (Dirichlet-Neumann) or weakly through the Robin condition
            // (Robin-Neumann; the time integrator's boundary load carries the
            // traction).
            MFEM_VERIFY(mesh_velocity, "boundary_conditions: the interface "
                        "group " << g << " needs the mesh velocity (an fsi "
                        "case)");
            if (params_.fsi.enabled &&
                (params_.fsi.coupling == FsiCoupling::RobinNeumann ||
                 params_.fsi.coupling == FsiCoupling::RobinRobin))
            {
               for (int a : attrs_[g])
               {
                  if (robin_alpha)
                  {
                     bc.AddRobin(a, *robin_alpha, robin_alpha_max, *mesh_velocity);
                  }
                  else
                  {
                     bc.AddRobin(a, params_.FsiFluidRobin(), *mesh_velocity);
                  }
               }
               break;
            }
            if (params_.fsi.enabled &&
                params_.fsi.coupling == FsiCoupling::NeumannDirichlet)
            {
               // A traction boundary: the boundary traction carries the
               // solid's reaction.
               for (int a : attrs_[g]) { bc.AddRobin(a, 0.0, *mesh_velocity); }
               break;
            }
            for (int a : attrs_[g]) { bc.AddVelocityDirichlet(a, *mesh_velocity); }
            break;
         case BcType::VelocityDirichlet:
         {
            VectorCoefficient* f = field ? field(s.group) : nullptr;
            MFEM_VERIFY(f, "boundary_conditions: no field is bound to the "
                        "velocity_dirichlet group '" << s.group << "' (bind one "
                        "from Python or C++, or use type velocity with a value "
                        "or profile in the deck)");
            for (int a : attrs_[g]) { bc.AddVelocityDirichlet(a, *f); }
            break;
         }
         case BcType::Velocity:
         {
            const BcSpec spec = s; // the coefficient keeps its own copy
            if (spec.profile == BcProfile::Pipe)
            {
               // A sum of separable terms (PipeInflow): s(t) times the mean,
               // and s(t) s_m(t) times each further shape (the perturbation's
               // modes, the synthetic turbulence's). The OIFS substeps and
               // the Stokes step project the shapes once and scale them (as
               // a plain function the data was projected on the host 29
               // times a step: half of a Q4 step). The plain pipe is one
               // term.
               auto pipe = std::make_shared<const PipeInflow>(spec);
               auto c = std::make_unique<SeparableVectorCoefficient>(
                           dim,
                           [spec, pipe](const Vector & x, double t, Vector & u)
               {
                  pipe->Velocity(x, t, u);
                  u *= TimeFactor(spec, t);
               },
               [pipe](const Vector & x, Vector & u) { pipe->Shape(0, x, u); },
               [spec](double t) { return TimeFactor(spec, t); });
               for (int m = 1; m < pipe->NumTerms(); ++m)
               {
                  c->AddTerm([pipe, m](const Vector & x, Vector & u)
                  {
                     pipe->Shape(m, x, u);
                  },
                  [spec, pipe, m](double t)
                  {
                     return TimeFactor(spec, t) * pipe->Factor(m, t);
                  });
               }
               coeffs_.push_back(std::move(c));
               for (int a : attrs_[g])
               {
                  bc.AddVelocityDirichlet(a, *coeffs_.back());
               }
               break;
            }
            // s(t) g(x): the OIFS substeps project g once and scale it.
            coeffs_.push_back(std::make_unique<SeparableVectorCoefficient>(
                                 dim,
                                 [spec, dim](const Vector & x, double t, Vector & u)
            {
               Profile(spec, dim, x, TimeFactor(spec, t), u);
            },
            [spec, dim](const Vector & x, Vector & u)
            {
               Profile(spec, dim, x, 1.0, u);
            },
            [spec](double t) { return TimeFactor(spec, t); }));
            for (int a : attrs_[g]) { bc.AddVelocityDirichlet(a, *coeffs_.back()); }
            break;
         }
         case BcType::Fixed:
         case BcType::Displacement:
         case BcType::Traction:
         case BcType::Free:
            MFEM_ABORT("boundary_conditions: group " << g << " has a solid "
                       "boundary type (fixed, displacement, traction, free) "
                       "in a flow case");
            break;
      }
   }
}

} // namespace incns
