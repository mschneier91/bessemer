/**
 * @file deck_boundary.hpp
 * @brief The deck's boundary_conditions groups applied to a
 *        BoundaryConditions set: selections resolved to attributes, deck-given
 *        velocities (constant, parabolic or pipe, optionally time-modulated) built
 *        as coefficients (the pipe inflow as PipeInflow: a measured mean
 *        profile, perturbations, synthetic turbulence), and a coverage check (every real boundary in exactly
 *        one group).
 */
#pragma once

#include "bc/boundary_conditions.hpp"
#include "config/parameters.hpp"
#include "mfem.hpp"

#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace incns
{

/// Number of travelling modes in the pipe profile's perturbation.
constexpr int kPipePerturbationModes = 6;

/**
 * @brief The deck's pipe inflow (profile: pipe) without its time modulation,
 *        as a sum of terms separable in time: u(x, t) = sum_m s_m(t) g_m(x).
 *
 * With a the unit axis, r the distance from the axis and rho = r / R:
 *
 * - **The mean** (term 0, s_0 = 1): U(rho) a, with U = 2 u_mean (1 - rho^2)
 *   or the spec's table (mean_profile: linear between its rows, scaled to the
 *   flux u_mean pi R^2).
 * - **The perturbation** (perturbation = eps > 0; K = 6 terms): eps u_mean /
 *   sqrt(K) S_m(rho) cos(m_k theta + phi_k) a times sin(2 pi f_k t + psi_k),
 *   m_k = 1 + (k - 1) mod 3, f_k = k f / K, S_m(rho) = rho^m (1 - rho^2)
 *   scaled to peak 1, theta measured in a fixed basis of the cross-section,
 *   the phases from the seed. Each mode has m >= 1, so it carries no net flux.
 * - **Synthetic turbulence** (turbulence_intensity; N modes, 2 N terms):
 *   random Fourier modes (Kraichnan 1970) carried along the axis at u_mean,
 *   u' = A(rho) sqrt(6 / N) sum_n sigma_n cos(k_n . x_perp - omega_n t +
 *   phi_n), with A = u_mean I(rho) the RMS of each component (I the spec's
 *   intensity times 1 - rho^8, or its table), the components of k_n normal
 *   with standard deviation 1 / L, sigma_n a random unit vector orthogonal to
 *   k_n (all three velocity components), omega_n = u_mean k_n . a. Each mode
 *   is two terms, cos(omega_n t) and sin(omega_n t), and each term's axial
 *   flux is removed with a multiple of A(rho), so the turbulence carries no
 *   net flux at any time.
 *
 * Every term vanishes at the wall and outside the pipe (rho >= 1). The modes
 * come from 64-bit linear congruential generators seeded by the spec: the
 * same on every rank.
 */
class PipeInflow
{
public:
   /// @param spec A BcSpec with profile Pipe (copied).
   explicit PipeInflow(const BcSpec& spec);

   /// @return The number of terms: 1, + kPipePerturbationModes with a
   ///         perturbation, + 2 turbulence_modes with synthetic turbulence.
   int NumTerms() const { return 1 + NumPerturbationTerms() + 2 * NumModes(); }

   /**
    * @brief Term m's shape g_m at a point.
    * @param m Term, 0 <= m < NumTerms().
    * @param x The point (3D).
    * @param u g_m(x) (resized to 3).
    */
   void Shape(int m, const mfem::Vector& x, mfem::Vector& u) const;

   /**
    * @brief Term m's factor s_m in time (1 for the mean).
    * @param m Term, 0 <= m < NumTerms().
    * @param t Time.
    */
   double Factor(int m, double t) const;

   /**
    * @brief The inflow velocity sum_m s_m(t) g_m(x).
    * @param x The point (3D).
    * @param t Time.
    * @param u The velocity (resized to 3).
    */
   void Velocity(const mfem::Vector& x, double t, mfem::Vector& u) const;

   /// @return The mean axial velocity U at rho = r / R (0 for rho >= 1).
   double MeanAxial(double rho) const;

   /// @return The synthetic turbulence's RMS A of each velocity component at
   ///         rho = r / R, before its flux is removed (0 without turbulence).
   double TurbulenceRms(double rho) const;

private:
   /// One Fourier mode of the synthetic turbulence, in the frame (e1, e2, a).
   struct Mode
   {
      double k1;      ///< Wave vector along e1.
      double k2;      ///< Wave vector along e2.
      double omega;   ///< Angular frequency u_mean k . a.
      double phase;   ///< Phase phi.
      double sigma[3]; ///< Unit direction of the velocity, in (e1, e2, a).
      double flux_cos; ///< Multiple of A removed from the cos term's axial part.
      double flux_sin; ///< Multiple of A removed from the sin term's axial part.
   };

   /// @return The number of perturbation terms (0 or kPipePerturbationModes).
   int NumPerturbationTerms() const
   {
      return spec_.perturbation > 0.0 ? kPipePerturbationModes : 0;
   }
   /// @return The number of turbulence modes (0 without turbulence).
   int NumModes() const { return static_cast<int>(modes_.size()); }
   /// The cross-section coordinates of x: along e1 and e2 from the axis
   /// (@p p1, @p p2), the radius over R (@p rho) and the azimuth (@p theta).
   void Polar(const mfem::Vector& x, double& p1, double& p2, double& rho,
              double& theta) const;
   /// @return Perturbation mode k's shape (axial) at (rho, theta), rho < 1.
   double PerturbationShape(int k, double rho, double theta) const;
   /// @return Perturbation mode k's factor in time.
   double PerturbationFactor(int k, double t) const;
   /// Turbulence mode n's cos (@p sine false) or sin term at (p1, p2, rho),
   /// rho < 1: its components in (e1, e2, a) into @p v.
   void ModeShape(int n, bool sine, double p1, double p2, double rho,
                  double v[3]) const;
   /// Draw the turbulence's modes and compute their flux corrections.
   void BuildTurbulence();

   BcSpec spec_;        ///< The spec.
   double a_[3];        ///< The unit axis.
   double e1_[3];       ///< First unit vector of the cross-section.
   double e2_[3];       ///< Second unit vector of the cross-section (a x e1).
   double phi_[kPipePerturbationModes]; ///< Perturbation: azimuthal phases.
   double psi_[kPipePerturbationModes]; ///< Perturbation: temporal phases.
   double mean_scale_ = 1.0;  ///< Mean table: factor to the flux u_mean pi R^2.
   double mode_amp_ = 0.0;    ///< Turbulence: sqrt(6 / N).
   std::vector<Mode> modes_;  ///< Turbulence: the modes.
};

/**
 * @brief The deck's pipe inflow at a point, without the time modulation:
 *        PipeInflow(spec).Velocity(x, t, u). It builds the inflow at every
 *        call (with synthetic turbulence that includes its flux integrals):
 *        for many points keep a PipeInflow.
 *
 * @param spec A BcSpec with profile Pipe.
 * @param x    The point (3D).
 * @param t    Time.
 * @param u    The velocity (resized to 3).
 */
void PipeVelocity(const BcSpec& spec, const mfem::Vector& x, double t,
                  mfem::Vector& u);

/**
 * @brief Builds and owns the boundary data of a deck's boundary_conditions.
 *
 * Shared by Case (decks run by apps/run_case: full coverage required) and the
 * Python bindings (which may add further conditions themselves).
 */
class DeckBoundaryConditions
{
public:
   /// Field of a velocity_dirichlet group, bound by its group name (null if
   /// none is bound).
   using FieldLookup =
      std::function<mfem::VectorCoefficient*(const std::string& group)>;

   /**
    * @brief Resolve every group's selection to attributes. Collective.
    * @param p    Parameters (the groups, geometry, dimension).
    * @param mesh The case mesh.
    */
   DeckBoundaryConditions(const Parameters& p, mfem::ParMesh& mesh);

   /**
    * @return Coverage problems: real boundary attributes no group selects or
    *         that two groups select (empty when every real boundary is in
    *         exactly one group).
    */
   std::vector<std::string> CoverageProblems() const;

   /**
    * @brief Add the groups to @p bc.
    * @param bc               Boundary conditions to fill.
    * @param field            Fields of velocity_dirichlet groups (may be empty:
    *                         such a group is then an error).
    * @param require_coverage Abort with CoverageProblems() unless empty.
    * @param mesh_velocity    The mesh velocity w (ALE): a no_slip group with
    *                         `motion` takes u = w from it (needed when one
    *                         has; borrowed).
    * @param robin_alpha      The Robin coefficient of the interface groups
    *                         under fsi.coupling robin_neumann (borrowed);
    *                         null: the constant Parameters::FsiFluidRobin().
    * @param robin_alpha_max  An upper bound of robin_alpha.
    */
   void Apply(BoundaryConditions& bc, const FieldLookup& field,
              bool require_coverage,
              mfem::VectorCoefficient* mesh_velocity = nullptr,
              mfem::Coefficient* robin_alpha = nullptr,
              double robin_alpha_max = 0.0);

private:
   const Parameters& params_;              ///< The deck's parameters.
   std::vector<std::vector<int>> attrs_;   ///< Attributes per group.
   std::vector<int> real_;                 ///< Every real boundary attribute.
   std::map<int, std::string> attr_name_;  ///< Boundary name per attribute.
   /// Deck-given velocity coefficients (outlive the BoundaryConditions use).
   std::vector<std::unique_ptr<mfem::VectorCoefficient>> coeffs_;
};

} // namespace incns
