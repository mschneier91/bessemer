/**
 * @file parameters.hpp
 * @brief Case parameters (physics, discretization, mesh, time, solver, output)
 *        and the YAML deck loader.
 */
#pragma once

#include "ale/mesh_motion_parameters.hpp"
#include "amr/amr_parameters.hpp"
#include "config/deck_key.hpp"
#include "config/nondimensionalization.hpp"
#include "mesh/cylinder_channel.hpp"
#include "mesh/periodic_box.hpp"
#include "mesh/square_cylinder.hpp"
#include "operators/convection.hpp" // ConvectiveForm
#include "operators/grad_div_scale.hpp"
#include "post/body_force.hpp"
#include "post/flow_statistics_parameters.hpp"
#include "precond/cahouet_chabard.hpp"
#include "precond/rotational_schur.hpp"
#include "fsi/fsi_parameters.hpp"
#include "solid/elasticity_parameters.hpp"
#include "solver/outer_solver.hpp"
#include "solver/solution_projection.hpp"
#include "solver/velocity_preconditioner.hpp"
#include "time/adaptive_controller.hpp"

#include <array>
#include <cmath>
#include <map>
#include <string>
#include <vector>

namespace incns
{

/// The equation set a case solves -- a runtime option. The unified flow Case
/// dispatches on Stokes / NavierStokes (never a class per flow physics); a
/// solid is a different unknown and has its own case (solid/elasticity_case).
enum class Equation
{
   Stokes,          ///< Unsteady Stokes (Sprint 1).
   NavierStokes,    ///< Incompressible Navier-Stokes (Sprint 2.2; IMEX BDF/AB).
   LinearElasticity, ///< Small-strain linear elasticity (ElasticityCase).
   /// Deform the mesh by prescribed boundary displacements (MeshMotionCase).
   MeshMotion,
   /// Large-deformation elasticity, St. Venant-Kirchhoff (ElasticityCase).
   Hyperelasticity
};

/// @return Whether @p e is a solid's (ElasticityCase).
inline bool IsSolid(Equation e)
{
   return e == Equation::LinearElasticity || e == Equation::Hyperelasticity;
}

/// How the time step is chosen (deck `time.step_control`).
/// What a time step does when its implicit solve does not converge.
enum class SolverFailure
{
   Abort,  ///< Stop the run; kdim and max_iter are used as given.
   CutStep, ///< Reject the step, shrink dt, solve again; the FGMRES restart
   ///< length is capped to the free GPU memory (the default).
   /// Not a deck value: a coupled driver (FsiCase) takes the failed step back
   /// itself; the flow reverts to the step's start and reports it
   /// (Case::TrialStep()).
   Report
};

enum class StepControl
{
   Fixed, ///< dt = time.dt throughout.
   /// Error control: BDF2 (EXT ext_order) advances, an embedded BDF3/EXT3
   /// candidate supplies the estimate (AdaptiveController, time.atol/rtol).
   Error,
   /// Nek-style CFL control: dt = cfl_target / c before every step, c the
   /// convective CFL rate (time/cfl.hpp); one solve per step. Navier-Stokes
   /// only -- Stokes has no convective CFL and steps at time.dt.
   Cfl
};

/// The kind of boundary condition a deck-declared group carries.
enum class BcType
{
   VelocityDirichlet, ///< Prescribed velocity (the field is bound in the driver).
   Velocity,          ///< Prescribed velocity given in the deck (value or profile).
   NoSlip,            ///< Zero velocity wall (no field needed).
   Outflow,           ///< Do-nothing / natural traction (no field).
   Fixed,             ///< Solid: zero displacement (clamped).
   /// Solid or mesh motion: a displacement, constant (`value`) or an
   /// expression of x, y, z, t (`expression`).
   Displacement,
   Traction,          ///< Solid: a constant traction sigma n (`value`).
   Free,              ///< Solid: traction-free.
   /// A flow's fluid-solid interface (section fsi): a no-slip wall that
   /// moves with the solid (u = w).
   Interface
};

/// Spatial shape of a deck-given boundary velocity (BcType::Velocity).
enum class BcProfile
{
   Constant,  ///< `value` everywhere on the group.
   Parabolic, ///< u_x = 4 u_max y (height - y) / height^2 (a channel inflow).
   /// Flow in a circular pipe (3D) along its axis: Poiseuille flow
   /// 2 u_mean (1 - (r/R)^2) or a tabulated mean profile of the same flux,
   /// optionally with travelling azimuthal perturbations and with synthetic
   /// turbulence (PipeInflow in bc/deck_boundary.hpp).
   Pipe
};

/// Time modulation s(t) of a deck-given boundary velocity.
enum class BcTimeProfile
{
   Constant, ///< s = 1.
   Ramp,     ///< s = sin^2(pi t / (2 T)) for t < T, then 1 (T = time_scale).
   Sine      ///< s = sin(pi t / T) (T = time_scale).
};

/**
 * @brief A boundary-condition group declared in the deck: a label, a boundary
 *        selection, and a type. The field for a Dirichlet group is bound in the
 *        driver by group name (fields never live in the deck).
 *
 * The selection mixes box face names (@c "xmin" ... resolved geometrically),
 * explicit boundary attribute integers, or @c select_all for every real
 * boundary -- MFEM attribute-marker style, by name or number.
 */
struct BcSpec
{
   std::string group;              ///< Label for binding a Dirichlet field.
   BcType type = BcType::VelocityDirichlet; ///< Dirichlet or outflow.
   bool select_all = false;        ///< Select every real (non-periodic) face.
   std::vector<std::string>
   faces; ///< Boundary-name selectors (box faces or geometry names).
   std::vector<int> attributes;    ///< Explicit boundary attribute selectors.
   /// BcType::Velocity: the constant value (Constant profile); the
   /// displacement or traction of the solid types Displacement and Traction.
   std::array<double, 3> value = {0.0, 0.0, 0.0};
   /// BcType::Displacement: one expression of (x, y, z, t) per component
   /// (config/expression.hpp) instead of `value`; empty when `value` is used.
   std::vector<std::string> expression;
   /// Named constants the expressions may use (deck `parameters`).
   std::map<std::string, double> expression_parameters;
   /// A flow boundary that moves (the ALE fluid, docs/ale_fluid.md): its
   /// mesh displacement d(X, t), one expression of the reference coordinates
   /// (x, y, z) and t per component, with `parameters` as for `expression`;
   /// empty: the boundary's mesh is held. A no_slip group that moves takes
   /// u = w, the mesh velocity.
   std::vector<std::string> motion;
   BcProfile profile = BcProfile::Constant;           ///< BcType::Velocity shape.
   double u_max = 1.0;   ///< Parabolic: peak velocity.
   double height = 1.0;  ///< Parabolic: channel height (y from 0 to height).
   /// Parabolic in 3D: channel width (z from 0 to width; 0 = height). The
   /// profile is then the product 16 u_max y (h - y) z (w - z) / (h w)^2.
   double width = 0.0;
   double u_mean = 1.0; ///< Pipe: bulk (mean) velocity.
   double radius = 1.0; ///< Pipe: radius R.
   std::array<double, 3> center = {0.0, 0.0, 0.0}; ///< Pipe: a point on the axis.
   /// Pipe: the axis, the direction of the flow (normalized when used).
   std::array<double, 3> axis = {0.0, 0.0, 1.0};
   /// Pipe: amplitude of the perturbation relative to u_mean (0 = none).
   double perturbation = 0.0;
   /// Pipe: the highest perturbation frequency (cycles per unit time).
   double perturbation_frequency = 1.0;
   int perturbation_seed = 1; ///< Pipe: seed of the perturbation's phases.
   /// Pipe: the mean axial velocity as a table of (r / R, value), linear
   /// between the rows, from r = 0 to the wall (value 0 there); the values
   /// are relative, the profile is scaled to the flux u_mean pi R^2. Empty:
   /// the parabola.
   std::vector<std::array<double, 2>> mean_profile;
   /// Pipe: RMS of each velocity component of the synthetic turbulence over
   /// u_mean, times the wall factor 1 - (r/R)^8 (0 = no synthetic
   /// turbulence). Not used when turbulence_profile is given.
   double turbulence_intensity = 0.0;
   /// Pipe: the same RMS as a table of (r / R, value) like mean_profile
   /// (0 at the wall), in place of turbulence_intensity.
   std::vector<std::array<double, 2>> turbulence_profile;
   /// Pipe: length scale L of the synthetic turbulence (its two-point
   /// correlation is exp(-r^2 / (2 L^2))); 0 = a quarter of the radius.
   double turbulence_length = 0.0;
   int turbulence_modes = 32; ///< Pipe: number of Fourier modes of the turbulence.
   int turbulence_seed = 1;   ///< Pipe: seed of the turbulence's modes.
   BcTimeProfile time_profile = BcTimeProfile::Constant; ///< Time modulation.
   double time_scale = 1.0; ///< T of the Ramp / Sine modulation.
};

/// Rolling checkpoint settings (see post/checkpoint).
struct CheckpointParameters
{
   bool enabled = false;     ///< Write a rolling checkpoint during Run().
   std::string path = "chk"; ///< Checkpoint directory (overwritten each write).
   int interval = 10;        ///< Write every this many accepted steps.
   /// Also write one checkpoint once t >= at_time (0 = off), e.g. after a
   /// spin-up, to branch several runs from.
   double at_time = 0.0;
};

/// ParaView output settings (see post/output).
/// The profile apps/run_case writes at the end of a run (deck `output.profile`).
enum class ProfileOutput
{
   Off,  ///< No profile file, no profile section in the summary.
   /// Plain wall time per region. On a GPU, asynchronous kernels are charged
   /// to the region that next waits for the device.
   Wall,
   /// Wait for the device at every region boundary (DeviceSync): GPU time is
   /// charged where it is spent. Slower: for profiling runs.
   Sync
};

struct OutputParameters
{
   bool enabled = false;      ///< Write ParaView output during Run().
   std::string path = ".";    ///< Prefix directory for the collection.
   std::string name = "case"; ///< Collection name.
   int interval = 1;          ///< Save every this many accepted steps.
   bool diagnostics = false;  ///< Also log KE/dissipation/||div u|| to a CSV.
   /// Print a progress line every this many time units (0 = never): time,
   /// dt and its range, CFL and where it peaks, forces, iterations, cells,
   /// wall time and an ETA.
   double progress = 0.0;
   /// Write a per-step history `<path>/<name>_history.csv` (t, dt, c_d,
   /// c_l, iterations, cells, step wall time).
   bool history = false;
   /// Where the time went: `<path>/<name>_profile.csv` and the summary's
   /// `profile` section, written by apps/run_case at the end of the run.
   ProfileOutput profile = ProfileOutput::Wall;
};

/// How vector diffusion stores its partial-assembly data (deck
/// `discretization.vector_diffusion`; LeanVectorDiffusionIntegrator).
enum class VectorDiffusionStorage
{
   Compact, ///< One symmetric matrix per point shared by the components.
   Mfem     ///< MFEM's own storage and apply (one per component).
};

/// The velocity mass matrix (deck `discretization.mass`). OIFS's substeps
/// always invert the same mass as the BDF step (time/oifs.hpp).
enum class VelocityMass
{
   Auto,       ///< Collocated under OIFS, consistent under IMEX.
   Collocated, ///< GLL quadrature: diagonal on conforming meshes.
   Consistent  ///< Exact (Gauss) quadrature.
};

/// The collocated mass at hanging nodes (deck `discretization.hanging_mass`).
enum class HangingMass
{
   Lumped, ///< Its row sums b = P^T d: diagonal (the default; amr.nc_limit 1).
   Exact   ///< P^T D P: a mass solve wherever its inverse is needed.
};

/// The case geometry (deck `mesh.geometry`); MakeCaseMesh builds it.
enum class MeshGeometry
{
   Box,            ///< The box of `mesh` (periodic and/or walled).
   SquareCylinder, ///< A square cylinder in a large domain (mesh/square_cylinder).
   /// The DFG channel with a circular cylinder (mesh/cylinder_channel); in 3D
   /// extruded in z (the DFG 3D-xZ benchmarks).
   CylinderChannel,
   File ///< A mesh file (`mesh.file`: Gmsh or MFEM; mesh/mesh_file).
};

/// Settings of the named initial conditions (deck section `initial`).
struct InitialFlowParameters
{
   /// uniform: the uniform velocity.
   std::array<double, 3> velocity = {1.0, 0.0, 0.0};
   /// uniform: amplitude, relative to |velocity|, of a Gaussian bump
   /// exp(-|x - c|^2) added to the second velocity component (breaks the
   /// symmetry so vortex shedding starts early). channel: amplitude of the
   /// divergence-free perturbation relative to the centreline velocity.
   /// 0 = none.
   double perturbation = 0.0;
   /// uniform: the bump's centre c.
   std::array<double, 3> perturbation_center = {0.0, 0.0, 0.0};
   /// channel: seed of the perturbation's random mode phases.
   int seed = 1;
};

/// A constant body force per unit mass (deck section `forcing`), e.g. the
/// mean pressure gradient that drives a periodic channel.
struct ForcingParameters
{
   /// The force f (zero = none; Case::SetForcing overrides it).
   std::array<double, 3> body_force = {0.0, 0.0, 0.0};
   /// @return True when any component is non-zero.
   bool Active() const
   {
      return body_force[0] != 0.0 || body_force[1] != 0.0 ||
             body_force[2] != 0.0;
   }
};

/// Channel statistics (deck section `channel_statistics`; post/
/// channel_statistics): time averages of plane-averaged velocity moments and
/// the wall shear stress, for walls normal to y.
struct ChannelStatisticsParameters
{
   bool enabled = false;     ///< Collect them.
   double start_time = 0.0;  ///< Average over t >= start_time (skip transients).
   int interval = 1;         ///< Sample every this many steps.
};

/// Point probes evaluated at the end of the run (Case::WriteSummary).
struct ProbeParameters
{
   /// Two points: the summary reports p(first) - p(second) (empty = none).
   std::vector<std::array<double, 3>> pressure_difference;
};

/**
 * @brief Reference values a run is compared against in its summary (NaN =
 *        not given). Relative errors for values, absolute for times.
 */
struct ReferenceValues
{
   double cd = std::nan("");          ///< Final drag coefficient.
   double cl = std::nan("");          ///< Final lift coefficient.
   double cd_mean = std::nan("");     ///< Period-mean drag coefficient.
   double cl_mean = std::nan("");     ///< Period-mean lift coefficient.
   double cl_rms = std::nan("");      ///< Period-rms lift coefficient.
   double strouhal = std::nan("");    ///< Strouhal number.
   double cd_max = std::nan("");      ///< Maximum drag coefficient.
   double t_cd_max = std::nan("");    ///< Its time.
   double cl_max = std::nan("");      ///< Maximum lift coefficient.
   double t_cl_max = std::nan("");    ///< Its time.
   double pressure_difference = std::nan(""); ///< The probe's p1 - p2.
   double re_tau = std::nan(""); ///< Channel: the achieved Re_tau.
   /// FSI: the solid probe's displacement (x, y), at the end of the run.
   double displacement_x = std::nan("");
   double displacement_y = std::nan(""); ///< See displacement_x.
};

/**
 * @brief Everything a case needs: physics, discretization, mesh, time
 *        integration, Krylov, initial condition, and output settings.
 *
 * A case is set up by a thin driver -- a .cpp program or a YAML deck via
 * LoadYAML() -- and both go through the same library surface (Case); the
 * solver core is never edited to run a new case. Every field has a sensible
 * default, so a deck only states what differs.
 */
struct Parameters
{
   // --- backend -------------------------------------------------------------
   /// MFEM device backend ("cpu", "cuda", "hip", ...); configured once at case
   /// setup before any mesh/space is built. Default CPU.
   std::string device = "cpu";

   // --- physics -------------------------------------------------------------
   /// Equation set to solve. NavierStokes (Sprint 2.2) adds the dealiased
   /// convection term, extrapolated to t^{n+1} by AB/EXT and carried on the
   /// right-hand side; the implicit block solve is identical to Stokes.
   Equation equation = Equation::Stokes;
   /// Kinematic viscosity. In Dimensionless mode this is read as 1/Re (a deck
   /// may equivalently give `physics: Re`); in Dimensional mode it carries
   /// units and Normalize() converts it to 1/Re.
   double nu = 1.0;
   /// Grad-div coefficient gamma = grad_div_h * h_K + grad_div_nu * nu on the
   /// velocity block (deck `physics.grad_div_h`, `physics.grad_div_nu`). On
   /// by default (human 2026-10-12); both 0 = off. grad_div_h < 0, the
   /// default, is 6 / k_u: gamma = 6 h_K / k_u scales with the resolution
   /// h_K / k_u and is 2 h_K at k_u = 3 (human 2026-10-16; with 2 h_K at every
   /// order the velocity PCG's iterations grew 17 -> 38 from Q3 to Q7 at equal
   /// DOFs, docs/throughput.md). Read it through GradDivH().
   double grad_div_h = -1.0;
   double grad_div_nu = 0.0; ///< See grad_div_h.
   /// Nonlinear-term treatment for NavierStokes (deck
   /// `physics.convective_form: convective|rotational`); see ConvectiveForm.
   ConvectiveForm convective_form = ConvectiveForm::Convective;
   /// Outflow condition on do-nothing boundaries with the convective form
   /// (deck `physics.outflow: directional|classical`; default directional,
   /// human decision 2026-10-08). The rotational form ignores it (classical).
   OutflowCondition outflow = OutflowCondition::Directional;
   /// Large-eddy simulation: the subgrid model (deck section
   /// `physics.subgrid`; off by default). An explicit stress term beside the
   /// convection: Navier-Stokes with the convective form only (docs/les.md).
   SubgridOptions subgrid;

   /// Input scaling: mode + reference scales (see nondimensionalization.hpp).
   Nondimensionalization nondim;

   // --- discretization (default Q6/Q5 Taylor-Hood: the polynomial-order study,
   // docs/throughput.md; human 2026-10-16) ----------------------------------
   int order_u = 6;              ///< Velocity polynomial order k_u.
   /// Pressure polynomial order k_p. A deck that sets only order_u gets
   /// k_u - 1.
   int order_p = 5;
   /// Velocity mass matrix (deck `discretization.mass`); Auto resolves by the
   /// convection treatment: read it through CollocatedMass().
   VelocityMass mass = VelocityMass::Auto;
   /// The collocated mass at hanging nodes (deck
   /// `discretization.hanging_mass`): lumped (default) or exact.
   HangingMass hanging_mass = HangingMass::Lumped;
   /// Vector-diffusion storage (deck `discretization.vector_diffusion`):
   /// compact (default; 6 numbers per point in 3D) or MFEM's (27).
   VectorDiffusionStorage vector_diffusion = VectorDiffusionStorage::Compact;
   /// Grad-div applied with the viscous term in one kernel (deck
   /// `discretization.fuse_grad_div`).
   bool fuse_grad_div = true;

   /// Box mesh specification (quads/hexes; per-direction periodicity).
   BoxSpec mesh;
   /// The geometry MakeCaseMesh builds (deck `mesh.geometry`); the box
   /// fields above apply to Box only.
   MeshGeometry geometry = MeshGeometry::Box;
   /// Geometry::SquareCylinder: the domain and its base-mesh grading.
   SquareCylinderSpec square_cylinder;
   /// Geometry::CylinderChannel: the DFG channel and its base mesh.
   CylinderChannelSpec cylinder_channel;
   /// Geometry::CylinderChannel: uniform refinement level of the base mesh
   /// (cell counts x 2^level, gradings nested).
   int cylinder_channel_level = 0;
   /// Geometry::CylinderChannel in 3D: element layers in z (x 2^level).
   int cylinder_channel_nz = 4;
   /// Geometry::CylinderChannel in 3D: extent in z (the DFG 3D channel is
   /// square: 0.41).
   double cylinder_channel_depth = 0.41;
   /// Geometry::File: the mesh file (Gmsh .msh or MFEM .mesh).
   std::string mesh_file;
   /// Boundary names -> attributes: from the file (Gmsh $PhysicalNames) and
   /// deck `mesh.boundary_names` (which wins).
   std::vector<std::pair<std::string, int>> boundary_names;

   /// Adaptive mesh refinement (deck section `amr:`; off by default).
   AmrParameters amr;

   /// Lift/drag on a body (deck section `forces:`; off by default).
   ForceParameters forces;

   // --- time integration ------------------------------------------------------
   /// Fixed step size; the first step in Cfl mode (capped by cfl_target);
   /// the initial guess in Error mode.
   double dt = 1e-2;
   double t_final = 1.0; ///< End time.
   /// BDF order (deck `time.order`): 2, 3, or 0 = auto -- BDF3 with OIFS
   /// (human 2026-10-09), BDF2 with IMEX. Read it through BdfOrder().
   int time_order = 0;
   /// Step-size control (deck `time.step_control: fixed|error|cfl`; the older
   /// `time.adaptive: true|false` means error|fixed). CASE-LEVEL DEFAULT: Cfl
   /// (human decision 2026-10-07: run Navier-Stokes like Nek, at a target CFL
   /// number). Stokes steps at time.dt under Cfl (no convective CFL). The
   /// low-level TimeIntegratorOptions keep fixed steps, so integrator unit
   /// tests pin what they test (the `schur` precedent).
   StepControl step_control = StepControl::Cfl;
   /// Cfl mode: the target CFL number c*dt (deck `time.cfl_target`). c is
   /// Nek5000's directional CFL rate (time/cfl.hpp), so this is Nek's
   /// `targetCFL`: the step as a multiple of the CFL = 1 step. Explicit
   /// (IMEX) convection bounds it below ~1 (DFG 2D-3: unstable at ~0.8-1.1);
   /// OIFS sub-steps the convection (the polynomial-order study: 2 is
   /// accurate, 4 is not). <= 0, the default: 2 under OIFS, 0.5 under IMEX;
   /// read it through CflTarget(). See TimeIntegratorOptions::cfl_target for
   /// the growth rules.
   double cfl_target = -1.0;
   /// Cfl mode: dt cap (deck `time.dt_max`; 0 = none). Scaled like dt.
   double dt_max = 0.0;
   /// A failed implicit solve: abort, or cut the step and retry (deck
   /// `time.on_solver_failure: abort|cut_step`; fixed and CFL steps). See
   /// TimeIntegratorOptions::retry_on_failure.
   /// CutStep is the case-level default (human 2026-10-13): it also caps the
   /// FGMRES restart length to the free GPU memory (krylov_memory_cap).
   SolverFailure on_solver_failure = SolverFailure::CutStep;
   /// Not a deck key: a coupled driver (FsiCase) sets every step's size
   /// (TimeIntegratorOptions::external_steps).
   bool driver_steps = false;
   double retry_factor = 0.5; ///< dt multiplier after a failed solve.
   int retry_hold = 5;        ///< Accepted steps without dt growth afterwards.
   int retry_max = 8;         ///< Cuts allowed within one step.
   double retry_dt_min = 0.0; ///< Smallest dt a cut may give. Scaled like dt.
   /// Convection: IMEX (explicit EXT convection) or OIFS (the BDF history
   /// advected by RK4 substeps, time/oifs.hpp; the BDF step may then run at a
   /// CFL number of several) -- deck `time.convection: auto|imex|oifs`. Auto,
   /// the default (human 2026-10-16): OIFS where it applies, IMEX for Stokes,
   /// the rotational form and error-controlled steps; read it through
   /// Convection(). OIFS: fixed or CFL step control, BDF3 by default
   /// (time_order).
   ConvectionTreatment convection_treatment = ConvectionTreatment::Auto;
   /// The mesh moves (ALE: a boundary group with `motion`, set by the deck
   /// loader, or Case::SetMeshMotion): Auto convection is then IMEX, since
   /// OIFS on a moving mesh is not built (docs/ale_fluid.md).
   bool moving_mesh = false;
   /// OIFS: CFL number of each RK4 substep (deck `time.oifs_cfl`; 1.5, the
   /// polynomial-order study's and the channel decks' setting).
   double oifs_cfl = 1.5;
   /// OIFS at velocity orders 6 and 7 on straight-sided elements: rebuild the
   /// convection's quadrature data at every substep apply instead of storing
   /// it (deck `memory.max_dofs`, older spelling `time.oifs_on_the_fly`;
   /// default false; a run near a full GPU suggests it). 11.6 GiB less at 57.3M
   /// DOFs, 6.5 % more time per step (job 49345844).
   bool oifs_on_the_fly = false;
   /// Extrapolation order of the explicit / lagged nonlinear term, 2 or 3
   /// (deck `time.ext_order`): BDF2/EXT2 or BDF2/EXT3. CASE-LEVEL DEFAULT 2
   /// (human decision 2026-10-08, from the DFG 2D-3 study,
   /// docs/imex_vs_semi_implicit.md section 7): on that flow EXT3 fails
   /// silently at CFL 0.7 in BOTH schemes while EXT2 stays accurate, and EXT3
   /// buys no accuracy there (the error is spatial). EXT3's stability region
   /// covers a stretch of the imaginary axis (nearly undamped advection, where
   /// Nek uses it); for damped spectra EXT2's is larger.
   int ext_order = 2;
   AdaptiveControllerOptions controller; ///< Adaptive tolerances/constants.
   /// Convective CFL limit for Navier-Stokes (deck `time.cfl_max`; 0 = off),
   /// BOTH forms: the IMEX convective form transports velocity explicitly,
   /// and the semi-implicit rotational form transports vorticity explicitly
   /// (DFG 2D-3 study: same stability threshold; the rotational failure is
   /// silent). The directional CFL number c*dt (see time/cfl.hpp) may not
   /// exceed it.
   /// Adaptive mode caps the step; fixed-step mode aborts at setup or after
   /// an AMR event that would exceed it (it never changes dt silently).
   double cfl_max = 0.0;

   // --- Krylov ----------------------------------------------------------------
   /// FGMRES relative tolerance; with the default step reference, of what a
   /// step changes (human decision 2026-10-15: 1e-6; was 1e-10 of the
   /// initial residual). CASE-LEVEL default: StokesSolverOptions keeps its own
   /// for the solver unit tests and their baselines.
   double krylov_rtol = 1e-6;
   double krylov_atol = 0.0;   ///< FGMRES absolute tolerance.
   /// What krylov_rtol is relative to (deck `solver.tolerance_reference`).
   ToleranceReference tolerance_reference = ToleranceReference::Step;
   /// The outer solve's initial guess (deck `solver.initial_guess`).
   InitialGuess initial_guess = InitialGuess::Project;
   int projection_k = 8; ///< Solutions kept (deck `solver.projection_k`).
   /// initial_guess project: the mass factor's relative change after which
   /// the kept images are recomputed (deck
   /// `solver.projection_rebuild_threshold`).
   double projection_rebuild_threshold = 0.05;
   int max_iter = 2000;        ///< FGMRES iteration cap.
   int kdim = 200;             ///< FGMRES restart size.
   int print_level = -1;       ///< Solver print level.
   /// Velocity-block preconditioner (deck `solver.preconditioner: jacobi|amg`).
   VelocityPreconditioner velocity_prec = VelocityPreconditioner::Jacobi;
   /// AMG only: reuse (freeze) the LOR hierarchy across Delta-t changes for
   /// cheap adaptive stepping (deck `solver.amg_reuse: true`).
   bool amg_reuse = false;
   /// Velocity-block PC with the rotational form (deck
   /// `solver.rotation_pc: symmetric|pbj_only|pbj_krylov`).
   RotationVelocityPC rotation_pc = RotationVelocityPC::Symmetric;
   /// Rotational form + LOR-AMG velocity PC: put the rotation term into the
   /// LOR operator too, re-set-up every step (deck `solver.rotation_lor`).
   bool rotation_in_lor = false;
   /// Rotational form, CC Schur path: the pressure Schur PC -- deck
   /// `solver.rotation_schur: cc|tensor|auto`, or a map with `mode`,
   /// `criterion: max_mu|volume_fraction`, `mu_on`, `mu_off`, `vol_on`,
   /// `vol_off`, `inner_iterations`. Default cc (today's preconditioner)
   /// until calibrated; see precond/rotational_schur.hpp.
   RotationalSchurPreconditioner::Options rotation_schur;
   /// Rotational form: write the per-step rotation log (rotation number,
   /// viscous ratio, Schur mode, iteration counts, timings) to
   /// `<output.path>/<output.name>_rotation.csv` every this many steps (deck
   /// `solver.rotation_log_interval`; 0 = off).
   int rotation_log_interval = 0;
   /// The outer iteration (deck `solver.outer: coupled | schur`): FGMRES on
   /// the coupled system, or the Schur complement (Uzawa) method. Default
   /// coupled; schur is an option under study (human 2026-10-16: "implement
   /// the uzawa stuff here as an option for the solver").
   OuterMethod outer = OuterMethod::Coupled;
   /// Options of the Schur method (deck `solver.uzawa.*`).
   SchurSolveOptions uzawa;
   /// Write the per-step solver log (outer iterations, velocity and Schur
   /// preconditioner work, timings, the final coupled residual, device memory
   /// in use) to `<output.path>/<output.name>_solver.csv` every this many
   /// steps, for either outer method (deck `solver.log_interval`; 0 = off).
   /// With solver.uzawa.history the Schur method's per-iteration record goes
   /// to `<output.name>_uzawa_history.csv` on the same steps.
   int solver_log_interval = 0;
   /// Pressure Schur block (deck `solver.schur: mass|cc|laplacian_legacy`).
   /// DEFAULT: CahouetChabard (human decision, 2026-07-17) -- Delta-t-robust,
   /// the right default for the adaptive-primary workflow. `mass` remains
   /// available (and is what the low-level solver unit tests pin explicitly).
   SchurBlockType schur = SchurBlockType::CahouetChabard;
   /// CC knobs (deck `solver.n_inner`, `solver.lp_vcycles`,
   /// `solver.block_shape: diag|lower|upper`, `solver.a_pc:
   /// loramg|jacobi_chebyshev|jacobi_pcg`, `solver.a_pcg_rtol`,
   /// `solver.a_pcg_max_iter`); sigma/nu are auto-filled.
   /// CASE-LEVEL DEFAULT velocity PC: JacobiPCG (human decision 2026-10-07,
   /// measured with bench/bench_velocity_pc: never the worst of the three,
   /// 4-8x faster than LOR-AMG at the mass-dominated steps of CFL-limited
   /// NSE, and robust with grad-div, which the LOR operator omits). The
   /// low-level CahouetChabardConfig default stays LORAMG so solver unit
   /// tests and their baselines pin what they test (the `schur` precedent).
   CahouetChabardConfig cc = CaseDefaultCc();

   /// @return The case-level CC configuration defaults (a_pc = JacobiPCG).
   static CahouetChabardConfig CaseDefaultCc()
   {
      CahouetChabardConfig c;
      c.a_pc = APC::JacobiPCG;
      // Grad-div is on by default at case level, and then it belongs in
      // the Schur PC's mass term (human decision 2026-10-13).
      c.schur_grad_div = true;
      // Two inner Schur iterations (human decision 2026-10-15; channel +12.5 %,
      // TGV +5.6 %, both gates passed; docs/throughput.md).
      c.n_inner = 2;
      return c;
   }

   // --- case data ---------------------------------------------------------------
   /// Named initial velocity: "zero", "uniform", "channel",
   /// "taylor_green_2d" (uses nu) or "taylor_green_3d". Decks
   /// select analytic ICs by name so no recompilation is needed per case.
   std::string initial_velocity = "zero";
   /// Settings of the named initial conditions.
   InitialFlowParameters initial;
   /// A constant body force (deck section `forcing`).
   ForcingParameters forcing;
   /// Channel statistics (deck section `channel_statistics`).
   ChannelStatisticsParameters channel_statistics;
   /// Running flow statistics and their sample sets (deck section
   /// `flow_statistics`).
   FlowStatisticsParameters flow_statistics;
   /// Point probes reported in the run summary.
   ProbeParameters probes;
   /// Reference values the run summary compares against.
   ReferenceValues reference;

   /// Boundary-condition groups (topology only; Dirichlet fields are bound in
   /// the driver by group name). Empty means the driver sets BCs explicitly (or
   /// a fully periodic mesh needs none).
   std::vector<BcSpec> boundary_conditions;

   OutputParameters output; ///< ParaView output settings.

   /// The solid of an equation: linear_elasticity case (deck section `solid`).
   ElasticityParameters solid;
   /// Fluid-structure interaction (deck section `fsi`): the flow coupled
   /// with the solid of section `solid`.
   FsiParameters fsi;
   /// The mesh deformation of equation mesh_motion (deck `mesh_motion`).
   MeshMotionParameters mesh_motion;

   CheckpointParameters checkpoint; ///< Rolling checkpoint settings.
   /// When non-empty, restore the marching state from this checkpoint
   /// directory before stepping (same-np restart; see post/checkpoint).
   std::string restart_from;

   /// @return The BDF order in effect: time_order, or with 0 (auto) 3 under
   ///         OIFS and 2 otherwise.
   int BdfOrder() const
   {
      if (time_order > 0) { return time_order; }
      return Convection() == ConvectionTreatment::Oifs ? 3 : 2;
   }

   /// @return Whether the velocity mass is the GLL collocated one: mass =
   ///         Collocated, or Auto under OIFS. OIFS's substeps invert the BDF
   ///         step's own mass, whatever it is (OifsAdvector aborts if they
   ///         differ); the collocated mass keeps that inverse pointwise on
   ///         conforming meshes instead of a CG solve per RK stage, hence
   ///         OIFS's default.
   bool CollocatedMass() const
   {
      return mass == VelocityMass::Collocated ||
             (mass == VelocityMass::Auto &&
              Convection() == ConvectionTreatment::Oifs);
   }

   /// @return The convection treatment in effect: convection_treatment, or
   ///         under Auto (the default) OIFS where it applies -- Navier-Stokes,
   ///         the convective form, fixed or CFL steps, a mesh that does not
   ///         move -- and IMEX otherwise.
   ConvectionTreatment Convection() const
   {
      if (convection_treatment != ConvectionTreatment::Auto)
      {
         return convection_treatment;
      }
      return (equation == Equation::NavierStokes &&
              convective_form == ConvectiveForm::Convective &&
              step_control != StepControl::Error && !moving_mesh) ?
             ConvectionTreatment::Oifs : ConvectionTreatment::Imex;
   }

   /// @return The target CFL number in effect: cfl_target, or when it is
   ///         <= 0 (the default) 2 under OIFS and 0.5 under IMEX.
   double CflTarget() const
   {
      if (cfl_target > 0.0) { return cfl_target; }
      return Convection() == ConvectionTreatment::Oifs ? 2.0 : 0.5;
   }

   /// @return The h_K part of the grad-div coefficient in effect:
   ///         grad_div_h, or 6 / k_u when it is < 0 (the default).
   double GradDivH() const
   {
      return grad_div_h >= 0.0 ? grad_div_h : 6.0 / order_u;
   }

   /// @return The fluid's constant Robin coefficient of the FSI coupling
   ///         divided by rho_f (the flow's equations are kinematic):
   ///         fsi.alpha_fluid, or rho_s H / dt (Badia, Nobile and Vergara
   ///         2008, the structure's inertia) when it is <= 0, H
   ///         fsi.structure_thickness or the flag's thickness. FsiCase uses
   ///         a face-by-face coefficient instead when neither key is set.
   double FsiFluidRobin() const
   {
      double a = fsi.alpha_fluid;
      if (a <= 0.0)
      {
         const double h = fsi.structure_thickness > 0.0 ?
                          fsi.structure_thickness :
                          cylinder_channel.flag_thickness;
         a = solid.density * h / dt;
      }
      return a / fsi.fluid_density;
   }

   /// @return True when the step is CFL-controlled: StepControl::Cfl on a
   ///         Navier-Stokes case (Stokes steps at time.dt under Cfl).
   bool CflSteps() const
   {
      return step_control == StepControl::Cfl &&
             equation == Equation::NavierStokes;
   }

   /**
    * @brief Apply the convective nondimensionalization in place (idempotent).
    *
    * Dimensionless mode: records Re = 1/nu, nothing else changes. Dimensional
    * mode: rescales mesh lengths (/L_ref), dt and t_final (*U_ref/L_ref),
    * nu -> 1/Re with Re = U_ref*L_ref/nu, and the adaptive atol (/U_ref --
    * the LTE is velocity-normed); named initial conditions other than "zero"
    * are rejected (registry entries are inherently nondimensional -- provide
    * dimensional data through WrapDimensionalVelocity instead).
    *
    * MUST run after the parameters are filled and BEFORE the mesh is built
    * (Case verifies this). LoadYAML() calls it automatically; in-code
    * drivers call it themselves.
    */
   void Normalize();

   /**
    * @brief Load a YAML deck, overriding the defaults field by field, and
    *        Normalize() the result.
    * @param path Path to the YAML file.
    * @return The populated, normalized parameters (throws on malformed input;
    *         aborts on an unknown key or a key a section sets twice).
    */
   static Parameters LoadYAML(const std::string& path);

   /**
    * @brief LoadYAML() on deck text instead of a file (tests, tools).
    * @param text YAML deck.
    * @return The loaded, validated, normalized parameters.
    */
   static Parameters LoadYAMLString(const std::string& text);

   /**
    * @brief The keys of a deck that the loader does not know, without
    *        aborting (LoadYAML aborts on any).
    * @param text YAML deck.
    * @return One entry per unknown key: "path" or "path (did you mean x?)".
    */
   static std::vector<std::string> UnknownDeckKeys(const std::string& text);

   /// @return Every key a deck may set, with its default, type, allowed
   ///         values and description (the loader run on an empty deck).
   static std::vector<DeckKey> DeckSchema();

   /// @return The deck reference (docs/deck_reference.md) as Markdown.
   static std::string DeckReferenceMarkdown();
};

} // namespace incns
