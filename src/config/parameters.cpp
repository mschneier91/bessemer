#include "config/parameters.hpp"

#include "config/deck_reader.hpp"
#include "config/expression.hpp"
#include "mesh/mesh_file.hpp"

#include "mfem.hpp" // MFEM_VERIFY

#include <yaml-cpp/yaml.h>

#include <cctype>
#include <cmath>
#include <set>
#include <stdexcept>

namespace incns
{

namespace
{
// The flow_statistics section: its scalar keys and the three set lists, whose
// entries' keys are checked here (as boundary_conditions' are).
void ReadFlowStatistics(DeckReader& r, const DeckSection& root, Parameters& p)
{
   FlowStatisticsParameters& fs = p.flow_statistics;
   const DeckSection s = r.Section(root, "flow_statistics",
                                   "Running time averages at every velocity and "
                                   "pressure node, on any fixed mesh: the mean "
                                   "velocity and pressure and the Reynolds "
                                   "stresses, one pass over the nodes per sample. "
                                   "Written with the ParaView output, sampled on "
                                   "lines, azimuthally averaged radial profiles "
                                   "and wall bins into <path>/<name>_stats_<set>"
                                   ".csv at the end and at every checkpoint (with "
                                   "_half1 / _half2 files once the window's "
                                   "midpoint has passed), compared half against "
                                   "half in the run summary, and carried through "
                                   "checkpoints (docs/using.md section 5).");
   r.Read(s, "enabled", fs.enabled, "Collect them.");
   r.Read(s, "start_time", fs.start_time,
          "Average over t >= start_time (skip the transient).");
   r.Read(s, "interval", fs.interval, "Sample every this many steps.");
   r.Read(s, "fields", fs.fields,
          "Write mean_velocity, mean_pressure, reynolds_normal (u'u', v'v', "
          "w'w') and reynolds_shear (u'v', u'w', v'w'; 2D: u'v', 0) with the "
          "ParaView output (output.enabled).");
   r.Declare(s, "lines", "list", "[]", "",
             "Sample lines, each {name, from: [x, y(, z)], to: [...], points: N "
             "(default 101)}: N evenly spaced points, both ends included. CSV "
             "columns: the arc length s, the point, the mean velocity u, v(, w) "
             "and pressure p, the Reynolds stresses R_ij = <u_i' u_j'> and the "
             "mean flow's viscous stress tau_ij = nu (dU_i/dx_j + dU_j/dx_i), "
             "Cartesian; NaN at points outside the mesh.");
   r.Declare(s, "profiles", "list", "[]", "",
             "Radial profiles (3D), each {name, origin: [x, y, z] on the axis, "
             "axis: [ax, ay, az], stations: [axial coordinates from origin], "
             "radius, points: N radii from 0 to radius (default 21), azimuths: "
             "K angles averaged over (default 8)}. CSV columns per station and "
             "radius: n (angles inside the mesh), then the mean velocity, "
             "pressure, Reynolds and viscous stresses in cylindrical components "
             "(a axial, r radial, t azimuthal) averaged over the angles.");
   r.Declare(s, "walls", "list", "[]", "",
             "Wall bins, each {name, boundaries: [names], origin, axis, from, to, "
             "bins: N (default 100)}: area averages of the mean pressure and the "
             "wall shear stress (the mean flow's tangential viscous traction; "
             "wss_axial along the axis's direction on the wall, in 3D wss_cross "
             "across it) over N equal bins of the axial coordinate "
             "(x - origin) . axis / |axis| in [from, to]. Wall points facing "
             "along the axis (a step) are skipped.");

   const int dim = p.mesh.dim;
   auto entries = [&](const char* key, const std::set<std::string>& keys)
   {
      std::vector<YAML::Node> out;
      if (!s.Has(key)) { return out; }
      const YAML::Node list = s.Get(key);
      MFEM_VERIFY(list.IsSequence(), "parameters: 'flow_statistics." << key
                  << "' must be a sequence");
      std::string allowed;
      for (const std::string& k : keys) { allowed += (allowed.empty() ? "" : ", ") + k; }
      for (const auto& e : list)
      {
         MFEM_VERIFY(e.IsMap(), "parameters: a flow_statistics." << key
                     << " entry must be a map");
         for (const auto& kv : e)
         {
            const std::string k = kv.first.as<std::string>();
            MFEM_VERIFY(keys.count(k), "parameters: unknown flow_statistics."
                        << key << " key '" << k << "' (" << allowed << ")");
         }
         MFEM_VERIFY(e["name"], "parameters: every flow_statistics." << key
                     << " entry needs a name");
         out.push_back(e);
      }
      return out;
   };
   auto point = [](const YAML::Node & e, const char* key, int n)
   {
      MFEM_VERIFY(e[key] && e[key].IsSequence() &&
                  static_cast<int>(e[key].size()) == n,
                  "parameters: flow_statistics entry '"
                  << e["name"].as<std::string>() << "' needs " << key << " with "
                  << n << " coordinates");
      std::array<double, 3> x = {0.0, 0.0, 0.0};
      for (int d = 0; d < n; ++d) { x[d] = e[key][d].as<double>(); }
      return x;
   };
   auto number = [](const YAML::Node & e, const char* key)
   {
      MFEM_VERIFY(e[key], "parameters: flow_statistics entry '"
                  << e["name"].as<std::string>() << "' needs " << key);
      return e[key].as<double>();
   };
   for (const YAML::Node& e : entries("lines", {"name", "from", "to", "points"}))
   {
      StatisticsLine l;
      l.name = e["name"].as<std::string>();
      l.from = point(e, "from", dim);
      l.to = point(e, "to", dim);
      if (e["points"]) { l.points = e["points"].as<int>(); }
      fs.lines.push_back(l);
   }
   const std::set<std::string> profile_keys =
   {
      "name", "origin", "axis", "stations", "radius", "points", "azimuths"
   };
   for (const YAML::Node& e : entries("profiles", profile_keys))
   {
      StatisticsProfiles pr;
      pr.name = e["name"].as<std::string>();
      pr.origin = point(e, "origin", 3);
      pr.axis = point(e, "axis", 3);
      MFEM_VERIFY(e["stations"] && e["stations"].IsSequence(), "parameters: "
                  "flow_statistics profile '" << pr.name << "' needs stations");
      pr.stations = e["stations"].as<std::vector<double>>();
      pr.radius = number(e, "radius");
      if (e["points"]) { pr.points = e["points"].as<int>(); }
      if (e["azimuths"]) { pr.azimuths = e["azimuths"].as<int>(); }
      fs.profiles.push_back(pr);
   }
   const std::set<std::string> wall_keys =
   {
      "name", "boundaries", "origin", "axis", "from", "to", "bins"
   };
   for (const YAML::Node& e : entries("walls", wall_keys))
   {
      StatisticsWall w;
      w.name = e["name"].as<std::string>();
      MFEM_VERIFY(e["boundaries"], "parameters: flow_statistics wall '" << w.name
                  << "' needs boundaries");
      if (e["boundaries"].IsSequence())
      {
         w.boundaries = e["boundaries"].as<std::vector<std::string>>();
      }
      else { w.boundaries = {e["boundaries"].as<std::string>()}; }
      w.origin = point(e, "origin", dim);
      w.axis = point(e, "axis", dim);
      w.from = number(e, "from");
      w.to = number(e, "to");
      if (e["bins"]) { w.bins = e["bins"].as<int>(); }
      fs.walls.push_back(w);
   }
}

// Every deck key is declared here, whether or not the deck sets it, so the
// same code reads a deck and -- run on an empty deck -- produces the deck
// reference (Parameters::DeckSchema). Descriptions are one line each.
void FillFromDeck(DeckReader& r, Parameters& p)
{
   const DeckSection root = r.Root();

   r.ReadEnum(root, "equation", p.equation,
   {
      {"stokes", Equation::Stokes}, {"navier_stokes", Equation::NavierStokes},
      {"linear_elasticity", Equation::LinearElasticity},
      {"mesh_motion", Equation::MeshMotion},
      {"hyperelasticity", Equation::Hyperelasticity},
      {"nse", Equation::NavierStokes}
   },
   "Equation set: unsteady Stokes, incompressible Navier-Stokes, a "
   "small-strain linear elastic solid, static or dynamic (section solid), "
   "mesh_motion: deform the mesh by prescribed boundary displacements "
   "(section mesh_motion), or hyperelasticity: a large-deformation solid, "
   "static or dynamic (section solid; docs/hyperelasticity.md).");
   r.Read(root, "device", p.device,
          "MFEM device backend (cpu, cuda, debug); the env var INCNS_DEVICE wins.");
   r.Read(root, "initial_velocity", p.initial_velocity,
          "Named initial condition: zero, uniform, channel (see the initial "
          "section), taylor_green_2d or taylor_green_3d (u = (sin x cos y cos z, "
          "-cos x sin y cos z, 0) on a 2 pi periodic box); anything else comes "
          "from Python or C++.");
   r.Read(root, "restart", p.restart_from,
          "Checkpoint directory to restart from (same number of MPI ranks).");

   const DeckSection physics = r.Section(root, "physics", "Physical parameters.");
   r.Read(physics, "nu", p.nu,
          "Kinematic viscosity (dimensionless: 1/Re).");
   r.Declare(physics, "Re", "real", "unset", "",
             "Reynolds number; sets nu = 1/Re (dimensionless mode; not with nu).");
   MFEM_VERIFY(!physics.Has("grad_div") && !physics.Has("grad_div_scale"),
               "parameters: physics.grad_div and physics.grad_div_scale were "
               "replaced by physics.grad_div_h and physics.grad_div_nu "
               "(gamma = grad_div_h * h + grad_div_nu * nu)");
   r.Read(physics, "grad_div_h", p.grad_div_h,
          "Grad-div stabilization gamma (div u, div v) on the velocity block, "
          "gamma = grad_div_h * h_K + grad_div_nu * nu: the part proportional "
          "to the element size h_K. < 0: 6 / k_u, i.e. gamma = 6 h_K / k_u "
          "(2 h_K at k_u = 3), scaling with the resolution. Both 0 = off.");
   r.Read(physics, "grad_div_nu", p.grad_div_nu,
          "Grad-div: the part of gamma proportional to the viscosity (see "
          "grad_div_h).");
   MFEM_VERIFY(p.grad_div_nu >= 0.0,
               "parameters: physics.grad_div_nu must be >= 0");
   r.ReadEnum(physics, "convective_form", p.convective_form,
   {
      {"convective", ConvectiveForm::Convective},
      {"rotational", ConvectiveForm::Rotational}
   },
   "Nonlinear term: explicit (u.grad)u, or the semi-implicit rotational form "
   "(the pressure becomes the Bernoulli head).");
   r.ReadEnum(physics, "outflow", p.outflow,
   {
      {"directional", OutflowCondition::Directional},
      {"classical", OutflowCondition::Classical}
   },
   "Condition on outflow boundaries: Braack-Mucha directional do-nothing "
   "(stable under backflow) or classical do-nothing.");
   {
      const DeckSection sg = r.Section(physics, "subgrid",
                                       "Large-eddy simulation: the subgrid model.");
      r.ReadEnum(sg, "model", p.subgrid.model,
      {
         {"none", SubgridModel::None},
         {"constant", SubgridModel::Constant},
         {"wale", SubgridModel::Wale},
         {"sigma", SubgridModel::Sigma}
      },
      "Subgrid-scale model of a large-eddy simulation, an eddy viscosity "
      "nu_t in the explicit stress term (2 nu_t S(u), S(v)) beside the "
      "convection (navier_stokes, convective form only; docs/les.md). sigma: "
      "Nicoud et al. 2011 (recommended; zero in pure shear, solid rotation "
      "and two-component flow). wale: Nicoud & Ducros 1999. constant: nu_t "
      "= coefficient everywhere (verification). none: DNS.");
      r.Read(sg, "coefficient", p.subgrid.coefficient,
             "The model constant: C_sigma (sigma), C_w (wale) or nu_t itself "
             "(constant). < 0: the model's published value, 1.35 for sigma "
             "and 0.5 for wale.");
      r.Read(sg, "filter_width", p.subgrid.filter_width,
             "Filter width as a multiple of the element's node spacing: "
             "Delta_K = filter_width * h_K / order_u.");
      MFEM_VERIFY(p.subgrid.filter_width > 0.0,
                  "parameters: physics.subgrid.filter_width must be > 0");
   }

   const DeckSection nd = r.Section(root, "nondimensionalization",
                                    "Input scaling: dimensionless (default) or "
                                    "dimensional with reference scales.");
   r.ReadEnum(nd, "mode", p.nondim.mode,
   {
      {"dimensionless", ScalingMode::Dimensionless},
      {"dimensional", ScalingMode::Dimensional}
   },
   "dimensional: lengths, times and nu carry units and are rescaled by L_ref, U_ref.");
   r.Read(nd, "L_ref", p.nondim.L_ref, "Reference length (dimensional mode).");
   r.Read(nd, "U_ref", p.nondim.U_ref, "Reference velocity (dimensional mode).");
   r.Read(nd, "rho", p.nondim.rho, "Density, for dimensional forces.");

   // Convenience: `physics: Re` in dimensionless mode sets nu = 1/Re.
   if (physics.Has("Re"))
   {
      MFEM_VERIFY(!physics.Has("nu"),
                  "parameters: give either physics.nu or physics.Re, not both");
      MFEM_VERIFY(p.nondim.mode == ScalingMode::Dimensionless,
                  "parameters: physics.Re is a dimensionless-mode input");
      p.nu = 1.0 / physics.Get("Re").as<double>();
   }

   const DeckSection disc = r.Section(root, "discretization",
                                      "Finite element orders and mass.");
   r.Read(disc, "order_u", p.order_u, "Velocity polynomial order k_u.");
   r.Read(disc, "order_p", p.order_p,
          "Pressure polynomial order k_p (Taylor-Hood: k_u - 1, also what a "
          "deck that sets only order_u gets).");
   if (disc.Has("order_u") && !disc.Has("order_p")) { p.order_p = p.order_u - 1; }
   MFEM_VERIFY(!disc.Has("collocated_mass"), "parameters: "
               "discretization.collocated_mass was replaced by "
               "discretization.mass: auto | collocated | consistent");
   r.Read(disc, "fuse_grad_div", p.fuse_grad_div,
          "Apply the grad-div term with the viscous term in one kernel (the "
          "velocity gradients once per apply; compact vector_diffusion only). "
          "false: two kernels.");
   r.ReadEnum(disc, "vector_diffusion", p.vector_diffusion,
   {
      {"compact", VectorDiffusionStorage::Compact},
      {"mfem", VectorDiffusionStorage::Mfem}
   },
   "Storage of the viscous term's partial-assembly data. compact: one "
   "symmetric matrix per quadrature point shared by the velocity components "
   "(6 numbers in 3D). mfem: MFEM's VectorDiffusionIntegrator, one per "
   "component (27); the same operator to roundoff.");
   r.ReadEnum(disc, "mass", p.mass,
   {
      {"auto", VelocityMass::Auto}, {"collocated", VelocityMass::Collocated},
      {"consistent", VelocityMass::Consistent}
   },
   "Velocity mass matrix. auto: collocated under OIFS, consistent under IMEX. "
   "collocated: GLL quadrature, diagonal on conforming meshes (OIFS's substeps "
   "then invert it pointwise). consistent: exact quadrature (under OIFS, a "
   "mass solve per substep stage). OIFS's substeps always invert this same "
   "mass.");
   r.ReadEnum(disc, "hanging_mass", p.hanging_mass,
   {
      {"lumped", HangingMass::Lumped}, {"exact", HangingMass::Exact}
   },
   "The collocated mass at hanging nodes (AMR), where it is not diagonal. "
   "lumped: its row sums (Nek5000's non-conforming lumping), so it stays "
   "diagonal; with one hanging level at least the conforming weight on "
   "straight-sided and low-order-geometry elements, hence amr.nc_limit 1 is "
   "required; checked at every assembly (the run aborts if a patch is not "
   "covered). exact: P^T D P, with a mass solve per OIFS substep stage.");

   const DeckSection mesh = r.Section(root, "mesh",
                                      "Box mesh (quads/hexes) for apps/run_case.");
   r.Read(mesh, "dim", p.mesh.dim, "Spatial dimension, 2 or 3.");
   r.ReadArray(mesh, "elements", p.mesh.num_elems, p.mesh.dim,
               "Elements per direction.");
   r.ReadArray(mesh, "lengths", p.mesh.lengths, p.mesh.dim,
               "Box edge lengths (the box starts at the origin).");
   r.ReadArray(mesh, "periodic", p.mesh.periodic, p.mesh.dim,
               "Periodic directions; non-periodic faces need boundary_conditions.");
   r.Declare(mesh, "stretch", "enum[dim]", "[none, none]", "none | tanh",
             "Per-direction node clustering: uniform, or two-sided tanh toward "
             "both ends.");
   if (mesh.Has("stretch"))
   {
      const YAML::Node seq = mesh.Get("stretch");
      MFEM_VERIFY(seq.IsSequence() && static_cast<int>(seq.size()) == p.mesh.dim,
                  "parameters: mesh.stretch must be a sequence of " << p.mesh.dim);
      for (int d = 0; d < p.mesh.dim; ++d)
      {
         const std::string kind = seq[d].as<std::string>();
         if (kind == "none") { p.mesh.stretch[d] = Stretch::None; }
         else if (kind == "tanh") { p.mesh.stretch[d] = Stretch::TwoSidedTanh; }
         else { MFEM_ABORT("parameters: unknown mesh.stretch '" << kind << "' (none|tanh)"); }
      }
   }
   r.ReadArray(mesh, "stretch_beta", p.mesh.stretch_beta, p.mesh.dim,
               "tanh clustering strength per direction.");
   r.ReadEnum(mesh, "geometry", p.geometry,
   {
      {"box", MeshGeometry::Box}, {"square_cylinder", MeshGeometry::SquareCylinder},
      {"cylinder_channel", MeshGeometry::CylinderChannel}, {"file", MeshGeometry::File}
   },
   "Domain: the box above; a square cylinder in a large domain (Joly et al. "
   "2012; 2D; boundaries inflow, outflow, sides, body); the DFG channel with a "
   "cylinder (2D, or extruded in z in 3D; boundaries inflow, outflow, walls, "
   "cylinder, and flag with a Turek-Hron flag); or a mesh file (mesh.file; boundaries named by the file's Gmsh "
   "physical groups and mesh.boundary_names).");
   r.Read(mesh, "file", p.mesh_file,
          "geometry file: a Gmsh (.msh, ASCII 2.2 or 4.x) or MFEM (.mesh) file of "
          "quadrilaterals (2D) or hexahedra (3D); relative paths are relative to "
          "the working directory.");
   r.Declare(mesh, "boundary_names", "map", "{}", "name: attribute",
             "geometry file: boundary names for attribute numbers, added to (and "
             "overriding) the Gmsh file's named physical groups, e.g. {inlet: 1, "
             "walls: 3}.");
   {
      SquareCylinderSpec& sq = p.square_cylinder;
      const DeckSection s = r.Section(mesh, "square_cylinder",
                                      "geometry square_cylinder: domain and base mesh.");
      r.Read(s, "side", sq.side, "Square side D.");
      r.Read(s, "upstream", sq.upstream, "Inlet distance from the square's centre.");
      r.Read(s, "downstream", sq.downstream, "Outlet distance from the centre.");
      r.Read(s, "half_height", sq.half_height,
             "Side boundaries at y = +-half_height.");
      r.Read(s, "n_face", sq.n_face, "Cells along each face of the square (even).");
      r.Read(s, "corner_ratio", sq.corner_ratio,
             "Cell growth from the corners to mid-face.");
      r.Read(s, "far_ratio", sq.far_ratio,
             "Cell growth upstream, sideways and far downstream.");
      r.Read(s, "wake_ratio", sq.wake_ratio,
             "Cell growth from the square into the near wake.");
      r.Read(s, "wake_h", sq.wake_h, "Cell width in the near wake.");
      r.Read(s, "wake_end", sq.wake_end,
             "x where the near wake's uniform cells end.");
   }
   {
      CylinderChannelSpec& cc = p.cylinder_channel;
      const DeckSection s = r.Section(mesh, "cylinder_channel",
                                      "geometry cylinder_channel: the DFG channel "
                                      "(default 2.2 x 0.41, cylinder of radius 0.05 "
                                      "at (0.2, 0.2); the DFG 3D benchmarks use "
                                      "length 2.5, cx 0.5) and its base mesh; "
                                      "any channel and cylinder size with the "
                                      "same block layout.");
      r.Read(s, "length", cc.length, "Channel length (x).");
      r.Read(s, "cx", cc.cx, "Cylinder centre x.");
      r.Read(s, "cy", cc.cy, "Cylinder centre y.");
      r.Read(s, "n_side", cc.n_side, "Cells along each side of the O-grid square.");
      r.Read(s, "n_ring", cc.n_ring, "Radial cell layers around the cylinder.");
      r.Read(s, "height", cc.height, "Channel height (y).");
      r.Read(s, "radius", cc.radius, "Cylinder radius.");
      r.Read(s, "box_half", cc.box_half,
             "Half-width of the O-grid's outer square (> radius).");
      r.Read(s, "ring_grading", cc.ring_grading,
             "Radial growth ratio of the ring layers (> 1 clusters at the "
             "cylinder).");
      r.Read(s, "n_up", cc.n_up, "Cells upstream of the O-grid.");
      r.Read(s, "n_down", cc.n_down, "Cells downstream of the O-grid.");
      r.Read(s, "n_below", cc.n_below, "Cells below the O-grid.");
      r.Read(s, "n_above", cc.n_above, "Cells above the O-grid.");
      r.Read(s, "down_grading", cc.down_grading,
             "Growth ratio of the downstream cells toward the outflow.");
      r.Read(s, "outer_grading", cc.outer_grading,
             "Growth ratio of the upstream, lower and upper cells away from "
             "the O-grid (1: uniform).");
      r.Read(s, "flag_length", cc.flag_length,
             "Turek-Hron flag behind the cylinder: its length from the "
             "cylinder's downstream end to its tip (0: no flag; Turek & Hron "
             "2006: 0.35). Boundary `flag`.");
      r.Read(s, "flag_thickness", cc.flag_thickness,
             "Flag thickness, centred on y = cy (Turek & Hron: 0.02).");
      r.Read(s, "n_flag", cc.n_flag,
             "Cells along the flag downstream of the O-grid.");
      r.Read(s, "n_flag_y", cc.n_flag_y, "Cells across the flag.");
      {
         bool solid = cc.solid;
         r.ReadEnum(s, "part", solid, {{"fluid", false}, {"solid", true}},
         "fluid: the channel around the cylinder (and flag); solid: "
         "the flag itself (boundaries flag and cylinder, its clamp), "
         "with the fluid mesh's nodes on the interface.");
         cc.solid = solid;
      }
      r.Read(s, "level", p.cylinder_channel_level,
             "Nested uniform refinement level (cell counts x 2^level).");
      r.Read(s, "nz", p.cylinder_channel_nz,
             "3D: element layers in z (x 2^level).");
      r.Read(s, "depth", p.cylinder_channel_depth,
             "3D: extent in z; the z = 0 and z = depth faces join the walls.");
   }

   if (p.geometry == MeshGeometry::SquareCylinder)
   {
      MFEM_VERIFY(p.mesh.dim == 2, "parameters: the square cylinder is 2D "
                  "(mesh.dim 2)");
   }
   if (p.geometry == MeshGeometry::CylinderChannel)
   {
      MFEM_VERIFY(p.mesh.dim == 2 || p.mesh.dim == 3, "parameters: the "
                  "cylinder channel is 2D or 3D");
      MFEM_VERIFY(p.cylinder_channel_nz >= 1 && p.cylinder_channel_depth > 0.0,
                  "parameters: cylinder_channel nz >= 1 and depth > 0");
   }
   if (p.geometry == MeshGeometry::File)
   {
      MFEM_VERIFY(!p.mesh_file.empty(), "parameters: geometry file needs "
                  "mesh.file");
      if (p.mesh_file.size() > 4 &&
          p.mesh_file.compare(p.mesh_file.size() - 4, 4, ".msh") == 0)
      {
         p.boundary_names = GmshPhysicalNames(p.mesh_file, p.mesh.dim - 1);
      }
   }
   if (mesh.Has("boundary_names"))
   {
      MFEM_VERIFY(p.geometry == MeshGeometry::File, "parameters: "
                  "mesh.boundary_names is for geometry file");
      const YAML::Node names = mesh.Get("boundary_names");
      MFEM_VERIFY(names.IsMap(), "parameters: mesh.boundary_names must be a "
                  "map of name: attribute");
      for (const auto& kv : names)
      {
         const std::string name = kv.first.as<std::string>();
         const int attr = kv.second.as<int>();
         MFEM_VERIFY(attr > 0, "parameters: boundary attribute of '" << name
                     << "' must be positive");
         bool replaced = false;
         for (auto& nb : p.boundary_names)
         {
            if (nb.first == name) { nb.second = attr; replaced = true; }
         }
         if (!replaced) { p.boundary_names.emplace_back(name, attr); }
      }
   }

   const DeckSection init = r.Section(root, "initial",
                                      "Settings of the named initial conditions. "
                                      "uniform: a uniform flow with an optional "
                                      "shedding trigger. channel (walls at y = 0 "
                                      "and y = 2 delta, x streamwise): Reichardt's "
                                      "mean profile for Re_tau = u_tau delta / nu, "
                                      "u_tau = sqrt(f_x delta) from forcing, plus a "
                                      "divergence-free perturbation that vanishes "
                                      "with its normal derivative at the walls.");
   r.ReadArray(init, "velocity", p.initial.velocity, p.mesh.dim,
               "uniform: the uniform velocity.");
   r.Read(init, "perturbation", p.initial.perturbation,
          "uniform: amplitude (relative to |velocity|) of a Gaussian bump "
          "exp(-|x - c|^2) added to the second velocity component, which starts "
          "vortex shedding early. channel: amplitude of the perturbation relative "
          "to the centreline velocity. 0 = none.");
   r.ReadArray(init, "perturbation_center", p.initial.perturbation_center,
               p.mesh.dim, "uniform: the bump's centre c.");
   r.Read(init, "seed", p.initial.seed,
          "channel: seed of the perturbation's random mode phases.");

   const DeckSection forcing = r.Section(root, "forcing",
                                         "A constant body force per unit mass.");
   r.ReadArray(forcing, "body_force", p.forcing.body_force, p.mesh.dim,
               "The force f, e.g. a mean pressure gradient: [1, 0, 0] drives a "
               "channel of half-height 1 at u_tau = 1, so Re_tau = 1 / nu. Zero = "
               "none.");

   const DeckSection chs = r.Section(root, "channel_statistics",
                                     "Channel statistics (walls normal to y, x "
                                     "and z homogeneous; a box mesh without "
                                     "refinement): time averages of x-z "
                                     "plane-averaged U, V, W and the Reynolds "
                                     "stresses at every velocity-node height, the "
                                     "wall shear stress, u_tau and Re_tau. Written "
                                     "to <path>/<name>_profiles.csv and the run "
                                     "summary; carried through checkpoints.");
   r.Read(chs, "enabled", p.channel_statistics.enabled, "Collect them.");
   r.Read(chs, "start_time", p.channel_statistics.start_time,
          "Average over t >= start_time (skip the transient).");
   r.Read(chs, "interval", p.channel_statistics.interval,
          "Sample every this many steps.");

   ReadFlowStatistics(r, root, p);

   const DeckSection time = r.Section(root, "time", "Time integration.");
   r.Read(time, "dt", p.dt,
          "Step size (fixed steps), or the first step (cfl / error control).");
   r.Read(time, "t_final", p.t_final, "End time.");
   r.ReadEnum(time, "step_control", p.step_control,
   {
      {"cfl", StepControl::Cfl}, {"fixed", StepControl::Fixed},
      {"error", StepControl::Error}
   },
   "How dt is chosen: dt = cfl_target / CFL rate before every step (Navier-Stokes), "
   "constant, or BDF2/BDF3 error control (IMEX only). A solid deck: fixed steps (cfl, fixed) or error control on the displacement (docs/elasticity.md). An fsi run's coupled step: the fluid's CFL step (cfl), or the smaller of it and the solid's error-controlled step (error; docs/fsi.md).");
   r.Declare(time, "adaptive", "bool", "unset", "",
             "Older spelling: true = step_control error, false = fixed.");
   if (time.Has("adaptive"))
   {
      MFEM_VERIFY(!time.Has("step_control"), "parameters: give time.step_control "
                  "or the older time.adaptive, not both");
      p.step_control = time.Get("adaptive").as<bool>() ? StepControl::Error
                       : StepControl::Fixed;
   }
   r.Read(time, "cfl_target", p.cfl_target,
          "Target CFL number (Nek5000's definition) under step_control cfl. "
          "<= 0: 2 under OIFS, 0.5 under IMEX.");
   r.Read(time, "cfl_max", p.cfl_max,
          "CFL ceiling (0 = off): caps error-controlled dt, aborts fixed steps above it.");
   r.Read(time, "dt_max", p.dt_max,
          "Largest step under cfl control (0 = no cap).");
   r.ReadEnum(time, "on_solver_failure", p.on_solver_failure,
   {{"abort", SolverFailure::Abort}, {"cut_step", SolverFailure::CutStep}},
   "abort: a solve that does not converge within solver.max_iter stops the "
   "run, and solver.kdim is used as given. cut_step: it rejects the step, "
   "multiplies dt by retry_factor and solves again (fixed and cfl step "
   "control), and on a GPU the FGMRES restart length is lowered below "
   "solver.kdim when its Krylov vectors would not fit in the free memory.");
   r.Read(time, "retry_factor", p.retry_factor,
          "cut_step: dt multiplier after a failed solve, in (0, 1).");
   r.Read(time, "retry_hold", p.retry_hold,
          "cut_step: accepted steps after a rejected one during which dt may "
          "not grow.");
   r.Read(time, "retry_max", p.retry_max,
          "cut_step: cuts allowed within one step before the run stops.");
   r.Read(time, "retry_dt_min", p.retry_dt_min,
          "cut_step: stop the run instead of cutting dt below this (0 = no "
          "floor).");
   r.ReadEnum(time, "convection", p.convection_treatment,
   {
      {"auto", ConvectionTreatment::Auto}, {"imex", ConvectionTreatment::Imex},
      {"oifs", ConvectionTreatment::Oifs}
   },
   "Convection: auto (OIFS where it applies -- Navier-Stokes, the convective "
   "form, fixed or cfl steps -- else IMEX), explicit and extrapolated (IMEX, "
   "CFL < ~0.7), or OIFS sub-stepping (CFL 2; BDF3 and, with "
   "discretization.mass auto, the collocated mass by default).");
   r.Read(time, "oifs_cfl", p.oifs_cfl, "CFL number of each OIFS substep.");
   r.Declare(time, "oifs_on_the_fly", "bool", "unset", "",
             "Older spelling of memory.max_dofs.");
   r.Read(time, "order", p.time_order,
          "BDF order 2 or 3; 0 = auto (3 under OIFS, 2 under IMEX).");
   r.Read(time, "ext_order", p.ext_order,
          "Extrapolation order of the explicit/lagged nonlinear term, 2 or 3.");
   r.Read(time, "atol", p.controller.atol,
          "Error control: absolute tolerance on the velocity error estimate (a solid deck's: the displacement's).");
   r.Read(time, "rtol", p.controller.rtol,
          "Error control: relative tolerance on the velocity error estimate (a solid deck's: the displacement's).");

   const DeckSection mem = r.Section(root, "memory",
                                     "Trading speed for capacity.");
   r.Read(mem, "max_dofs", p.oifs_on_the_fly,
          "Fit more DOFs on each GPU at a cost in speed: OIFS at velocity orders "
          "6-7 on straight-sided elements rebuilds the convection's quadrature "
          "data at every substep instead of storing it (about 90 B/DOF less, "
          "about 6-7 % slower per step). A run whose GPU is 85 % full suggests "
          "it where it applies.");
   if (time.Has("oifs_on_the_fly"))
   {
      MFEM_VERIFY(!mem.Has("max_dofs"), "parameters: give memory.max_dofs or the "
                  "older time.oifs_on_the_fly, not both");
      p.oifs_on_the_fly = time.Get("oifs_on_the_fly").as<bool>();
   }

   const DeckSection solver = r.Section(root, "solver",
                                        "Linear solver: FGMRES on the monolithic "
                                        "velocity-pressure system with a block "
                                        "preconditioner.");
   r.Read(solver, "rtol", p.krylov_rtol, "FGMRES relative tolerance.");
   r.Read(solver, "atol", p.krylov_atol, "FGMRES absolute tolerance.");
   r.Read(solver, "max_iter", p.max_iter, "FGMRES iteration cap.");
   r.Read(solver, "kdim", p.kdim, "FGMRES restart size.");
   r.ReadEnum(solver, "tolerance_reference", p.tolerance_reference,
   {
      {"initial_residual", ToleranceReference::InitialResidual},
      {"rhs", ToleranceReference::Rhs},
      {"step", ToleranceReference::Step}
   },
   "What solver.rtol is relative to. initial_residual: ||r|| <= rtol ||r_0|| "
   "(MFEM's; a better initial guess then saves no iterations). rhs: ||r|| <= "
   "rtol ||b||, so that solver.initial_guess pays off (loose at a small dt: "
   "||b|| holds c0 M u_n). step: ||r|| <= rtol ||b - A x_prev||, the previous "
   "solution's residual -- rtol of what the step changes, at any dt, with "
   "initial_guess project at no extra operator application.");
   r.ReadEnum(solver, "initial_guess", p.initial_guess,
   {
      {"previous", InitialGuess::Previous},
      {"extrapolate", InitialGuess::Extrapolate},
      {"project", InitialGuess::Project}
   },
   "The outer solve's initial guess. previous: the last step's solution. "
   "extrapolate: its linear extrapolation in time (one more system vector). "
   "project: the least-squares projection onto the last solver.projection_k "
   "solutions (2 projection_k system vectors). Pair with "
   "tolerance_reference: rhs.");
   r.Read(solver, "projection_k", p.projection_k,
          "initial_guess project: the most solutions kept (>= 1).");
   MFEM_VERIFY(p.projection_k >= 1, "parameters: solver.projection_k must be "
               ">= 1");
   r.Read(solver, "projection_rebuild_threshold", p.projection_rebuild_threshold,
          "initial_guess project: recompute the kept solutions' images (k "
          "operator applications) once the mass factor beta0/dt has moved by "
          "more than this fraction since they were made; until then the "
          "guess uses the older operator's images (valid, less good).");
   MFEM_VERIFY(p.projection_rebuild_threshold > 0.0, "parameters: "
               "solver.projection_rebuild_threshold must be positive");
   r.Read(solver, "print_level", p.print_level, "Solver verbosity (-1 = quiet).");
   r.Declare(solver, "schur", "enum", "cc", "cc | mass | laplacian_legacy",
             "Pressure Schur block: Cahouet-Chabard, scaled pressure mass, or the "
             "legacy Laplacian CC (comparison only).");
   if (solver.Has("schur"))
   {
      const std::string sm = solver.Get("schur").as<std::string>();
      if (sm == "mass") { p.schur = SchurBlockType::Mass; }
      else if (sm == "cc")
      {
         p.schur = SchurBlockType::CahouetChabard;
         p.cc.schur_model = SchurModel::ConsistentBMB;
      }
      else if (sm == "laplacian_legacy")
      {
         p.schur = SchurBlockType::CahouetChabard;
         p.cc.schur_model = SchurModel::LaplacianLegacy;
      }
      else
      {
         MFEM_ABORT("parameters: unknown solver.schur '" << sm
                    << "' (cc|mass|laplacian_legacy)");
      }
   }
   r.ReadEnum(solver, "a_pc", p.cc.a_pc,
   {
      {"jacobi_pcg", APC::JacobiPCG}, {"jacobi_chebyshev", APC::JacobiChebyshev},
      {"loramg", APC::LORAMG}
   },
   "Velocity-block preconditioner (Cahouet-Chabard path): Jacobi-PCG, "
   "Jacobi-Chebyshev, or one LOR-AMG V-cycle (best when viscous-dominated).");
   r.ReadEnum(solver, "a_pcg_pc", p.cc.a_pcg_pc,
   {
      {"auto", APcgPC::Auto}, {"jacobi", APcgPC::Jacobi},
      {"pbj", APcgPC::PointBlockJacobi}
   },
   "jacobi_pcg: what preconditions the inner CG. jacobi: the diagonal. pbj: "
   "point-block Jacobi, the dim x dim block at each velocity node, which "
   "holds the grad-div term's coupling of the components. auto: pbj when "
   "grad-div is on, jacobi otherwise.");
   r.Read(solver, "schur_grad_div", p.cc.schur_grad_div,
          "Cahouet-Chabard: put the grad-div coefficient gamma in the Schur "
          "preconditioner's pressure-mass term (the mass weighted by "
          "1/(nu + gamma) instead of nu M_p^-1).");
   r.Read(solver, "a_pcg_rtol", p.cc.a_pcg_rtol,
          "jacobi_pcg: inner CG tolerance.");
   r.Read(solver, "a_pcg_max_iter", p.cc.a_pcg_max_iter,
          "jacobi_pcg: inner CG iteration cap.");
   r.ReadEnum(solver, "preconditioner", p.velocity_prec,
   {
      {"jacobi", VelocityPreconditioner::Jacobi},
      {"loramg", VelocityPreconditioner::LORAMG},
      {"lor_amg", VelocityPreconditioner::LORAMG},
      {"amg", VelocityPreconditioner::LORAMG},
      {"boomer_amg", VelocityPreconditioner::LORAMG}
   },
   "Velocity-block preconditioner on the mass Schur path.");
   r.ReadEnum(solver, "block_shape", p.cc.block_shape,
   {
      {"upper", BlockPCShape::UpperTri}, {"lower", BlockPCShape::LowerTri},
      {"diag", BlockPCShape::Diag}
   },
   "Block preconditioner shape.");
   r.Read(solver, "n_inner", p.cc.n_inner,
          "Cahouet-Chabard: fixed inner CG iterations on the pressure Poisson block.");
   r.Read(solver, "lp_strong_threshold", p.cc.lp_strong_threshold,
          "Pressure LOR-AMG: BoomerAMG strength threshold (< 0: 0.25; until "
          "2026-10-24 0.1 in 2D, which took 1-21 % more iterations). On a GPU "
          "(PMIS coarsening) 0.5 and 0.6 gave LARGER hierarchies than 0.25 "
          "(Taylor-Green Q7, 2026-10-16).");
   r.Read(solver, "lp_agg_levels", p.cc.lp_agg_levels,
          "Pressure LOR-AMG: levels of aggressive coarsening (0 = none).");
   r.Read(solver, "lp_print_level", p.cc.lp_print_level,
          "Pressure LOR-AMG: hypre's setup print level (1 prints the grid and "
          "operator complexities).");
   r.Read(solver, "lp_vcycles", p.cc.lp_vcycles,
          "Cahouet-Chabard: LOR-AMG V-cycles preconditioning the inner CG.");
   r.ReadEnum(solver, "pc_quadrature", p.cc.pc_quadrature,
   {
      {"inherit", PcQuadrature::Inherit},
      {"gll_collocated", PcQuadrature::GllCollocated}
   },
   "Quadrature of the preconditioner's operators.");
   r.Read(solver, "amg_reuse", p.amg_reuse,
          "Freeze the LOR-AMG hierarchy across dt changes.");
   r.ReadEnum(solver, "rotation_pc", p.rotation_pc,
   {
      {"symmetric", RotationVelocityPC::Symmetric},
      {"pbj_only", RotationVelocityPC::PbjOnly},
      {"pbj_krylov", RotationVelocityPC::PbjKrylov}
   },
   "Rotational form: velocity preconditioner (pbj_krylov recommended).");
   r.Read(solver, "rotation_lor", p.rotation_in_lor,
          "Rotational form: put the rotation term into LOR-AMG (measured not to pay off).");
   r.Read(solver, "rotation_log_interval", p.rotation_log_interval,
          "Rotational form: log rotation-number statistics every N steps (0 = off).");
   {
      using RSP = RotationalSchurPreconditioner;
      RSP::Options& o = p.rotation_schur;
      const std::initializer_list<std::pair<const char*, RSP::Mode>> modes =
      {{"cc", RSP::Mode::CahouetChabard}, {"tensor", RSP::Mode::Tensor}, {"auto", RSP::Mode::Auto}};
      // Either a mode name, or a map with the mode and its switch options.
      r.Declare(solver, "rotation_schur", "enum or map", "cc", "cc | tensor | auto",
                "Rotational form: Schur preconditioner (a mode, or a map with the "
                "keys below).");
      const DeckSection rs = r.Section(solver, "rotation_schur",
                                       "Rotation-aware Schur preconditioner options.");
      if (solver.Has("rotation_schur") && solver.Get("rotation_schur").IsScalar())
      {
         const std::string m = solver.Get("rotation_schur").as<std::string>();
         bool found = false;
         for (const auto& n : modes)
         {
            if (m == n.first) { o.mode = n.second; found = true; }
         }
         MFEM_VERIFY(found, "parameters: unknown solver.rotation_schur '" << m
                     << "' (cc|tensor|auto)");
      }
      r.ReadEnum(rs, "mode", o.mode, modes, "Schur mode.");
      r.ReadEnum(rs, "criterion", o.criterion,
      {
         {"max_mu", RSP::Criterion::MaxMu},
         {"volume_fraction", RSP::Criterion::VolumeFraction}
      },
      "auto: switch on the maximum rotation number or the volume fraction above it.");
      r.Read(rs, "mu_on", o.mu_on,
             "auto: switch to tensor above this rotation number.");
      r.Read(rs, "mu_off", o.mu_off, "auto: switch back below this rotation number.");
      r.Read(rs, "vol_on", o.vol_on, "auto (volume_fraction): switch-on fraction.");
      r.Read(rs, "vol_off", o.vol_off,
             "auto (volume_fraction): switch-off fraction.");
      r.Read(rs, "inner_iterations", o.inner_iterations,
             "tensor: fixed inner FGMRES iterations.");
      MFEM_VERIFY(o.mu_off <= o.mu_on && o.vol_off <= o.vol_on &&
                  o.inner_iterations >= 1, "parameters: bad "
                  "solver.rotation_schur thresholds / inner_iterations");
   }
   MFEM_VERIFY(p.rotation_log_interval >= 0,
               "parameters: solver.rotation_log_interval must be >= 0");
   r.ReadEnum(solver, "outer", p.outer,
   {{"coupled", OuterMethod::Coupled}, {"schur", OuterMethod::Schur}},
   "Outer iteration. coupled: FGMRES on the velocity-pressure system with the "
   "block preconditioner. schur: flexible CG on the pressure Schur complement "
   "B A^-1 B^T (Uzawa), each operator application a velocity solve; same "
   "preconditioners and the same coupled-residual stopping rule (solver.rtol, "
   "atol, tolerance_reference), a few pressure and velocity vectors instead "
   "of the coupled Krylov basis. Needs solver.schur cc or laplacian_legacy "
   "and a symmetric momentum block (not the rotational form). initial_guess "
   "project then projects the pressure only.");
   r.Read(solver, "log_interval", p.solver_log_interval,
          "Write the per-step solver log (<name>_solver.csv: iterations, inner "
          "work, timings, final coupled residual, device memory) every N steps "
          "(0 = off).");
   MFEM_VERIFY(p.solver_log_interval >= 0,
               "parameters: solver.log_interval must be >= 0");
   {
      SchurSolveOptions& o = p.uzawa;
      const DeckSection uz = r.Section(solver, "uzawa",
                                       "Schur complement (Uzawa) outer method.");
      r.ReadEnum(uz, "inner_tolerance", o.inner,
      {
         {"relaxed", InnerTolerance::Relaxed}, {"tight", InnerTolerance::Tight},
         {"loose", InnerTolerance::Loose}
      },
      "outer schur: the velocity solve inside each Schur application. relaxed: "
      "min(eps_max, max(eps_tight, relax_c tol / ||r||)). tight: eps_tight. "
      "loose: eps_loose.");
      r.Read(uz, "eps_tight", o.eps_tight,
             "outer schur: tight inner relative tolerance (relaxed: the floor).");
      r.Read(uz, "eps_loose", o.eps_loose,
             "outer schur: loose inner relative tolerance.");
      r.Read(uz, "eps_max", o.eps_max,
             "outer schur, relaxed: the loosest inner relative tolerance.");
      r.Read(uz, "relax_c", o.relax_c,
             "outer schur, relaxed: the constant c of the schedule.");
      r.Read(uz, "inner_max_iter", o.inner_max_iter,
             "outer schur: iteration cap of each velocity solve.");
      r.Read(uz, "max_cycles", o.max_cycles,
             "outer schur: CG cycles, each ended by a velocity solve and a "
             "true pressure-residual check that restarts the iteration if the "
             "residual drifted above the tolerance.");
      r.Read(uz, "history", o.history,
             "outer schur: record every iteration (recurrence residual, inner "
             "tolerance and iterations, coupled residual of the iterate: one "
             "momentum application each) for solver.log_interval.");
      MFEM_VERIFY(o.max_cycles >= 1 && o.inner_max_iter >= 1 &&
                  o.eps_tight > 0.0 && o.eps_tight <= o.eps_max &&
                  o.eps_loose > 0.0 && o.relax_c > 0.0,
                  "parameters: bad solver.uzawa options");
   }
   MFEM_VERIFY(p.outer == OuterMethod::Coupled ||
               p.schur == SchurBlockType::CahouetChabard,
               "parameters: solver.outer schur needs solver.schur cc or "
               "laplacian_legacy");
   MFEM_VERIFY(p.outer == OuterMethod::Coupled ||
               p.equation != Equation::NavierStokes ||
               p.convective_form != ConvectiveForm::Rotational,
               "parameters: solver.outer schur needs a symmetric momentum "
               "block: not with physics.convective_form rotational (use "
               "solver.outer: coupled)");

   // Boundary-condition groups: topology + type only (fields are bound in the
   // driver by group name). A selector token is an attribute integer if it
   // parses fully as one, otherwise a box face name.
   r.Declare(root, "boundary_conditions", "list", "[]", "",
             "Boundary groups, each {select: [names or attributes], type: no_slip | "
             "outflow | velocity | velocity_dirichlet, ...}; a solid (equation "
             "linear_elasticity) takes type fixed | displacement | traction | free "
             "instead, displacement and traction with value: [x, y(, z)] (a "
             "traction is sigma n, force per unit area); a displacement may "
             "instead give expression: one string per component in x, y, z, t "
             "(+ - * / ^, sin, cos, exp, sqrt, abs, min, max, ..., pi), with "
             "optional parameters: {name: value} usable in it. equation "
             "mesh_motion takes fixed | displacement. Names: box faces xmin, "
             "xmax, ymin, ymax, zmin, zmax; the geometry's boundary names; or all. "
             "type velocity takes value: [u, v] (constant), or profile: parabolic "
             "with u_max and height (u_x = 4 u_max y (height - y) / height^2; in 3D "
             "times 4 z (width - z) / width^2, width defaulting to height), or (3D) "
             "profile: pipe with u_mean and radius R, optionally center (a point "
             "on the axis, default the origin) and axis (the flow direction, "
             "default [0, 0, 1]): Poiseuille flow 2 u_mean (1 - (r/R)^2) along the "
             "axis, plus with perturbation: eps (default 0) six travelling "
             "azimuthal modes in the axial component, k = 1..6 with azimuthal "
             "number 1 + (k - 1) mod 3, frequency k f / 6 (f = "
             "perturbation_frequency, default 1), radial shape (r/R)^m (1 - "
             "(r/R)^2) scaled to peak 1, each of amplitude eps u_mean / sqrt(6), "
             "phases from perturbation_seed (default 1); they carry no net flux. "
             "A pipe's mean profile may be measured instead of the parabola: "
             "mean_profile: [[r/R, value], ...] from [0, v0] to [1, 0], linear "
             "between the rows, the values relative (it is scaled to the flux "
             "u_mean pi R^2). Synthetic turbulence on a pipe inflow: "
             "turbulence_intensity: I (default 0, none), the RMS of each "
             "velocity component over u_mean, times 1 - (r/R)^8 (zero at the "
             "wall), or as a table [[r/R, I], ...] ending at [1, 0]; "
             "turbulence_length: L (default radius / 4), the two-point "
             "correlation being exp(-r^2 / (2 L^2)); turbulence_modes: N "
             "(default 32) Fourier modes, each a plane wave of all three "
             "components carried along the axis at u_mean, its wave vector "
             "normal with standard deviation 1 / L per component; "
             "turbulence_seed (default 1). The turbulence carries no net flux "
             "and costs 2 N separable terms. "
             "Both kinds of velocity take, "
             "optionally, time_profile: ramp | sine with time_scale T (ramp: "
             "sin^2(pi t / 2T) for t < T; sine: sin(pi t / T)). velocity_dirichlet "
             "takes its field from Python or C++ by the group name. A flow "
             "boundary may move (the ALE fluid, docs/ale_fluid.md): motion: "
             "one string per component, its mesh displacement in the "
             "reference x, y, z and t, with parameters as for expression; a "
             "moving no_slip wall takes u = w (the mesh velocity), boundaries "
             "without motion keep their mesh in place, and the interior follows "
             "by the model of section mesh_motion, at every step. Every real "
             "boundary needs exactly one group when run by run_case.");
   if (root.Has("boundary_conditions"))
   {
      const YAML::Node bcs = root.Get("boundary_conditions");
      MFEM_VERIFY(bcs.IsSequence(),
                  "parameters: 'boundary_conditions' must be a sequence");
      auto add_token = [](const std::string & tok, BcSpec & s)
      {
         try
         {
            std::size_t pos = 0;
            const int a = std::stoi(tok, &pos);
            if (pos == tok.size()) { s.attributes.push_back(a); return; }
         }
         catch (...) { /* not an int -> a face name */ }
         if (tok == "all") { s.select_all = true; }
         else { s.faces.push_back(tok); }
      };
      for (const auto& e : bcs)
      {
         static const std::set<std::string> entry_keys =
         {
            "group", "type", "select", "value", "profile", "u_max", "height",
            "width", "u_mean", "radius", "center", "axis", "perturbation",
            "perturbation_frequency", "perturbation_seed", "mean_profile",
            "turbulence_intensity", "turbulence_length", "turbulence_modes",
            "turbulence_seed", "time_profile", "time_scale", "expression",
            "parameters", "motion"
         };
         for (const auto& kv : e)
         {
            const std::string k = kv.first.as<std::string>();
            MFEM_VERIFY(entry_keys.count(k), "parameters: unknown "
                        "boundary_conditions key '" << k << "' (group, type, "
                        "select, value, profile, u_max, height, width, u_mean, "
                        "radius, center, axis, perturbation, "
                        "perturbation_frequency, perturbation_seed, mean_profile, "
                        "turbulence_intensity, turbulence_length, "
                        "turbulence_modes, turbulence_seed, time_profile, "
                        "time_scale, expression, parameters, motion)");
         }
         BcSpec s;
         if (e["group"]) { s.group = e["group"].as<std::string>(); }
         MFEM_VERIFY(e["type"], "parameters: a boundary_conditions entry needs 'type'");
         const std::string ty = e["type"].as<std::string>();
         if (ty == "outflow") { s.type = BcType::Outflow; }
         else if (ty == "no_slip") { s.type = BcType::NoSlip; }
         else if (ty == "velocity") { s.type = BcType::Velocity; }
         else if (ty == "fixed") { s.type = BcType::Fixed; }
         else if (ty == "displacement") { s.type = BcType::Displacement; }
         else if (ty == "traction") { s.type = BcType::Traction; }
         else if (ty == "free") { s.type = BcType::Free; }
         else if (ty == "interface") { s.type = BcType::Interface; }
         else
         {
            MFEM_VERIFY(ty == "velocity_dirichlet",
                        "parameters: unknown boundary type '" << ty
                        << "' (no_slip|outflow|velocity|velocity_dirichlet|"
                        "interface; solid: fixed|displacement|traction|free)");
            s.type = BcType::VelocityDirichlet;
         }
         const bool by_expression = s.type == BcType::Displacement &&
                                    e["expression"];
         const bool flow_type = s.type == BcType::Outflow ||
                                s.type == BcType::NoSlip ||
                                s.type == BcType::Velocity ||
                                s.type == BcType::VelocityDirichlet;
         MFEM_VERIFY(!e["motion"] || flow_type, "parameters: boundary key "
                     "'motion' is for a flow boundary (no_slip, outflow, "
                     "velocity, velocity_dirichlet); a mesh_motion deck moves "
                     "a boundary with type displacement");
         const bool moves = flow_type && e["motion"];
         MFEM_VERIFY(by_expression || !e["expression"],
                     "parameters: boundary key 'expression' needs type "
                     "displacement (a moving flow boundary takes 'motion')");
         MFEM_VERIFY(by_expression || moves || !e["parameters"],
                     "parameters: boundary key 'parameters' needs "
                     "'expression' or 'motion'");
         if (by_expression || moves)
         {
            const YAML::Node ex = by_expression ? e["expression"] : e["motion"];
            const char* what = by_expression ? "displacement expression" :
                               "boundary motion";
            MFEM_VERIFY(!by_expression || !e["value"], "parameters: a "
                        "displacement boundary takes value or expression, not "
                        "both");
            MFEM_VERIFY(ex.IsSequence() &&
                        static_cast<int>(ex.size()) == p.mesh.dim,
                        "parameters: a " << what << " needs one string per "
                        "component (" << p.mesh.dim << ")");
            std::vector<std::string>& dst = by_expression ? s.expression :
                                            s.motion;
            for (const auto& c : ex) { dst.push_back(c.as<std::string>()); }
            if (e["parameters"])
            {
               MFEM_VERIFY(e["parameters"].IsMap(), "parameters: a boundary's "
                           "parameters must be a map {name: value}");
               for (const auto& kv : e["parameters"])
               {
                  s.expression_parameters[kv.first.as<std::string>()] =
                     kv.second.as<double>();
               }
            }
            try
            {
               VectorExpression check(by_expression ? s.expression : s.motion,
                                      s.expression_parameters);
            }
            catch (const std::invalid_argument& err)
            {
               MFEM_ABORT("parameters: boundary_conditions: " << err.what());
            }
         }
         if (by_expression)
         {
            for (const char* k :
                 {"profile", "u_max", "height", "width", "u_mean", "radius",
                  "center", "axis", "perturbation", "perturbation_frequency",
                  "perturbation_seed", "mean_profile", "turbulence_intensity",
                  "turbulence_length", "turbulence_modes", "turbulence_seed",
                  "time_profile", "time_scale"
                 })
            {
               MFEM_VERIFY(!e[k], "parameters: boundary key '" << k
                           << "' needs type velocity");
            }
         }
         else if (s.type == BcType::Displacement || s.type == BcType::Traction)
         {
            MFEM_VERIFY(e["value"] && e["value"].IsSequence() &&
                        static_cast<int>(e["value"].size()) == p.mesh.dim,
                        "parameters: a " << ty << " boundary needs value: a "
                        "list of " << p.mesh.dim << " components"
                        << (s.type == BcType::Displacement ?
                            " (or expression: one string per component)" : ""));
            for (int d = 0; d < p.mesh.dim; ++d)
            {
               s.value[d] = e["value"][d].as<double>();
            }
            for (const char* k :
                 {"profile", "u_max", "height", "width", "u_mean", "radius",
                  "center", "axis", "perturbation", "perturbation_frequency",
                  "perturbation_seed", "mean_profile", "turbulence_intensity",
                  "turbulence_length", "turbulence_modes", "turbulence_seed",
                  "time_profile", "time_scale"
                 })
            {
               MFEM_VERIFY(!e[k], "parameters: boundary key '" << k
                           << "' needs type velocity");
            }
         }
         else if (s.type == BcType::Velocity)
         {
            const std::string prof = e["profile"] ? e["profile"].as<std::string>()
                                     : std::string("constant");
            if (prof == "constant")
            {
               s.profile = BcProfile::Constant;
               MFEM_VERIFY(e["value"] && e["value"].IsSequence() &&
                           static_cast<int>(e["value"].size()) == p.mesh.dim,
                           "parameters: a constant velocity boundary needs value: "
                           "a list of " << p.mesh.dim << " components");
               for (int d = 0; d < p.mesh.dim; ++d)
               {
                  s.value[d] = e["value"][d].as<double>();
               }
            }
            else if (prof == "parabolic")
            {
               s.profile = BcProfile::Parabolic;
               MFEM_VERIFY(e["u_max"] && e["height"], "parameters: profile "
                           "parabolic needs u_max and height");
               s.u_max = e["u_max"].as<double>();
               s.height = e["height"].as<double>();
               if (e["width"]) { s.width = e["width"].as<double>(); }
            }
            else if (prof == "pipe")
            {
               s.profile = BcProfile::Pipe;
               MFEM_VERIFY(p.mesh.dim == 3, "parameters: profile pipe is 3D");
               MFEM_VERIFY(e["u_mean"] && e["radius"], "parameters: profile "
                           "pipe needs u_mean and radius");
               s.u_mean = e["u_mean"].as<double>();
               s.radius = e["radius"].as<double>();
               MFEM_VERIFY(s.radius > 0.0, "parameters: pipe radius must be > 0");
               auto point = [&](const char* k, std::array<double, 3>& dst)
               {
                  if (!e[k]) { return; }
                  MFEM_VERIFY(e[k].IsSequence() && e[k].size() == 3,
                              "parameters: pipe " << k << " needs 3 components");
                  for (int d = 0; d < 3; ++d) { dst[d] = e[k][d].as<double>(); }
               };
               point("center", s.center);
               point("axis", s.axis);
               const double an = std::sqrt(s.axis[0] * s.axis[0] +
                                           s.axis[1] * s.axis[1] +
                                           s.axis[2] * s.axis[2]);
               MFEM_VERIFY(an > 0.0, "parameters: pipe axis must be nonzero");
               if (e["perturbation"])
               {
                  s.perturbation = e["perturbation"].as<double>();
               }
               if (e["perturbation_frequency"])
               {
                  s.perturbation_frequency =
                     e["perturbation_frequency"].as<double>();
               }
               if (e["perturbation_seed"])
               {
                  s.perturbation_seed = e["perturbation_seed"].as<int>();
               }
               MFEM_VERIFY(s.perturbation >= 0.0 &&
                           s.perturbation_frequency >= 0.0, "parameters: pipe "
                           "perturbation and perturbation_frequency must be >= 0");
               // A table over the radius: rows [r/R, value], r/R ascending
               // from 0 to 1, values >= 0 and 0 at the wall.
               auto table = [&](const char* k,
                                std::vector<std::array<double, 2>>& dst)
               {
                  const YAML::Node t = e[k];
                  MFEM_VERIFY(t.IsSequence() && t.size() >= 2, "parameters: "
                              "pipe " << k << " needs a list of at least two "
                              "rows [r/R, value]");
                  for (const auto& row : t)
                  {
                     MFEM_VERIFY(row.IsSequence() && row.size() == 2,
                                 "parameters: every row of pipe " << k
                                 << " is [r/R, value]");
                     dst.push_back({row[0].as<double>(), row[1].as<double>()});
                  }
                  bool ok = dst.front()[0] == 0.0 && dst.back()[0] == 1.0 &&
                            dst.back()[1] == 0.0;
                  bool positive = false;
                  for (std::size_t i = 0; i < dst.size(); ++i)
                  {
                     ok = ok && dst[i][1] >= 0.0 &&
                          (i == 0 || dst[i][0] > dst[i - 1][0]);
                     positive = positive || dst[i][1] > 0.0;
                  }
                  MFEM_VERIFY(ok && positive, "parameters: pipe " << k
                              << " needs r/R ascending from 0 to 1, values "
                              ">= 0 (one of them > 0) and the value 0 at "
                              "r/R = 1 (the wall)");
               };
               if (e["mean_profile"]) { table("mean_profile", s.mean_profile); }
               if (e["turbulence_intensity"])
               {
                  if (e["turbulence_intensity"].IsSequence())
                  {
                     table("turbulence_intensity", s.turbulence_profile);
                  }
                  else
                  {
                     s.turbulence_intensity =
                        e["turbulence_intensity"].as<double>();
                  }
               }
               if (e["turbulence_length"])
               {
                  s.turbulence_length = e["turbulence_length"].as<double>();
               }
               if (e["turbulence_modes"])
               {
                  s.turbulence_modes = e["turbulence_modes"].as<int>();
               }
               if (e["turbulence_seed"])
               {
                  s.turbulence_seed = e["turbulence_seed"].as<int>();
               }
               MFEM_VERIFY(s.turbulence_intensity >= 0.0 &&
                           s.turbulence_length >= 0.0 &&
                           s.turbulence_modes >= 1 && s.turbulence_modes <= 256,
                           "parameters: pipe turbulence_intensity and "
                           "turbulence_length must be >= 0 and turbulence_modes "
                           "from 1 to 256");
            }
            else
            {
               MFEM_ABORT("parameters: unknown boundary profile '" << prof
                          << "' (constant|parabolic|pipe)");
            }
            if (s.profile != BcProfile::Pipe)
            {
               for (const char* k :
                    {"u_mean", "radius", "center", "axis", "perturbation",
                     "perturbation_frequency", "perturbation_seed",
                     "mean_profile", "turbulence_intensity",
                     "turbulence_length", "turbulence_modes", "turbulence_seed"
                    })
               {
                  MFEM_VERIFY(!e[k], "parameters: boundary key '" << k
                              << "' needs profile pipe");
               }
            }
            if (e["time_profile"])
            {
               const std::string tp = e["time_profile"].as<std::string>();
               if (tp == "constant") { s.time_profile = BcTimeProfile::Constant; }
               else if (tp == "ramp") { s.time_profile = BcTimeProfile::Ramp; }
               else if (tp == "sine") { s.time_profile = BcTimeProfile::Sine; }
               else
               {
                  MFEM_ABORT("parameters: unknown boundary time_profile '" << tp
                             << "' (constant|ramp|sine)");
               }
            }
            if (e["time_scale"]) { s.time_scale = e["time_scale"].as<double>(); }
            MFEM_VERIFY(s.time_scale > 0.0, "parameters: time_scale must be > 0");
         }
         else
         {
            for (const char* k :
                 {"value", "profile", "u_max", "height", "width", "u_mean",
                  "radius", "center", "axis", "perturbation",
                  "perturbation_frequency", "perturbation_seed", "mean_profile",
                  "turbulence_intensity", "turbulence_length",
                  "turbulence_modes", "turbulence_seed", "time_profile",
                  "time_scale"
                 })
            {
               MFEM_VERIFY(!e[k], "parameters: boundary key '" << k
                           << "' needs type velocity");
            }
         }
         const YAML::Node sel = e["select"];
         MFEM_VERIFY(sel, "parameters: a boundary_conditions entry needs 'select'");
         if (sel.IsSequence())
         {
            for (const auto& x : sel) { add_token(x.as<std::string>(), s); }
         }
         else { add_token(sel.as<std::string>(), s); }
         p.boundary_conditions.push_back(std::move(s));
      }
   }
   for (const BcSpec& s : p.boundary_conditions)
   {
      p.moving_mesh = p.moving_mesh || !s.motion.empty() ||
                      s.type == BcType::Interface;
   }

   const DeckSection output = r.Section(root, "output",
                                        "ParaView output and diagnostics.");
   r.Read(output, "enabled", p.output.enabled, "Write ParaView output.");
   r.Read(output, "path", p.output.path, "Output directory prefix.");
   r.Read(output, "name", p.output.name, "Collection name.");
   r.Read(output, "interval", p.output.interval, "Write every N accepted steps.");
   r.Read(output, "diagnostics", p.output.diagnostics,
          "Log t, kinetic energy (1/2 int |u|^2), dissipation (nu int |grad u|^2) "
          "and ||div u|| to <path>/<name>_diagnostics.csv every interval steps "
          "(independent of enabled; appended on restart).");
   r.Read(output, "progress", p.output.progress,
          "Print a progress line every this many time units (0 = never): t, dt "
          "and its range, CFL and where it peaks, forces, iterations, cells, wall "
          "time, ETA.");
   r.Read(output, "history", p.output.history,
          "Write a per-step <path>/<name>_history.csv (t, dt, c_d, c_l, "
          "iterations, OIFS substeps, cells, step wall time, velocity-block "
          "inner iterations, inner solves at their cap).");
   r.ReadEnum(output, "profile", p.output.profile,
   {
      {"off", ProfileOutput::Off}, {"wall", ProfileOutput::Wall},
      {"sync", ProfileOutput::Sync}
   },
   "Where the run's time went: at the end, apps/run_case writes the profiler's "
   "region tree (calls, inclusive and exclusive wall seconds, max and min over "
   "the ranks) to <path>/<name>_profile.csv and its top levels to the summary. "
   "wall: plain wall time; on a GPU, asynchronous kernels are charged to the "
   "region that next waits for the device. sync: wait for the device at every "
   "region boundary, so GPU time is charged where it is spent (slower: for "
   "profiling runs). off: neither.");

   const DeckSection amr = r.Section(root, "amr",
                                     "Adaptive mesh refinement (and, with derefine, "
                                     "coarsening).");
   r.Read(amr, "enabled", p.amr.enabled,
          "Turn AMR on (the mesh becomes nonconforming).");
   r.Read(amr, "interval", p.amr.interval, "Adapt every N accepted steps.");
   r.Read(amr, "initial_passes", p.amr.initial_passes,
          "Refinement passes on the initial condition.");
   r.Read(amr, "passes_per_event", p.amr.passes_per_event,
          "Refinement passes per adaptation event.");
   r.Read(amr, "anisotropic", p.amr.anisotropic,
          "Split only the directions with large gradients.");
   r.Read(amr, "aniso_ratio", p.amr.aniso_ratio,
          "Anisotropic: split direction d if its gradient >= ratio * the largest.");
   r.ReadEnum(amr, "threshold_mode", p.amr.threshold_mode,
   {{"relative", AmrThreshold::Relative}, {"absolute", AmrThreshold::Absolute}},
   "Mark where the indicator >= theta * its max (relative) or >= tolerance (absolute).");
   r.Read(amr, "theta", p.amr.theta, "Relative marking fraction.");
   r.Read(amr, "tolerance", p.amr.tolerance,
          "Absolute marking threshold (velocity units).");
   r.Read(amr, "min_size", p.amr.min_size,
          "Do not split below this element extent.");
   r.Read(amr, "max_elements", p.amr.max_elements, "Element cap (0 = none).");
   r.Read(amr, "nc_limit", p.amr.nc_limit,
          "Maximum hanging-node level difference.");
   r.Read(amr, "rebalance", p.amr.rebalance,
          "Rebalance the partition after refining.");
   r.Read(amr, "project_history", p.amr.project_history,
          "Divergence-free projection of the time history after an event.");
   r.Read(amr, "derefine", p.amr.derefine,
          "Also coarsen: after the refinement passes, merge sibling families "
          "whose merged indicator would stay below derefine_fraction times the "
          "refinement threshold. Every history level becomes its L2 projection "
          "onto the coarse space (3D: isotropic refinement only).");
   r.Read(amr, "derefine_fraction", p.amr.derefine_fraction,
          "Coarsening hysteresis: merge when twice the children's largest "
          "indicator is below this fraction of the refinement threshold.");
   r.Read(amr, "write_indicator", p.amr.write_indicator,
          "Write the refinement indicator with the output.");
   r.Read(amr, "every_time", p.amr.every_time,
          "Adapt every this many time units instead of every interval steps "
          "(0 = step-based); use it with CFL-controlled steps.");
   r.Read(amr, "start_time", p.amr.start_time,
          "Time-based events only from this time on (spin up on the coarse mesh).");
   r.Read(amr, "end_time", p.amr.end_time,
          "Time-based events only up to this time (0 = no end).");
   r.Read(amr, "first_event_passes", p.amr.first_event_passes,
          "Refinement passes at the first time-based event (stops when a pass "
          "changes nothing).");

   const DeckSection forces = r.Section(root, "forces",
                                        "Lift and drag on a body (John's volume "
                                        "integral of the momentum residual).");
   r.Read(forces, "enabled", p.forces.enabled, "Compute forces.");
   r.Read(forces, "attributes", p.forces.attributes,
          "Boundary attributes of the body.");
   r.Declare(forces, "boundaries", "string list", "[]", "",
             "The body by boundary name (e.g. [body], [cylinder], [ymin]); "
             "alternative to attributes.");
   if (forces.Has("boundaries"))
   {
      p.forces.boundaries = forces.Get("boundaries").as<std::vector<std::string>>();
   }
   r.Read(forces, "reference_velocity", p.forces.reference_velocity,
          "U in C = 2F / (rho U^2 A).");
   r.Read(forces, "reference_area", p.forces.reference_area,
          "A in C = 2F / (rho U^2 A) (a length in 2D).");
   r.Read(forces, "interval", p.forces.interval,
          "Log to <path>/<name>_forces.csv every N steps (0 = no log).");
   r.Read(forces, "statistics", p.forces.statistics,
          "Evaluate the coefficients every step; the run summary reports final "
          "values, maxima and averages over shedding periods (mean C_D, mean and "
          "rms C_L, Strouhal number = reference_area / (reference_velocity "
          "period) in 2D).");
   r.Read(forces, "average_periods", p.forces.average_periods,
          "Shedding periods (the last ones) the averages cover.");

   const DeckSection chk = r.Section(root, "checkpoint", "Rolling checkpoints.");
   r.Read(chk, "enabled", p.checkpoint.enabled, "Write rolling checkpoints.");
   r.Read(chk, "path", p.checkpoint.path,
          "Checkpoint directory (overwritten each time).");
   r.Read(chk, "interval", p.checkpoint.interval, "Write every N accepted steps.");
   r.Read(chk, "at_time", p.checkpoint.at_time,
          "Also write one checkpoint once t >= at_time, to branch runs from "
          "(0 = off; independent of enabled).");

   const DeckSection probes = r.Section(root, "probes",
                                        "Point values reported in the run summary.");
   r.Declare(probes, "pressure_difference", "two points", "[]", "",
             "[[x1, y1], [x2, y2]]: the summary reports p(x1) - p(x2) at the end "
             "(e.g. the DFG benchmark's front-back pressure difference).");
   if (probes.Has("pressure_difference"))
   {
      const YAML::Node pts = probes.Get("pressure_difference");
      MFEM_VERIFY(pts.IsSequence() && pts.size() == 2, "parameters: "
                  "probes.pressure_difference needs two points");
      for (const auto& pt : pts)
      {
         MFEM_VERIFY(pt.IsSequence() && static_cast<int>(pt.size()) == p.mesh.dim,
                     "parameters: a probe point needs " << p.mesh.dim
                     << " coordinates");
         std::array<double, 3> x = {0.0, 0.0, 0.0};
         for (int d = 0; d < p.mesh.dim; ++d) { x[d] = pt[d].as<double>(); }
         p.probes.pressure_difference.push_back(x);
      }
   }

   const DeckSection ref = r.Section(root, "reference",
                                     "Benchmark values the run summary compares "
                                     "against (relative errors; absolute for times).");
   ReferenceValues& rv = p.reference;
   r.Read(ref, "cd", rv.cd, "Final drag coefficient.");
   r.Read(ref, "cl", rv.cl, "Final lift coefficient.");
   r.Read(ref, "cd_mean", rv.cd_mean, "Period-mean drag coefficient.");
   r.Read(ref, "cl_mean", rv.cl_mean, "Period-mean lift coefficient.");
   r.Read(ref, "cl_rms", rv.cl_rms, "Period-rms lift coefficient.");
   r.Read(ref, "strouhal", rv.strouhal, "Strouhal number.");
   r.Read(ref, "cd_max", rv.cd_max, "Maximum drag coefficient.");
   r.Read(ref, "t_cd_max", rv.t_cd_max, "Time of the maximum drag.");
   r.Read(ref, "cl_max", rv.cl_max, "Maximum lift coefficient.");
   r.Read(ref, "t_cl_max", rv.t_cl_max, "Time of the maximum lift.");
   r.Read(ref, "pressure_difference", rv.pressure_difference,
          "The pressure-difference probe's value.");
   r.Read(ref, "re_tau", rv.re_tau,
          "Channel: Re_tau from the time-averaged wall shear stress.");
   r.Read(ref, "displacement_x", rv.displacement_x,
          "FSI: the x displacement of the solid's probe (solid.probe) at the "
          "end of the run.");
   r.Read(ref, "displacement_y", rv.displacement_y,
          "FSI: its y displacement.");

   ElasticityParameters& sp = p.solid;
   const DeckSection solid = r.Section(root, "solid",
                                       "The solid of equations linear_elasticity "
                                       "(small strains) and hyperelasticity "
                                       "(large deformation, dead loads): "
                                       "isotropic and homogeneous, "
                                       "displacement-only on the reference "
                                       "configuration (docs/elasticity.md, "
                                       "docs/hyperelasticity.md). Units are the "
                                       "deck's own, consistent ones.");
   r.Read(solid, "youngs_modulus", sp.youngs_modulus, "Young's modulus E.");
   r.Read(solid, "poisson_ratio", sp.poisson_ratio,
          "Poisson's ratio (-1 < nu < 1/2). A displacement-only discretization "
          "locks as nu -> 1/2; high orders delay it.");
   r.ReadEnum(solid, "plane", sp.plane,
   {{"strain", PlaneModel::Strain}, {"stress", PlaneModel::Stress}},
   "2D model: plane strain, or plane stress (lambda* = 2 lambda mu / (lambda + "
   "2 mu)). Ignored in 3D.");
   r.Read(solid, "order", sp.order,
          "Displacement polynomial order; <= 0: discretization.order_u, so the "
          "solid matches the fluid's velocity at a future interface.");
   r.ReadArray(solid, "body_force", sp.body_force, p.mesh.dim,
               "A constant body force per unit volume.");
   r.Read(solid, "rtol", sp.rtol,
          "CG relative tolerance (hyperelasticity: of each Newton correction).");
   r.Read(solid, "atol", sp.atol, "CG absolute tolerance.");
   r.Read(solid, "max_iter", sp.max_iter, "CG iteration cap.");
   r.ReadEnum(solid, "preconditioner", sp.preconditioner,
   {{"loramg", ElasticityPC::LorAmg}, {"jacobi", ElasticityPC::Jacobi}},
   "CG preconditioner: one BoomerAMG V-cycle (systems mode) on the low-order-"
   "refined operator, or the operator's diagonal (no setup, iterations grow "
   "with the resolution).");
   r.Declare(solid, "probe", "real[dim]", "unset", "",
             "A point whose displacement the run summary reports (e.g. the tip "
             "of a cantilever).");
   if (solid.Has("probe"))
   {
      const YAML::Node pt = solid.Get("probe");
      MFEM_VERIFY(pt.IsSequence() && static_cast<int>(pt.size()) == p.mesh.dim,
                  "parameters: solid.probe needs " << p.mesh.dim << " coordinates");
      for (int d = 0; d < p.mesh.dim; ++d) { sp.probe[d] = pt[d].as<double>(); }
      sp.has_probe = true;
   }
   r.ReadEnum(solid, "analysis", sp.analysis,
   {{"static", SolidAnalysis::Static}, {"dynamic", SolidAnalysis::Dynamic}},
   "static: one solve of K u = f. dynamic: rho u_tt + K u = f marched from rest "
   "at t = 0 to time.t_final in fixed steps of time.dt (the last one shortened "
   "to land on t_final); the loads act from t = 0.");
   r.Read(solid, "density", sp.density, "Mass density rho (dynamic analysis).");
   r.ReadEnum(solid, "time_scheme", sp.time_scheme,
   {
      {"generalized_alpha", SolidTimeScheme::GeneralizedAlpha},
      {"bdf", SolidTimeScheme::Bdf}
   },
   "Dynamic time integrator: Chung-Hulbert generalized-alpha (second order, "
   "high-frequency damping set by rho_inf), or the fluid's variable-step BDF "
   "(order bdf_order) on the first-order system (u, v), started by one "
   "trapezoidal step.");
   r.Read(solid, "bdf_order", sp.bdf_order,
          "BDF order, 2 or 3. BDF3 is not A-stable: an undamped mode with "
          "omega dt between about 0.5 and 2 grows (4 % per step at omega dt "
          "= 1), so it suits short or damped runs only; BDF2 and "
          "generalized-alpha are unconditionally stable.");
   r.Read(solid, "rho_inf", sp.rho_inf,
          "Generalized-alpha spectral radius at infinite frequency, in [0, 1]: "
          "1 is the trapezoidal rule (energy-conserving, no damping), smaller "
          "values damp the unresolved high frequencies more.");
   r.ReadEnum(solid, "model", sp.model,
   {
      {"st_venant_kirchhoff", SolidModel::StVenantKirchhoff},
      {"neo_hookean", SolidModel::NeoHookean}
   },
   "Equation hyperelasticity: the material (plane strain in 2D). St. "
   "Venant-Kirchhoff: W = lambda/2 (tr E)^2 + mu E : E, E the Green-Lagrange "
   "strain (the Turek-Hron benchmarks'). Neo-Hookean: W = mu/2 (tr C - dim) - "
   "mu ln J + lambda/2 (ln J)^2, which resists compression without bound "
   "(J -> 0) where St. Venant-Kirchhoff softens; both are the linear model at "
   "small strain.");
   r.Read(solid, "newton_rtol", sp.newton_rtol,
          "Equation hyperelasticity: a load step converges when its residual "
          "falls below newton_rtol times the largest of its first residual, its "
          "load and its Dirichlet increment's pull. The residual has a roundoff "
          "floor that grows with slenderness and refinement (1e-7 of the load "
          "on CSM1's flag at 4e4 dofs); newton_dx_rtol then decides.");
   r.Read(solid, "newton_atol", sp.newton_atol,
          "Equation hyperelasticity: Newton's absolute residual tolerance.");
   r.Read(solid, "newton_dx_rtol", sp.newton_dx_rtol,
          "Equation hyperelasticity: a load step also converges when a Newton "
          "correction's norm falls below newton_dx_rtol times the "
          "displacement's (0: off). Unlike the residual, the correction keeps "
          "falling below the residual's roundoff floor.");
   r.Read(solid, "newton_max_iter", sp.newton_max_iter,
          "Equation hyperelasticity: Newton iterations per load step.");
   r.Read(solid, "load_steps", sp.load_steps,
          "Equation hyperelasticity: the static solve ramps the body force, "
          "tractions and prescribed displacements from zero in this many "
          "equal steps.");
   r.Read(solid, "line_search", sp.line_search,
          "Equation hyperelasticity: halve a Newton step until the residual "
          "norm drops (large loads).");

   FsiParameters& fp = p.fsi;
   const DeckSection fsi = r.Section(root, "fsi", "Fluid-structure "
                                     "interaction (docs/fsi.md): the flow of "
                                     "this deck, whose boundary groups of type "
                                     "interface are the wetted surface, "
                                     "coupled with the solid of section solid "
                                     "on its own mesh, iterated in every time "
                                     "step (partitioned: fsi.coupling).");
   r.Read(fsi, "enabled", fp.enabled, "Run the coupled problem.");
   r.Declare(fsi, "solid_fixed", "string list", "[]", "",
             "Boundary names of the solid mesh held fixed (the clamp).");
   if (fsi.Has("solid_fixed"))
   {
      fp.solid_fixed = fsi.Get("solid_fixed").as<std::vector<std::string>>();
   }
   r.Declare(fsi, "solid_interface", "string list", "[]", "",
             "Boundary names of the solid mesh on the interface; empty: the "
             "names of the fluid's interface groups.");
   if (fsi.Has("solid_interface"))
   {
      fp.solid_interface =
         fsi.Get("solid_interface").as<std::vector<std::string>>();
   }
   r.Read(fsi, "fluid_density", fp.fluid_density,
          "rho_f: the traction on the solid is rho_f times the flow's "
          "kinematic traction (the flow's pressure is p / rho_f).");
   r.ReadEnum(fsi, "coupling", fp.coupling,
   {
      {"robin_neumann", FsiCoupling::RobinNeumann},
      {"dirichlet_neumann", FsiCoupling::DirichletNeumann},
      {"neumann_dirichlet", FsiCoupling::NeumannDirichlet},
      {"robin_robin", FsiCoupling::RobinRobin}
   },
   "Interface conditions. dirichlet_neumann and robin_neumann move the "
   "fluid's mesh with the solid's interface and load the solid with the "
   "fluid's traction. neumann_dirichlet loads the fluid with the solid's "
   "interface reaction and prescribes the solid's interface displacement "
   "(the one the fluid's interface velocity integrates to), iterated on "
   "that displacement. robin_robin adds a Robin condition on the solid, "
   "sigma_s n_s + alpha_solid w = -sigma_f n + alpha_solid u, to "
   "robin_neumann's (alpha_solid 0 would be robin_neumann). "
   "dirichlet_neumann imposes u = w on the fluid's interface; robin_neumann "
   "imposes sigma_f n + alpha_f u = the last subiteration's traction + "
   "alpha_f w and iterates on the traction (Badia, Nobile and Vergara 2008); "
   "it converges to the same solution, but slowly on a wall wetted on both "
   "sides (its squeeze mode; docs/fsi.md).");
   r.ReadEnum(fsi, "solid", fp.solid,
   {
      {"linear_elasticity", FsiSolidModel::LinearElasticity},
      {"hyperelasticity", FsiSolidModel::Hyperelasticity}
   },
   "The solid's model: linear_elasticity (small strain) or hyperelasticity "
   "(large deformation, the material of solid.model; the Turek-Hron "
   "benchmarks' St. Venant-Kirchhoff). hyperelasticity takes the fluid's "
   "load per reference area: the interface's nodal moments, under every "
   "coupling.");
   r.Read(fsi, "alpha_fluid", fp.alpha_fluid,
          "robin_neumann, robin_robin: the fluid's Robin coefficient (a density times a "
          "velocity, as rho_s H / dt); <= 0: rho_s h / dt face by face, h "
          "the solid's thickness behind the face (capped at the P-wave "
          "speed times dt), or structure_thickness when that is > 0.");
   r.Read(fsi, "structure_thickness", fp.structure_thickness,
          "> 0: one alpha_fluid = rho_s H / dt with this H on the whole "
          "interface instead of the face-by-face thickness.");
   r.Read(fsi, "alpha_solid", fp.alpha_solid,
          "robin_robin: the solid's Robin coefficient (a density times a "
          "velocity), > 0.");
   r.ReadEnum(fsi, "acceleration", fp.acceleration,
   {
      {"aitken", FsiAcceleration::Aitken}, {"constant", FsiAcceleration::Constant},
      {"iqn_ils", FsiAcceleration::IqnIls}
   },
   "The update of the interface displacement between subiterations: dynamic "
   "Aitken relaxation (Kuttler and Wall 2008), the constant factor "
   "relaxation, or the interface quasi-Newton method IQN-ILS (Degroote et "
   "al. 2009; the default: Aitken fails Turek-Hron FSI1's first step). "
   "robin_neumann relaxes the interface traction instead.");
   r.Read(fsi, "print_level", fp.print_level,
          "1: print every subiteration's residual and relaxation factor on "
          "rank 0; 0: nothing.");
   r.Read(fsi, "reuse", fp.reuse,
          "IQN-ILS: earlier steps whose least-squares columns are kept.");
   r.Read(fsi, "relaxation", fp.relaxation,
          "The relaxation factor of the first subiteration (aitken) or of "
          "every one (constant), in (0, 1].");
   r.Read(fsi, "omega_max", fp.omega_max,
          "Aitken's factor is kept within [-omega_max, omega_max].");
   r.Read(fsi, "rtol", fp.rtol,
          "Subiterations stop when |r| <= rtol |d| + atol, r the change of "
          "the interface displacement d in a subiteration.");
   r.Read(fsi, "atol", fp.atol, "Absolute part of the stopping test.");
   r.Read(fsi, "max_iterations", fp.max_iterations,
          "Subiterations per step; a step that does not converge in them "
          "stops the run.");
   r.Read(fsi, "backtracks", fp.backtracks,
          "A failed solid solve halves the subiteration's input toward the "
          "last one whose subiteration completed, at most this many times, "
          "before the attempt fails (0: at once). An accelerated input can "
          "throw the load far out, and a nonlinear solid's Newton fail on it.");
   r.Read(fsi, "predictor", fp.predictor,
          "The first subiteration's interface displacement: 0 the last "
          "step's, 1 or 2 its linear or quadratic extrapolation.");

   MeshMotionParameters& mm = p.mesh_motion;
   const DeckSection motion = r.Section(root, "mesh_motion",
                                        "Equation mesh_motion: the mesh is "
                                        "deformed by the boundary groups of "
                                        "type displacement, every other "
                                        "boundary held (type fixed), the "
                                        "displacement extended into the domain "
                                        "by a pseudo-solid (docs/mesh_motion.md). "
                                        "A flow deck whose boundaries have "
                                        "motion uses the same model to move "
                                        "its mesh at every step "
                                        "(docs/ale_fluid.md); steps is then "
                                        "not used.");
   r.ReadEnum(motion, "model", mm.model,
   {
      {"linear_elastic", MeshMotionModelType::LinearElastic},
      {"neo_hookean", MeshMotionModelType::NeoHookean}
   },
   "The extension model, both with the Jacobian stiffening. linear_elastic: "
   "small-strain linear elasticity on the reference mesh (Stein, Tezduyar and "
   "Benney 2003), the standard for moderate motions. neo_hookean: a "
   "neo-Hookean pseudo-solid, one Newton solve per move: frame-indifferent, so "
   "a turned body region costs nothing, and its energy grows without bound as "
   "an element is squeezed flat (docs/mesh_motion.md); for large motions.");
   r.Read(motion, "poisson_ratio", mm.poisson_ratio,
          "Poisson's ratio of the pseudo-solid (-1 < nu < 1/2); its Young's "
          "modulus does not matter (the problem is displacement-driven).");
   r.Read(motion, "stiffening", mm.stiffening,
          "Jacobian stiffening exponent chi >= 0: each element's stiffness "
          "times (V_mean / V_K)^chi, so small elements move nearly rigidly; 0 "
          "is a homogeneous solid.");
   r.Read(motion, "order", mm.order,
          "Displacement and geometry order; <= 0: discretization.order_u. A "
          "curved geometry (which has its own nodes) keeps its order.");
   r.Read(motion, "steps", mm.steps,
          "Moves at t_k = k time.t_final / steps, k = 1..steps (the "
          "expressions' t); 1 is a single static deformation at t_final.");
   r.Read(motion, "rtol", mm.rtol, "CG relative tolerance.");
   r.Read(motion, "atol", mm.atol, "CG absolute tolerance.");
   r.Read(motion, "max_iter", mm.max_iter, "CG iteration cap.");
   r.Read(motion, "basis_size", mm.basis_size,
          "Earlier solutions kept for reuse (0: none). The displacement is "
          "linear in the boundary data, so a move whose data lie in the span "
          "of earlier data (a rigid or modal motion: a few shapes times "
          "functions of t) is the same combination of the earlier solutions, "
          "with no solve.");
   r.ReadEnum(motion, "preconditioner", mm.preconditioner,
   {{"loramg", ElasticityPC::LorAmg}, {"jacobi", ElasticityPC::Jacobi}},
   "CG preconditioner: one BoomerAMG V-cycle on the low-order-refined "
   "operator, or its diagonal.");
   r.ReadEnum(motion, "refresh", mm.refresh,
   {{"in_place", AleRefresh::InPlace}, {"rebuild", AleRefresh::Rebuild}},
   "A moving-mesh flow: after each move, re-assemble the flow solvers' "
   "operators on the moved mesh and keep the rest (in_place), or build "
   "every solver anew (rebuild). Both give the same answer to the solver "
   "tolerance (docs/ale_fluid.md).");
   r.Read(motion, "amg_interval", mm.amg_interval,
          "A moving-mesh flow with refresh in_place: rebuild the AMG "
          "hierarchies and the Chebyshev eigenvalue estimates of the flow "
          "solvers every this many moves (>= 1); in between they are an "
          "earlier mesh's, which only preconditions.");
   MFEM_VERIFY(mm.amg_interval >= 1,
               "deck: mesh_motion.amg_interval must be >= 1");
}

// Abort with every unknown key a deck sets, each with its closest valid key.
void VerifyNoUnknownKeys(const DeckReader& r, const std::string& where)
{
   const std::vector<std::string> unknown = r.UnknownKeys();
   if (unknown.empty()) { return; }
   std::string list;
   for (const std::string& u : unknown) { list += "\n  " + u; }
   MFEM_ABORT("parameters: unknown key(s) in " << where << ":" << list
              << "\n(every valid key: docs/deck_reference.md, or "
              "run_case --deck-reference)");
}

// Abort with every key a map of the deck sets twice: only the first would be
// read, and the later value silently ignored.
void VerifyNoDuplicateKeys(const DeckReader& r, const std::string& where)
{
   const std::vector<std::string> dups = r.DuplicateKeys();
   if (dups.empty()) { return; }
   std::string list;
   for (const std::string& d : dups) { list += "\n  " + d; }
   MFEM_ABORT("parameters: duplicate key(s) in " << where << ":" << list
              << "\n(a key may be set once per section; YAML would keep "
              "only the first value)");
}

Parameters FromYAML(const YAML::Node& root, const std::string& where);
} // namespace

Parameters Parameters::LoadYAML(const std::string& path)
{
   return FromYAML(YAML::LoadFile(path), path);
}

Parameters Parameters::LoadYAMLString(const std::string& text)
{
   return FromYAML(YAML::Load(text), "<string>");
}

std::vector<std::string> Parameters::UnknownDeckKeys(const std::string& text)
{
   Parameters p;
   DeckReader r(YAML::Load(text));
   FillFromDeck(r, p);
   return r.UnknownKeys();
}

std::vector<DeckKey> Parameters::DeckSchema()
{
   Parameters p;
   DeckReader r{YAML::Node(YAML::NodeType::Map)};
   FillFromDeck(r, p);
   return r.Keys();
}

std::string Parameters::DeckReferenceMarkdown()
{
   return DeckReader::Markdown(DeckSchema());
}

namespace
{
// Check for duplicate keys, read, check for unknown keys, validate, normalize.
Parameters FromYAML(const YAML::Node& root, const std::string& where)
{
   Parameters p;
   DeckReader r(root);
   VerifyNoDuplicateKeys(r, where);
   FillFromDeck(r, p);
   VerifyNoUnknownKeys(r, where);

   // Basic validation (module-level invariants are re-checked downstream).
   MFEM_VERIFY(p.nu > 0.0, "parameters: nu must be positive");
   MFEM_VERIFY(p.order_u >= 1 && p.order_p >= 1, "parameters: bad orders");
   MFEM_VERIFY(p.dt > 0.0 && p.t_final > 0.0, "parameters: bad time settings");
   MFEM_VERIFY(p.cfl_max >= 0.0, "parameters: time.cfl_max must be >= 0");
   MFEM_VERIFY(p.dt_max >= 0.0,
               "parameters: time.dt_max must be >= 0 (choose the mode with "
               "time.step_control)");
   MFEM_VERIFY(!p.CflSteps() || p.cfl_max == 0.0 || p.CflTarget() <= p.cfl_max,
               "parameters: time.cfl_target exceeds time.cfl_max");
   MFEM_VERIFY(p.ext_order == 2 || p.ext_order == 3,
               "parameters: time.ext_order must be 2 or 3");
   MFEM_VERIFY(p.time_order == 0 || p.time_order == 2 || p.time_order == 3,
               "parameters: time.order must be 2, 3 or 0 (auto)");
   MFEM_VERIFY(p.oifs_cfl > 0.0, "parameters: time.oifs_cfl must be > 0");
   MFEM_VERIFY(!p.subgrid.Enabled() ||
               (p.equation == Equation::NavierStokes &&
                p.convective_form == ConvectiveForm::Convective),
               "parameters: physics.subgrid.model needs equation "
               "navier_stokes and physics.convective_form convective");
   MFEM_VERIFY(p.convection_treatment != ConvectionTreatment::Oifs ||
               (p.equation == Equation::NavierStokes &&
                p.convective_form == ConvectiveForm::Convective &&
                p.step_control != StepControl::Error),
               "parameters: time.convection: oifs needs navier_stokes, the "
               "convective form and fixed or cfl step control");
   MFEM_VERIFY(p.output.interval >= 1, "parameters: bad output interval");
   MFEM_VERIFY(p.checkpoint.interval >= 1, "parameters: bad checkpoint interval");
   p.amr.Validate();
   MFEM_VERIFY(!p.amr.enabled || !p.amr.derefine || !p.amr.anisotropic ||
               p.mesh.dim == 2, "parameters: amr.derefine in 3D needs isotropic "
               "refinement (amr.anisotropic: false): MFEM does not coarsen 3D "
               "anisotropic meshes");
   MFEM_VERIFY(!p.amr.enabled || !p.CollocatedMass() ||
               p.hanging_mass != HangingMass::Lumped || p.amr.nc_limit == 1,
               "parameters: the collocated mass is lumped at hanging nodes "
               "(discretization.hanging_mass: lumped, the default), which is "
               "guaranteed for one hanging level: set amr.nc_limit: 1, or "
               "discretization.hanging_mass: exact");
   MFEM_VERIFY(!p.forces.enabled || !p.forces.attributes.empty() ||
               !p.forces.boundaries.empty(),
               "parameters: forces.enabled needs forces.attributes or "
               "forces.boundaries");
   MFEM_VERIFY(p.forces.reference_velocity > 0.0 &&
               p.forces.reference_area > 0.0 && p.forces.interval >= 0,
               "parameters: bad forces reference scales or interval");
   MFEM_VERIFY(!p.forces.statistics || p.forces.enabled,
               "parameters: forces.statistics needs forces.enabled");
   MFEM_VERIFY(p.forces.average_periods >= 1,
               "parameters: forces.average_periods must be >= 1");
   MFEM_VERIFY(p.output.progress >= 0.0 && p.checkpoint.at_time >= 0.0,
               "parameters: output.progress and checkpoint.at_time must be >= 0");
   MFEM_VERIFY(p.channel_statistics.interval >= 1 &&
               p.channel_statistics.start_time >= 0.0,
               "parameters: channel_statistics needs interval >= 1 and "
               "start_time >= 0");
   MFEM_VERIFY(!p.channel_statistics.enabled || !p.amr.enabled,
               "parameters: channel_statistics needs a fixed mesh (amr off): "
               "every node height must span the whole x-z plane");
   {
      const FlowStatisticsParameters& fs = p.flow_statistics;
      MFEM_VERIFY(fs.interval >= 1 && fs.start_time >= 0.0,
                  "parameters: flow_statistics needs interval >= 1 and "
                  "start_time >= 0");
      MFEM_VERIFY(!fs.enabled || (!p.amr.enabled && !p.fsi.enabled),
                  "parameters: flow_statistics needs a fixed mesh (amr off, no "
                  "fsi): the averages are kept per node");
      MFEM_VERIFY(!fs.enabled || p.equation == Equation::NavierStokes ||
                  p.equation == Equation::Stokes,
                  "parameters: flow_statistics is for a flow (equation "
                  "navier_stokes or stokes)");
      std::set<std::string> names;
      auto check_name = [&names](const std::string & n)
      {
         bool ok = !n.empty();
         for (char c : n) { ok = ok && (std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-'); }
         MFEM_VERIFY(ok, "parameters: flow_statistics set name '" << n
                     << "' must be letters, digits, _ or - (it names a file)");
         MFEM_VERIFY(names.insert(n).second, "parameters: flow_statistics set "
                     "name '" << n << "' is used twice");
      };
      auto norm = [](const std::array<double, 3>& a)
      {
         return std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
      };
      for (const StatisticsLine& l : fs.lines)
      {
         check_name(l.name);
         const std::array<double, 3> d = {l.to[0] - l.from[0], l.to[1] - l.from[1],
                                          l.to[2] - l.from[2]
                                         };
         MFEM_VERIFY(l.points >= 2 && norm(d) > 0.0, "parameters: flow_statistics "
                     "line '" << l.name << "' needs points >= 2 and from != to");
      }
      for (const StatisticsProfiles& s : fs.profiles)
      {
         check_name(s.name);
         MFEM_VERIFY(p.mesh.dim == 3, "parameters: flow_statistics profiles are "
                     "for 3D (use lines in 2D)");
         MFEM_VERIFY(norm(s.axis) > 0.0 && s.radius > 0.0 && s.points >= 2 &&
                     s.azimuths >= 1 && !s.stations.empty(),
                     "parameters: flow_statistics profile '" << s.name << "' needs "
                     "an axis, radius > 0, points >= 2, azimuths >= 1 and stations");
      }
      for (const StatisticsWall& w : fs.walls)
      {
         check_name(w.name);
         MFEM_VERIFY(!w.boundaries.empty() && norm(w.axis) > 0.0 && w.to > w.from &&
                     w.bins >= 1, "parameters: flow_statistics wall '" << w.name
                     << "' needs boundaries, an axis, to > from and bins >= 1");
      }
   }
   // A solid takes the solid boundary types, a flow the flow ones, a mesh
   // motion fixed and displacement.
   const bool solid = IsSolid(p.equation);
   const bool motion = (p.equation == Equation::MeshMotion);
   bool held = false;
   for (const BcSpec& s : p.boundary_conditions)
   {
      MFEM_VERIFY(s.type != BcType::Interface || p.fsi.enabled,
                  "parameters: boundary type interface needs fsi.enabled");
      const bool solid_type = s.type == BcType::Fixed ||
                              s.type == BcType::Displacement ||
                              s.type == BcType::Traction ||
                              s.type == BcType::Free;
      MFEM_VERIFY(solid_type == (solid || motion), "parameters: boundary types "
                  "fixed, displacement, traction and free are for equations "
                  "linear_elasticity and hyperelasticity (and fixed, "
                  "displacement for mesh_motion), and only they are");
      MFEM_VERIFY(!motion || s.type == BcType::Fixed ||
                  s.type == BcType::Displacement, "parameters: equation "
                  "mesh_motion takes boundary types fixed and displacement only "
                  "(a mesh boundary is held or moved)");
      held = held || s.type == BcType::Fixed || s.type == BcType::Displacement;
   }
   if (p.moving_mesh)
   {
      MFEM_VERIFY(p.equation == Equation::Stokes ||
                  p.equation == Equation::NavierStokes,
                  "parameters: a boundary motion moves a flow's mesh");
      MFEM_VERIFY(p.nondim.mode == ScalingMode::Dimensionless,
                  "parameters: a moving mesh uses the deck's own units "
                  "(nondimensionalization.mode dimensionless)");
      MFEM_VERIFY(!p.amr.enabled, "parameters: AMR on a moving mesh is not "
                  "available");
      MFEM_VERIFY(p.convection_treatment != ConvectionTreatment::Oifs,
                  "parameters: OIFS on a moving mesh is not available "
                  "(time.convection: imex, or auto)");
      MFEM_VERIFY(p.step_control != StepControl::Error || p.fsi.enabled,
                  "parameters: error-controlled steps on a moving mesh are "
                  "not available (time.step_control: cfl or fixed; an fsi "
                  "run's error control is its solid's)");
      MFEM_VERIFY(p.convective_form == ConvectiveForm::Convective,
                  "parameters: the rotational form on a moving mesh is not "
                  "available");
   }
   if (p.fsi.enabled)
   {
      const FsiParameters& f = p.fsi;
      bool wetted = false;
      for (const BcSpec& s : p.boundary_conditions)
      {
         wetted = wetted || s.type == BcType::Interface;
      }
      MFEM_VERIFY(wetted, "parameters: fsi needs a boundary group of type "
                  "interface (the wetted surface)");
      MFEM_VERIFY(p.equation == Equation::Stokes ||
                  p.equation == Equation::NavierStokes,
                  "parameters: fsi couples a flow (equation navier_stokes or "
                  "stokes) with the solid of section solid");
      MFEM_VERIFY(f.fluid_density > 0.0 && f.relaxation > 0.0 &&
                  f.relaxation <= 1.0 && f.omega_max > 0.0 && f.rtol > 0.0 &&
                  f.atol >= 0.0 && f.max_iterations >= 1 &&
                  f.predictor >= 0 && f.predictor <= 2 && f.reuse >= 0 &&
                  f.backtracks >= 0,
                  "parameters: bad fsi settings (fluid_density > 0, "
                  "relaxation in (0, 1], omega_max > 0, rtol > 0, atol >= 0, "
                  "max_iterations >= 1, predictor 0-2, reuse >= 0, "
                  "backtracks >= 0)");
      const ElasticityParameters& sp = p.solid;
      MFEM_VERIFY(sp.youngs_modulus > 0.0 && sp.poisson_ratio > -1.0 &&
                  sp.poisson_ratio < 0.5 && sp.density > 0.0,
                  "parameters: bad solid material (youngs_modulus > 0, "
                  "poisson_ratio in (-1, 1/2), density > 0)");
      MFEM_VERIFY(f.solid != FsiSolidModel::Hyperelasticity ||
                  sp.analysis == SolidAnalysis::Dynamic,
                  "parameters: fsi.solid hyperelasticity needs solid.analysis: "
                  "dynamic (a massless solid makes the subiterations explore "
                  "displacements far beyond the flag's, where St. "
                  "Venant-Kirchhoff folds; docs/fsi.md)");
   }
   if (motion || p.moving_mesh)
   {
      const MeshMotionParameters& mm = p.mesh_motion;
      MFEM_VERIFY(mm.poisson_ratio > -1.0 && mm.poisson_ratio < 0.5,
                  "parameters: mesh_motion.poisson_ratio must be in (-1, 1/2)");
      MFEM_VERIFY(mm.stiffening >= 0.0,
                  "parameters: mesh_motion.stiffening must be >= 0");
      MFEM_VERIFY(mm.steps >= 1, "parameters: mesh_motion.steps must be >= 1");
      MFEM_VERIFY(p.t_final > 0.0, "parameters: mesh_motion needs time.t_final "
                  "> 0 (the time of the last move)");
      MFEM_VERIFY(mm.basis_size >= 0,
                  "parameters: mesh_motion.basis_size must be >= 0");
      MFEM_VERIFY(mm.rtol > 0.0 && mm.atol >= 0.0 && mm.max_iter >= 1,
                  "parameters: bad mesh_motion.rtol, atol or max_iter");
      MFEM_VERIFY(p.nondim.mode == ScalingMode::Dimensionless,
                  "parameters: mesh_motion uses the deck's own units "
                  "(nondimensionalization.mode dimensionless)");
      MFEM_VERIFY(!p.amr.enabled, "parameters: AMR is not available for "
                  "mesh_motion");
   }
   if (solid)
   {
      const ElasticityParameters& sp = p.solid;
      MFEM_VERIFY(sp.youngs_modulus > 0.0,
                  "parameters: solid.youngs_modulus must be > 0");
      MFEM_VERIFY(sp.poisson_ratio > -1.0 && sp.poisson_ratio < 0.5,
                  "parameters: solid.poisson_ratio must be in (-1, 1/2)");
      MFEM_VERIFY(sp.rtol > 0.0 && sp.atol >= 0.0 && sp.max_iter >= 1,
                  "parameters: bad solid.rtol, solid.atol or solid.max_iter");
      MFEM_VERIFY(p.nondim.mode == ScalingMode::Dimensionless,
                  "parameters: a solid uses the deck's own consistent units "
                  "(nondimensionalization.mode dimensionless)");
      MFEM_VERIFY(!p.amr.enabled, "parameters: AMR is not available for a solid");
      MFEM_VERIFY(sp.density > 0.0, "parameters: solid.density must be > 0");
      MFEM_VERIFY(sp.bdf_order == 2 || sp.bdf_order == 3,
                  "parameters: solid.bdf_order must be 2 or 3");
      MFEM_VERIFY(sp.rho_inf >= 0.0 && sp.rho_inf <= 1.0,
                  "parameters: solid.rho_inf must be in [0, 1]");
      MFEM_VERIFY(sp.analysis == SolidAnalysis::Static ||
                  (p.dt > 0.0 && p.t_final > 0.0),
                  "parameters: a dynamic solid needs time.dt > 0 and "
                  "time.t_final > 0");
      MFEM_VERIFY(p.boundary_conditions.empty() || held,
                  "parameters: a solid needs a fixed or displacement boundary "
                  "(otherwise its rigid motions are free)");
   }
   if (p.equation == Equation::Hyperelasticity)
   {
      const ElasticityParameters& sp = p.solid;
      MFEM_VERIFY(sp.analysis == SolidAnalysis::Static ||
                  sp.time_scheme == SolidTimeScheme::GeneralizedAlpha ||
                  sp.bdf_order == 2, "parameters: equation hyperelasticity "
                  "takes BDF2 only (solid.bdf_order: 2; BDF3 is not A-stable)");
      MFEM_VERIFY(p.mesh.dim == 3 || sp.plane == PlaneModel::Strain,
                  "parameters: equation hyperelasticity is plane strain in 2D "
                  "(plane stress needs a pointwise solve for the out-of-plane "
                  "stretch)");
      MFEM_VERIFY(sp.preconditioner == ElasticityPC::LorAmg,
                  "parameters: equation hyperelasticity preconditions with "
                  "the LOR-AMG only (solid.preconditioner: loramg)");
      MFEM_VERIFY(sp.newton_rtol >= 0.0 && sp.newton_atol >= 0.0 &&
                  sp.newton_dx_rtol >= 0.0 &&
                  (sp.newton_rtol > 0.0 || sp.newton_atol > 0.0) &&
                  sp.newton_max_iter >= 1 && sp.load_steps >= 1,
                  "parameters: bad solid.newton_rtol, newton_atol, "
                  "newton_max_iter or load_steps");
   }
   p.Normalize();
   return p;
}
} // namespace

void Parameters::Normalize()
{
   if (nondim.normalized) { return; }

   if (nondim.mode == ScalingMode::Dimensionless)
   {
      nondim.L_ref = 1.0;
      nondim.U_ref = 1.0;
      nondim.Re = 1.0 / nu;
   }
   else
   {
      MFEM_VERIFY(nondim.L_ref > 0.0 && nondim.U_ref > 0.0,
                  "parameters: dimensional mode needs positive L_ref, U_ref");
      MFEM_VERIFY(initial_velocity == "zero",
                  "parameters: named initial conditions are nondimensional; "
                  "in dimensional mode provide the IC through "
                  "WrapDimensionalVelocity");
      nondim.Re = nondim.U_ref * nondim.L_ref / nu;

      const double U_over_L = nondim.U_ref / nondim.L_ref;
      for (int d = 0; d < 3; ++d) { mesh.lengths[d] /= nondim.L_ref; }
      amr.min_size /= nondim.L_ref;
      // Force coefficients use nondimensional references: U / U_ref and the
      // area (a length in 2D) / L_ref^(dim - 1).
      forces.reference_velocity /= nondim.U_ref;
      forces.reference_area /= std::pow(nondim.L_ref, mesh.dim - 1);
      dt *= U_over_L;
      t_final *= U_over_L;
      dt_max *= U_over_L;
      retry_dt_min *= U_over_L;
      nu = 1.0 / nondim.Re;
      // A constant eddy viscosity carries nu's units; the model constants
      // (C_sigma, C_w) and the filter-width multiple are dimensionless.
      if (subgrid.model == SubgridModel::Constant && subgrid.coefficient > 0.0)
      {
         subgrid.coefficient /= nondim.U_ref * nondim.L_ref;
      }
      controller.atol /= nondim.U_ref; // the LTE norm carries velocity units
      MFEM_VERIFY(geometry == MeshGeometry::Box, "parameters: the cylinder "
                  "and file geometries are nondimensional (mode dimensionless)");
      // A force per unit mass is an acceleration: U^2 / L.
      for (double& f : forcing.body_force)
      {
         f *= nondim.L_ref / (nondim.U_ref * nondim.U_ref);
      }
      channel_statistics.start_time *= U_over_L;
      flow_statistics.start_time *= U_over_L;
      for (StatisticsLine& l : flow_statistics.lines)
      {
         for (int d = 0; d < 3; ++d)
         {
            l.from[d] /= nondim.L_ref;
            l.to[d] /= nondim.L_ref;
         }
      }
      for (StatisticsProfiles& s : flow_statistics.profiles)
      {
         for (double& c : s.origin) { c /= nondim.L_ref; }
         for (double& c : s.stations) { c /= nondim.L_ref; }
         s.radius /= nondim.L_ref;
      }
      for (StatisticsWall& w : flow_statistics.walls)
      {
         for (double& c : w.origin) { c /= nondim.L_ref; }
         w.from /= nondim.L_ref;
         w.to /= nondim.L_ref;
      }
      // Times, lengths and velocities of the scheduling, boundary and probe
      // settings.
      amr.every_time *= U_over_L;
      amr.start_time *= U_over_L;
      amr.end_time *= U_over_L;
      output.progress *= U_over_L;
      checkpoint.at_time *= U_over_L;
      for (BcSpec& s : boundary_conditions)
      {
         for (double& v : s.value) { v /= nondim.U_ref; }
         s.u_max /= nondim.U_ref;
         s.height /= nondim.L_ref;
         s.width /= nondim.L_ref;
         s.u_mean /= nondim.U_ref;
         s.radius /= nondim.L_ref;
         for (double& c : s.center) { c /= nondim.L_ref; }
         s.perturbation_frequency /= U_over_L; // cycles per unit time
         s.turbulence_length /= nondim.L_ref;
         s.time_scale *= U_over_L;
      }
      for (auto& x : probes.pressure_difference)
      {
         for (double& c : x) { c /= nondim.L_ref; }
      }
      reference.t_cd_max *= U_over_L;
      reference.t_cl_max *= U_over_L;
   }
   nondim.normalized = true;
}

} // namespace incns
