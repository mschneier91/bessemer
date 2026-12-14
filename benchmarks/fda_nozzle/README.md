# FDA benchmark nozzle

FDA's first computational round robin (Hariharan et al. 2011; Stewart et al. 2012): flow
through a nozzle with a 20° conical contraction, a throat of diameter d and a sudden
expansion, in the sudden-expansion direction. Laminar at throat Re 500, transitional around
2000 (where the jet breaks down depends on the inflow disturbances), turbulent at 6500.
FDA's PIV, pressure and blood-damage data:
https://github.com/OSEL-DAM/CFD-and-Blood-Damage-Benchmarks (not fetched by
`fetch_references.py` yet).

**Status (2026-12-14):** stage 1 of [HANDOFF.md](HANDOFF.md) has run at Re 500 on A100s, at
Q3/Q2 and Q4/Q3 (Results below). Against FDA's Re 500 data the velocities fall within or
close to the five labs' spread; the wall pressure differs from the experiment as every
code's in FDA's study did. At Re 6500 five runs on the level-0 mesh with the laminar inflow
(Q3/Q2 with 0, 1 and 15 % inlet perturbation, Q4/Q3, Q5/Q4) do **not** match FDA's data:
the throat centreline is 1.4 to 4.9 % below every lab in all of them, and the jet breaks
down too early ("Re 6500 pilots", "A strong inlet perturbation" and "Re 6500 at Q5/Q4"
below). The Q4 and Q5 runs are not stationary over t = 100 to 300: their second halves
agree with each other and have the shorter jet. Not run: Re 500 at the defaults (Q6/Q5; a
24-step probe only), the Re 2000 inflow sweep, and at Re 6500 the level-1 mesh, Q6 and a
turbulent inflow.

## Files

| file | what |
|---|---|
| `fda_nozzle_mesh.py` | the structured hex mesh (gmsh): a butterfly O-grid, conforming, curved walls; every count and ratio an option |
| `fda_nozzle_tiny.msh` | a 148-hex order-2 version for tests and CPU tries (`--order 2 --nc 2 --nr 1 --no 1 --n-in 1 --n-cone 1 --n-throat 2 --n-jet 4 --n-far 1`) |
| `fda_nozzle_re500_smoke.yaml` | Re 500, Q3/Q2, t = 5: does it run, how much memory, how fast |
| `fda_nozzle_re500_q3.yaml` | Re 500, Q3/Q2, t = 1000: time to steady state, the coarse p-ladder member |
| `fda_nozzle_re500.yaml` | Re 500 at the defaults (Q6/Q5) |
| `fda_nozzle_re2000.yaml` | Re 2000, one member of the inflow-perturbation sweep |
| `run.sbatch` | one deck on GPUs (Delta header; Bridges-2 in its comments) |

## Setup

Lengths in throat diameters (d = 1), the throat's mean velocity 1, so Re = 1/ν and time is
in d/U_th. Inlet pipe D = 3 from z = −27.67 (12 long), the cone, the throat (10 long), the
expansion at z = 0, the outlet pipe to z = 30 (as Fehn, Wall & Kronbichler 2019). The
inflow is Poiseuille flow in the inlet pipe (`profile: pipe`, mean velocity 1/9), ramped up
over two time units, with optional travelling perturbations (`perturbation`). Walls
no-slip, the outlet do-nothing.

The level-0 mesh (`--level 0 --order 3`, 56,320 hexes, 126 MB) is generated, not committed:

```sh
mkdir -p runs/fda_nozzle
python3 benchmarks/fda_nozzle/fda_nozzle_mesh.py --level 0 --order 3 \
    -o runs/fda_nozzle/fda_nozzle_l0.msh
```

At Q3/Q2 it has 4.63M velocity and 0.46M pressure DOFs, at Q6/Q5 about 43.5M in all.
Level 1 has 8× the hexes.

**At Re 500 the outlet to z = 30 is too short** (Results): the recirculation behind the
expansion reattaches at z = 52. The Re 500 results use an outlet to z = 90 (87,040 hexes):

```sh
python3 benchmarks/fda_nozzle/fda_nozzle_mesh.py --level 0 --order 3 \
    --outlet-D 30 --n-far 60 --far-ratio 1.03 -o runs/fda_nozzle/fda_nozzle_l0_o30.msh
```

Each deck samples time averages (`flow_statistics`): the centreline, radial profiles at
FDA's axial stations, and wall pressure and shear stress in axial bins.
`benchmarks/flow_stats.py` reduces them (jet breakdown along the centreline, separation and
reattachment along the wall).

## Results

**Stage 1: Re 500 at Q3/Q2 and Q4/Q3** (recorded 2026-11-11; human: "Yes, record them").
NCSA Delta, A100 40 GB, one GPU per rank, the CUDA build of main 7aae328. The decks are
copies of `fda_nozzle_re500_q3.yaml` with the changes below; they are in
`runs/fda_nozzle/decks/` of the Delta checkout, not committed. OIFS, BDF3, CFL target 2 (the
deck's settings). Step counts, iterations and times are from the per-step histories, over
every restart segment; the long-outlet runs were restarted from checkpoints several times.

| Run | Mesh | Orders | DOFs (u + p) | GPUs | End time | Steps | dt | Outer iterations per step | Time per step | Stepping time |
|---|---|---|---|---|---|---|---|---|---|---|
| short outlet | 56,320 hexes, outlet to z = 30 | Q3/Q2 | 4.63M + 0.46M | 1 | 180 | 4,753 | 0.001 to 0.079 | 5.5 | 0.78 s | 1.0 h |
| long outlet | 87,040 hexes, outlet to z = 90 | Q3/Q2 | 7.14M + 0.71M | 1 | 350 | 8,773 | 0.001 to 0.079 | 6.2 | 1.40 s | 3.4 h |
| long outlet | the same | Q4/Q3 | 16.87M + 2.38M | 2 | 350 | 13,787 | 0.001 to 0.066 | 6.1 | 2.03 s | 7.8 h |

Every run ended with status ok and no rejected step. After t = 100 the steps settle at dt
0.047 (Q3) and 0.030 (Q4), with 3.5 to 4.9 outer iterations each. Peak device memory of the
Q4 run: 19.1 GiB per GPU (`output.profile: sync`, its last segment); not measured at Q3.

Changes to the committed deck: the short-outlet run stops at t = 180 and averages from
t = 100. The long-outlet runs use the mesh of "Setup", stop at t = 350, average over
t = 200 to 350, sample the centreline to z = 90, add profile stations at z = 25 to 80 and
bin the far wall from z = 15 to 90 in 75 bins. Below, velocities are in the throat's mean
velocity, pressures in its square, and z in throat diameters from the expansion.

- **The outlet to z = 30 is too short at Re 500.** The short-outlet run is steady by
  t = 180: its two half windows differ by 2.9e-5 in centreline velocity, relative. But its
  wall shear stress is negative through the last wall bin (z = 29.5): the recirculation
  leaves through the outlet. On the long outlet the flow reattaches at z = 52.4. Upstream of
  z = 25 the outlet length does not matter: the two Q3 runs' centreline velocities differ by
  at most 3e-5 for 0 < z < 25 and 2.3e-4 upstream of the expansion.
- **Q3 and Q4 agree downstream of the throat entrance** (long outlet, the same window):

  | Quantity | Q3/Q2 | Q4/Q3 | Difference |
  |---|---|---|---|
  | Peak centreline velocity (z = 0) | 1.8091 | 1.8082 | 0.05 % |
  | Centreline velocity, z > 0 | | | at most 1.6e-3 (0.09 % of the peak) |
  | Centreline pressure, z > 0 | | | at most 7.2e-4 |
  | Reattachment (wall shear changes sign) | z = 52.42 | z = 52.37 | 0.1 % |
  | Wall pressure, z > 0 | | | at most 7.0e-4 (its range there: 0.16) |
  | Wall shear stress, z > 0 | | | at most 9.2e-6 (its range there: 1.3e-3) |

  Centreline velocity, Q3 / Q4: z = 10: 1.5457 / 1.5441; z = 20: 1.2231 / 1.2217; z = 40:
  0.7087 / 0.7075; z = 60: 0.3670 / 0.3668; z = 80: 0.2300 / 0.2301.
- **Q3 is not resolved where the cone meets the throat (z = -10).** Wall shear stress in
  the bins from z = -11.1 to -9.1 differs by up to 4.5e-3, 11 % of its local peak (0.0370
  against 0.0414 in the peak's bin), with the sign alternating from bin to bin; wall
  pressure by 2.6e-2 (1.6 % of the pressure drop, 1.57); centreline velocity by 6.8e-3 and
  centreline pressure by 8.2e-3. One bin further downstream the wall shear agrees to 0.6 %.
- **Neither long-outlet run is steady beyond z = 65 at t = 350.** The Q4 run's two half
  windows (75 time units each) differ in centreline velocity by less than 5e-10 for z < 20,
  1.1e-5 for 20 < z < 45, and 2.7e-2 at z = 70 to 73, where the velocity is about 0.27. Q3
  and Q4 agree there to 1.3e-4, so both follow the same slow transient. The pressure level
  differs by 1.1e-3 to 1.6e-3 between the half windows at every z. Whether the far
  downstream settles is not known; the values beyond z = 65 are not a steady answer.

What these runs do not establish: one mesh at two orders is not a mesh-converged answer;
the two orders' radial profile sets were not compared with each other. Re 500 at
the defaults (Q6/Q5) has only a probe on the short-outlet mesh: 24 steps to t = 0.3 at
36.8M velocity DOFs, status ok. The smoke deck ran before these (Q3/Q2, short outlet, 302
steps to t = 5 in 5.4 min, status ok).

**Re 500 against FDA's experiments** (2026-11-11; human: "the ultimate goal is to make sure
we are matching the FDA results", "Yes, record it"). `SE_exp_0500.zip` of FDA's repository:
five labs' PIV (centreline and radial profiles of the axial velocity), four labs' wall
pressures; SI units. Its stated flow rate (5.20624e-6 m³/s), throat diameter (4 mm), density
(1056 kg/m³) and viscosity (0.0035 Pa s) give a throat mean velocity U = 0.4143 m/s, ρU² =
181.3 Pa and Re 500.0; the data are scaled with these. FDA's profile stations, in diameters:
z = -22, -16, -12, -5, -2, 0, 2, 4, 6, 8, 15, 20, so the data end at z = 20, where neither the
outlet length nor the unsteady far field matters. The long-outlet Q4/Q3 run is compared; Q3
gives the same numbers to three digits at every station. The comparison scripts are not
committed, and the data are not fetched by `fetch_references.py` yet.

Centreline axial velocity, in U:

| z | Labs, min to max | Labs, mean | Run |
|---|---|---|---|
| -22 | 0.201 to 0.224 | 0.210 | 0.222 |
| -16 | 0.205 to 0.216 | 0.212 | 0.224 |
| -12 | 0.456 to 0.571 | 0.482 | 0.454 |
| -10.5 (3 labs) | 0.911 to 0.919 | 0.914 | 0.894 |
| -5 | 1.589 to 1.725 | 1.642 | 1.632 |
| -2 | 1.693 to 1.854 | 1.770 | 1.755 |
| 0 | 1.712 to 1.818 | 1.757 | 1.808 |
| 2 | 1.673 to 1.786 | 1.752 | 1.773 |
| 4 (4 labs) | 1.620 to 1.741 | 1.697 | 1.726 |
| 6 (4 labs) | 1.572 to 1.635 | 1.610 | 1.671 |
| 8 | 1.515 to 1.579 | 1.539 | 1.609 |
| 10 (3 labs) | 1.473 to 1.538 | 1.508 | 1.544 |
| 12 (3 labs) | 1.445 to 1.518 | 1.483 | 1.478 |
| 15 | 1.072 to 1.417 | 1.295 | 1.379 |
| 20 (4 labs) | 1.006 to 1.239 | 1.108 | 1.222 |

- **Centreline:** the run is inside the labs' range at 9 of the 15 points and within 2.2 % of
  the nearest lab at the others, except z = -16 (3.7 % above the highest lab). In the inlet
  pipe the run has developed pipe flow's 2/9; the labs average 5 % below it.
- **Radial profiles** at the 11 stations the deck shares with FDA (each lab's two sides
  averaged; 20 radii per station; "inside" allows 0.01 beyond the labs' lowest and highest):
  the run is inside the labs' envelope at 20 of 20 radii at z = -22, -16, -5, -2 and 15, 18 at
  z = 0 and 2, 19 at z = 20, and 14 at z = 4. Its RMS distance from the labs' mean is 0.008 to
  0.061 there; the labs' own RMS spread about their mean is 0.004 to 0.063.
- **At z = 6 and 8 the run is 2 to 7 % above every lab across the jet** (inside at 9 of 20
  radii; RMS distance 0.040 and 0.044 against a lab spread of 0.009 and 0.011). The labs'
  profiles there integrate to 0.92 to 0.95 and 0.88 to 0.96 of the nominal flow rate; the
  run's to 1.001. With each lab's profile scaled to the nominal flow rate the run is inside
  at 18 and 20 of 20 radii. That reading (a flow-rate offset in the measurements, not a
  different jet) is the agent's; it is not established.
- **These runs sampled z = -10.5, which is not one of FDA's profile stations, and not FDA's
  z = -12 (in the cone).** The handoff's stations were from memory. The decks now have
  z = -12 (profile set `cone`, to r = 0.85; the wall is at 0.8527) in place of -10.5
  (2026-11-11). The changed decks have not been run or loaded by a test here: no build on
  the machine they were edited on.

Wall pressure relative to z = 0, in Pa at FDA's scales (ρU² = 181.3 Pa):

| z | Labs 243, 468, 763 (mean) | Lab 999 | Run |
|---|---|---|---|
| -22.6 | 484, 544, 551 (526) | 222 | 311 |
| -12.9 | 393, 469, 468 (443) | 142 | 304 |
| -10.0 | 262, 251, 234 (249) | 117 | 193 |
| -7.5 | 183, 185, 165 (178) | 72 | 113 |
| -5.0 | 131, 123, 110 (121) | 26 | 71 |
| -2.5 | 26, 38, 28 (30) | 9 | 33 |
| 0.5 | 131, 90, 83 (101) | 14 | -1 |
| 2.0 | 157, 117, 83 (119) | -16 | -1 |
| 8.0 | 131, 145, 138 (138) | -7 | 2 |

- **The run's pressure does not match the experiment, and neither did any code in FDA's
  study.** Three labs put the inlet about 530 Pa above z = 0 and show a rise of 100 to 140 Pa
  within half a diameter after the expansion; the run gives 311 Pa and no rise. Stewart et
  al. (2012), Figure 4a, shows the same for every code: the laminar solutions near 310 Pa
  upstream (all codes about 280 to 390 Pa, read from the figure) and 0 to 25 Pa downstream,
  none with the rise. The paper: "Experimental errors at the z = 0.0 m normalization point
  may partly explain the 100-250 N/m² ... offset at Ret = 500. Errors were traced to not
  using differential pressure transducers in some of the experiments." One lab's pressures
  are left out of that figure for measurement errors; by the numbers it is lab 999.
- So the run's pressure agrees with the study's laminar CFD, and the experiment cannot
  validate it more closely. About 100 Pa of the upstream difference is left unexplained by
  the paper ("partly").

Not compared: FDA's wall shear stress data (24 points per lab); the shear and Reynolds
stress profiles. Read of Stewart et al. (2012): the pressure passages and Figures 3 and 4,
not the whole paper.

**Re 6500 pilots: Q3/Q2 and Q4/Q3 on the level-0 mesh, against FDA's experiments**
(recorded 2026-12-03; human: "can we try skipping to Re = 6500?", "Yes, record them").
NCSA Delta, one A100 40 GB per run, the CUDA build of main 09be0f0. The decks are copies of
`fda_nozzle_re2000.yaml` with ν = 1/6500, the orders below, `t_final: 300`, statistics from
t = 100 and `output.profile: sync`; they are in `runs/fda_nozzle/decks/` of the Delta
checkout, not committed. The mesh is the committed level-0 one (56,320 hexes, outlet to
z = 30); the inflow is the deck's laminar Poiseuille profile (inlet pipe Re 2167), with or
without its 1 % travelling perturbation. OIFS, BDF3, CFL target 2. Each run was restarted
from checkpoints (2, 3 and 6 segments); the numbers below are from the per-step histories
over every segment.

| Run | Orders | DOFs (u + p) | Inflow perturbation | Steps | dt after t = 100 | Outer iterations per step | Time per step | Stepping time |
|---|---|---|---|---|---|---|---|---|
| Q3, no perturbation | Q3/Q2 | 4.63M + 0.46M | 0 | 30,258 | 0.0055 to 0.0141 | 11.0 | 1.00 s | 8.4 h |
| Q3, 1 % | Q3/Q2 | 4.63M + 0.46M | 0.01 | 30,234 | 0.0043 to 0.0138 | 11.0 | 2.04 s | 17.1 h |
| Q4, 1 % | Q4/Q3 | 10.93M + 1.54M | 0.01 | 47,821 | 0.0029 to 0.0089 | 11.1 | 4.80 s | 63.8 h |

Every run ended with status ok at t = 300, with no rejected step in its last segment (the
earlier segments' summaries were overwritten) and six OIFS substeps per step. Peak device
memory in each run's last segment: 12.6 GiB (Q3, no perturbation) and 23.7 GiB (Q4). The
perturbed Q3 run took twice the time per step of the unperturbed one at the same step count
and iterations. The runs' profiles show why: the perturbed inflow was handed to the solver
as a general function, and its data was projected over the whole Dirichlet boundary on the
host 29 times per step (25 OIFS stages, 3 for a check that the data is static, 1 for the
Stokes solve), 35 ms each at Q3 and 83 ms at Q4. That was 1.02 s of the Q3 run's 2.04 s per
step and 2.40 s of the Q4 run's 4.76 s, about 40 of the 92.4 GPU hours (the last segments'
profiles). Since 2026-12-03 the perturbed inflow is a sum of seven separable terms, whose
shapes are projected once and scaled on the device like the unperturbed profile; these runs
were made before that. With it a perturbed Q3 run takes 1.00 s per step, the unperturbed
run's time ("A strong inlet perturbation" below). The eleven jobs ran 92.4
GPU hours in all. The summaries' divergence norm at t = 300 is 0.74, 0.72 and 0.60.

FDA's `SE_exp_6500.zip`: five labs' PIV, four labs' wall pressures. Its flow rate gives
U = 5.3859 m/s and ρU² = 30,632 Pa. Statistics are averaged over t = 100 to 300; the
"halves" are t = 100 to 200 and t = 200 to 300.

Centreline axial velocity, in U:

| z | Labs, min to max | Q3, no perturbation | Q3, 1 % | Q4, 1 % | Q4, first / second half |
|---|---|---|---|---|---|
| -22 (4 labs) | 0.169 to 0.207 | 0.222 | 0.222 | 0.222 | 0.222 / 0.222 |
| -16 | 0.178 to 0.214 | 0.223 | 0.223 | 0.223 | 0.222 / 0.223 |
| -12 | 0.411 to 0.561 | 0.405 | 0.405 | 0.406 | 0.405 / 0.406 |
| -10.5 (3 labs) | 0.824 to 0.844 | 0.794 | 0.794 | 0.799 | 0.795 / 0.803 |
| -5 | 1.263 to 1.395 | 1.202 | 1.202 | 1.202 | 1.198 / 1.206 |
| -2 | 1.290 to 1.432 | 1.241 | 1.241 | 1.240 | 1.237 / 1.244 |
| 0 | 1.280 to 1.392 | 1.262 | 1.262 | 1.260 | 1.257 / 1.264 |
| 2 | 1.295 to 1.383 | 1.259 | 1.261 | 1.258 | 1.257 / 1.259 |
| 4 (4 labs) | 1.272 to 1.386 | 1.245 | 1.254 | 1.248 | 1.245 / 1.251 |
| 6 (4 labs) | 1.152 to 1.238 | 1.010 | 1.038 | 1.071 | 1.106 / 1.035 |
| 8 | 0.704 to 0.846 | 0.658 | 0.674 | 0.742 | 0.774 / 0.710 |
| 10 (3 labs) | 0.456 to 0.480 | 0.381 | 0.420 | 0.420 | 0.406 / 0.435 |
| 12 (3 labs) | 0.277 to 0.281 | 0.216 | 0.216 | 0.272 | 0.262 / 0.282 |
| 15 | 0.149 to 0.160 | 0.139 | 0.113 | 0.137 | 0.128 / 0.146 |
| 20 (4 labs) | 0.124 to 0.131 | 0.124 | 0.127 | 0.130 | 0.118 / 0.141 |

- **The runs do not match the experiments.** The centreline is inside the labs' range at 0,
  1 and 2 of the 15 points (Q3 without and with the perturbation, Q4).
- **Throat: 1.4 to 4.9 % below the lowest lab from z = -5 to 4, and the same in every run.**
  The three runs agree to 0.005 from z = -22 to 0 and the Q4 run's halves to 0.008, so
  neither Q3 to Q4 nor the 1 % perturbation nor the averaging window moves it. The labs'
  radial profiles in the throat integrate to more than the nominal flow rate (1.07 to 1.12
  of it at z = -5, 0.99 to 1.23 at -2, 1.02 to 1.11 at 0); the run's to 0.997 to 0.998.
  Whether the difference is the inflow, the resolution at the wall or the measurements is
  not established.
- **Inlet pipe:** the run has developed laminar pipe flow's 2/9 on the centreline; the labs
  measured 0.169 to 0.207 at z = -22, so the run is 7.1 % above the highest lab there and
  4.0 % at z = -16.
- **Jet: it breaks down too early.** Downstream of z = 4 the Q4 run is 7.1 % below the
  lowest lab at z = 6, inside at 8, 7.8 % below at 10, 1.7 % at 12, 8.0 % at 15 and inside
  at 20. Q3 is further off (9.9 to 12.3 % low at z = 6, 22 % at z = 12), so the jet is not
  resolved at Q3, and the step from Q3 to Q4 (0.033 at z = 6, 0.068 at 8, 0.056 at 12) is
  as large as the Q4 run's distance from the labs (0.081 at z = 6, 0.036 at 10): Q4 is not
  shown to be converged either.
- **The jet statistics are not converged in time.** The Q4 run's halves differ by 0.071 at
  z = 6, 0.064 at 8, 0.029 at 10 and 0.023 at 20, as much as the distance from the labs.
- **No effect of the 1 % perturbation is shown, and it was too weak to be a test.** The two
  Q3 runs differ by at most 0.039 on the centreline (z = 10), inside the scatter of their
  own halves (0.044 and 0.123 there). The jet breaks down without the perturbation. Each
  of the six modes has 0.4 % of the inlet's mean velocity (4.5e-4 U), their wavelengths at
  the inlet's mean speed are 0.11 to 0.67 d on axial cells of 1 d, and the axial
  fluctuation upstream of the throat is the same with and without it ("A strong inlet
  perturbation" below).

Radial profiles of the axial velocity, the Q4 run (each lab's two sides averaged, 20 radii
per station, "inside" as at Re 500; the flux is the profile's integral over the nominal
flow rate):

| z | RMS distance from the labs' mean | Labs' own RMS spread | Inside the envelope | Flux, labs | Flux, run |
|---|---|---|---|---|---|
| -22 (4 labs) | 0.019 | 0.012 | 16 of 20 | 1.00 to 1.06 | 1.000 |
| -16 | 0.014 | 0.011 | 20 | 0.99 to 1.10 | 1.000 |
| -12 | 0.046 | 0.062 | 20 | 1.04 to 1.48 | 0.996 |
| -5 | 0.110 | 0.061 | 0 | 1.07 to 1.12 | 0.997 |
| -2 | 0.073 | 0.094 | 6 | 0.99 to 1.23 | 0.997 |
| 0 | 0.033 | 0.055 | 18 | 1.02 to 1.11 | 0.998 |
| 2 | 0.034 | 0.026 | 15 | 0.97 to 1.08 | 1.001 |
| 4 (4 labs) | 0.045 | 0.036 | 14 | 0.93 to 1.01 | 1.007 |
| 6 (4 labs) | 0.047 | 0.017 | 10 | 0.92 to 1.04 | 1.011 |
| 8 | 0.012 | 0.027 | 20 | 0.91 to 1.05 | 1.002 |
| 15 | 0.008 | 0.004 | 18 | 0.98 to 1.07 | 1.001 |
| 20 (4 labs) | 0.002 | 0.003 | 20 | 0.98 to 1.06 | 1.001 |

The Q3 run with the perturbation is inside at 7, 9 and 11 of 20 radii at z = 6, 8 and 15
and has the Q4 run's count at every other station.

Wall pressure in ρU², relative to z = 8 (the tap where every lab reads zero); the run's
values are interpolated between its axial wall bins:

| z | Labs, min to max (4 labs) | Q3, no perturbation | Q3, 1 % | Q4, 1 % |
|---|---|---|---|---|
| -22.6 | 0.731 to 0.781 | 0.711 | 0.713 | 0.717 |
| -15.8 | 0.731 to 0.782 | 0.711 | 0.713 | 0.716 |
| -12.9 | 0.704 to 0.755 | 0.687 | 0.690 | 0.693 |
| -11.4 | 0.640 to 0.668 | 0.608 | 0.611 | 0.620 |
| -10.0 | 0.024 to 0.118 | 0.206 | 0.209 | 0.211 |
| -7.5 (3 labs) | -0.031 to -0.013 | 0.062 | 0.064 | 0.072 |
| -5.0 | -0.096 to 0.019 | 0.013 | 0.015 | 0.021 |
| -2.5 | -0.137 to -0.009 | -0.029 | -0.026 | -0.021 |
| 0.0 | -0.196 to -0.057 | -0.063 | -0.061 | -0.056 |
| 0.5 | -0.120 to -0.066 | -0.065 | -0.063 | -0.057 |
| 2.0 | -0.086 to -0.065 | -0.066 | -0.064 | -0.059 |
| 4.0 | -0.086 to -0.063 | -0.070 | -0.068 | -0.062 |
| 6.0 | -0.054 to -0.037 | -0.047 | -0.050 | -0.047 |

- **Upstream of the cone** the Q4 run is 1.4 to 3.1 % below the lowest lab (0.717 against
  0.731 to 0.781 at the inlet); the three runs agree to 0.006 there.
- **At the throat's entrance the runs are far from the labs:** 0.21 against 0.02 to 0.12 at
  z = -10 and 0.06 to 0.07 against -0.03 to -0.01 at z = -7.5, in all three runs (within
  0.01 of each other; the Q4 run's halves within 0.009). z = -10 is where the cone meets
  the throat and the pressure falls steeply; the Re 500 runs were not resolved there at Q3.
- **From z = -2.5 to 6** the Q4 run is inside the labs' range at z = -2.5 and 6 and within
  0.009 of it at the four taps between; the Q3 runs are inside at five (no perturbation)
  and four (1 %) of those six taps and within 0.003 at the others.

**A strong inlet perturbation (15 %), Q3/Q2** (recorded 2026-12-07; human: "wait what do
we think is going on with the throat part?", "Yes, submit both", "Yes, record them"). One
more run, to test whether disturbances at the inlet change the throat: the Q3 1 % deck with
`perturbation: 0.15` and `perturbation_frequency: 0.1`, `t_final: 200`, statistics from
t = 120. Each mode then has 6.1 % of the inlet's mean velocity (6.8e-3 U) and a wavelength
of 1.1 to 6.7 d at the inlet's mean speed; the inflow never reverses. NCSA Delta, one A100,
the CUDA build of main f00cec5, one job (5.6 h): status ok at t = 200, 19,977 steps, no
rejected step, 10.9 outer iterations and six OIFS substeps per step, dt 0.0054 to 0.0139
after t = 120, peak device memory 13.2 GiB, divergence norm 0.68 at the end.

- **The separable inflow on a GPU: 1.00 s per step**, against 2.04 s for the 1 % pilot
  before it and 1.00 s for the unperturbed pilot (same mesh, orders and iterations). It is
  the first GPU run of that path.
- **The throat does not change.** Centreline 1.202, 1.241 and 1.262 at z = -5, -2 and 0,
  the pilots' values to 0.001, in both halves of the window (t = 120 to 160, 160 to 200);
  0.222 at z = -22. The wall pressure is within 0.007 of the 1 % pilot's at every tap
  (0.213 at z = -10, 0.069 at z = -7.5).
- **The disturbance decays in the inlet pipe.** Largest axial RMS fluctuation over a
  station's profile, in U:

  | z | Q3, no perturbation | Q3, 1 % | Q3, 15 % | Q4, 1 % |
  |---|---|---|---|---|
  | -22 | 1.38e-3 | 1.38e-3 | 4.51e-3 | |
  | -16 | 2.64e-3 | 2.64e-3 | 4.29e-3 | |
  | -12 (cone) | 1.71e-3 | 1.73e-3 | 3.00e-3 | |
  | -5 (throat) | 1.00e-2 | 9.96e-3 | 2.55e-2 | 4.32e-2 |

  The inlet pipe stays laminar with its parabolic mean profile (its Reynolds number is
  2167, and it is 12 d = 4 D long), so the labs' blunter inlet profile (0.169 to 0.207 on
  the centreline) is not reproduced by perturbing a laminar inflow.
- **The jet moves toward the Q4 run.** Centreline at z = 6, 8, 10, 12, 15 and 20: 1.079,
  0.737, 0.420, 0.290, 0.137 and 0.114 (first / second half: 1.069 / 1.089, 0.727 / 0.746,
  0.414 / 0.426, 0.275 / 0.304, 0.144 / 0.131, 0.109 / 0.119). At z = 6, 8 and 12 both
  halves are above every half window of the two Q3 pilots (at most 1.043, 0.705 and 0.227)
  and the run's means are within 0.02 of the Q4 run's (1.071, 0.742, 0.272). Against the
  labs: 6.4 %
  below the lowest at z = 6, inside at 8, 7.9 % below at 10, 3.1 % above the highest at 12,
  7.7 and 8.5 % below at 15 and 20; inside at 1 of 15 points. The window is 80 time units
  against the pilots' 200, so this is not a converged difference.

What it does not establish: why the labs' throat core is higher. Resolution (Q3 to Q4) and
inlet disturbances of this kind are ruled out as the cause in these runs. The labs' core
is nearly flat along the throat (1.26 to 1.30 at z = -5, -2 and 0 in four labs) where the
run's rises (1.20 to 1.26), and their wall pressure reaches the throat's level at its
entrance; both would fit a thicker, turbulent or transitional wall layer in the experiment,
but that is a reading, not a result. A turbulent inflow (a precursor or recycled pipe flow)
would test it; bessemer has none.

What these runs do not establish: they are pilots on one mesh, at two orders, with a
laminar inflow, and the jet statistics differ between their halves. They do not separate
the resolution from the inflow as the cause of the jet differences. Q3 to Q4 and the
perturbed laminar inflows (1 % and 15 %) leave the throat unchanged, but a turbulent or
measured inlet profile was not tried and neither was the level-1 mesh or Q6 (Q5 has run
since, below). The outlet
length (z = 30) was not checked at this Reynolds number. Not compared: FDA's Reynolds
stresses (the run's are sampled, but which component and scaling FDA's files hold was not
verified) and its wall shear stress data. The comparison scripts and the FDA data are not
committed.

**Re 6500 at Q5/Q4, and the averaging window** (recorded 2026-12-14; human: "ok I think we
need to run a finer job now?", "Yes, submit Q5", "record the Q5 results in the README and
status"). The Q4 pilot's deck at Q5/Q4: the level-0 mesh, the laminar inflow with its 1 %
perturbation, `t_final: 300`, statistics from t = 100. NCSA Delta, two A100 40 GB (one rank
each), the CUDA build of main f00cec5, two jobs (48 h to t = 268, then a restart of 6.2 h):
status ok at t = 300. 21.30M velocity + 3.64M pressure DOFs, 68,913 steps, no rejected step
in the last segment, dt 0.0024 to 0.0059 after t = 100, 10.7 outer iterations and six OIFS
substeps per step, **2.80 s per step**, 53.6 h of stepping, 108 GPU hours. Peak device
memory in the last segment 22.4 GiB (the larger of the two GPUs); divergence norm 0.54 at
the end.

Centreline axial velocity, in U; the halves are t = 100 to 200 and t = 200 to 300:

| z | Labs, min to max | Q5, whole window | Q5, first half | Q5, second half | Q4, second half |
|---|---|---|---|---|---|
| -22 (4 labs) | 0.169 to 0.207 | 0.222 | 0.222 | 0.222 | 0.222 |
| -16 | 0.178 to 0.214 | 0.223 | 0.222 | 0.223 | 0.223 |
| -12 | 0.411 to 0.561 | 0.405 | 0.405 | 0.406 | 0.406 |
| -10.5 (3 labs) | 0.824 to 0.844 | 0.801 | 0.797 | 0.805 | 0.803 |
| -5 | 1.263 to 1.395 | 1.205 | 1.202 | 1.208 | 1.206 |
| -2 | 1.290 to 1.432 | 1.242 | 1.241 | 1.244 | 1.244 |
| 0 | 1.280 to 1.392 | 1.262 | 1.261 | 1.263 | 1.264 |
| 2 | 1.295 to 1.383 | 1.262 | 1.262 | 1.262 | 1.259 |
| 4 (4 labs) | 1.272 to 1.386 | 1.248 | 1.246 | 1.250 | 1.251 |
| 6 (4 labs) | 1.152 to 1.238 | 1.134 | 1.205 | 1.063 | 1.035 |
| 8 | 0.704 to 0.846 | 0.798 | 0.878 | 0.719 | 0.710 |
| 10 (3 labs) | 0.456 to 0.480 | 0.484 | 0.537 | 0.430 | 0.435 |
| 12 (3 labs) | 0.277 to 0.281 | 0.284 | 0.332 | 0.237 | 0.282 |
| 15 | 0.149 to 0.160 | 0.156 | 0.172 | 0.141 | 0.146 |
| 20 (4 labs) | 0.124 to 0.131 | 0.117 | 0.118 | 0.116 | 0.141 |

Axial velocity variance on the centreline, in U² (the runs' R_zz; FDA's files hold a
Reynolds stress whose component and scaling were not verified, so the labs' column is for
the order of magnitude only):

| z | Labs, min to max | Q5, first half | Q5, second half | Q4, first half | Q4, second half |
|---|---|---|---|---|---|
| -12 | 2.4e-5 to 1.2e-4 | 1.1e-6 | 8.3e-8 | 1.6e-6 | 9.8e-8 |
| -5 | 6.0e-5 to 5.2e-4 | 5.3e-5 | 1.9e-4 | 8.1e-5 | 1.6e-4 |
| -2 | 3.7e-5 to 5.5e-4 | 4.1e-5 | 1.4e-4 | 8.4e-5 | 1.9e-4 |
| 0 | 2.7e-5 to 6.2e-2 | 3.7e-5 | 1.2e-4 | 7.5e-5 | 1.8e-4 |
| 2 | 1.5e-4 to 9.4e-4 | 4.5e-5 | 2.5e-4 | 1.1e-4 | 4.6e-4 |
| 4 | 4.9e-3 to 8.3e-3 | 3.8e-3 | 9.0e-3 | 5.8e-3 | 7.4e-3 |
| 6 | 3.2e-2 to 3.7e-2 | 2.2e-2 | 4.1e-2 | 3.5e-2 | 3.9e-2 |
| 8 | 4.9e-2 to 9.6e-2 | 4.8e-2 | 5.4e-2 | 4.5e-2 | 4.5e-2 |
| 15 | 5.1e-3 to 6.1e-3 | 5.7e-3 | 4.6e-3 | 3.7e-3 | 4.8e-3 |
| 20 | 1.06e-3 to 1.13e-3 | 5.5e-4 | 8.2e-4 | 4.3e-4 | 7.7e-4 |

- **The window t = 100 to 300 is not stationary, in either run.** In the Q5 run's first
  half the jet is long (above the highest lab at z = 8 to 15, by 3.7 to 18 %); in its second
  half it is short (7.8 % below the lowest lab at z = 6, inside at 8, 5.7, 14.4, 5.2 and
  7.1 % below at z = 10, 12, 15 and 20). The halves differ by 0.142, 0.159, 0.107 and 0.095
  at z = 6, 8, 10 and 12. The run's kinetic energy over 25-unit windows from t = 100: 12.62,
  12.67, 12.54, 12.37, 12.43, 12.20, 12.04, 12.05. The whole-window means, which are inside
  or within 1.6 % of the labs' range from z = 6 to 15, average the two states and are not a
  result.
- **The jet's length follows the fluctuation in the throat.** Between the halves the axial
  variance on the throat's centreline rose 3.2 to 3.5 times in the Q5 run (z = -5 to 0) and
  2.0 to 2.4 times in the Q4 run, and the jet shortened in both. The variance upstream of
  the throat fell at the same time (z = -12), so the throat's fluctuation does not come from
  the inflow perturbation. Where it comes from was not traced.
- **In the second half Q4 and Q5 agree:** within 0.028 on the centreline at z = 6, 8, 10
  and 15, 0.045 at z = 12 and 0.025 at z = 20, against the 0.142 between the Q5 run's own
  halves; the throat's variance is within a factor 1.5. The Q5 run's first half, read alone
  (as it was at t = 186, with 1.216, 0.885, 0.556 and 0.334 at z = 6 to 12), looked like a
  longer jet at the higher order; it was the transient.
- **Throat: unchanged.** 1.205, 1.242 and 1.262 at z = -5, -2 and 0, within 0.003 of the
  Q3 and Q4 pilots and within 0.006 between the halves: 1.4 to 4.6 % below the lowest lab
  from z = -5 to 4.
  Three orders, three perturbation levels and both halves give the same throat.
- **Second half against the labs:** inside the labs' range at 1 of 15 centreline points.
  The throat is low as above, and the jet breaks down too early, by roughly half a throat
  diameter going by the slope of the labs' centreline.

Radial profiles of the axial velocity downstream of the expansion, the Q5 run (RMS distance
from the labs' mean, and the radii inside the labs' envelope, of 20). Upstream of z = 2
every window has the Q4 pilot's numbers (0 of 20 inside at z = -5, 6 at -2, 18 at 0):

| z | Labs' own RMS spread | Whole window | First half | Second half |
|---|---|---|---|---|
| 2 | 0.026 | 0.033, 15 | 0.033, 15 | 0.033, 15 |
| 4 (4 labs) | 0.036 | 0.034, 16 | 0.060, 5 | 0.040, 14 |
| 6 (4 labs) | 0.017 | 0.017, 18 | 0.027, 14 | 0.052, 12 |
| 8 | 0.027 | 0.018, 20 | 0.060, 9 | 0.029, 13 |
| 15 | 0.004 | 0.003, 20 | 0.007, 18 | 0.009, 20 |
| 20 (4 labs) | 0.003 | 0.006, 20 | 0.006, 20 | 0.006, 20 |

Wall pressure in ρU², relative to z = 8:

| z | Labs, min to max (4 labs) | Q5, first half | Q5, second half |
|---|---|---|---|
| -22.6 | 0.731 to 0.781 | 0.738 | 0.712 |
| -12.9 | 0.704 to 0.755 | 0.715 | 0.689 |
| -11.4 | 0.640 to 0.668 | 0.639 | 0.613 |
| -10.0 | 0.024 to 0.118 | 0.260 | 0.236 |
| -7.5 (3 labs) | -0.031 to -0.013 | 0.096 | 0.070 |
| -5.0 | -0.096 to 0.019 | 0.044 | 0.017 |
| -2.5 | -0.137 to -0.009 | 0.002 | -0.024 |
| 0.0 | -0.196 to -0.057 | -0.033 | -0.060 |
| 2.0 | -0.086 to -0.065 | -0.035 | -0.062 |
| 4.0 | -0.086 to -0.063 | -0.037 | -0.066 |
| 6.0 | -0.054 to -0.037 | -0.034 | -0.051 |

- **The halves differ by a constant** (0.025 to 0.027 from z = -22.6 to 2): the zero tap at
  z = 8 is in the jet, which moved. The drop from the inlet to z = 0 is 0.771 and 0.772 in
  the two halves, and 0.773 and 0.774 in the Q4 and Q3 pilots.
- **That drop is 2.0 to 5.4 % below three labs' and 21 % below the fourth's** (0.788, 0.800
  and 0.816; 0.977).
- **The tap at z = -10 is not a usable comparison at this sampling.** It sits on the corner
  where the cone meets the throat (40.01 mm from the expansion), and the run's wall bins
  are 0.49 d wide: the two bins either side of the corner read 0.30 and 0.14 (the Q5 run at
  t = 186), and the labs' 0.10 to 0.12 (three labs) lies between them.
- **z = -7.5 is a real difference:** three labs read -0.03 to -0.01 there and rise by 0.031
  to 0.035 to z = -5; the runs read 0.06 to 0.10 and fall monotonically along the throat.
  A pressure minimum just inside the throat would fit a separation at its entrance corner
  in the experiment; the runs have none (the Q4 and Q5 runs' wall shear stress is positive
  in the first bin past the corner, the Q3 run's reversed). Not established: whether it is
  a separation or an effect of the taps.
- **The labs' velocities and pressures in the throat do not agree with each other.**
  Bernoulli's relation between the inlet pipe and the throat's core reproduces the runs'
  centreline velocity to 0.003 at z = -5, -2.5 and 0. Applied to two labs' own taps it gives
  1.217 and 1.232 at z = -5, where their PIV reads 1.268 and 1.286; a third lab's taps give
  1.337 against its 1.276. By their pressures those two labs' core at z = -5 is 1 to 2.5 %
  above the runs', by their PIV 5 to 7 %.

What this does not establish: that t = 200 to 300 is the stationary state. It is one window
of 100 time units, two orders agree in it, and the kinetic energy is flat only over the
last 50 time units. An extension of the Q5 run to t = 400 was queued and cancelled before
it started (Delta job 25262888, 2026-12-14): between the halves the jet went from longer
than the labs' to shorter, so a longer run would settle the window, not the mismatch. Nor
does it establish why the jet is short or the throat slow: the
mesh (one level, with the same axial cell sizes at every order), the laminar inflow and the
outlet at z = 30 are unchanged across all five runs, and none was varied. FDA's wall shear
stress data was not compared.
