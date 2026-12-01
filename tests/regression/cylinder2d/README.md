# cylinder2d validation

Flow past a circular cylinder, the first regression of the embedded-boundary (EB) support
(stationary body; cut-cell geometry with Bouzidi linear-interpolation walls; node types come
from the AMReX EB factory and the per-link wall fractions `q` live in a `MultiCutFab`, both held
by `GeometryHandler`, see `src/LBM/BCTypes/EmbeddedBoundary.H` and the top-level README).
Two configurations share one test program, `main.cpp` (target `test_cylinder2d`), which prints PASS/FAIL per
check and **exits nonzero if any check fails**:

| input | Re | what is checked |
|---|---|---|
| `inputs_re20` | 20 | Schafer & Turek (1996) benchmark 2D-1: steady wake, `C_D`, `C_L`, recirculation length `L_r`, parabolic inflow profile |
| `inputs` | 100 | periodic vortex shedding: established, period scatter < 2 %, amplitude constant to 5 %, Strouhal number in 0.17 - 0.20 |

The force on the body comes from `ebMomentumExchange` (`src/LBM/BCTypes/EmbeddedBoundary.H`), the Ladd
momentum-exchange sum over the wall links `F = sum_links c_n (f*(x,n) + f(s, opp n))`;
`C = 2 F / (rho U^2 D)` with `U` the mean inflow velocity (`bc.lox_Uin`, or 2/3 of it for `InflowParabolic`).

## Re = 20: Schafer & Turek (1996) benchmark 2D-1 (`inputs_re20`)

M. Schafer, S. Turek, "Benchmark computations of laminar flow around a cylinder", in *Flow Simulation with
High-Performance Computers II*, Notes on Numerical Fluid Mechanics 52 (1996) 547-566. Steady case 2D-1:

- channel `2.2 m x 0.41 m`, cylinder `D = 0.1 m` centered at `(0.2, 0.2)` (0.005 m below the midline, so
  the wake is not symmetric and `C_L != 0`; `test.symmetric = 0` switches off the symmetry checks);
- `bc.lo_type = InflowParabolic NoSlip`: `U(0,y) = 4 Um y (H - y) / H^2`, `Um = bc.lox_Uin = 0.3 m/s`
  (mean `0.2 m/s`); `bc.hi_type = PressureOutlet NoSlip`; no-slip channel walls;
- `nu = 1e-3 m^2/s`, `rho = 1`, so `Re = U_mean D / nu = 20`. `units.ref_length` is the channel length
  (the unit converter takes it to span the cells of the longest direction) and `units.Re = Um * 2.2 / nu = 660`;
- reference intervals (Table 3 of the paper): `C_D` 5.57 - 5.59, `C_L` 0.0104 - 0.0110,
  `L_r = x_r - 0.25 m` 0.0842 - 0.0852 m (0.842 - 0.852 `D`), `L_r` measured on the line `y = 0.2 m`.

`InflowParabolic` is the `Inflow` halfway bounce-back with the face velocity `Uin * profile(x)` evaluated at each
link's face crossing (`src/LBM/BCTypes/InflowProfileKernel.H`); the test checks the first cell column against the
parabola (0.7 % at D = 20, 0.3 % at D = 30).

Default resolution `D = 20` cells (440 x 82, `dx = 5 mm`), `tau = 0.6` (`Um_lat = 0.05`, Ma 0.087), 60000 steps
(~1.5 min on 4 ranks; `C_D` settled to 1e-5, `C_L` to 5e-4). Output: 4 plotfiles (every 20000 steps) and the
step-0 checkpoint. At D = 20 the discretization error is 0.3 % (`C_D`), 1.3 % (`C_L`) and 1.5 % (`L_r`), so the
regression bands are the benchmark intervals widened only on the coarse-grid side (`C_D` 5.57 - 5.62,
`C_L` 0.0104 - 0.0114, `L_r` 0.825 - 0.852 `D`); the intervals themselves are verified by the grid study below.

### Grid study against the benchmark: `convergence.py`

Runs `inputs_re20` at `D/dx = 20, 30, 40` (D must be a multiple of 10 so the channel height `4.1 D` is whole cells)
with diffusive scaling (`tau` pinned, `u_lat ~ 1/D`, 100 convective times `D/U_mean`, i.e. steps `~ D^2`; no
plotfiles or checkpoints are written), computes the observed order from the three grids (any ratios) and the
Richardson extrapolation (`p = 2`, two finest grids), and fails if an extrapolated value is outside its benchmark
interval or the observed order of `C_D` is below 1.5.

```sh
python3 convergence.py --exe /path/to/test_cylinder2d --launcher "mpirun -np 6"   # needs numpy (+ matplotlib)
python3 convergence.py --exe ... --diameters 20 40 80                             # longer
python3 convergence.py --exe ... --wall-model halfway                             # A/B against halfway bounce-back
python3 convergence.py --reuse                                                    # re-analyze existing runs
```

Measured (Bouzidi, 6 MPI ranks; the D = 40 run, 240 k steps on 880 x 164 cells, dominates):

| `D/dx` | steps | Ma | `C_D` | `C_L` | `L_r/D` |
|---|---|---|---|---|---|
| 20 | 60 k | 0.087 | 5.6054 | 0.011146 | 0.8301 |
| 30 | 135 k | 0.058 | 5.5898 | 0.010940 | 0.8373 |
| 40 | 240 k | 0.043 | **5.5849** | **0.010817** | 0.8409 |
| observed order | | | 2.31 | 0.51 | 1.04 |
| Richardson (`p = 2`) | | | **5.5786** | **0.01066** | **0.8455** |
| Schafer & Turek | | | 5.57 - 5.59 | 0.0104 - 0.0110 | 0.842 - 0.852 |

At D = 40 `C_D` and `C_L` are inside the benchmark intervals and `L_r` is 0.13 % below its lower bound; all three
extrapolated values are inside. `C_D` converges at second order; `L_r` is close to first order on these grids (an
extrapolation with its observed `p = 1` gives 0.852, also inside) and `C_L`, a small difference of large surface
forces, is not yet in the asymptotic range, so only `C_D` is used for the order check (`--check`). The centerline
profile difference is reported but is not a usable order metric here (samples next to the body mix in solid nodes).

## Re = 100: vortex shedding (`inputs`)

Lengths are physical with the cylinder diameter `D = 1`; the channel is `20 D x 8 D` (blockage `D/Ly = 1/8`), the
cylinder is `6 D` from the inlet, `0.01 D` off the midline to break mirror symmetry so shedding starts promptly.
Uniform `Inflow` at x-lo, `PressureOutlet` at x-hi, periodic in y. `lbm.tau` is pinned, so `u_lat = Re_D nu_lat / D_lat`;
`units.ref_length` is the domain length (20) and `units.Re = Re_D * 20 / D = 2000`. 640 x 256 cells (`D` = 32),
`tau = 0.56`, `u_lat = 0.0625`, 100000 steps (~20 min), 802 solid cells / 132 boundary cells / 308 wall links.
Output: 11 plotfiles (every 10000 steps) and the step-0 checkpoint.

`EBFunc.cpp` builds `SphereIF(eb.radius, eb.center, /*inside=*/false)` from the `eb.*` inputs (both cases).
`eb.wall_model = halfway` (default `bouzidi`) keeps the same node
classification but forces `q = 1/2` on every link, for an A/B comparison of the interpolation.

## Build and run

```sh
# GNUMake (from this directory; USE_EB=TRUE is set in the GNUmakefile)
make -j6                                  # -> test_cylinder2d2d.gnu.ex
./test_cylinder2d2d.gnu.ex inputs_re20
./test_cylinder2d2d.gnu.ex inputs

# CMake (from repo root; EB and 2-D only)
cmake -S . -B build2d -Dmuphfasa_DIM=2 -Dmuphfasa_ENABLE_EB=ON -Dmuphfasa_BUILD_TESTS=ON
cmake --build build2d -j6 --target test_cylinder2d
ctest --test-dir build2d -R cylinder2d --output-on-failure   # regression_cylinder2d_re20 and regression_cylinder2d
```

Options (`name=value` on the command line or in the inputs): `test.mode` (`steady`/`shedding`), `test.probe`
(wake probe offset from the cylinder center, in `D`), `test.sample_int`, `test.discard` (fraction of the run
dropped from the analysis), `test.st_lo/st_hi`, `test.lr_lo/lr_hi`, `test.cd_lo/cd_hi`, `test.cl_lo/cl_hi` (checked when hi > lo),
`test.symmetric` (steady mode: check mirror symmetry, default 1), `test.inflow_tol`, and `cylinder2d.csv_prefix=<p>` to write
`<p>_history.csv` (probe `u`, `v`, `Cd`, `Cl` vs step) and `<p>_centerline.csv` (`u/U` along the wake axis).
In plotfiles the cylinder is the region where density and velocity are zero.

## Re = 100 measured values and tolerance bands

The bands are regression guards set around the values measured with this setup, not a literature validation.

| quantity | measured | literature, unbounded | note |
|---|---|---|---|
| Re = 100 `St` | 0.182 | ~0.165 | y-periodic row spaced 8 D apart raises St |
| Re = 100 `Cd` (mean) | 1.53 | ~1.3 - 1.4 | `Cl` rms 0.26 |
| Re = 100 period scatter | 0.04 % | | 17 periods in the window |
