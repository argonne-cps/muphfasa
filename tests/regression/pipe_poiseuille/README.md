# pipe_poiseuille — body-force-driven Poiseuille flow bounded by EB walls

The embedded-boundary (EB) analogue of `tests/regression/poiseuille`: a uniform body
force (`forcing.accel`, along x) drives flow through a duct whose walls are
**embedded boundaries** (cut cells + Bouzidi linear interpolation, `eb.wall_model`,
default `bouzidi`; `halfway` forces q = 1/2 on every link). Two geometries share one
test program, `main.cpp` (target `test_pipe_poiseuille`; 2D and 3D builds):

| inputs | geometry (local `EBFunc.cpp`) | analytic steady profile (lattice/index units, cell centre = index + 1/2) |
|---|---|---|
| `inputs` (2D) | planar channel along x between EB walls at `eb.wall_lo=0.07`, `eb.wall_hi=0.96` | `u(y) = F/(2 nu) (y-a)(b-y)`, `U_max = F (b-a)^2/(8 nu)` |
| `inputs3d` (3D) | circular pipe along x, `CylinderIF(eb.radius=0.4, direction=0, eb.center, inside=true)` — fluid inside the pipe | `u(r) = F/(4 nu) (R^2 - r^2)`, `U_max = F R^2/(4 nu)` |

`F = toLatticeAcceleration(forcing.accel[0])`, `nu = (tau - 1/2)/3`. The domain is
periodic in x; the y/z domain faces are `NoSlip`, but the **EB has priority over the
domain BCs** (`fillGhostCells()` runs `FillBoundary` -> physical BCs -> `fillEB` last),
so the EB walls own the flow and the domain faces never see fluid.

## Wall fractions q (2D base config)

`dx = 0.05`, so the walls sit at index y = 1.4 and 19.2 (cell centres at j+1/2). The
lower wall cuts the link between cell centres 1.5 and 0.5 at **q = 0.1 < 1/2**
(stored at the fluid node, the `2q f*(x,n) + (1-2q) f*(x-c_n,n)` branch), the upper
wall cuts the link between 18.5 and 19.5 at **q = 0.7 >= 1/2** (stored at the solid
node, the `f*(x,n)/(2q) + (1-1/(2q)) f*(x,opp n)` branch) — both Bouzidi branches
are exercised on every run. In 3D the pipe axis is offset from the cell centres by
(0.3, -0.3) cells — axis at (10.3, 9.7) in a 20x20 cross-section, R = 8 cells — so q
varies continuously around the circumference. Sanity check: with the walls moved onto
cell faces (`eb.wall_lo=0.05 eb.wall_hi=0.95`, q = 1/2 exactly), `bouzidi` and
`halfway` produce **bit-identical** results (l2 = 2.1976431e-3 both), as they must.

## What the test checks

`main.cpp` runs to `sim.max_step`, then over **fluid nodes only**
(solid nodes, `ebIsSolid(vfrac)` from `sim->EBFactory()`, skipped) against the analytic profile at the
same nodes, and prints PASS/FAIL per check (exit nonzero on failure) plus a
machine-readable `RESULT ...` line:

- `test.max_rel_err` — max |u_x - u_a| / U_max
- `test.l2_rel_err` — L2 relative error sqrt(sum (u_x-u_a)^2 / sum u_a^2)
- `test.max_transverse` — max transverse velocity / U_max
- `test.flow_rel_err` — |sum u_x - sum u_a| / |sum u_a| over the same fluid nodes
- `test.steady_tol` — drift of the mean u_x between the last two quarters of the
  sampled history, relative to U_max (steady-state check)

Tolerances in `inputs`/`inputs3d` are ~3x the measured values below.

## Build and run

```sh
# GNUMake (from this directory; USE_EB=TRUE is set in the GNUmakefile)
make -j6 DIM=2                                  # test_pipe_poiseuille2d.gnu.ex
./test_pipe_poiseuille2d.gnu.ex inputs
./test_pipe_poiseuille2d.gnu.ex inputs eb.wall_model=halfway   # A/B wall model (reads RESULT; tighter tols will FAIL by design)
make -j6 DIM=3                                  # test_pipe_poiseuille3d.gnu.ex
./test_pipe_poiseuille3d.gnu.ex inputs3d        # lbm.lattice_type=D3Q15/D3Q27 for the others

# CMake (from repo root; EB builds, 2D and 3D)
cmake -S . -B build2d -Dmuphfasa_DIM=2 -Dmuphfasa_ENABLE_EB=ON -Dmuphfasa_BUILD_TESTS=ON
cmake --build build2d -j6 --target test_pipe_poiseuille
ctest --test-dir build2d -R pipe_poiseuille --output-on-failure   # same for a 3D build dir
```

## Measured values (single rank, CPU)

Base configs: 2D `inputs` (4x20, 8000 steps = 2.5 H^2/nu_lat, tau = 0.8, nu_lat = 0.1,
F_lat = 1.25e-4, U_max = 0.0495, Ma = 0.086; 8 solid / 8 boundary cells, 24 wall links),
3D `inputs3d` (4x20x20, 4500 steps = 7 R^2/nu_lat, F_lat = 3.125e-4, U_max = 0.05,
Ma = 0.087; 804 solid / 240 boundary cells, 1128 wall links). `RESULT` quantities:

| config | wall model | max_rel_err | l2_rel_err | max_transverse | flow_rel_err | steady_drift | runtime |
|---|---|---|---|---|---|---|---|
| 2D, 8000 steps | bouzidi | 4.38e-3 | 3.21e-3 | 1.0e-14 | 1.15e-3 | 2.0e-7 | 1.2 s |
| 2D, 8000 steps | halfway | 8.65e-2 | 6.21e-2 | 1.4e-13 | 3.35e-2 | 2.8e-7 | 1.2 s |
| 3D, 4500 steps | bouzidi | 1.04e-2 | 1.04e-2 | 3.0e-4 | 1.17e-2 | 1.2e-4 | 3.7 s |
| 3D, 4500 steps | halfway | 7.26e-2 | 6.27e-2 | 1.3e-4 | 6.24e-2 | 8.5e-12 | 4.4 s |

Bouzidi is ~15x (2D) / ~6x (3D) more accurate than halfway on the misaligned walls,
as expected. The small steady transverse velocity in 3D (3e-4 of U_max) is a
grid-asymmetry effect: the pipe axis (10.3, 9.7) is not a symmetry point of the
20x20 grid, so the discrete wall is not mirror-symmetric about the axis.

Steady state was verified by rerunning at 1.5x the steps: 2D is identical to 8
digits (l2 3.2146781e-3 at both 8000 and 12000 steps); 3D changes by < 3 % between
3000 and 4500 steps (l2 1.073e-2 -> 1.044e-2), so `inputs3d` uses 4500 steps.

## Resolution study: `convergence.py`

Physical problem fixed (EB walls at the same physical positions), `lbm.tau = 0.8`
pinned (diffusive scaling, nu_lat constant), `forcing.accel` scaled like 1/dx so
U_max and Ma stay constant, and each run lasts `--time-factor` H^2/nu (2D) or
R^2/nu (3D) (default 2.5; all study runs reached steady state, drift < 1e-7):

```sh
python3 convergence.py --exe /tmp/build_pipe2d/tests/test_pipe_poiseuille                 # 2D, N = 16 32 64
python3 convergence.py --exe /tmp/build_pipe3d/tests/test_pipe_poiseuille --dim 3 --time-factor 4.0   # 3D, N = 20 30 40
python3 convergence.py --exe ... --wall-model halfway --min-order 0.9                      # first-order reference
```

Measured (l2_rel_err, order per consecutive pair `p = log(e_prev/e)/log(N/N_prev)`):

| study | N | l2_rel_err | order_l2 | overall order |
|---|---|---|---|---|
| 2D bouzidi | 16 / 32 / 64 | 5.70e-3 / 1.49e-3 / 4.47e-4 | 1.94 / 1.73 | 1.84 (16->64) |
| 3D bouzidi | 20 / 30 / 40 | 1.08e-2 / 6.24e-3 / 2.36e-3 | 1.35 / 3.38 | 2.20 (20->40) |
| 2D halfway | 16 / 32 / 64 | 7.02e-2 / 5.01e-2 / 2.56e-2 | 0.49 / 0.97 | 1.01 (16->64) |

Bouzidi converges at ~2nd order overall (the pair-wise order fluctuates with the
wall fraction q — q_lo = 0.38/0.26/0.02 at N = 16/32/64 and the upper wall switches
between the q<1/2 and q>=1/2 branches — the known BGK/tau-dependence of the linear
Bouzidi wall model), while halfway is cleanly first order on the misaligned walls.
Raw runs are in `convergence_runs*/` and the tables in
`pipe_poiseuille{2,3}d_convergence*.csv` (all git-ignored).
