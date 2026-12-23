# MuPhFASa

The MultiPHase Flow Adaptive Simulator (MuPhFASa) is a Lattice Boltzmann solver for multiphase flows built on the [AMReX](https://amrex-codes.github.io/amrex/) framework for adaptive mesh refinement (AMR).

Currently focused on single-phase flow validation (Couette, Poiseuille, Taylor-Green, lid-driven cavity, uniform forcing).

## Requirements

- C++17 compiler (GCC ≥ 10, Clang, or Intel)
- MPI (OpenMPI or MPICH) — optional for single-rank runs
- `git` with submodule support
- CMake ≥ 3.20 **or** GNU Make (both build systems are supported)
- Python 3: GNU Make builds run AMReX's buildInfo script; `matplotlib` / `yt` only for plotting and convergence scripts

Clone and initialize the vendored AMReX submodule:

```sh
git clone --recursive https://github.com/argonne-cps/muphfasa.git
# or, if already cloned:
git submodule update --init --recursive
```

## Building the solver

Two build systems are supported. Both default to **DIM=3, MPI on, EB off**.

### GNUMake (quick local builds)

```sh
# 3-D solver (default)
make -j$(nproc)

# 2-D solver
make -j$(nproc) DIM=2

# single-rank (no MPI), debug, or with EB
make -j$(nproc) DIM=2 USE_MPI=FALSE
make -j$(nproc) DIM=3 DEBUG=TRUE
make -j$(nproc) DIM=3 USE_EB=TRUE        # embedded-boundary support (off by default)
make -j$(nproc) DIM=3 USE_SYCL=TRUE      # SYCL build with Intel oneAPI (USE_SYCL=TRUE forces
                                         # COMP=sycl -> icpx; COMP=intel resolves to the same icpx)

# clean
make clean
```

This produces `muphfasa3d.gnu.MPI.ex` (or `muphfasa2d.gnu.MPI.ex` for `DIM=2`). Top-level GNUMake enables MPI by default; regression tests (see below) default to no MPI for quick single-rank runs.

### CMake (recommended for tests and installs)

```sh
# 3-D, no tests
cmake -S . -B build -Dmuphfasa_DIM=3
cmake --build build -j$(nproc)

# 2-D with tests enabled
cmake -S . -B build2d -Dmuphfasa_DIM=2 -Dmuphfasa_BUILD_TESTS=ON
cmake --build build2d -j$(nproc)

# with EB or without MPI
cmake -S . -B build -Dmuphfasa_ENABLE_EB=ON -Dmuphfasa_ENABLE_MPI=OFF
cmake --build build -j$(nproc)

# 3-D with MPI + SYCL (Intel oneAPI DPC++: icpx; AdaptiveCpp's acpp also works)
cmake -S . -B build-sycl -Dmuphfasa_DIM=3 -Dmuphfasa_ENABLE_SYCL=ON -DCMAKE_CXX_COMPILER=icpx
cmake --build build-sycl -j$(nproc)
```

The CMake binary is `build/muphfasa` (or `build2d/muphfasa`).

#### Build options

| GNUMake (`make VAR=...`) | CMake (`-DVAR=...`) | Default | Description |
|---|---|---|---|
| `DIM=2\|3` | `muphfasa_DIM=2\|3` | `3` | Dimensionality (also selects the lattice family: `D2Q5` / `D2Q9` for 2D, `D3Q7/15/19/27` for 3D; pick one with `lbm.lattice_type`). `D2Q5` and `D3Q7` have no diagonal velocities, so they do not reproduce the Navier-Stokes shear stress (use `D2Q9` / `D3Q19` for flow); they are meant for small test cases and scalar advection-diffusion work. `D3Q7` uses cs² = 1/4 (w₀ = 1/4, w_face = 1/8); every other lattice uses cs² = 1/3 |
| `USE_EB=TRUE/FALSE` | `muphfasa_ENABLE_EB=ON/OFF` | `FALSE/OFF` | AMReX embedded-boundary support |
| `USE_MPI=TRUE/FALSE` | `muphfasa_ENABLE_MPI=ON/OFF` | `TRUE/ON` | MPI parallelism |
| `USE_OMP=TRUE/FALSE` | `muphfasa_ENABLE_OMP=ON/OFF` | `FALSE/OFF` | OpenMP threading |
| `USE_CUDA/HIP=TRUE` | `muphfasa_ENABLE_CUDA/HIP=ON` | `FALSE/OFF` | NVIDIA/AMD GPU backends (mutually exclusive) |
| `USE_SYCL=TRUE` | `muphfasa_ENABLE_SYCL=ON` | `FALSE/OFF` | SYCL GPU backend (DPC++/icpx or AdaptiveCpp; GNUMake forces `COMP=sycl`). Mutually exclusive with CUDA/HIP |
| `DEBUG=TRUE/FALSE` | `CMAKE_BUILD_TYPE=Debug/Release` | `FALSE/Release` | Debug build |
| `USE_CONDUIT=TRUE USE_ASCENT=TRUE ASCENT_DIR=.. CONDUIT_DIR=..` | `muphfasa_ENABLE_ASCENT=ON -DAscent_DIR=<install>/lib/cmake/ascent` | `FALSE/OFF` | In situ visualization with Ascent (see below) |
| — | `muphfasa_BUILD_TESTS=ON/OFF` | `OFF` | Build unit + regression tests |

## Running the solver

```sh
# GNUMake build
./muphfasa3d.gnu.MPI.ex example_inputs/inputs.3d
mpirun -n 4 ./muphfasa3d.gnu.MPI.ex example_inputs/inputs.3d

# CMake build
./build/muphfasa example_inputs/inputs.3d
```

Example inputs are in `example_inputs/` (`inputs.2d`, `inputs.3d`). Key parameters are documented there.

## Collision models

`lbm.collision_model` selects `BGK` (default), `TRT` or `MRT`. For every model the shear viscosity is set the same way, `nu = cs^2 (tau - 1/2)`, with `tau` from `lbm.tau` or derived from `lbm.u_lat` / `lbm.mach` and `units.Re` / `units.nu_phys`.

| Key | Models | Default | Meaning |
|---|---|---|---|
| `lbm.magic_param` | TRT, MRT | `0.25` | Magic parameter Λ = (τ⁺ − ½)(τ⁻ − ½), which sets ω⁻. `0.25` is the most stable choice; `0.1875` puts halfway bounce-back walls exactly midway, independent of viscosity |
| `lbm.omega_minus` | TRT, MRT | — | ω⁻ directly (0 < ω⁻ < 2); give either this or `lbm.magic_param` |
| `lbm.mrt.s_e`, `s_eps`, `s_pi`, `s_zeta`, `s_q`, `s_m`, `s_t` | MRT | ω⁺ (even classes: e, ε, π, ζ) / ω⁻ (odd classes: q, m, t) | Relaxation rates of the non-hydrodynamic moment classes (0 < s < 2). `s_pi` exists for D3Q19/D3Q27, `s_m` for D3Q15/19/27, `s_zeta` and `s_t` for D3Q27 only |

- **TRT** relaxes the parts of f that are even and odd under c → −c with ω⁺ = 1/τ and ω⁻.
- **MRT** relaxes each class of an orthogonal moment basis at its own rate: Lallemand & Luo for D2Q9 (and reduced 5- and 7-moment bases for D2Q5 and D3Q7), d'Humières et al. (2002) for D3Q15/D3Q19, and a tensor-product basis for D3Q27. With the default rates MRT is identical to TRT, only slower, so set the `lbm.mrt.s_*` keys to make it differ. Λ = 3/16 wall exactness in MRT needs every odd-class rate equal (`s_q`, `s_m`, and `s_t` on D3Q27).
- Body forces (Guo scheme) work with all three models.
- `util/input_info` prints the resolved rates and checks these keys.

## Output: plotfiles, checkpoints and job_info

Every plotfile and checkpoint directory also gets a `job_info` text file, in the style of Castro and MAESTROeX. It records what the plotfile `Header` does not:
- **Model:** the lattice, the collision model and the rates in use (`collision.*`), and the derived lattice units (`derived.*`).
- **Run:** the command line and the input parameters you set (verbatim, so they can be reused as an inputs file).
- **Build:** the muphfasa version, the git describe of muphfasa and AMReX, the compiler and flags, and the grid and boundary conditions.

Build details come from AMReX's buildInfo in both build systems; GNUMake builds need `python3` and relink on every `make`.

The file is yt-readable: `yt.load("plt0001000")` returns an `AMReXDataset` with the `key = value` lines in `ds.parameters`, and with per-axis periodicity from the `Prob.lo_bc` line. Units still have to be given through `units_override`.

When restarting (`amr.restart`), the checkpoint's `job_info` is compared with the current inputs, and a warning lists any change of lattice, collision model or rates. Switching models mid-run is allowed.

## Initial conditions and iterative initialization

`initData()` (`src/Simulation/InitData.cpp`, overridable per problem like `EBFunc.cpp`) supplies the target density and velocity. By default the distributions are built from them in one shot, `f = feq(rho, u)`. That state has no non-equilibrium part and a density that need not match the velocity, so it radiates acoustic waves and is wrong at walls.

`init.strategy = relax` instead runs the Mei-style iterative initialization (Mei, Luo, Lallemand & d'Humieres 2006): pseudo-timesteps, with the boundary conditions, embedded boundaries and body force active, in which the velocity used for the equilibrium (and the Guo term) is held at the `initData()` target. Density and the non-equilibrium part adjust to it. No physical time passes (`time()` stays 0, the step counter is untouched) and it only runs on a fresh start; `amr.restart` ignores it.

```
init.strategy       = relax     # equilibrium (default) | relax
init.tol            = 1e-10     # stop when the change of rho and u between two checks < tol (lattice units)
init.max_iter       = 10000     # pseudo-step cap
init.check_interval = 10        # pseudo-steps between checks
init.final_reset    = 1         # afterwards pin the reported velocity to the target (mass and fneq kept)
init.run_on_max     = 0         # 0: abort if max_iter is reached before tol is met; 1: warn and continue
```

- **Forcing, fixed point and `init.final_reset`.** The pseudo-step collides exactly like the production (Guo) collision evaluated at the target velocity, so a forced steady state whose velocity is the target is itself a fixed point and reports the target (the forced EB pipe does, to ~1e-15). A constant force moves the fixed point, not the stability of the iteration. Where the target does not balance the momentum equation the streamed velocity settles at an offset instead; with a body force and no momentum sink (a fully periodic box) it is exactly `u_target + F/(omega rho)`, with `omega` the rate the momentum relaxes at (BGK ω, TRT/MRT ω⁻). The reset pass removes that offset without changing the mass: on the streamed populations it adds `feq(rho, u_target) - feq(rho, u_cur)` and pushes that correction back to the cells the populations come from, so the velocity reported after initialization (and seen by the first collision) is the target wherever the streaming sources are fluid cells. It is a no-op at an exact fixed point; its size is printed (a large one starts the run with a matching acoustic transient).
- **Convergence.** It is judged on the change of the streamed velocity, of the density *shape* (its change about the mean) and of the populations over one pseudo-step with the density change scaled out (this catches kinetic modes that density and velocity do not show). Whether the mean density counts depends on what sets it:
  - *anchored*, counted: a `PressureOutlet` fixes the level, or an `Inflow` / `InflowParabolic` fixes the mass flux (its bounce-back injects `rho_in U.n`; it pins the flux, not the level), so the mean has to settle;
  - *conserved*, not counted: only periodic and wall faces, so the conserved mass fixes the mean. Bouzidi EB walls are not mass-conservative and let it creep slowly (as they do during a run);
  - *open, unanchored*, not counted: a zero-gradient `Outflow` and no anchoring face, so nothing fixes the level.

  When the mean is not counted but still changes by more than `init.tol` per check at the end, a warning names the likely cause (EB walls, or a net flux through the `Outflow`), and the seed and relaxed mean densities are always printed.
- **Open boundaries need a compatible target.** The target's net mass flux through the open faces must vanish. With an `Inflow` the target must carry the inflow's mass flux: in an inflow / pressure-outlet channel the default quiescent target has no fixed point (the density piles up, a warning says so, and the relaxation aborts at `init.max_iter`); prescribe a flow-carrying target in `initData()`.
- **Boundary conditions.** Moving walls and inflows inject momentum on every pseudo-step; this is intended, the iteration finds the consistent state. A too-tight `init.tol` together with `init.run_on_max = 0` aborts the run at initialization; raise `init.max_iter`, loosen `init.tol`, or set `init.run_on_max = 1`.
- **Extending.** A new strategy is one value of `InitStrategy` (`src/LBM/Initialization.H`), one case in `SimulationImpl::setInitialConditions()` (no `default:`, so `-Wswitch` flags a missing case) and its kernels and driver in `src/LBM/Initialization.cpp` (the relaxation's loop, convergence test and reset pass are `relaxFixedVelocity()`; `SimulationImpl` only passes in its state, the target velocity and its ghost-cell fill).
- `util/input_info` reports the settings and warns about combinations that do not do what they suggest.

## In situ visualization (Ascent)

The solver can render images while it runs, using [Ascent](https://github.com/Alpine-DAV/ascent) through AMReX's Conduit Blueprint converter. It needs an Ascent install (built with MPI if the solver uses MPI), and is off unless the solver is built with it:

```sh
# CMake
cmake -S . -B build -Dmuphfasa_ENABLE_ASCENT=ON -DAscent_DIR=<ascent install>/lib/cmake/ascent
# GNUMake
make DIM=3 USE_CONDUIT=TRUE USE_ASCENT=TRUE ASCENT_DIR=<ascent install> CONDUIT_DIR=<conduit install>
```

Then enable it in the input file:

```
insitu.interval     = 500                          # every N steps; 0 (default) = off
insitu.actions_file = ascent_actions_3d.yaml       # what to render (default ascent_actions.yaml)
# insitu.backend    = openmp                       # optional Viskores backend for Ascent
```

The actions file is read by Ascent at every in situ step, so the pictures can be changed while the run is going, without recompiling. Examples are in `example_inputs/` (`ascent_actions_2d.yaml`: pseudocolor of `vy`; `ascent_actions_3d.yaml`: z-vorticity derived in Ascent, on a slice). Ascent sees `density`, `vx`, `vy`, `vz`, all in SI units, on the same grid as the plotfiles, plus one layer of ghost cells (not rendered) so derived quantities are continuous across boxes and boundaries. The ghost cells outside the domain hold the macroscopic version of each boundary condition (walls and inflows set the face velocity, outlets extrapolate). For gradients and vorticity use `use_cell_gradient: "true"`; Ascent's default point gradient needs two ghost layers. Ascent writes `<image_prefix><step>.png` into the directory the solver runs in. Ascent does not abort on a misspelled field name in the actions file, so check that the colour bar of the first image shows the expected range.

`insitu.interval` is independent of `amr.plot_int`; in situ runs are synchronous (the solver waits for Ascent). `util/input_info` reports the in situ settings.

> GPU builds are not tested: the field data is handed to Ascent as it is, and with AMReX's default settings it lives in device memory. A warning is printed at the first in situ step if it is not host-accessible; if Ascent cannot use it, run with `amrex.the_arena_is_managed=1`.

## Embedded boundaries

Build with `USE_EB=TRUE` (GNUMake) or `-Dmuphfasa_ENABLE_EB=ON` (CMake), set `geometry.use_eb = 1`, and
describe the body in an `EBFunc.cpp` placed next to the program's `GNUmakefile` (it shadows the default
`src/Geometry/EBFunc.cpp`, a box centered at the origin, exactly like `InitData.cpp`):

```cpp
#include <Geometry/EBFunc.H>

void muphfasa::EBFunc(const EBBuilder& build)
{
    // AMReX convention: the implicit function is > 0 in the solid, so `inside=false` makes the sphere a solid body.
    build(amrex::EB2::SphereIF(0.5, {0.0, 0.0}, /*inside=*/false));
}
```

Bodies are stationary and no-slip. A lattice node (cell center) is **solid iff the AMReX volume fraction is <= 0.5**
(exact for straight cuts, first-order for curved ones). The node types live in an amrex::EBFactory which holds cell flags
(`EBCellFlagFab`: covered = solid node, singlevalued = fluid or solid node based on volume fraction criterion, 
regular = interior fluid node) and the wall fractions in a `MultiCutFab`, both owned by `GeometryHandler` (`src/Geometry/GeometryHandler.H`); 
Inside a cut cell the wall is reconstructed as a plane through the AMReX boundary centroid `bcent` with the 
boundary normal `bnorm` pointing into the body, and every fluid->solid link `x -> s = x + c_n` gets a wall 
fraction `q` (distance from the fluid node to the wall over
the link length). Each link is stored exactly once (`ebFillQ`), in the cell the wall crosses the link in: at the
fluid node `x` if its own plane puts the wall in `x`'s half (`q < 1/2`), otherwise at the solid cut cell `s`
(`q >= 1/2`, possibly in the ghost layer of `x`'s box); `q = 1/2` when no plane gives a crossing in the owner's half
(e.g. grid-aligned walls). `fillEB` picks the formula from the owner's node type.

The wall is treated with **Bouzidi linear interpolation** (second order in the geometry), applied by `fillEB`
(`src/LBM/BCTypes/EmbeddedBoundary.H`) when filling the solid-node populations from the post-collision values `f*`:
`q < 1/2`: `f(s, opp n) = 2q f*(x,n) + (1-2q) f*(x-c_n, n)`;
`q >= 1/2`: `f(s, opp n) = f*(x,n)/(2q) + (1-1/(2q)) f*(x, opp n)`.
`q = 1/2` is exactly halfway bounce-back. Select the model with `eb.wall_model = bouzidi` (default) or `halfway`
(same node classification, `q = 1/2` everywhere, for A/B comparison). For `q < 1/2` a link needs the next fluid
node behind the first one; where it is missing (thin gaps, domain edge) that link falls back to `q = 1/2`, and 
the number of such links is printed at startup. The collide/stream kernel skips solid nodes. 
The **EB has priority over the domain BCs**:
ghost cells are filled in the order `FillBoundary` -> physical BCs -> `fillEB`, so ghost cells outside a
non-periodic face that lie inside the body are EB-solid and the EB overwrites the BC values there; keep the body
inside the domain if the BCs should own the domain faces. The force on the body is the Ladd momentum-exchange sum
over the wall links, `ebMomentumExchange` (`F = sum_links c_n (f*(x,n) + f(s, opp n))`, global sum).
In the plotfiles, the body is the region where **density and velocity are exactly zero**. 
See [`tests/regression/cylinder2d/`](tests/regression/cylinder2d/) for a worked example.

## Tests

### Unit tests (`tests/unit/`)

Unit tests cover lattices, equilibria, macroscopic moments, BC corners/edges, mass conservation, forcing, and the iterative initialization (`test_init_relax`). They are **CMake-only** (each `test_*.cpp` is its own executable sharing the solver sources).

```sh
# 3-D unit tests
cmake -S . -B build -Dmuphfasa_DIM=3 -Dmuphfasa_BUILD_TESTS=ON
cmake --build build -j$(nproc)
ctest --test-dir build --output-on-failure -R "^test_"

# 2-D unit tests (D2Q5 and D2Q9 lattices)
cmake -S . -B build2d -Dmuphfasa_DIM=2 -Dmuphfasa_BUILD_TESTS=ON
cmake --build build2d -j$(nproc)
ctest --test-dir build2d --output-on-failure

# run a single test directly
build2d/tests/test_bc_corners
build/tests/test_mass_conservation
```

> **Note:** tests are only built when the build directory is configured with `-Dmuphfasa_BUILD_TESTS=ON`. If your existing build was configured without it, re-run `cmake` with this flag (or configure a new build directory).

### Regression tests (`tests/regression/`)

Each case has its own `GNUmakefile` (standalone, no MPI) and a CMake target. See per-case READMEs for physics and expected results:

- [`couette/`](tests/regression/couette/) — transient Couette startup vs analytic
- [`poiseuille/`](tests/regression/poiseuille/) — Poiseuille flow (body-force, inflow, and `init.strategy = relax` variants)
- [`tgv2d/`](tests/regression/tgv2d/) — 2-D Taylor-Green vortex decay (2D only)
- [`lid2d/`](tests/regression/lid2d/) — 2-D lid-driven cavity vs Ghia et al. (2D only)
- [`uniform_force/`](tests/regression/uniform_force/) — periodic box with uniform Guo forcing
- [`init_relax_tgv/`](tests/regression/init_relax_tgv/) — iterative initialization (`init.strategy = relax`) on a velocity-only Taylor-Green start: density/pressure error against the exact solution, relax vs the equilibrium start (2D only)
- [`init_relax_pipe/`](tests/regression/init_relax_pipe/) — iterative initialization of the body-force-driven EB pipe (Guo forcing + Bouzidi walls + D3Q lattice); needs `USE_EB=TRUE` / `muphfasa_ENABLE_EB=ON` (3D only)
- [`cylinder2d/`](tests/regression/cylinder2d/) — 2-D flow past a cylinder: Schafer & Turek (1996) benchmark 2D-1 (Re=20, parabolic `InflowParabolic` inlet; `C_D`, `C_L`, `L_r`) and vortex shedding (Re=100); embedded boundary, needs `USE_EB=TRUE` / `muphfasa_ENABLE_EB=ON` (2D only)
- [`pipe_poiseuille/`](tests/regression/pipe_poiseuille/) — 2-D channel / 3-D circular pipe Poiseuille flow with EB walls; needs `USE_EB=TRUE` / `muphfasa_ENABLE_EB=ON`

GNUMake (from each case directory):

```sh
cd tests/regression/couette
make DIM=2                  # -> test_couette2d.gnu.ex
./test_couette2d.gnu.ex inputs

cd ../poiseuille
make DIM=3                  # -> test_poiseuille3d.gnu.ex
./test_poiseuille3d.gnu.ex inputs3d
```

CMake (from repo root):

```sh
cmake -S . -B build2d -Dmuphfasa_DIM=2 -Dmuphfasa_BUILD_TESTS=ON
cmake --build build2d -j$(nproc) --target test_couette
build2d/tests/test_couette tests/regression/couette/inputs
ctest --test-dir build2d -R regression --output-on-failure
```

Some convergence and plotting scripts (`convergence.py`, `plot_*.py`) require `fcompare` and `faverage` (AMReX tools) and `yt`/`matplotlib`; they are documented in each regression README.
