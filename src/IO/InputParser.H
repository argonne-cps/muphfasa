// InputParser.H — Wrapper around AMReX ParmParse for muphfasa input files.
// Reads all solver parameters from the input file and exposes typed accessors.
// Unrecognised keys are silently ignored by ParmParse; this class enforces
// required keys and provides defaults for optional ones.

#ifndef MUPHFASA_INPUT_PARSER_H
#define MUPHFASA_INPUT_PARSER_H

#include "LBM/CollisionParams.H"

#include <AMReX_Array.H>
#include <AMReX_REAL.H>

#include <array>
#include <optional>
#include <string>

namespace muphfasa {

class InputParser
{
public:
    // Reads from the file already loaded by AMReX (specified on the command
    // line as the first positional argument, or via amrex.input_file).
    InputParser();

    // ── Grid ─────────────────────────────────────────────────────────────
    std::vector<int> ncells()       const;  // cells per direction
    int                              maxGridSize()  const;

    // ── Time stepping ─────────────────────────────────────────────────────
    int         maxStep()      const;
    amrex::Real stopTime()     const;  // physical end time (optional)

    // ── LBM parameters ───────────────────────────────────────────────────
    std::string latticeType()    const;  // "D2Q5" | "D2Q9" | "D3Q7" | "D3Q15" | "D3Q19" | "D3Q27"
    std::string collisionModel() const;  // "BGK" | "TRT" | "MRT"

    // tau (relaxation time), u_lat (dimensionless lattice reference velocity)
    // and mach (lattice Mach number, Ma = u_lat / cs) are three ways of
    // pinning the same lattice-spacing choice -- see UnitConverter. At most
    // one may be given (UnitConverter's constructor aborts otherwise);
    // nullopt means "not specified in the input file", not zero.
    // Supplying none falls back to UnitConverter's default u_lat.
    std::optional<amrex::Real> relaxationTime() const;  // lbm.tau
    std::optional<amrex::Real> latticeVelocity() const; // lbm.u_lat
    std::optional<amrex::Real> machNumber() const;      // lbm.mach

    // Collision-model inputs beyond tau (see CollisionParams.H):
    // lbm.collision_model, lbm.magic_param / lbm.omega_minus (TRT, MRT) and the
    // per-class MRT rates lbm.mrt.s_e, s_eps, s_pi, s_zeta, s_q, s_m, s_t. Any
    // other lbm.mrt.* entry is returned in bad_mrt_keys. Nothing is validated here.
    CollisionInputs collisionInputs() const;

    // ── Physical / unit parameters ────────────────────────────────────────
    std::optional<amrex::Real> reynoldsNumber() const;
    std::optional<amrex::Real> physViscosity()   const;   // [m^2/s]
    amrex::Real refLength()      const;   // [m]
    amrex::Real refVelocity()    const;   // [m/s]
    amrex::Real refDensity()     const;   // [kg/m^3]

    // ── Geometry ─────────────────────────────────────────────────────────
    std::vector<amrex::Real> geometryProbLo()   const;   // [m] AMREX_SPACEDIM entries
    std::vector<amrex::Real> geometryProbHi()   const;   // [m] AMREX_SPACEDIM entries
    bool        useEB()          const;
    std::string ebWallModel()    const;  // "bouzidi" (default) | "halfway"

    // ── Boundary conditions ───────────────────────────────────────────────
    // bc.lo_type = <x> [<y> [<z>]], bc.hi_type = <x> [<y> [<z>]], one name
    // per direction, each "NoSlip" | "FreeSlip" | "MovingWall" | "Inflow" | "InflowParabolic" | "Outflow" |
    // "PressureOutlet" | "Periodic"
    // Returned array order matches muphfasa::faceIndex(dir, bound) in
    // BoundaryConditions.H: [xlo, xhi, ylo, yhi, zlo, zhi].
    std::array<std::string, 2 * AMREX_SPACEDIM> bcNames() const;
    amrex::GpuArray<amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>, 2 * AMREX_SPACEDIM> Uwall() const;

    // Per-face inflow velocity (bc.lox_Uin, bc.hix_Uin, ...), same shape as
    // Uwall() but with no restriction on the normal component (inflow
    // velocity is expected to point into the domain). For InflowParabolic
    // faces it is the peak velocity of the profile.
    amrex::GpuArray<amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>, 2 * AMREX_SPACEDIM> Uinflow() const;

    // Per-face density [kg/m^3] for PressureOutlet faces (bc.lox_rho,
    // bc.hix_rho, ...); faces without the key default to units.ref_density.
    std::array<amrex::Real, 2 * AMREX_SPACEDIM> faceDensity() const;

    // ── Body force ────────────────────────────────────────────────────────
    // forcing.accel = <ax> [<ay> [<az>]]: uniform body force per unit mass
    // [m/s^2], applied with the Guo scheme in the collision step. Absent key
    // -> zero vector, which keeps the force-free fast path (no forcing
    // kernels run). Validated configurations: periodic streamwise forcing, and
    // Inflow + PressureOutlet (tests/regression/poiseuille/inputs_inflow). The
    // zero-gradient Outflow has no density anchor and drifts with NoSlip walls,
    // so do not pair it with forcing.
    amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> forcingAccel() const;

    // ── Initialization (init.*) ───────────────────────────────────────────
    // How the distributions are built from the target (rho, u) of initData():
    //   init.strategy       = equilibrium (default) | relax
    //                         equilibrium: f = feq(rho, u) in one shot.
    //                         relax: Mei-style iteration (Mei et al. 2006): pseudo-timesteps
    //                         (BCs, EB and body force included) with the velocity held at the
    //                         initData() target, until the density stops changing. No physical
    //                         time passes; fresh starts only (ignored on amr.restart).
    // The keys below only matter for init.strategy = relax:
    //   init.max_iter       = 10000   maximum number of pseudo-steps (>= 1)
    //   init.tol            = 1e-10   stop when the change of rho and of the streamed velocity between two checks < tol, lattice units (> 0)
    //   init.check_interval = 10      pseudo-steps between convergence checks (>= 1)
    //   init.final_reset    = 1       after the loop pin the reported velocity to the target
    //                                 (exact wherever the streaming sources are fluid cells; mass
    //                                 and the non-equilibrium part are kept)
    //   init.run_on_max     = 0       0: abort if max_iter is reached before tol is met
    //                                 1: print a warning and carry on
    // init.strategy is returned as written; InitStrategy parseInitStrategy() (LBM/Initialization.H)
    // turns it into the enum and aborts on an unknown name.
    std::string initStrategy()      const;
    int         initMaxIter()       const;
    amrex::Real initTol()           const;
    int         initCheckInterval() const;
    bool        initFinalReset()    const;
    bool        initRunOnMax()      const;

    // ── Output ───────────────────────────────────────────────────────────
    int         plotInterval()       const;
    int         checkpointInterval() const;
    std::string plotfilePrefix()     const;
    std::string checkpointPrefix()   const;

    // amr.restart = <checkpoint directory>: resume from a checkpoint written
    // by writeCheckpoint (e.g. chk0001000). Empty string -> fresh start.
    // sim.max_step stays an absolute step count, so a restart from step S
    // runs steps S+1 .. max_step.
    std::string restartFile()        const;

    // ── In situ visualization (Ascent) ───────────────────────────────────
    // insitu.interval     : run the in situ pipeline every N steps (0 = off).
    // insitu.actions_file : Ascent actions YAML/JSON (default ascent_actions.yaml).
    // insitu.backend      : optional Viskores backend for Ascent's runtime
    //                       (serial | openmp | cuda | ...); empty = Ascent default.
    int         insituInterval()     const;
    std::string insituActionsFile()  const;
    std::string insituBackend()      const;
};

} // namespace muphfasa

#endif // MUPHFASA_INPUT_PARSER_H
