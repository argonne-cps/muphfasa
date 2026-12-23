// SimulationSetup.H — Top-level simulation object for the muphfasa LBM solver.
// Owns all persistent AMReX data (Geometry, BoxArray, MultiFabs) and
// orchestrates initialisation, time-advance, and output.  Physics details
// are delegated to the LBM sub-modules.

#ifndef MUPHFASA_SIMULATION_SETUP_H
#define MUPHFASA_SIMULATION_SETUP_H

#include "ISimulation.H"
#include "IO/InSitu.H"
#include "IO/JobInfo.H"
#include "LBM/BoundaryConditions.H"
#include "Geometry/GeometryHandler.H"
#include "LBM/Collision.H"
#include "LBM/CollisionParams.H"

#include <AMReX_Array.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>
#include <AMReX_PhysBCFunct.H>
#include <AMReX_REAL.H>

#include <memory>

namespace muphfasa {

class InputParser;
class UnitConverter;

// LatticeTag fixes the velocity set (D2Q5, D2Q9, D3Q7, D3Q15, D3Q19, or D3Q27), and
// CollisionModel fixes the collision operator (BGK, TRT, MRT), both at
// compile time -- this is what lets the LBM kernels use compile-time-known
// component counts and constexpr lattice data on the GPU. The *runtime*
// choice of lattice and collision model (read from the input file) happens
// once, in makeSimulation() (SimulationFactory.H), which picks which
// SimulationImpl<LatticeTag, CollisionModel> to instantiate.
template <typename LatticeTag, typename CollisionModel>
class SimulationImpl : public ISimulation
{
public:
    explicit SimulationImpl(const InputParser& params);
    ~SimulationImpl() override;

    // ── Lifecycle ─────────────────────────────────────────────────────────
    // Set initial conditions and fill ghost cells, or, if amr.restart is set,
    // load f / time from that checkpoint and fill ghost cells.
    void initialize() override;

    // Advance by one time step: 
    // Fused Kernel for streaming -> collision -> boundary conditions
    void advance() override;

    // update density and velocity inbetween steps 
    void updateMacroscopic(int step, bool phys = true) override;
    // Convert cached rho/vel from lattice to physical units in place
    // (no streaming / recompute from populations).
    void convertMacroToPhysical() override;
    // Write plotfile and/or checkpoint when the output intervals are hit.
    void writeOutput(int step) override;

    // ── State accessors ───────────────────────────────────────────────────
    const amrex::MultiFab& f()   const noexcept override { return m_fin;   }
    const amrex::MultiFab& rho() const noexcept override { return m_rho; }
    const amrex::MultiFab& vel() const noexcept override { return m_vel; }

    amrex::Real time() const noexcept override { return m_time; }
    int startStep() const noexcept override { return m_start_step; }
    amrex::Real viscosity() const noexcept override { return m_nu_lat; }
    const CollisionRates& collisionRates() const noexcept override { return m_rates; }
    const UnitConverter& units() const noexcept override { return *m_units; }
    const amrex::Geometry& geom() const noexcept override { return m_geom; }
    bool hasEB() const noexcept override { return m_geom_handler->hasEB(); }
#ifdef AMREX_USE_EB
    const amrex::EBFArrayBoxFactory& EBFactory() const noexcept override { return m_geom_handler->EBFactory(); }
    const amrex::MultiCutFab& qval() const noexcept override { return m_geom_handler->qval(); }
#endif

private:
    // ── Input and unit conversion ─────────────────────────────────────────
    const InputParser&           m_params;
    InSitu                       m_insitu;   // Ascent hook, inert unless insitu.interval > 0
    std::unique_ptr<UnitConverter> m_units;

    // ── Collision model ───────────────────────────────────────────────────
    CollisionRates m_rates;                                  // resolved inputs (host)
    CollisionParams<LatticeTag, CollisionModel> m_coll{};   // kernel parameters
    amrex::Real m_nu_lat{};                                  // lattice viscosity

    // Uniform body force (lattice units). m_has_forcing is cached at
    // construction so advance() picks the forced or plain kernels once per
    // step; force-free runs execute exactly the unforced kernels.
    amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> m_force_lat{};
    bool m_has_forcing = false;

    // ── AMReX grid objects ────────────────────────────────────────────────
    std::unique_ptr<GeometryHandler<LatticeTag>> m_geom_handler;
    amrex::Geometry                  m_geom;
    amrex::BoxArray                  m_ba;
    amrex::DistributionMapping       m_dm;

    // ── Distribution function and macroscopic fields ──────────────────────
    amrex::MultiFab m_fin;     // standard distribution: LatticeTag::Q components
    amrex::MultiFab m_fout;    // output distribution in Fused: LatticeTag::Q components
    amrex::MultiFab m_rho;  // density:      1 component
    amrex::MultiFab m_vel;  // velocity:     AMREX_SPACEDIM components

    // Ghost layers on m_rho / m_vel, filled by updateMacroscopic() (see
    // MacroBCManager). One layer covers Ascent's gradient/vorticity with
    // use_cell_gradient: "true"; its default point gradient would need two.
    static constexpr int kMacroGhost = 1;

    // ── Boundary conditions ───────────────────────────────────────────────
    // LatBCManager set once at setup, used to set m_phys_bc
    using PhysBCFunctType = amrex::PhysBCFunct<amrex::GpuBndryFuncFab<LatBCManager<LatticeTag>>>;
    std::unique_ptr<PhysBCFunctType> m_phys_bc;
    // Outside-domain ghost fill for m_rho / m_vel (lattice units), see MacroBCManager
    using MacroBCFunctType = amrex::PhysBCFunct<amrex::GpuBndryFuncFab<MacroBCManager>>;
    std::unique_ptr<MacroBCFunctType> m_rho_bc;
    std::unique_ptr<MacroBCFunctType> m_vel_bc;

    // ── Time tracking ─────────────────────────────────────────────────────
    amrex::Real m_time = amrex::Real(0.0);

    // ── First loop step (0, or checkpoint step + 1 after a restart) ───────
    int m_start_step = 0;

    // ── Step of last macro update ─────────────────────────────────────────
    int m_macro_update_step = -1;

    // ── Private helpers ───────────────────────────────────────────────────
    void setInitialConditions();
    // init.strategy = relax: hands the equilibrium seed to relaxFixedVelocity
    // (LBM/Initialization.H) with the initData() velocity as target, then refreshes
    // m_rho / m_vel (lattice units). Called from setInitialConditions(), fresh starts
    // only. Never touches m_time, m_start_step or m_macro_update_step.
    void relaxInitialConditions();
    // m_rho / m_vel (lattice units, ghost cells filled) from the current m_fin; streams
    // into m_fout as scratch. Shared by updateMacroscopic() and relaxInitialConditions().
    void computeLatticeMacroscopic();
    void restartFromCheckpoint(const std::string& dir_name);
    jobinfo::RunInfo jobInfo(const std::string& kind, int step, amrex::Real io_time) const;
    void fillGhostCells();
    void fillMacroGhostCells();
    void buildBCManager();
};

} // namespace muphfasa

#endif // MUPHFASA_SIMULATION_SETUP_H
