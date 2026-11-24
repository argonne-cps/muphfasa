// SimulationSetup.cpp — Top-level simulation orchestration.
// Constructs and owns all AMReX data structures, and implements the
// collision -> streaming -> BC -> macroscopic update cycle.
//
// Templated on LatticeTag (see SimulationSetup.H); explicitly instantiated
// below for every lattice matching this build's AMREX_SPACEDIM, mirroring
// the explicit-instantiation pattern used throughout src/LBM/.

#include "SimulationSetup.H"

#include "InitData.H"
#include "IO/InputParser.H"
#include "IO/Checkpoint.H"
#include "IO/Plotfile.H"
#include "Geometry/GeometryHandler.H"
#include "LBM/BoundaryConditions.H"
#include "LBM/Collision.H"
#include "LBM/Equilibrium.H"
#include "LBM/LatticeDescriptor.H"
#include "LBM/Macroscopic.H"
#include "LBM/Streaming.H"
#include "LBM/Units.H"

#include <AMReX_BLProfiler.H>
#include <AMReX_GpuDevice.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>
#include <AMReX_Utility.H>

namespace muphfasa {

template <typename LatticeTag, typename CollisionModel>
SimulationImpl<LatticeTag, CollisionModel>::SimulationImpl(const InputParser& params)
    : m_params(params),
      m_insitu(params)
{

    // Set phys/lattice units. lbm.u_lat / lbm.tau (both optional) let the
    // user pin the lattice spacing directly; UnitConverter checks they're
    // mutually consistent (and with the other physical scales) if both are
    // given, and falls back to its own default u_lat if neither is.
    m_units = std::make_unique<UnitConverter>(params.refLength(),
                                              params.refVelocity(),
                                              params.refDensity(),
                                              params.ncells(),
                                              params.geometryProbLo(),
                                              params.geometryProbHi(),
                                              LatticeTag::cs2,
                                              params.reynoldsNumber(),
                                              params.physViscosity(),
                                              params.latticeVelocity(),
                                              params.relaxationTime());

    // Set collision param: omega = 1/tau.
    m_omega = amrex::Real(1.0) / m_units->relaxationTime();

    // Body force: physical acceleration -> lattice units, cached once.
    const auto accel_phys = params.forcingAccel();
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        m_force_lat[d] = m_units->toLatticeAcceleration(accel_phys[d]);
        if (accel_phys[d] != amrex::Real(0.0)) { m_has_forcing = true; }
    }

    // Setup Geometry of Problem
    m_geom_handler = std::make_unique<GeometryHandler>(params);
    if (params.useEB()) {
#ifdef AMREX_USE_EB
        m_geom_handler->initEB(params.geometryType());
#else
        amrex::Abort(
            "inputs: geometry.use_eb=1 but muphfasa was built without EB "
            "support; rebuild with USE_EB=TRUE (GNUMake) or "
            "-Dmuphfasa_ENABLE_EB=ON (CMake)");
#endif
    }
    m_geom_handler->buildBoxArray(params.maxGridSize());

    m_geom = m_geom_handler->geometry();
    m_ba   = m_geom_handler->boxArray();
    m_dm   = m_geom_handler->distMap();

    // init multifabs
    m_fin.define  (m_ba, m_dm, LatticeTag::Q,  LatticeTag::nGhost);
    m_fout.define  (m_ba, m_dm, LatticeTag::Q,   LatticeTag::nGhost);
    m_rho.define(m_ba, m_dm, 1,              0);
    m_vel.define(m_ba, m_dm, AMREX_SPACEDIM, 0);

    // setup boundary conditions
    buildBCManager();
}

template <typename LatticeTag, typename CollisionModel>
SimulationImpl<LatticeTag, CollisionModel>::~SimulationImpl() = default;

template <typename LatticeTag, typename CollisionModel>
void SimulationImpl<LatticeTag, CollisionModel>::initialize()
{
    const std::string restart = m_params.restartFile();
    if (restart.empty()) {
        setInitialConditions();
    } else {
        restartFromCheckpoint(restart);
    }
    fillGhostCells();
}

template <typename LatticeTag, typename CollisionModel>
void SimulationImpl<LatticeTag, CollisionModel>::restartFromCheckpoint(const std::string& dir_name)
{
    int chk_step = 0;
    amrex::Real chk_time = amrex::Real(0.0);
    readCheckpoint(dir_name, m_fin, m_geom, chk_step, chk_time);

    // The checkpoint was written after advance() at loop step chk_step, so
    // that step is complete: resume with the next one.
    m_time = chk_time;
    m_start_step = chk_step + 1;
}

template <typename LatticeTag, typename CollisionModel>
void SimulationImpl<LatticeTag, CollisionModel>::advance()
{
    BL_PROFILE("SimulationImpl::advance()");

    // fused stream then collide
    if (m_has_forcing) {
        pullCollideFusedMF<LatticeTag, CollisionModel>(m_fin, m_fout, m_omega, m_force_lat);
    } else {
        pullCollideFusedMF<LatticeTag, CollisionModel>(m_fin, m_fout, m_omega);
    }

    // swap pointers
    std::swap(m_fin, m_fout);

    // fill ghost
    fillGhostCells();

    // update time
    m_time += amrex::Real(1.0);
}

template <typename LatticeTag, typename CollisionModel>
void SimulationImpl<LatticeTag, CollisionModel>::updateMacroscopic(int step)
{
    // only compute macro variables if they haven't been filled for
    // this timestep
    if (step > m_macro_update_step) {
        // compute macroscopic NOTE: need to stream fstar_in first.
        // This is kind of wasted computation
        streamMF<LatticeTag>(m_fin, m_fout, m_geom);

        if (!m_has_forcing) {
            computeMacroscopic<LatticeTag>(m_fout, m_rho, m_vel);
        }
        else {
            computeMacroscopic<LatticeTag>(m_fout, m_rho, m_vel, m_force_lat);
        }

        m_macro_update_step = step;
    }
#ifdef AMREX_DEBUG
    else {
        amrex::Print() << "Macroscpic Values have already been updated for this timestep: " << step << std::endl;
    }
#endif

}

template <typename LatticeTag, typename CollisionModel>
void SimulationImpl<LatticeTag, CollisionModel>::writeOutput(int step)
{
    BL_PROFILE("SimulationImpl::writeOutput()");

    const bool plot_due   = m_params.plotInterval() > 0 && step % m_params.plotInterval() == 0;
    const bool insitu_due = m_insitu.due(step);

    if (plot_due || insitu_due) {

        updateMacroscopic(step);

        // Plotfiles and in situ output are in physical (SI) units; solver state stays lattice.
        const amrex::Real t_phys = m_units->toPhysicalTime(m_time);

        // copy rho/vel
        amrex::MultiFab rho_phys(m_rho.boxArray(), m_rho.DistributionMap(), m_rho.nComp(), 0);
        amrex::MultiFab vel_phys(m_vel.boxArray(), m_vel.DistributionMap(), m_vel.nComp(), 0);
        amrex::MultiFab::Copy(rho_phys, m_rho, 0, 0, m_rho.nComp(), 0);
        amrex::MultiFab::Copy(vel_phys, m_vel, 0, 0, m_vel.nComp(), 0);

        // convert units
        m_units->toPhysical(rho_phys, vel_phys);

        if (plot_due) {
            const std::string fname = plotfileName(m_params.plotfilePrefix(), step);
        writeMacroPlotfile(fname, rho_phys, vel_phys, m_geom, t_phys, step);
        }
        if (insitu_due) {
            m_insitu.execute(rho_phys, vel_phys, m_geom, t_phys, step);
        }
    }

    if (m_params.checkpointInterval() > 0 && step % m_params.checkpointInterval() == 0) {
        const std::string cname = checkpointName(m_params.checkpointPrefix(), step);
        writeCheckpoint(cname, m_fin, m_geom, step, m_time);
    }
}

template <typename LatticeTag, typename CollisionModel>
void SimulationImpl<LatticeTag, CollisionModel>::setInitialConditions()
{
    initData(m_rho, m_vel, *m_units);

    if (!m_has_forcing) {
        computeEquilibriumMF<LatticeTag>(m_rho, m_vel, m_fin);
    }
    else {
        // Guo initialisation: the reported velocity is u = (sum c f + F/2)/rho, so
        // to start at the requested u0 build f from feq(rho, u0 - F/(2 rho)), then
        // recompute the macroscopic fields to restore m_vel = u0.
        initVelCorrection(m_rho, m_vel, m_force_lat);

        computeEquilibriumMF<LatticeTag>(m_rho, m_vel, m_fin);
        computeMacroscopic<LatticeTag>(m_fin, m_rho, m_vel, m_force_lat);

    }

}

template <typename LatticeTag, typename CollisionModel>
void SimulationImpl<LatticeTag, CollisionModel>::fillGhostCells()
{
    BL_PROFILE("SimulationImpl::fillGhostCells()");

    // fill internal bounds/periodic
    m_fin.FillBoundary(m_geom.periodicity());

    // fill physical bounds via BCManager<LatticeTag> (see buildBCManager())
    (*m_phys_bc)(m_fin, 0, m_fin.nComp(), m_fin.nGrowVect(), m_time, 0);

    // sync for profiling
    amrex::Gpu::streamSynchronize();
}

template <typename LatticeTag, typename CollisionModel>
void SimulationImpl<LatticeTag, CollisionModel>::buildBCManager()
{
    const auto names = m_params.bcNames();

    // wall/inflow params in lattice units
    const auto rhoWall = m_units->toLatticeDensity(m_params.refDensity());
    auto Uwall = m_params.Uwall();
    auto Uin = m_params.Uinflow();
    const auto faceRho = m_params.faceDensity();
    for (int wall_idx=0; wall_idx < 2 * AMREX_SPACEDIM; ++wall_idx) {
        for (int dim=0; dim < AMREX_SPACEDIM; ++dim) {
            Uwall[wall_idx][dim] = m_units->toLatticeVelocity(Uwall[wall_idx][dim]);
            Uin[wall_idx][dim]   = m_units->toLatticeVelocity(Uin[wall_idx][dim]);
        }
    }
    BCManager<LatticeTag> bc_manager{};
    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
        for (int bound : {-1, 1}) {
            const std::string& name = names[faceIndex(dir, bound)];
            if (name == "Periodic") {
                AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
                    m_geom.isPeriodic(dir),
                    "buildBCManager: bc input requests \"Periodic\" on a "
                    "face whose Geometry is not periodic in that direction");
                continue; // no lbmBCtype to set; FillBoundary handles it
            }
            bc_manager.setFaceBC(dir, bound, parselbmBCtype(name));
            if (name == "MovingWall") {
                bc_manager.setFaceDensity(dir, bound, rhoWall);
                if (bound == -1)
                    bc_manager.setFaceVel(dir, bound, Uwall[2*dir]);
                else if (bound == 1)
                    bc_manager.setFaceVel(dir, bound, Uwall[2*dir+1]);
            } else if (name == "NoSlip") {
                bc_manager.setFaceDensity(dir, bound, rhoWall);
                amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> zero{AMREX_D_DECL(0.,0.,0.)};
                bc_manager.setFaceVel(dir, bound, zero);
            } else if (name == "Inflow") {
                // reuses the reference density as rho_in; see InputParser::Uinflow()
                bc_manager.setFaceDensity(dir, bound, rhoWall);
                if (bound == -1)
                    bc_manager.setFaceVel(dir, bound, Uin[2*dir]);
                else if (bound == 1)
                    bc_manager.setFaceVel(dir, bound, Uin[2*dir+1]);
            } else if (name == "PressureOutlet") {
                bc_manager.setFaceDensity(dir, bound,
                    m_units->toLatticeDensity(faceRho[faceIndex(dir, bound)]));
                amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> zero{AMREX_D_DECL(0.,0.,0.)};
                bc_manager.setFaceVel(dir, bound, zero);
            } else if (name == "Outflow") {
                bc_manager.setFaceDensity(dir, bound, rhoWall);
                amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> zero{AMREX_D_DECL(0.,0.,0.)};
                bc_manager.setFaceVel(dir, bound, zero);
            }
        }
    }
    bc_manager.finalize();

    amrex::Vector<amrex::BCRec> bcs = makeBCRecVector(names, LatticeTag::Q);

    amrex::GpuBndryFuncFab<BCManager<LatticeTag>> gpu_bndry_func(bc_manager);
    m_phys_bc = std::make_unique<PhysBCFunctType>(m_geom, bcs, gpu_bndry_func);
}

// ── Explicit instantiations ─────────────────────────────────────────────────
// Dimension-matched only: a 2D build only ever has D2Q9; a 3D build offers a
// runtime choice among D3Q15/D3Q19/D3Q27 (see SimulationFactory.cpp).
//
// Only BGK is instantiated for now, since TRT/MRT (Collision.H) don't yet
// implement collide(). Adding a new collision model means
// implementing it in Collision.cpp, then adding its instantiation lines here
// and wiring it into SimulationFactory.cpp's collision-model dispatch.
#if (AMREX_SPACEDIM == 2)
template class SimulationImpl<D2Q9, BGK>;
#else
template class SimulationImpl<D3Q15, BGK>;
template class SimulationImpl<D3Q19, BGK>;
template class SimulationImpl<D3Q27, BGK>;
#endif

} // namespace muphfasa
