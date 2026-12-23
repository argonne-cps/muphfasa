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
#include "IO/JobInfo.H"
#include "IO/Plotfile.H"
#include "Geometry/GeometryHandler.H"
#include "LBM/BCTypes/EmbeddedBoundary.H"
#include "LBM/BoundaryConditions.H"
#include "LBM/Collision.H"
#include "LBM/Equilibrium.H"
#include "LBM/Initialization.H"
#include "LBM/LatticeDescriptor.H"
#include "LBM/Macroscopic.H"
#include "LBM/Streaming.H"
#include "LBM/Units.H"

#include <AMReX_BLProfiler.H>
#include <AMReX_GpuDevice.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>
#include <AMReX_Utility.H>

#include <algorithm>
#include <array>
#include <cmath>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace muphfasa {

template <typename LatticeTag, typename CollisionModel>
SimulationImpl<LatticeTag, CollisionModel>::SimulationImpl(const InputParser& params)
    : m_params(params),
      m_insitu(params)
{

    // Set phys/lattice units. lbm.u_lat / lbm.tau / lbm.mach (all optional) let
    // the user pin the lattice spacing directly; UnitConverter aborts if more
    // than one is given, and falls back to its own default u_lat=0.1 if none is.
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
                                              params.relaxationTime(),
                                              params.machNumber());

    // Collision model: omega+ = 1/tau sets the viscosity for every model; TRT
    // and MRT add omega- (lbm.magic_param / lbm.omega_minus) and MRT its
    // per-class rates (lbm.mrt.s_*). See CollisionParams.H.
    {
        CollisionInputs cin = params.collisionInputs();
        cin.model = CollisionModel::name;
        RateReport report;
        m_rates = resolveCollisionRates(cin, m_units->relaxationTime(), LatticeTag::name, report);
        for (const auto& w : report.warnings) { amrex::Print() << "WARNING: " << w << "\n"; }
        for (const auto& n : report.notes)    { amrex::Print() << "Note: " << n << "\n"; }
        if (!report.errors.empty()) {
            std::string msg = "collision model inputs:";
            for (const auto& e : report.errors) { msg += "\n  " + e; }
            amrex::Abort(msg);
        }
        amrex::Print() << "Collision " << collisionSummary(m_rates) << "\n";
        m_coll = makeCollisionParams<LatticeTag, CollisionModel>(m_rates);
        m_nu_lat = LatticeTag::cs2 * (amrex::Real(1.0) / m_rates.omega_plus - amrex::Real(0.5));
    }

    // Body force: physical acceleration -> lattice units, cached once.
    const auto accel_phys = params.forcingAccel();
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        m_force_lat[d] = m_units->toLatticeAcceleration(accel_phys[d]);
        if (accel_phys[d] != amrex::Real(0.0)) { m_has_forcing = true; }
    }

    // Setup Geometry of Problem
    m_geom_handler = std::make_unique<GeometryHandler<LatticeTag>>(params);
    m_geom_handler->buildBoxArray(params.maxGridSize());

    // init EB
    if (params.useEB()) {
#ifdef AMREX_USE_EB
    m_geom_handler->initEB();
#else 
    amrex::Abort(
        "inputs: geometry.use_eb=1 but muphfasa was built without EB "
        "support; rebuild with USE_EB=TRUE (GNUMake) or "
        "-Dmuphfasa_ENABLE_EB=ON (CMake)");
#endif
    }

    m_geom = m_geom_handler->geometry();
    m_ba   = m_geom_handler->boxArray();
    m_dm   = m_geom_handler->distMap();

    // init multifabs
    m_fin.define  (m_ba, m_dm, LatticeTag::Q,  LatticeTag::nGhost);
    m_fout.define  (m_ba, m_dm, LatticeTag::Q,   LatticeTag::nGhost);
    m_rho.define(m_ba, m_dm, 1,              kMacroGhost);
    m_vel.define(m_ba, m_dm, AMREX_SPACEDIM, kMacroGhost);

    // setup boundary conditions
    buildBCManager();
}

template <typename LatticeTag, typename CollisionModel>
SimulationImpl<LatticeTag, CollisionModel>::~SimulationImpl() = default;

template <typename LatticeTag, typename CollisionModel>
void SimulationImpl<LatticeTag, CollisionModel>::initialize()
{
    BL_PROFILE("SimulationImpl::initialize()");

    const std::string restart = m_params.restartFile();
    if (restart.empty()) {
        setInitialConditions();
    } else {
        // the checkpoint already holds an evolved state: nothing to relax
        if (parseInitStrategy(m_params.initStrategy()) != InitStrategy::Equilibrium) {
            amrex::Print() << "init.strategy = " << m_params.initStrategy()
                           << " is ignored on restart (amr.restart is set).\n";
        }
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

    // Warn (but continue) if the checkpoint was written with another lattice,
    // collision model or rates: switching models mid-run is allowed.
    const auto saved = jobinfo::readParams(dir_name);
    if (!saved.empty()) {
        std::vector<std::pair<std::string, std::string>> now = collisionKeyValues(m_rates);
        now.emplace_back("lbm.lattice_type", LatticeTag::name);
        std::string diffs;
        for (const auto& [key, value] : now) {
            const auto it = saved.find(key);
            if (it == saved.end()) { continue; }
            bool same = (it->second == value);
            if (!same) {
                try {
                    const double a = std::stod(it->second), b = std::stod(value);
                    same = std::abs(a - b) <= 1e-12 * std::max(std::abs(a), std::abs(b));
                } catch (const std::exception&) {}
            }
            if (!same) { diffs += "\n    " + key + ": checkpoint " + it->second + ", now " + value; }
        }
        if (!diffs.empty()) {
            amrex::Print() << "WARNING: restarting from " << dir_name
                           << " with different model settings than it was written with:" << diffs << "\n";
        }
    }

    // The checkpoint was written after advance() at loop step chk_step, so
    // that step is complete: resume with the next one.
    m_time = chk_time;
    m_start_step = chk_step + 1;

#ifdef AMREX_USE_EB
    // as in setInitialConditions: the fused kernel never writes solid cells
    if (m_geom_handler->hasEB()) {
        amrex::MultiFab::Copy(m_fout, m_fin, 0, 0, m_fin.nComp(), 0);
    }
#endif
}

template <typename LatticeTag, typename CollisionModel>
void SimulationImpl<LatticeTag, CollisionModel>::advance()
{
    BL_PROFILE("SimulationImpl::advance()");

    // fused stream then collide. The body-force model is a compile-time policy
    // (NoForce / GuoForce, Collision.H), chosen once here per step.
    auto pullCollide = [&](auto const& force) {
#ifdef AMREX_USE_EB
        if (m_geom_handler->hasEB()) {
            // solid cells are skipped
            pullCollideFusedMF<LatticeTag, CollisionModel>(m_fin, m_fout, m_geom_handler->EBFactory(), m_coll, force);
            return;
        }
#endif
        pullCollideFusedMF<LatticeTag, CollisionModel>(m_fin, m_fout, m_coll, force);
    };
    if (m_has_forcing) {
        pullCollide(GuoForce{m_force_lat});
    } else {
        pullCollide(NoForce{});
    }

    // swap pointers
    std::swap(m_fin, m_fout);

    // fill ghost
    fillGhostCells();

    // update time
    m_time += amrex::Real(1.0);
}

template <typename LatticeTag, typename CollisionModel>
void SimulationImpl<LatticeTag, CollisionModel>::updateMacroscopic(int step, bool phys)
{
    BL_PROFILE("SimulationImpl::updateMacroscopic()");

    // only compute macro variables if they haven't been filled for
    // this timestep
    if (step > m_macro_update_step) {
        computeLatticeMacroscopic();

        // convert to physical units (ghost cells included)
        if (phys) { convertMacroToPhysical(); }

        m_macro_update_step = step;
    }
#ifdef AMREX_DEBUG
    else {
        amrex::Print() << "Macroscpic Values have already been updated for this timestep: " << step << std::endl;
    }
#endif

}

template <typename LatticeTag, typename CollisionModel>
void SimulationImpl<LatticeTag, CollisionModel>::convertMacroToPhysical()
{
    m_units->toPhysical(m_rho, m_vel);
}

template <typename LatticeTag, typename CollisionModel>
void SimulationImpl<LatticeTag, CollisionModel>::computeLatticeMacroscopic()
{
    BL_PROFILE("SimulationImpl::computeLatticeMacroscopic()");

    // the stored state is post-collision, so stream first (m_fout is scratch here).
    // This is kind of wasted computation
    streamMF<LatticeTag>(m_fin, m_fout, m_geom);

    if (!m_has_forcing) {
        computeMacroscopic<LatticeTag>(m_fout, m_rho, m_vel);
    }
    else {
        computeMacroscopic<LatticeTag>(m_fout, m_rho, m_vel, m_force_lat);
    }
#ifdef AMREX_USE_EB
    // embedded solid nodes carry no physical state: rho = u = 0 there
    if (m_geom_handler->hasEB()) {
        m_geom_handler->zeroSolid(m_rho);
        m_geom_handler->zeroSolid(m_vel);
    }
#endif
    fillMacroGhostCells();
}

template <typename LatticeTag, typename CollisionModel>
void SimulationImpl<LatticeTag, CollisionModel>::writeOutput(int step)
{
    BL_PROFILE("SimulationImpl::writeOutput()");

    const bool plot_due   = m_params.plotInterval() > 0 && step % m_params.plotInterval() == 0;
    const bool insitu_due = m_insitu.due(step);

    if (plot_due || insitu_due) {

        // calc physical rho and vel
        updateMacroscopic(step);

        // Plotfiles and in situ output are in physical (SI) units; solver state stays lattice.
        const amrex::Real t_phys = m_units->toPhysicalTime(m_time);

        if (plot_due) {
            const std::string fname = plotfileName(m_params.plotfilePrefix(), step);
            const amrex::Real t0 = amrex::second();
#ifdef AMREX_USE_EB
            if (m_geom_handler->hasEB()) {
                writeMacroPlotfile(fname, m_rho, m_vel, m_geom, t_phys, step,
                                   m_geom_handler->EBFactory());
            } else
#endif
            {
                writeMacroPlotfile(fname, m_rho, m_vel, m_geom, t_phys, step);
            }
            jobinfo::write(fname, jobInfo("Plotfile", step, amrex::second() - t0));
        }
        if (insitu_due) {
#ifdef AMREX_USE_EB
            if (m_geom_handler->hasEB()) {
                m_insitu.execute(m_rho, m_vel, m_geom, t_phys, step,
                                 m_geom_handler->EBFactory());
            } else
#endif
            {
                m_insitu.execute(m_rho, m_vel, m_geom, t_phys, step);
            }
        }
    }

    if (m_params.checkpointInterval() > 0 && step % m_params.checkpointInterval() == 0) {
        const std::string cname = checkpointName(m_params.checkpointPrefix(), step);
        const amrex::Real t0 = amrex::second();
        writeCheckpoint(cname, m_fin, m_geom, step, m_time);
        jobinfo::write(cname, jobInfo("Checkpoint", step, amrex::second() - t0));
    }
}

template <typename LatticeTag, typename CollisionModel>
jobinfo::RunInfo SimulationImpl<LatticeTag, CollisionModel>::jobInfo(const std::string& kind, int step,
                                                                      amrex::Real io_time) const
{
    jobinfo::RunInfo info;
    info.kind = kind;
    info.step = step;
    info.time_phys = m_units->toPhysicalTime(m_time);
    info.io_time = io_time;
    info.restart_from = m_params.restartFile();
    info.lattice = LatticeTag::name;
    info.collision = CollisionModel::name;
    info.model = collisionKeyValues(m_rates);
    auto add = [&] (const std::string& key, amrex::Real v) {
        std::ostringstream os;
        os.precision(10);
        os << v;
        info.model.emplace_back("derived." + key, os.str());
    };
    add("nu_lat", m_nu_lat);
    add("u_lat", m_units->latticeVelocity());
    add("Ma", m_units->machNumber());
    add("Re", m_units->reynoldsNumber());
    add("dx", m_units->dx());
    add("dt", m_units->dt());
    add("cs2", LatticeTag::cs2);
    info.bc_names = m_params.bcNames();
    info.geom = &m_geom;
    info.ba = &m_ba;
    return info;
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

#ifdef AMREX_USE_EB
    // The fused kernel never writes solid cells, so give both buffers the same
    // finite initial state there. (updateMacroscopic streams over every cell,
    // so solid-cell populations are not preserved; fluid nodes never read
    // them except through the links fillEB rewrites every step.)
    if (m_geom_handler->hasEB()) {
        amrex::MultiFab::Copy(m_fout, m_fin, 0, 0, m_fin.nComp(), 0);
    }
#endif

    // Strategy-specific refinement of the equilibrium seed. No `default:`, so
    // -Wswitch flags a new InitStrategy that is not handled here.
    switch (parseInitStrategy(m_params.initStrategy())) {
        case InitStrategy::Equilibrium:
            break;   // the seed is the initial state
        case InitStrategy::FixedVelocityRelax:
            relaxInitialConditions();
            break;
    }
}

template <typename LatticeTag, typename CollisionModel>
void SimulationImpl<LatticeTag, CollisionModel>::relaxInitialConditions()
{
    BL_PROFILE("SimulationImpl::relaxInitialConditions()");

    RelaxControl ctl;
    ctl.max_iter       = m_params.initMaxIter();
    ctl.tol            = m_params.initTol();
    ctl.check_interval = m_params.initCheckInterval();
    ctl.final_reset    = m_params.initFinalReset();
    ctl.run_on_max     = m_params.initRunOnMax();
    const auto bc_names = m_params.bcNames();
    ctl.density_mode   = meanDensityMode({bc_names.begin(), bc_names.end()});

    // Target velocity (lattice units). Snapshot it here, after the forced seeding in
    // setInitialConditions() restored m_vel = u0.
    amrex::MultiFab u_target(m_ba, m_dm, AMREX_SPACEDIM, 0);
    amrex::MultiFab::Copy(u_target, m_vel, 0, 0, AMREX_SPACEDIM, 0);

    // The loop, convergence test and reset pass live in relaxFixedVelocity (LBM/Initialization.H).
    // It swaps m_fin / m_fout by value, so fillGhostCells() always acts on the current state.
    // The body-force model is a compile-time policy, picked once here like in advance().
    auto relax = [&](auto const& force) {
        relaxFixedVelocity<LatticeTag, CollisionModel>(m_fin, m_fout, u_target, *m_geom_handler,
                                                       m_coll, force, ctl, [this] { fillGhostCells(); });
    };
    if (m_has_forcing) { relax(GuoForce{m_force_lat}); }
    else               { relax(NoForce{}); }

    // Macroscopic fields of the relaxed state, left in lattice units. updateMacroscopic() is
    // deliberately not used: its per-step cache and in-place conversion to SI would make
    // writeOutput(0) skip the real update.
    computeLatticeMacroscopic();

#ifdef AMREX_USE_EB
    // the fused kernels never write solid cells: both buffers must hold the same finite state there
    if (m_geom_handler->hasEB()) {
        amrex::MultiFab::Copy(m_fout, m_fin, 0, 0, m_fin.nComp(), 0);
    }
#endif
}

template <typename LatticeTag, typename CollisionModel>
void SimulationImpl<LatticeTag, CollisionModel>::fillGhostCells()
{
    BL_PROFILE("SimulationImpl::fillGhostCells()");

    // fill internal bounds/periodic skip rest population 
    m_fin.FillBoundary(1, LatticeTag::Q-1, m_geom.periodicity());

    // fill physical bounds via LatBCManager<LatticeTag> (see buildBCManager())
    (*m_phys_bc)(m_fin, 1, m_fin.nComp()-1, m_fin.nGrowVect(), m_time, 0);

    // embedded boundary last, so it has priority over the physical BCs on
    // ghost cells that are EB-solid; it writes only solid cells and reads
    // fluid cells (including BC-filled ghosts).
#ifdef AMREX_USE_EB
    if (m_geom_handler->hasEB()) { fillEB<LatticeTag>(m_fin, m_geom_handler->EBFactory(), m_geom_handler->qval()); }
#endif

    // sync for profiling
    amrex::Gpu::streamSynchronize();
}

template <typename LatticeTag, typename CollisionModel>
void SimulationImpl<LatticeTag, CollisionModel>::fillMacroGhostCells()
{
    BL_PROFILE("SimulationImpl::fillMacroGhostCells()");

    // between boxes / periodic: exact copies of neighbouring valid cells
    m_rho.FillBoundary(m_geom.periodicity());
    m_vel.FillBoundary(m_geom.periodicity());

    // outside the domain: macroscopic version of each face's BC (lattice units)
    (*m_rho_bc)(m_rho, 0, m_rho.nComp(), m_rho.nGrowVect(), m_time, 0);
    (*m_vel_bc)(m_vel, 0, m_vel.nComp(), m_vel.nGrowVect(), m_time, 0);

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
    // The lattice and macroscopic (rho, u) managers share the face types and
    // per-face rho / U, so they are all set through the common BCManager base.
    LatBCManager<LatticeTag> lat_manager{};
    MacroBCManager rho_manager(/*velocity=*/false);
    MacroBCManager vel_manager(/*velocity=*/true);
    const std::array<BCManager*, 3> managers{&lat_manager, &rho_manager, &vel_manager};
    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
        for (int bound : {-1, 1}) {
            const int face = faceIndex(dir, bound);
            const std::string& name = names[face];
            if (name == "Periodic") {
                AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
                    m_geom.isPeriodic(dir),
                    "buildBCManager: bc input requests \"Periodic\" on a "
                    "face whose Geometry is not periodic in that direction");
                continue; // no lbmBCtype to set; FillBoundary handles it
            }
            const lbmBCtype type = parselbmBCtype(name);
            // Inflow reuses the reference density as rho_in; see InputParser::Uinflow()
            amrex::Real rho = rhoWall;
            amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> U{AMREX_D_DECL(0.,0.,0.)};
            if (type == lbmBCtype::MovingWall)     { U = Uwall[face]; }
            if (type == lbmBCtype::Inflow ||
                type == lbmBCtype::InflowParabolic) { U = Uin[face]; }   // InflowParabolic: peak velocity
            if (type == lbmBCtype::PressureOutlet) { rho = m_units->toLatticeDensity(faceRho[face]); }

            for (BCManager* m : managers) {
                m->setFaceBC(dir, bound, type);
                m->setFaceDensity(dir, bound, rho);
                m->setFaceVel(dir, bound, U);
            }
        }
    }
    for (BCManager* m : managers) { m->finalize(); }

    amrex::Vector<amrex::BCRec> bcs = makeBCRecVector(names, LatticeTag::Q);

    amrex::GpuBndryFuncFab<LatBCManager<LatticeTag>> gpu_bndry_func(lat_manager);
    m_phys_bc = std::make_unique<PhysBCFunctType>(m_geom, bcs, gpu_bndry_func);

    m_rho_bc = std::make_unique<MacroBCFunctType>(m_geom, makeBCRecVector(names, 1),
                                                  amrex::GpuBndryFuncFab<MacroBCManager>(rho_manager));
    m_vel_bc = std::make_unique<MacroBCFunctType>(m_geom, makeBCRecVector(names, AMREX_SPACEDIM),
                                                  amrex::GpuBndryFuncFab<MacroBCManager>(vel_manager));
}

// ── Explicit instantiations ─────────────────────────────────────────────────
// Dimension-matched only: a 2D build offers a runtime choice between D2Q5/D2Q9; a 3D
// build offers a runtime choice among D3Q7/D3Q15/D3Q19/D3Q27 (see SimulationFactory.cpp),
// each with every collision model (BGK, TRT, MRT; Collision.H).
#if (AMREX_SPACEDIM == 2)
template class SimulationImpl<D2Q5, BGK>;
template class SimulationImpl<D2Q9, BGK>;
template class SimulationImpl<D2Q5, TRT>;
template class SimulationImpl<D2Q9, TRT>;
template class SimulationImpl<D2Q5, MRT>;
template class SimulationImpl<D2Q9, MRT>;
#else
template class SimulationImpl<D3Q7, BGK>;
template class SimulationImpl<D3Q15, BGK>;
template class SimulationImpl<D3Q19, BGK>;
template class SimulationImpl<D3Q27, BGK>;
template class SimulationImpl<D3Q7, TRT>;
template class SimulationImpl<D3Q15, TRT>;
template class SimulationImpl<D3Q19, TRT>;
template class SimulationImpl<D3Q27, TRT>;
template class SimulationImpl<D3Q7, MRT>;
template class SimulationImpl<D3Q15, MRT>;
template class SimulationImpl<D3Q19, MRT>;
template class SimulationImpl<D3Q27, MRT>;
#endif

} // namespace muphfasa
