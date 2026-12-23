// InSitu.cpp — Ascent in situ hook. See InSitu.H.
// The Ascent code is compiled only when AMReX was configured with Ascent
// (AMREX_USE_ASCENT); otherwise this file provides an inert stub.

#include "InSitu.H"

#include "InputParser.H"

#include <AMReX_BLProfiler.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#ifdef AMREX_USE_ASCENT
#include <AMReX_Conduit_Blueprint.H>
#include <ascent.hpp>
#include <conduit/conduit.hpp>
#endif

#include <cmath>
#include <fstream>
#include <string>

namespace muphfasa {

struct InSitu::Impl {
#ifdef AMREX_USE_ASCENT
    ascent::Ascent ascent;
    bool           opened          = false;
    bool           memory_checked  = false;
#endif
};

InSitu::InSitu(const InputParser& params)
    : m_interval(params.insituInterval()),
      m_actions_file(params.insituActionsFile()),
      m_backend(params.insituBackend()),
      m_impl(std::make_unique<Impl>())
{
    if (m_interval < 0) { m_interval = 0; }
    if (m_interval == 0) { return; }

#ifndef AMREX_USE_ASCENT
    amrex::Abort("insitu.interval = " + std::to_string(m_interval) +
                 " but muphfasa was built without Ascent; rebuild with "
                 "-Dmuphfasa_ENABLE_ASCENT=ON (CMake) or USE_CONDUIT=TRUE USE_ASCENT=TRUE "
                 "ASCENT_DIR=... CONDUIT_DIR=... (GNUMake), or set insitu.interval = 0");
#else
    // Ascent only reads the actions file on rank 0. With the default file name it
    // silently does nothing when the file is missing, so check here and fail early.
    int found = 0;
    if (amrex::ParallelDescriptor::IOProcessor()) {
        found = std::ifstream(m_actions_file).good() ? 1 : 0;
        if (!found) {
            amrex::Abort("insitu.actions_file \"" + m_actions_file +
                         "\" not found (path is relative to the directory the solver runs in)");
        }
    }
    amrex::ParallelDescriptor::Barrier();
#endif
}

InSitu::~InSitu()
{
#ifdef AMREX_USE_ASCENT
    if (m_impl && m_impl->opened) {
        try {
            m_impl->ascent.close();
        } catch (const conduit::Error& e) {
            amrex::Print() << "InSitu: Ascent close failed: " << e.message() << "\n";
        }
    }
#endif
}

void InSitu::execute(const amrex::MultiFab& rho,
                     const amrex::MultiFab& vel,
                     const amrex::Geometry& geom,
                     amrex::Real            t_phys,
                     int                    step)
{
#ifdef AMREX_USE_ASCENT
    BL_PROFILE("InSitu::execute()");

    // The Blueprint converter hands Conduit the raw field pointers (zero copy).
    if (!m_impl->memory_checked) {
        m_impl->memory_checked = true;
        if (!rho.arena()->isHostAccessible()) {
            amrex::Print() << "InSitu: field data lives in device-only memory; staging a\n"
                              "        host-pinned copy for Ascent.\n";
        }
    }

    if (!m_impl->opened) {
        conduit::Node opts;
#ifdef AMREX_USE_MPI
        opts["mpi_comm"] = MPI_Comm_c2f(amrex::ParallelDescriptor::Communicator());
#endif
        opts["exceptions"]   = "forward";
        opts["actions_file"] = m_actions_file;
        if (!m_backend.empty()) { opts["runtime/viskores/backend"] = m_backend; }
        try {
            m_impl->ascent.open(opts);
        } catch (const conduit::Error& e) {
            amrex::Abort(std::string("InSitu: Ascent open failed: ") + e.message());
        }
        m_impl->opened = true;
    }

    // Pack density and velocity into the single MultiFab the Blueprint converter takes.
    const amrex::IntVect ng = rho.nGrowVect();
    // Ascent's filters (and Viskores) may not be able to read device-only
    // memory on GPU builds. Stage the published fields in host-pinned memory.
    amrex::MultiFab mf(rho.boxArray(), rho.DistributionMap(), AMREX_SPACEDIM + 1, ng,
                       amrex::MFInfo().SetArena(amrex::The_Pinned_Arena()));
    amrex::MultiFab::Copy(mf, rho, 0, 0, 1, ng);
    amrex::MultiFab::Copy(mf, vel, 0, 1, AMREX_SPACEDIM, ng);

    amrex::Vector<std::string> names = {"density", AMREX_D_DECL("vx", "vy", "vz")};

    try {
        conduit::Node mesh;
        amrex::SingleLevelToBlueprint(mf, names, geom, t_phys, step, mesh);
        m_impl->ascent.publish(mesh);

        conduit::Node actions;   // empty: the actions come from insitu.actions_file
        m_impl->ascent.execute(actions);
    } catch (const conduit::Error& e) {
        amrex::Abort(std::string("InSitu: Ascent failed at step ") + std::to_string(step) + ": " + e.message());
    }
#else
    amrex::ignore_unused(rho, vel, geom, t_phys, step);
    amrex::Abort("InSitu::execute called but muphfasa was built without Ascent");
#endif
}

#ifdef AMREX_USE_EB
void InSitu::execute(const amrex::MultiFab&             rho,
                     const amrex::MultiFab&             vel,
                     const amrex::Geometry&             geom,
                     amrex::Real                        t_phys,
                     int                                step,
                     const amrex::EBFArrayBoxFactory&   eb_factory)
{
#ifdef AMREX_USE_ASCENT
    BL_PROFILE("InSitu::execute(EB)");

    if (!m_impl->memory_checked) {
        m_impl->memory_checked = true;
        if (!rho.arena()->isHostAccessible()) {
            amrex::Print() << "InSitu: field data lives in device-only memory; staging a\n"
                              "        host-pinned copy for Ascent.\n";
        }
    }

    if (!m_impl->opened) {
        conduit::Node opts;
#ifdef AMREX_USE_MPI
        opts["mpi_comm"] = MPI_Comm_c2f(amrex::ParallelDescriptor::Communicator());
#endif
        opts["exceptions"]   = "forward";
        opts["actions_file"] = m_actions_file;
        if (!m_backend.empty()) { opts["runtime/viskores/backend"] = m_backend; }
        try {
            m_impl->ascent.open(opts);
        } catch (const conduit::Error& e) {
            amrex::Abort(std::string("InSitu: Ascent open failed: ") + e.message());
        }
        m_impl->opened = true;
    }

    // Pack density, velocity, and volfrac. There is no EB-specific
    // SingleLevelToBlueprint, so volfrac is just another field — Ascent
    // actions threshold on it (volfrac > 0.5) to hide solid/cut cells.
    const amrex::IntVect ng = rho.nGrowVect();
    // Stage in host-pinned memory so Ascent/Viskores can read GPU-run fields.
    amrex::MultiFab mf(rho.boxArray(), rho.DistributionMap(), AMREX_SPACEDIM + 2, ng,
                       amrex::MFInfo().SetArena(amrex::The_Pinned_Arena()));
    amrex::MultiFab::Copy(mf, rho, 0, 0, 1, ng);
    amrex::MultiFab::Copy(mf, vel, 0, 1, AMREX_SPACEDIM, ng);
    amrex::MultiFab::Copy(mf, eb_factory.getVolFrac(), 0, AMREX_SPACEDIM + 1, 1, ng);

    amrex::Vector<std::string> names = {"density", AMREX_D_DECL("vx", "vy", "vz"), "volfrac"};

    try {
        conduit::Node mesh;
        amrex::SingleLevelToBlueprint(mf, names, geom, t_phys, step, mesh);
        m_impl->ascent.publish(mesh);

        conduit::Node actions;
        m_impl->ascent.execute(actions);
    } catch (const conduit::Error& e) {
        amrex::Abort(std::string("InSitu: Ascent failed at step ") + std::to_string(step) + ": " + e.message());
    }
#else
    amrex::ignore_unused(rho, vel, geom, t_phys, step, eb_factory);
    amrex::Abort("InSitu::execute called but muphfasa was built without Ascent");
#endif
}
#endif // AMREX_USE_EB

} // namespace muphfasa
