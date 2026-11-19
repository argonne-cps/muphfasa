// GeometryHandler.H — Interface for setting up the AMReX Geometry and,
// optionally, the Embedded Boundary (EB) description.
// Wraps BoxArray / DistributionMapping creation and exposes query helpers
// that the rest of the solver uses without touching AMReX internals directly.

#ifndef MUPHFASA_GEOMETRY_HANDLER_H
#define MUPHFASA_GEOMETRY_HANDLER_H

#include <AMReX_BoxArray.H>
#include <AMReX_Config.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>
#include <AMReX_REAL.H>
#include <AMReX_RealBox.H>

#ifdef AMREX_USE_EB
#include <AMReX_EBFabFactory.H>
#endif

#include <memory>
#include <string>

namespace muphfasa {

class InputParser;  // forward declaration

class GeometryHandler
{
public:
    explicit GeometryHandler(const InputParser& params);

    // ── AMReX objects ────────────────────────────────────────────────────
    const amrex::Geometry&            geometry()  const noexcept { return m_geom; }
    const amrex::BoxArray&            boxArray()  const noexcept { return m_ba;   }
    const amrex::DistributionMapping& distMap()   const noexcept { return m_dm;   }

    // ── Embedded boundary ────────────────────────────────────────────────
    bool hasEB() const noexcept { return m_has_eb; }

    // Build the EB geometry by running the user's EBFunc() (see EBFunc.H).
    // Needs only the Geometry, so it can run before buildBoxArray().
    void initEB();

    // After buildBoxArray(): build the EB factory at EBSupport::full with
    // `nghost` ghost layers, drop every box whose valid cells are all solid
    // (vfrac <= 0.5, see EBClassify.H), and rebuild the BoxArray,
    // DistributionMapping and factory on the remaining boxes. The BoxArray
    // therefore no longer covers the domain: ghost cells that fall inside a
    // removed box are solid and are never filled by FillBoundary.
    void buildEBFactory(int nghost);

#ifdef AMREX_USE_EB
    // Factory (and its cell flags) matching boxArray()/distMap(); valid after
    // buildEBFactory() until releaseEBFactory().
    const amrex::EBFArrayBoxFactory& ebFactory() const noexcept { return *m_EBfactory; }
    bool hasEBFactory() const noexcept { return m_EBfactory != nullptr; }
    void releaseEBFactory() noexcept { m_EBfactory.reset(); }
#endif

    // ── Grid construction ────────────────────────────────────────────────
    // Build BoxArray and DistributionMapping from the domain and max_grid_size.
    void buildBoxArray(int max_grid_size);

    // ── Physical domain extents ──────────────────────────────────────────
    amrex::RealBox physDomain() const noexcept;

private:
    amrex::Geometry            m_geom;
    amrex::BoxArray            m_ba;
    amrex::DistributionMapping m_dm;
#ifdef AMREX_USE_EB
    std::unique_ptr<amrex::EBFArrayBoxFactory> m_EBfactory;
#endif
    bool                       m_has_eb = false;
};

} // namespace muphfasa

#endif // MUPHFASA_GEOMETRY_HANDLER_H
