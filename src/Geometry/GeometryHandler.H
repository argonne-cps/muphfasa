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

#include "EBClassify.H"

#ifdef AMREX_USE_EB
#include <AMReX_EBFabFactory.H>
#include <AMReX_MultiCutFab.H>
#endif

#include <memory>
#include <string>

namespace muphfasa {

class InputParser;  // forward declaration

template <typename LatticeTag>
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

    // Call after buildBoxArray(): runs the user's EBFunc() (see EBFunc.H),
    // builds the EB factory (LatticeTag::nGhost ghosts) and fills qval.
    void initEB();



#ifdef AMREX_USE_EB
    // Factory (and its cell flags) matching boxArray()/distMap(); valid after
    // initEB() (only if hasEB())
    const amrex::EBFArrayBoxFactory& EBFactory() const noexcept
    {
        AMREX_ASSERT_WITH_MESSAGE(m_EBfactory, "EBFactory(): no embedded boundary (geometry.use_eb = 0)");
        return *m_EBfactory;
    }
    bool hasEBFactory() const noexcept { return m_EBfactory != nullptr; }
    const amrex::MultiCutFab& qval() const noexcept { return m_qval; }

    const EBWallModel& wallModel() const noexcept { return m_wm; }

    void setSolid(amrex::MultiFab& mf, amrex::Real val) const;
    void zeroSolid(amrex::MultiFab& mf) const { setSolid(mf, amrex::Real(0.0)); }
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

    EBWallModel m_wm;
    // After buildBoxArray(): build the EB factory at EBSupport::full with
    // LatticeTag::nGhost ghost layers
    void buildEBFactory();
    std::unique_ptr<amrex::EBFArrayBoxFactory> m_EBfactory;

    // m_qval: LatticeTag::Q components on the singlevalued fabs of the factory
    // flags, wall fraction q of each fluid->solid link stored once at its owner
    // (see LBM/BCTypes/EmbeddedBoundary.H): fluid node (vfrac > 1/2) q in
    // (0, 1/2], solid cut cell (vfrac <= 1/2) q in [1/2, 1]; halfway: all 1/2.
    // fillQ (ebFillQ) runs once in initEB after the factory is built.
    amrex::MultiCutFab m_qval;
    void fillQ();

#endif
    bool                       m_has_eb = false;
};

} // namespace muphfasa

#endif // MUPHFASA_GEOMETRY_HANDLER_H
