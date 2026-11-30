// EBClassify.H — shared predicates for the Bouzidi EB treatment.
//
// Node classification: a lattice node (cell center) is solid iff its volume
// fraction vfrac <= 0.5. A cell exactly half covered is treated as solid, so
// the fluid region is strictly the interior of the body complement. For a
// straight cut this rule is exact by central symmetry; for curved walls it is
// a first-order approximation whose error shrinks with resolution.
//
// Note this differs from EBFabFactory::getMultiEBCellFlagFab()
// isRegular() always corresponds to fluid nodes
// isCovered() always corresponds to solid nodes
// isSingular() can be fluid or solid based on vfrac
// 
// planeQ calculates the wall fraction q of a fluid->solid link x -> s = x + c_n
// from a cell's AMReX plane, n . (p - bcent) = 0 with bnorm pointing into the
// body. ebFillQ (LBM/BCTypes/EmbeddedBoundary.H) stores each link once, in
// component n of its owner: the fluid node x (q in (0, 1/2]) or the solid cut
// cell s (q in [1/2, 1]); kNoLink (< 0) elsewhere. A fluid cell can hold
// q = 1/2 (clamp or fallback), so fillEB tells the owner by its node type
// (vfrac), not by q. Crossings outside the owner's half give q = 1/2, halfway
// bounce-back (counted in nClamp).
//
// Straight walls give the exact q. A q < 1/2 link also needs
// the next fluid node x2 = x - c_n; if x2 is solid the link falls back to
// q = 1/2 (counted in nFallback).
//
// The EB has priority over the domain BCs: cells outside a non-periodic face
// are classified from the EB like any other ghost, and fillEB runs after the
// physical-BC fill, so it overwrites BC ghosts that are EB-solid. A fluid
// ghost x2 outside the domain is read after the BC fill (f(x2,n) is then the
// population the BC streams into x). Keep the body inside the domain if the
// BCs should own the domain faces. Outside a non-periodic face AMReX by
// default extrudes the geometry normal to the face (eb2.extend_domain_face =
// 1), so ghost classification and planes there follow the extruded body; set
// eb2.extend_domain_face = 0 to use the implicit function itself.
//

#ifndef MUPHFASA_EBCLASSIFY_H
#define MUPHFASA_EBCLASSIFY_H

#include <AMReX.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>
#include <AMReX_Array.H>
#include <AMReX_Array4.H>
#include <AMReX_IntVect.H>

#include <string>

namespace muphfasa {

inline constexpr amrex::Real kNoLink = amrex::Real(-1.0);
// qval component 0 (the rest direction, which has no link) marks cells that
// hold at least one link entry, so fillEB can skip every other cell cheaply.
inline constexpr amrex::Real kHasLinks = amrex::Real(1.0);

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool ebIsSolid(amrex::Real vfrac) noexcept
{
    return vfrac <= amrex::Real(0.5);
}

enum class EBWallModel { Bouzidi, Halfway };

inline EBWallModel ebParseWallModel(const std::string& s)
{
    if (s == "halfway" || s == "Halfway") { return EBWallModel::Halfway; }
    if (s == "bouzidi" || s == "Bouzidi") { return EBWallModel::Bouzidi; }
    amrex::Abort("eb.wall_model must be 'bouzidi' or 'halfway'");
    return EBWallModel::Bouzidi;
}

inline const char* ebWallModelName(EBWallModel m) noexcept
{
    return (m == EBWallModel::Halfway) ? "halfway" : "bouzidi";
}

// Wall fraction q of a link from fluid node xf toward solid node xf + c, from
// the AMReX plane of cell `x` (bnorm points into the body, bcent in cell units
// from the cell center). c always points from the fluid end to the solid end:
//   linkSolid = true : x is the fluid node xf, link x -> x + c, q in (0, 1/2)
//   linkSolid = false: x is the solid node,    link x - c -> x, q in [1/2, 1]
// Outside these ranges (tangential link, crossing in the other cell's half)
// it returns 1/2 and counts nclamp.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real planeQ(bool linkSolid,
                   amrex::Array4<amrex::Real const> const& bc,
                   amrex::Array4<amrex::Real const> const& bn,
                   const amrex::IntVect& x, const amrex::IntVect& c,
                   amrex::Long& nclamp) noexcept
{
    const amrex::Real eps = amrex::Real(1e-12);
    amrex::Real nc = 0, nb = 0;
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
            nc += bn(x, d) * amrex::Real(c[d]);
            nb += bn(x, d) * bc(x, d);
    }

    if (nc > eps) {
        // iv is fluid, linking to solid node
        // q < 1/2
        if (linkSolid) {
            const amrex::Real q = nb / nc;
            if (q > amrex::Real(0.0) && q < amrex::Real(0.5)) { return q; }
        }
        // iv is solid, linking to fluid node
        // q > 1/2
        else {
            const amrex::Real q = amrex::Real(1.0) + nb / nc;
            if (q >= amrex::Real(0.5) && q <= amrex::Real(1.0)) { return q; }
        }
    }
    ++nclamp;
    return amrex::Real(0.5);
}
} // namespace muphfasa

#endif // MUPHFASA_EBCLASSIFY_H
