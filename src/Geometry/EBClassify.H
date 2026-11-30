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
// plane Q calculates the wall fraction q of each 
// fluid->solid link x -> s = x + c_n, stored in
// component n of cell that the wall crosses. the link derives from 
// that cell's AMReX plane, n . (p - bcent) = 0 with bnorm pointing into the body.
//   q <  1/2  stored at a fluid node 
//   q >= 1/2  stored at a solid node 
// Entries are kNoLink (< 0) elsewhere. A fluid cell only ever holds q < 1/2 and
// a solid cell q >= 1/2, so the value alone tells which cell is filled (see
// linkQ and fillEB). If q is calculated outside these ranges, the default is 
// always q=1/2, halfway bounceback (counted in nClamp).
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

#include <string>

namespace muphfasa {

inline constexpr amrex::Real kNoLink = amrex::Real(-1.0);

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

// Wall fraction of x -> s = x + c from the AMReX planes (see file header).
// links to solid nodes implies plane in current cell, x, (q < 1/2)
// links to fluid nodes implies plane in adjacent cell, x+c, (q > 1/2)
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
