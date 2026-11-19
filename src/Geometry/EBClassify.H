// EBClassify.H — shared predicates and constants for the Bouzidi EB treatment.
//
// Node classification: a lattice node (cell center) is solid iff its volume
// fraction vfrac <= 0.5. This matches the AMReX convention that the implicit
// function is >= 0 inside the body: a cell exactly half covered is treated as
// solid, so the fluid region is strictly the interior of the body complement.
// For a straight cut this rule is exact by central symmetry; for curved walls
// it is a first-order approximation whose error shrinks with resolution.
//
// Node type multifab (EBMask::m_type) stores a bit mask on valid cells only:
//   kSolid    = 1  fluid iff bit clear
//   kBoundary = 2  fluid node that owns at least one wall link (needs Bouzidi)
// kSolid and kBoundary are mutually exclusive in the persistent multifab
// (solid cells never carry the boundary bit). The transient host mask used
// during the link scan adds a third state kOutside for ghost cells outside a
// non-periodic domain face, which are owned by the physical BCs.

#ifndef MUPHFASA_EBCLASSIFY_H
#define MUPHFASA_EBCLASSIFY_H

#include <AMReX.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>

#include <string>

namespace muphfasa {

inline constexpr int eb_kSolid    = 1;
inline constexpr int eb_kBoundary = 2;
inline constexpr int eb_kOutside  = 4;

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

} // namespace muphfasa

#endif // MUPHFASA_EBCLASSIFY_H
