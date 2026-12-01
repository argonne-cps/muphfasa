// EBFunc.cpp — default embedded-boundary geometry: a solid box centered at
// the origin, about a quarter of the domain wide in each direction (so it only
// intersects the domain if the origin lies inside it). Copy this file next to
// your GNUmakefile and edit it to describe your own body; see EBFunc.H for
// the conventions.

#include "EBFunc.H"

#ifdef AMREX_USE_EB

#include <AMReX_Array.H>
#include <AMReX_REAL.H>

namespace muphfasa {

void EBFunc(const EBBuilder& build)
{
    const auto prob_lo = build.geometry().ProbLoArray();
    const auto prob_hi = build.geometry().ProbHiArray();

    amrex::RealArray lo{};
    amrex::RealArray hi{};
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        const amrex::Real half = amrex::Real(0.15) * (prob_hi[d] - prob_lo[d]);
        lo[d] = -half;
        hi[d] =  half;
    }

    build(amrex::EB2::BoxIF(lo, hi, /*inside=*/false));
}

} // namespace muphfasa

#endif // AMREX_USE_EB
