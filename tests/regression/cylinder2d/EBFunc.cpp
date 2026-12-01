// EBFunc.cpp — cylinder (disc in 2-D) for the cylinder2d regression test.
//
// The default src/Geometry/EBFunc.cpp is the template for this file. Radius
// and center come from the inputs file, in the physical units of
// geometry.prob_lo/prob_hi:
//   eb.radius = 0.5
//   eb.center = 6.0 4.0

#include <Geometry/EBFunc.H>

#ifdef AMREX_USE_EB

#include <AMReX_ParmParse.H>
#include <AMReX_REAL.H>

#include <vector>

namespace muphfasa {

void EBFunc(const EBBuilder& build)
{
    amrex::ParmParse pp("eb");
    amrex::Real radius = 0.0;
    pp.get("radius", radius);
    std::vector<amrex::Real> c;
    pp.getarr("center", c);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(c.size() == AMREX_SPACEDIM, "eb.center needs AMREX_SPACEDIM entries");

    amrex::RealArray center{};
    for (int d = 0; d < AMREX_SPACEDIM; ++d) { center[d] = c[d]; }

    // inside=false: the interior of the sphere is the solid body
    build(amrex::EB2::SphereIF(radius, center, /*inside=*/false));
}

} // namespace muphfasa

#endif // AMREX_USE_EB
