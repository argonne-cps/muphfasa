// EBFunc.cpp — embedded-boundary geometry for the pipe_poiseuille regression test.
//
// The default src/Geometry/EBFunc.cpp is the template for this file. All
// parameters come from the inputs file in the physical units of
// geometry.prob_lo/prob_hi:
//
//   2-D (inputs): a planar channel along x between two walls at
//       eb.wall_lo = 0.07
//       eb.wall_hi = 0.96
//     i.e. the fluid is the strip wall_lo < y < wall_hi.
//   3-D (inputs3d): a circular pipe along x,
//       eb.radius = 0.4
//       eb.center = 0.0 0.515 0.485
//     i.e. the fluid is the interior of the cylinder of radius eb.radius
//     around the x-axis through eb.center.
//
// AMReX implicit functions are > 0 in the solid and < 0 in the fluid.

#include <Geometry/EBFunc.H>

#ifdef AMREX_USE_EB

#include <AMReX_ParmParse.H>
#include <AMReX_REAL.H>

#include <vector>

namespace muphfasa {

void EBFunc(const EBBuilder& build)
{
#if (AMREX_SPACEDIM == 2)
    amrex::ParmParse pp("eb");
    amrex::Real wall_lo = 0.0, wall_hi = 0.0;
    pp.get("wall_lo", wall_lo);
    pp.get("wall_hi", wall_hi);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(wall_lo < wall_hi, "eb.wall_lo < eb.wall_hi required");

    // Solid = {y < wall_lo} union {y < wall_hi complement}, i.e. the union of
    // the two solid half-spaces outside the channel (makeUnion = max of the
    // implicit functions; IF > 0 is body). PlaneIF(point, normal, inside=true)
    // has IF = (p - point) . normal, positive on the side the normal points to:
    //   plane at wall_lo, normal -y, inside=true -> body for y < wall_lo
    //   plane at wall_hi, normal +y, inside=true -> body for y > wall_hi
    amrex::RealArray p_lo{}, n_dn{};
    p_lo[0] = amrex::Real(0.0); p_lo[1] = wall_lo;
    n_dn[0]  = amrex::Real(0.0); n_dn[1]  = amrex::Real(-1.0);
    amrex::RealArray p_hi{}, n_up{};
    p_hi[0] = amrex::Real(0.0); p_hi[1] = wall_hi;
    n_up[0]  = amrex::Real(0.0); n_up[1]  = amrex::Real(1.0);

    auto solid_below = amrex::EB2::PlaneIF(p_lo, n_dn, /*inside=*/true);
    auto solid_above = amrex::EB2::PlaneIF(p_hi, n_up, /*inside=*/true);
    build(amrex::EB2::makeUnion(solid_below, solid_above));
#else
    amrex::ParmParse pp("eb");
    amrex::Real radius = 0.0;
    pp.get("radius", radius);
    std::vector<amrex::Real> c;
    pp.getarr("center", c);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(static_cast<int>(c.size()) == AMREX_SPACEDIM,
        "eb.center needs AMREX_SPACEDIM entries");

    amrex::RealArray center{};
    for (int d = 0; d < AMREX_SPACEDIM; ++d) { center[d] = c[d]; }

    // Pipe along x: inside=true makes the cylinder interior the fluid
    // (IF = r^2 - R^2 < 0 inside; IF > 0 is the solid wall material outside).
    build(amrex::EB2::CylinderIF(radius, /*direction=*/0, center, /*inside=*/true));
#endif
}

} // namespace muphfasa

#endif // AMREX_USE_EB
