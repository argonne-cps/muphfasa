// EBFunc.H — user hook that defines the embedded-boundary geometry.
//
// A program describes its embedded body by providing a definition of
//
//     void muphfasa::EBFunc(const EBBuilder& build);
//
// in an EBFunc.cpp placed next to its GNUmakefile (it shadows the default
// src/Geometry/EBFunc.cpp, exactly like InitData.cpp). The body hands one
// AMReX implicit function to `build`:
//
//     void EBFunc(const EBBuilder& build) {
//         build(amrex::EB2::SphereIF(0.5, {0.0, 0.0}, /*inside=*/false));
//     }
//
// AMReX convention: the implicit function is > 0 in the solid, < 0 in the
// fluid, so a solid body needs `inside=false` (inside=true makes the
// interior the fluid). Combine bodies with EB2::makeUnion / makeIntersection /
// makeComplement. A lattice node is solid iff the cell volume fraction is
// <= 0.5. Inside cut cells the wall is the AMReX plane through the boundary
// centroid with the boundary normal (pointing into the body); each
// fluid->solid link gets a wall fraction q stored in the cell the wall crosses
// the link in (q < 1/2 at the fluid node, q >= 1/2 at the solid node), and the
// wall is treated by Bouzidi interpolation or halfway bounce-back
// (see EBMask.H, `eb.wall_model`).
//
// Only available when muphfasa is built with EB (USE_EB=TRUE / -Dmuphfasa_ENABLE_EB=ON).

#ifndef MUPHFASA_EBFUNC_H
#define MUPHFASA_EBFUNC_H

#include <AMReX_Config.H>

#ifdef AMREX_USE_EB

#include <AMReX_EB2.H>
#include <AMReX_EB2_IF.H>   // SphereIF, BoxIF, makeUnion, ... for user EBFunc.cpp files
#include <AMReX_Geometry.H>

#include <utility>

namespace muphfasa {

// Wraps the geometry so a user's one-liner can run makeShop + EB2::Build.
// The templated operator() lives in this header so any implicit-function type
// (each is a distinct C++ type) can be passed from the user's translation unit.
class EBBuilder
{
public:
    EBBuilder(const amrex::Geometry& geom, int ngrow) : m_geom(geom), m_ngrow(ngrow) {}

    template <typename IF>
    void operator()(IF&& implicit_fn) const
    {
        auto gshop = amrex::EB2::makeShop(std::forward<IF>(implicit_fn));
        amrex::EB2::Build(gshop, m_geom, 0, 0, m_ngrow);
    }

    const amrex::Geometry& geometry() const noexcept { return m_geom; }

private:
    amrex::Geometry m_geom;
    int             m_ngrow;
};

// Defined by the user (default: src/Geometry/EBFunc.cpp, a box at the domain center).
void EBFunc(const EBBuilder& build);

} // namespace muphfasa

#endif // AMREX_USE_EB
#endif // MUPHFASA_EBFUNC_H
