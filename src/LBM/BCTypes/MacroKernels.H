// MacroKernels.H — Ghost-cell rules for the macroscopic fields (rho, u), the
// counterpart of the lattice BC kernels in this directory. Used by
// MacroBCManager (BoundaryConditions.H).
//
// `code` is the ghost's position relative to the domain, code[d] in {-1, 0, +1}
// (0 for periodic directions and directions inside the domain). Each rule reads
// cells inside the domain only (along the outside directions), so faces, edges
// and corners are handled the same way, independent of the order AMReX fills them.

#ifndef MUPHFASA_MACRO_KERNELS_H
#define MUPHFASA_MACRO_KERNELS_H

#include "InflowProfileKernel.H"   // ParabolicProfile

#include <AMReX_Array4.H>
#include <AMReX_Box.H>
#include <AMReX_Geometry.H>
#include <AMReX_IntVect.H>
#include <AMReX_REAL.H>

namespace muphfasa::macro {

// Nearest cell inside the domain (along the outside directions).
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::IntVect inner(const amrex::IntVect& iv, const amrex::IntVect& code, const amrex::Box& domain) noexcept
{
    amrex::IntVect c = iv;
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        if (code[d] < 0) { c[d] = domain.smallEnd(d); }
        if (code[d] > 0) { c[d] = domain.bigEnd(d); }
    }
    return c;
}

// Value V prescribed on the boundary face (halfway between ghost and interior
// cell centres, as in halfway bounce-back): mirror through the face, g = 2V - c.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void faceValue(const amrex::IntVect& iv, const amrex::IntVect& code, const amrex::Box& domain,
               amrex::Array4<amrex::Real> const& dest, int dcomp, int numcomp,
               const amrex::Real* V) noexcept
{
    amrex::IntVect mirror = iv;
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        if (code[d] < 0) { mirror[d] = 2 * domain.smallEnd(d) - 1 - iv[d]; }
        if (code[d] > 0) { mirror[d] = 2 * domain.bigEnd(d) + 1 - iv[d]; }
    }
    for (int n = 0; n < numcomp; ++n) {
        dest(iv, dcomp + n) = amrex::Real(2.0) * V[n] - dest(mirror, dcomp + n);
    }
}

// Zero normal gradient: copy the nearest interior cell.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void zeroGradient(const amrex::IntVect& iv, const amrex::IntVect& code, const amrex::Box& domain,
                  amrex::Array4<amrex::Real> const& dest, int dcomp, int numcomp) noexcept
{
    const amrex::IntVect c0 = inner(iv, code, domain);
    for (int n = 0; n < numcomp; ++n) {
        dest(iv, dcomp + n) = dest(c0, dcomp + n);
    }
}

// Linear extrapolation from the two nearest interior cells along each outside
// direction: g = c0 + sum_d m_d (c0 - c0_shifted_inward_d), m_d = ghost distance.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void linearExtrap(const amrex::IntVect& iv, const amrex::IntVect& code, const amrex::Box& domain,
                  amrex::Array4<amrex::Real> const& dest, int dcomp, int numcomp) noexcept
{
    const amrex::IntVect c0 = inner(iv, code, domain);
    for (int n = 0; n < numcomp; ++n) {
        amrex::Real g = dest(c0, dcomp + n);
        for (int d = 0; d < AMREX_SPACEDIM; ++d) {
            if (code[d] == 0) { continue; }
            amrex::IntVect c1 = c0;
            c1[d] -= code[d];
            const int m = (code[d] < 0) ? c0[d] - iv[d] : iv[d] - c0[d];
            g += amrex::Real(m) * (dest(c0, dcomp + n) - dest(c1, dcomp + n));
        }
        dest(iv, dcomp + n) = g;
    }
}

// Parabolic profile prescribed on the boundary face: faceValue with
// V[n] = Upeak[n] * ParabolicProfile(x), x the face point (ghost cell centre in
// the tangential directions; the profile ignores the face-normal direction).
// Upeak holds numcomp values, the peak value of each component.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void faceParabola(const amrex::IntVect& iv, const amrex::IntVect& code, const amrex::Box& domain,
                  amrex::GeometryData const& geom,
                  amrex::Array4<amrex::Real> const& dest, int dcomp, int numcomp,
                  const amrex::Real* Upeak) noexcept
{
    amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> x{};
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        x[d] = geom.ProbLo(d) + (amrex::Real(iv[d]) + amrex::Real(0.5)) * geom.CellSize(d);
    }
    const amrex::Real p = ParabolicProfile{}(x, geom, code);
    for (int n = 0; n < numcomp; ++n) {
        const amrex::Real V = p * Upeak[n];
        faceValue(iv, code, domain, dest, dcomp + n, 1, &V);
    }
}

} // namespace muphfasa::macro

#endif // MUPHFASA_MACRO_KERNELS_H
