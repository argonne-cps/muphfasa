// InflowProfileKernel.H — Dirichlet-velocity inflow with a spatial profile,
// ghost-fill form. Same halfway bounce-back as InflowKernel (see BounceBack.H),
// but the face velocity is Uin * profile(x), evaluated per population n at the
// point where the link g -> g + c_n crosses the boundary face (its midpoint).
//
// Profiles are small device-callable functors with
//     Real operator()(const Real* x, GeometryData const& geom, IntVect const& code)
// where x is the physical crossing point and code[d] != 0 marks the face
// normal direction(s) of the ghost.

#ifndef MUPHFASA_INFLOW_PROFILE_KERNEL_H
#define MUPHFASA_INFLOW_PROFILE_KERNEL_H

#include <AMReX_Array4.H>
#include <AMReX_Box.H>
#include <AMReX_Geometry.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_IntVect.H>
#include <AMReX_REAL.H>

#include "BounceBack.H"

namespace muphfasa {

// Fully developed channel/duct profile: the product over the non-periodic
// tangential directions t of 4 s_t (L_t - s_t) / L_t^2, with s_t measured from
// the domain's low face and L_t the domain extent. Uin is therefore the peak
// velocity: in 2-D U(y) = 4 Uin y (H - y) / H^2 (mean 2/3 Uin), in 3-D
// U(y,z) = 16 Uin y z (H - y)(W - z) / (H^2 W^2).
struct ParabolicProfile
{
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::Real operator()(amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& x,
                           amrex::GeometryData const& geom,
                           amrex::IntVect const& code) const noexcept
    {
        amrex::Real p = amrex::Real(1.0);
        for (int d = 0; d < AMREX_SPACEDIM; ++d) {
            if (code[d] != 0 || geom.isPeriodic(d)) { continue; }
            const amrex::Real L = geom.ProbHi(d) - geom.ProbLo(d);
            const amrex::Real s = x[d] - geom.ProbLo(d);
            p *= amrex::Real(4.0) * s * (L - s) / (L * L);
        }
        return p;
    }
};

template <typename LatticeTag, typename Profile>
struct InflowProfileKernel
{
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static void apply(const amrex::IntVect& iv,
                      amrex::Array4<amrex::Real> const& f,
                      const amrex::Box& domain,
                      amrex::GeometryData const& geom,
                      amrex::IntVect const& code,
                      amrex::Real rho_in,
                      amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& Uin) noexcept
    {
        const Profile profile{};
        for (int n = 0; n < LatticeTag::Q; ++n) {
            const amrex::IntVect c{AMREX_D_DECL(LatticeTag::cx(n), LatticeTag::cy(n), LatticeTag::cz(n))};
            const amrex::IntVect src = iv + c;
            if (!(domain.contains(src) && f.contains(src))) { continue; }

            amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> x{};
            for (int d = 0; d < AMREX_SPACEDIM; ++d) {
                // calc position on wall (cell-face)
                x[d] = geom.ProbLo(d) + (amrex::Real(iv[d]) + amrex::Real(0.5) + amrex::Real(0.5) * c[d])
                                         * geom.CellSize(d);
            }
            
            // calc U from profile
            const amrex::Real p = profile(x, geom, code);
            amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> U{};
            for (int d = 0; d < AMREX_SPACEDIM; ++d) { U[d] = p * Uin[d]; }

            // apply bounceback
            BounceBack<LatticeTag>::applyDir(iv, n, f, rho_in, U);
        }
    }
};

} // namespace muphfasa

#endif // MUPHFASA_INFLOW_PROFILE_KERNEL_H
