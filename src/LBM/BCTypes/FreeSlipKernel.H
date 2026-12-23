// FreeSlipKernel.H — Specular-reflection free-slip wall, ghost-fill form.
//
// Free-slip (symmetry) wall: normal velocity vanishes at the wall and the
// tangential stress vanishes. For the lattice Boltzmann equation this is
// realised by specular reflection (Succi 2001, Latt et al.): the population
// incident on the wall (c · n < 0) is reflected so that the normal component
// of c is reversed while the tangential part is kept.
//
// In the ghost-fill picture the wall sits halfway between the last fluid
// node x_f and the first ghost node g. The fluid cell that pulls f(g,n) is
// x_f=g+c_n (g+c_n inside domain). The reflected population comes from the
// mirror image of g across the wall — not from x_f when c_n has a tangential
// component. Hence
//
//     mirror(g)[d] = 2*domain.smallEnd(d)-1 - g[d]  (lo)  or  2*bigEnd+1-g[d] (hi)
//                    g[d]                            (tangential / periodic)
//     f(g, n) = f(mirror(g), r)   with  c_r[d] = -c_n[d] if code[d]!=0 else c_n[d]
//
// At a face this flips only the normal component (diagonal (1,1)->(-1,1),
// unlike bounce-back (-1,-1)). At edges/corners every outside direction is
// flipped, so a body-diagonal at a corner returns to its opposite — the
// correct double/triple specular reflection. Mass-conserving, no rho/U correction.
//
// Requires the caller's `code` (ghost position relative to the domain,
// code[d] in {-1,0,+1}, periodic dims zero) as used by MacroKernels.H.

#ifndef MUPHFASA_FREESLIP_KERNEL_H
#define MUPHFASA_FREESLIP_KERNEL_H

#include <AMReX_Array4.H>
#include <AMReX_Box.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_IntVect.H>
#include <AMReX_REAL.H>

namespace muphfasa {

template <typename LatticeTag>
struct FreeSlipKernel
{
    // Ghost population fill for a free-slip wall. `code` is the ghost's
    // position relative to the domain (see detail::boundaryCode).
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static void apply(const amrex::IntVect& iv,
                      amrex::Array4<amrex::Real> const& f,
                      const amrex::Box& domain,
                      const amrex::IntVect& code) noexcept
    {
        // mirror of the ghost cell across the wall(s)
        amrex::IntVect mirror = iv;
        for (int d = 0; d < AMREX_SPACEDIM; ++d) {
            if (code[d] < 0) { mirror[d] = iv[d] + 1; }
            if (code[d] > 0) { mirror[d] = iv[d] - 1; }
        }

        for (int n = 1; n < LatticeTag::Q; ++n) {
            const amrex::IntVect c = LatticeTag::c(n);
            // "needed" filter: the streaming pull at g+c_n must be inside the domain
            if (!domain.contains(iv + c)) { continue; }
            // specular partner of n (flip normal components)
            const int r = specular(n, code);
            AMREX_ASSERT(r >= 0);
            if (r < 0) { continue; }
            f(iv, n) = f(mirror, r);
        }
    }

    // Specular reflection of population n at a ghost with given code.
    // Flips c_n along every outside direction (code[d]!=0).
    // Exposed for unit testing; returns -1 only if lattice not reflection-closed.
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static int specular(int n, const amrex::IntVect& code) noexcept
    {
        amrex::IntVect cr = LatticeTag::c(n);
        for (int d = 0; d < AMREX_SPACEDIM; ++d) {
            if (code[d] != 0) { cr[d] = -cr[d]; }
        }
        for (int m = 0; m < LatticeTag::Q; ++m) {
            if (LatticeTag::c(m) == cr) { return m; }
        }
        return -1;
    }
};

} // namespace muphfasa

#endif // MUPHFASA_FREESLIP_KERNEL_H
