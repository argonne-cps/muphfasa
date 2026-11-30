// EmbeddedBoundary.H — stationary no-slip embedded boundary via Bouzidi linear
// interpolation, driven by the AMReX EB factory (node types) and the qval
// MultiCutFab of wall fractions (GeometryHandler::qval()).
//
// Node types: covered = solid, regular = fluid, singlevalued = solid iff
// vfrac <= 1/2 (ebIsSolid), i.e. a node is solid iff ebIsSolid(vfrac).
//
// qval (LatticeTag::Q components, LatticeTag::nGhost ghosts, allocated on singlevalued fabs):
// every fluid->solid link x -> s = x + c_n is stored exactly once, in
// component n of the cell that owns it:
//   at the fluid node x (q in (0, 1/2]): x is a cut cell whose own plane puts
//     the wall in x's half of the link, or the link has no usable plane
//     (solid end covered: q = 1/2), or x2 = x - c_n is solid (fallback q = 1/2);
//   at the solid node s (q in [1/2, 1]): otherwise; s may lie in the ghost
//     layer of the fab that owns x, so links across box seams are filled by
//     the fab whose **valid fluid node** pulls them. qval is therefore not
//     FillBoundary-consistent by design.
// Component 0 (rest direction, no link) holds kHasLinks in every cell that
// stores an entry, so the kernels below touch only those cells.
//
// Streaming is a pull: fluid node x reads f(x - c_m, m). For a wall link
// x -> s = x + c_n that is f(s, opp(n)), so fillEB() writes exactly those
// solid-cell populations from post-collision fluid values f*:
//   q <  1/2:  f(s,opp n) = 2q f*(x,n) + (1-2q) f*(x - c_n, n)
//   q >= 1/2:  f(s,opp n) = f*(x,n)/(2q) + (1 - 1/(2q)) f*(x,opp n)
// q = 1/2 is halfway bounce-back, f(s,opp n) = f*(x,n). Every read is a fluid
// node within one ghost layer of a valid node and every write a solid node, so
// links never race. fillEB runs after the physical-boundary fill, so the EB
// wins on ghost cells that are EB-solid.

#ifndef MUPHFASA_EMBEDDED_BOUNDARY_H
#define MUPHFASA_EMBEDDED_BOUNDARY_H

#include <AMReX_Config.H>

#ifdef AMREX_USE_EB

#include "Geometry/EBClassify.H"

#include <AMReX_EBCellFlag.H>
#include <AMReX_EBFabFactory.H>
#include <AMReX_Gpu.H>
#include <AMReX_MFIter.H>
#include <AMReX_MultiCutFab.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParallelReduce.H>
#include <AMReX_Reduce.H>

namespace muphfasa {

struct EBLinkStats {
    amrex::Long nLinks    = 0;   // fluid->solid links (each stored once)
    amrex::Long nFallback = 0;   // q < 1/2 links whose x2 is solid -> 1/2
    amrex::Long nClamp    = 0;   // links whose owning cut cell's plane misses its half -> 1/2
};

template <typename LatticeTag>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::IntVect ebLatticeVec(int n) noexcept
{
    return amrex::IntVect{AMREX_D_DECL(LatticeTag::cx(n), LatticeTag::cy(n), LatticeTag::cz(n))};
}

// q of the link from fluid node x toward x + c from x's own plane, or 1/2 if x
// is not a cut cell / the model is halfway / the crossing is not in x's half.
// The single expression both the fluid and the solid side use to decide the
// owner (fluid owns iff the result is < 1/2), so they always agree.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real ebFluidPlaneQ(bool bouzidi,
                          amrex::Array4<amrex::EBCellFlag const> const& t,
                          amrex::Array4<amrex::Real const> const& bc,
                          amrex::Array4<amrex::Real const> const& bn,
                          const amrex::IntVect& x, const amrex::IntVect& c) noexcept
{
    if (!bouzidi || !t(x).isSingleValued()) { return amrex::Real(0.5); }
    amrex::Long dummy = 0;
    return planeQ(true, bc, bn, x, c, dummy);
}

// Fill qval (see file header) from the factory. qval must be defined on the
// factory's BoxArray/DistributionMapping with LatticeTag::Q components and one
// ghost cell, on the factory's cell flags; the factory needs EBSupport::full
// and one ghost cell. Returns global counts.
template <typename LatticeTag>
EBLinkStats ebFillQ(const amrex::EBFArrayBoxFactory& factory, amrex::MultiCutFab& qval,
                    EBWallModel wall_model)
{
    const auto& flags = factory.getMultiEBCellFlagFab();
    const auto& vfrac = factory.getVolFrac();
    const auto& bcent = factory.getBndryCent();
    const auto& bnorm = factory.getBndryNormal();
    const int ng = qval.nGrow();
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(qval.nComp() == LatticeTag::Q && ng >= 1,
        "ebFillQ: qval needs LatticeTag::Q components and at least one ghost cell");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(flags.nGrow() >= ng && vfrac.nGrow() >= ng &&
                                     bcent.nGrow() >= ng && bnorm.nGrow() >= ng,
        "ebFillQ: the EB factory needs at least as many ghost cells as qval");

    qval.setVal(kNoLink);
    const bool bouzidi = (wall_model == EBWallModel::Bouzidi);

    amrex::ReduceOps<amrex::ReduceOpSum, amrex::ReduceOpSum, amrex::ReduceOpSum> ro;
    amrex::ReduceData<amrex::Long, amrex::Long, amrex::Long> rd(ro);
    using RT = typename decltype(rd)::Type;

    for (amrex::MFIter mfi(flags); mfi.isValid(); ++mfi) {
        // fab type over valid + ghost cells: qval is allocated iff singlevalued
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(flags[mfi].getType() != amrex::FabType::multivalued,
            "ebFillQ: multivalued EB cells are not supported; increase the resolution");
        if (flags[mfi].getType() != amrex::FabType::singlevalued) { continue; }
        // links reach one lattice step from a valid fluid node, so any ghost
        // depth >= 1 covers every owner cell
        const amrex::Box vbx = mfi.validbox();
        const amrex::Box gbx = amrex::grow(vbx, ng);

        auto const& t  = flags.const_array(mfi);
        auto const& vf = vfrac.const_array(mfi);
        auto const& bc = bcent.const_array(mfi);
        auto const& bn = bnorm.const_array(mfi);
        auto const& qv = qval.array(mfi);

        // Fluid entries are written only by their own (valid) cell; a solid
        // entry (s, n) only by the thread of s, for the link from the valid
        // fluid node s - c_n. No two threads write the same entry.
        ro.eval(gbx, rd, [=] AMREX_GPU_DEVICE (amrex::IntVect iv) noexcept -> RT
        {
            amrex::Long nlinks = 0, nfallback = 0, nclamp = 0;
            if (t(iv).isCovered()) { return {nlinks, nfallback, nclamp}; }
            bool hasLink = false;

            if (!ebIsSolid(vf(iv))) {
                // fluid node x = iv: links to solid s = x + c_n
                if (!vbx.contains(iv)) { return {nlinks, nfallback, nclamp}; }
                const bool xcut = t(iv).isSingleValued();
                for (int n = 1; n < LatticeTag::Q; ++n) {
                    const amrex::IntVect cn = ebLatticeVec<LatticeTag>(n);
                    const amrex::IntVect s = iv + cn;
                    if (!ebIsSolid(vf(s))) { continue; }
                    amrex::Real q = amrex::Real(0.5);
                    bool own = true;
                    const amrex::Real qx = ebFluidPlaneQ(bouzidi, t, bc, bn, iv, cn);
                    if (qx < amrex::Real(0.5)) {
                        q = qx;
                    } else if (t(s).isSingleValued()) {
                        own = false;                       // the solid cut cell owns it
                    } else if (bouzidi && xcut) {
                        ++nclamp;                          // x's plane misses its half, s covered
                    }                                      // (regular x, covered s: exactly 1/2)
                    if (!own) { continue; }
                    if (q < amrex::Real(0.5) && ebIsSolid(vf(iv - cn))) {
                        q = amrex::Real(0.5);
                        ++nfallback;
                    }
                    qv(iv, n) = q;
                    hasLink = true;
                    ++nlinks;
                }
            } else {
                // solid cut cell s = iv: links from valid fluid x = s - c_n that x does not own
                for (int n = 1; n < LatticeTag::Q; ++n) {
                    const amrex::IntVect cn = ebLatticeVec<LatticeTag>(n);
                    const amrex::IntVect x = iv - cn;
                    if (!vbx.contains(x) || ebIsSolid(vf(x))) { continue; }
                    // check cut truly resides on solid side
                    if (ebFluidPlaneQ(bouzidi, t, bc, bn, x, cn) < amrex::Real(0.5)) { continue; }
                    qv(iv, n) = bouzidi ? planeQ(false, bc, bn, iv, cn, nclamp) : amrex::Real(0.5);
                    hasLink = true;
                    ++nlinks;
                }
            }
            if (hasLink) { qv(iv, 0) = kHasLinks; }
            return {nlinks, nfallback, nclamp};
        });
    }

    auto const hv = rd.value(ro);
    EBLinkStats st;
    st.nLinks    = amrex::get<0>(hv);
    st.nFallback = amrex::get<1>(hv);
    st.nClamp    = amrex::get<2>(hv);
    amrex::ParallelAllReduce::Sum(st.nLinks,    amrex::ParallelContext::CommunicatorSub());
    amrex::ParallelAllReduce::Sum(st.nFallback, amrex::ParallelContext::CommunicatorSub());
    amrex::ParallelAllReduce::Sum(st.nClamp,    amrex::ParallelContext::CommunicatorSub());
    return st;
}

// Number of solid nodes (ebIsSolid(vfrac)) in the valid cells, global.
inline amrex::Long ebNumSolidCells(const amrex::EBFArrayBoxFactory& factory)
{
    const auto& vfrac = factory.getVolFrac();
    amrex::ReduceOps<amrex::ReduceOpSum> ro;
    amrex::ReduceData<amrex::Long> rd(ro);
    using RT = typename decltype(rd)::Type;
    for (amrex::MFIter mfi(vfrac); mfi.isValid(); ++mfi) {
        auto const& vf = vfrac.const_array(mfi);
        ro.eval(mfi.validbox(), rd, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept -> RT {
            return ebIsSolid(vf(i, j, k)) ? amrex::Long(1) : amrex::Long(0);
        });
    }
    amrex::Long n = amrex::get<0>(rd.value(ro));
    amrex::ParallelAllReduce::Sum(n, amrex::ParallelContext::CommunicatorSub());
    return n;
}

// Fill the solid-node populations that streaming will pull. Must run after
// FillBoundary and the physical-boundary fill.
template <typename LatticeTag>
void fillEB(amrex::MultiFab& f,
            const amrex::EBFArrayBoxFactory& factory,
            const amrex::MultiCutFab& qval)
{
    BL_PROFILE("fillEB");
    const auto& flags = factory.getMultiEBCellFlagFab();
    const auto& vfrac = factory.getVolFrac();
    // the kernel visits every cell of f's fab box and reads qval/vfrac there
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(f.nGrow() >= 1 && qval.nGrow() >= f.nGrow() && vfrac.nGrow() >= f.nGrow(),
        "fillEB: f needs a ghost cell, and qval / the EB factory at least as many as f");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(f.boxArray() == flags.boxArray() && f.DistributionMap() == flags.DistributionMap(),
        "fillEB: f must live on the EB factory's BoxArray and DistributionMapping");

#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (amrex::MFIter mfi(f); mfi.isValid(); ++mfi) {
        auto const bx = mfi.fabbox();
        if (flags[mfi].getType(bx) != amrex::FabType::singlevalued) { continue; }
        auto const& arr = f.array(mfi);
        auto const& vf  = vfrac.const_array(mfi);
        auto const& qv  = qval.const_array(mfi);

        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (amrex::IntVect iv) noexcept
        {
            // Check if any links in cell
            if (qv(iv, 0) <= amrex::Real(0.0)) { return; } 

            const bool solid = ebIsSolid(vf(iv));
            for (int n = 1; n < LatticeTag::Q; ++n) {
                const amrex::Real q = qv(iv, n);
                if (q < amrex::Real(0.0)) { continue; } // no link in this direction

                const amrex::IntVect cn = ebLatticeVec<LatticeTag>(n);
                const int opp_n = LatticeTag::opposite(n);
                if (!solid) {
                    // iv = fluid x, fill s = x + c_n
                    if (q < amrex::Real(0.5)) {
                        arr(iv + cn, opp_n) = amrex::Real(2.0) * q * arr(iv, n)
                                            + (amrex::Real(1.0) - amrex::Real(2.0) * q) * arr(iv - cn, n);
                    } else {
                        // halfway bouceback
                        arr(iv + cn, opp_n) = arr(iv, n);
                    }
                } else {
                    // iv = solid s, fluid x = s - c_n
                    const amrex::Real inv2q = amrex::Real(1.0) / (amrex::Real(2.0) * q);
                    arr(iv, opp_n) = inv2q * arr(iv - cn, n)
                                   + (amrex::Real(1.0) - inv2q) * arr(iv - cn, opp_n);
                }
            }
        });
    }
    amrex::Gpu::streamSynchronize();
}

// Momentum-exchange (Ladd) force on the embedded bodies, lattice units:
// F = sum over wall links x -> s = x + c_n of c_n ( f*(x,n) + f(s,opp n) ).
// Call on the populations right after fillEB (before streaming). Global sum.
template <typename LatticeTag>
amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>
ebMomentumExchange(const amrex::MultiFab& f,
                   const amrex::EBFArrayBoxFactory& factory,
                   const amrex::MultiCutFab& qval)
{
    const auto& flags = factory.getMultiEBCellFlagFab();
    const auto& vfrac = factory.getVolFrac();
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(f.nGrow() >= 1 && qval.nGrow() >= f.nGrow() && vfrac.nGrow() >= f.nGrow(),
        "ebMomentumExchange: f needs a ghost cell, and qval / the EB factory at least as many as f");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(f.boxArray() == flags.boxArray() && f.DistributionMap() == flags.DistributionMap(),
        "ebMomentumExchange: f must live on the EB factory's BoxArray and DistributionMapping");

    amrex::ReduceOps<amrex::ReduceOpSum, amrex::ReduceOpSum, amrex::ReduceOpSum> ro;
    amrex::ReduceData<amrex::Real, amrex::Real, amrex::Real> rd(ro);
    using RT = typename decltype(rd)::Type;
    for (amrex::MFIter mfi(f); mfi.isValid(); ++mfi) {
        const amrex::Box bx = mfi.fabbox();
        if (flags[mfi].getType(bx) != amrex::FabType::singlevalued) { continue; }

        auto const& arr = f.const_array(mfi);
        auto const& vf  = vfrac.const_array(mfi);
        auto const& qv  = qval.const_array(mfi);
        ro.eval(bx, rd, [=] AMREX_GPU_DEVICE (amrex::IntVect iv) noexcept -> RT
        {
            amrex::Real F[3] = {0, 0, 0};
            if (qv(iv, 0) <= amrex::Real(0.0)) { return {F[0], F[1], F[2]}; }
            const bool solid = ebIsSolid(vf(iv));
            for (int n = 1; n < LatticeTag::Q; ++n) {
                if (qv(iv, n) < amrex::Real(0.0)) { continue; }
                const amrex::IntVect cn = ebLatticeVec<LatticeTag>(n);
                const int opp_n = LatticeTag::opposite(n);
                const amrex::IntVect x = solid ? iv - cn : iv;
                const amrex::Real g = arr(x, n) + arr(x + cn, opp_n);
                for (int d = 0; d < AMREX_SPACEDIM; ++d) { F[d] += cn[d] * g; }
            }
            return {F[0], F[1], F[2]};
        });
    }
    auto const hv = rd.value(ro);
    amrex::Real F[3] = {amrex::get<0>(hv), amrex::get<1>(hv), amrex::get<2>(hv)};
    amrex::ParallelAllReduce::Sum(F, 3, amrex::ParallelContext::CommunicatorSub());
    amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> out{};
    for (int d = 0; d < AMREX_SPACEDIM; ++d) { out[d] = F[d]; }
    return out;
}

} // namespace muphfasa

#endif // AMREX_USE_EB
#endif // MUPHFASA_EMBEDDED_BOUNDARY_H
