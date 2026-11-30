// EmbeddedBoundary.H — stationary no-slip embedded boundary via Bouzidi linear
// interpolation, driven by the GeometryHandler EBFactory node types and wall fractions q.
//
// Streaming is a pull: fluid node x reads f(x - c_m, m). For a wall link
// x -> s = x + c_n (s solid) that is f(s, opp(n)), so fillEB() writes exactly
// those solid-cell populations from post-collision fluid values f*:
//   q <  1/2 (q stored at x):  f(s,opp n) = 2q f*(x,n) + (1-2q) f*(x - c_n, n)
//   q >= 1/2 (q stored at s):  f(s,opp n) = f*(x,n)/(2q) + (1 - 1/(2q)) f*(x,opp n)
// q = 1/2 is halfway bounce-back, f(s,opp n) = f*(x,n). Every read is a fluid
// node within one ghost layer of a valid node and every write a solid node, so
// links never race. Note `iv` in the ParallelFor can be either x or s 
// depending on the value of q
//
// fillEB runs after the physical-boundary fill, so the EB
// wins on ghost cells that are EB-solid.
//
// Solid nodes are otherwise never touched: the EB overloads of
// pullCollideFusedMF skip covered cells (FabType::covered)

#ifndef MUPHFASA_EMBEDDED_BOUNDARY_H
#define MUPHFASA_EMBEDDED_BOUNDARY_H

#include <AMReX_Config.H>

#ifdef AMREX_USE_EB

#include "Geometry/GeometryHandler.H"

#include <AMReX_EBFabFactory.H>
#include <AMReX_MultiCutFab.H>
#include <AMReX_EBCellFlag.H>

#include <AMReX_Gpu.H>
#include <AMReX_MFIter.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParallelReduce.H>
#include <AMReX_Reduce.H>

namespace muphfasa {

// Fill the solid-node populations that streaming will pull. Must run after
// FillBoundary and the physical-boundary fill.
template <typename LatticeTag>
void fillEB(amrex::MultiFab& f, 
            const amrex::EBFArrayBoxFactory& factory, 
            const amrex::MultiCutFab& qval)
{
    const amrex::FabArray<amrex::EBCellFlagFab>& type = factory.getMultiEBCellFlagFab();

    BL_PROFILE("fillEB");
    for (amrex::MFIter mfi(f, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box tileBox = mfi.tilebox();

        // get type of box
        amrex::FabType fabtype = type[mfi].getType(tileBox);

        // only fill singlevalued boxes
        if (fabtype == amrex::FabType::singlevalued) {
            auto const& arr = f.array(mfi);
            auto const& t   = type.const_array(mfi);
            auto const& qv  = qval.const_array(mfi);

            amrex::ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (amrex::IntVect iv) noexcept
            {
                // only fill around singlvalued cell
                if (!t(iv).isSingleValued()) { return; }
                for (int n = 1; n < LatticeTag::Q; ++n) {
                    const amrex::Real q = qv(iv, n);
                    // neg q not on boundary
                    if (q < amrex::Real(0.0)) { continue; }
                    const amrex::IntVect cn{AMREX_D_DECL(LatticeTag::cx(n),
                                                       LatticeTag::cy(n),
                                                       LatticeTag::cz(n))};

                    const int opp_n = LatticeTag::opposite(n);
                    
                    // q < 1/2: iv is boundary-fluid cell. Fill (iv+c)
                    // interp from interior fluid cell (iv-c)
                    if (q < amrex::Real(0.5)) {
                        arr(iv+cn, opp_n) = amrex::Real(2.0) * q * arr(iv, n)
                                         + (amrex::Real(1.0) - amrex::Real(2.0) * q) * arr(iv-cn, n);

                    // q > 1/2: iv is solid cell. Fill (iv)
                    // interp from boundary-fluid cell (iv-c)
                    } else {
                        const amrex::Real inv2q = amrex::Real(1.0) / (amrex::Real(2.0) * q);
                        arr(iv, opp_n) = inv2q * arr(iv-cn) 
                                       + (amrex::Real(1.0) - inv2q) * arr(iv-cn, opp_n);
                    }
                }
            });
        }
    }
    amrex::Gpu::streamSynchronize();
}

// Momentum-exchange (Ladd) force on the embedded bodies, lattice units:
// F = sum over wall links x -> s = x + c_n of c_n ( f*(x,n) + f(s,opp n) ).
// Call on the populations right after fillEB (before streaming). Global sum.
template <typename LatticeTag>
amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> ebMomentumExchange(const amrex::MultiFab& f, 
                                                                const GeometryHandler<LatticeTag>& geom_handler)
{

    const amrex::EBFArrayBoxFactory& factory = geom_handler.EBFactory();
    const amrex::MultiCutFab& qval = geom_handler.qval();
    const auto& type = factory.getMultiEBCellFlagFab();

    amrex::ReduceOps<amrex::ReduceOpSum, amrex::ReduceOpSum, amrex::ReduceOpSum> ro;
    amrex::ReduceData<amrex::Real, amrex::Real, amrex::Real> rd(ro);
    using RT = typename decltype(rd)::Type;
    for (amrex::MFIter mfi(f); mfi.isValid(); ++mfi) {
        const auto tileBox = mfi.validbox();
        amrex::FabType fabtype = type[mfi].getType(tileBox);

        // only reduce singlevalued boxes
        if (fabtype != amrex::FabType::singlevalued) { continue; };

        auto const& arr = f.const_array(mfi);
        auto const& t   = type.const_array(mfi);
        auto const& qv  = qval.const_array(mfi);

        ro.eval(tileBox, rd, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept -> RT
        {
            amrex::Real F[3] = {0, 0, 0};
            // reduce over cut cells
            if (t(i, j, k).isSingleValued()) {
                for (int n = 1; n < LatticeTag::Q; ++n) {
                    const amrex::Real q = qv(i, j, k, n);
                    // neg q not on boundary
                    if (q < amrex::Real(0.0)) { continue; }

                    const int cx = LatticeTag::cx(n);
                    const int cy = LatticeTag::cy(n);
#if (AMREX_SPACEDIM == 3)
                    const int cz = LatticeTag::cz(n);
#else
                    const int cz = 0;
#endif
                    const amrex::Real g=0;
                    // q < 1/2: (i,j,k) fluid-boundary
                    if (q < amrex::Real(0.5)) {
                        q = arr(i, j, k, n) + arr(i + cx, j + cy, k + cz, LatticeTag::opposite(n));
                    }
                    // q > 1/2: (i,j,k) solid
                    else {
                        q = arr(i-cx, j-cy, k-cz, n) + arr(i, j, k, LatticeTag::opposite(n));
                    }

                    F[0] += cx * g;
                    F[1] += cy * g;
                    F[2] += cz * g;
                }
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
