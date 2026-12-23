// Streaming.cpp — Implementation of the LBM streaming (propagation) step.
// Performs: f_out(x, q) = f_in(x - c_q, q) for every cell and direction.
// Relies on ghost cells being pre-filled by the caller (FillBoundary or
// FillPatch), so that cells adjacent to MPI boundaries are available.

#include "Streaming.H"
#include "LatticeDescriptor.H"

#include <AMReX_BLProfiler.H>
#include <AMReX_GpuLaunch.H>

namespace muphfasa {


template <typename LatticeTag>
void streamArr(const amrex::Box& box,
                    amrex::Array4<const amrex::Real> const& f_in_arr,
                    amrex::Array4<amrex::Real> const& f_out_arr) {

    BL_PROFILE("default_stream()");

    amrex::ParallelFor(box, LatticeTag::Q, [=] AMREX_GPU_DEVICE(int i, int j, int k, int n) {
        f_out_arr(i, j, k, n) = streamPop<LatticeTag>(f_in_arr, i, j, k, n);
    });
}

// ── Two-MultiFab streaming ────────────────────────────────────────────────
template <typename LatticeTag>
void streamMF(const amrex::MultiFab& f_in,
            amrex::MultiFab&       f_out,
            const amrex::Geometry& geom)
{
    BL_PROFILE("stream()");

    #ifdef AMREX_USE_OMP
    #pragma omp parallel
    #endif
    for (amrex::MFIter mfi(f_in, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const auto tileBox = mfi.tilebox();

        amrex::Array4<amrex::Real> const& fo_arr = f_out[mfi].array();
        amrex::Array4<amrex::Real const> const& fi_arr = f_in[mfi].const_array();

        streamArr<LatticeTag>(tileBox, fi_arr, fo_arr);
    }

    // sync for profiling
    amrex::Gpu::streamSynchronize();
}

// ── Explicit instantiations ───────────────────────────────────────────────
// Dimension-matched only: streamPop branches on AMREX_SPACEDIM.
#if (AMREX_SPACEDIM == 2)
template amrex::Real streamPop<D2Q5>(amrex::Array4<const amrex::Real> const&, int, int, int, int);
template amrex::Real streamPop<D2Q9>(amrex::Array4<const amrex::Real> const&, int, int, int, int);
#else
template amrex::Real streamPop<D3Q7>(amrex::Array4<const amrex::Real> const&, int, int, int, int);
template amrex::Real streamPop<D3Q15>(amrex::Array4<const amrex::Real> const&, int, int, int, int);
template amrex::Real streamPop<D3Q19>(amrex::Array4<const amrex::Real> const&, int, int, int, int);
template amrex::Real streamPop<D3Q27>(amrex::Array4<const amrex::Real> const&, int, int, int, int);
#endif

#if (AMREX_SPACEDIM == 2)
template void streamArr<D2Q5>(const amrex::Box&, amrex::Array4<const amrex::Real> const&, amrex::Array4<amrex::Real> const&);
template void streamArr<D2Q9>(const amrex::Box&, amrex::Array4<const amrex::Real> const&, amrex::Array4<amrex::Real> const&);
#else
template void streamArr<D3Q7>(const amrex::Box&, amrex::Array4<const amrex::Real> const&, amrex::Array4<amrex::Real> const&);
template void streamArr<D3Q15>(const amrex::Box&, amrex::Array4<const amrex::Real> const&, amrex::Array4<amrex::Real> const&);
template void streamArr<D3Q19>(const amrex::Box&, amrex::Array4<const amrex::Real> const&, amrex::Array4<amrex::Real> const&);
template void streamArr<D3Q27>(const amrex::Box&, amrex::Array4<const amrex::Real> const&, amrex::Array4<amrex::Real> const&);
#endif

#if (AMREX_SPACEDIM == 2)
template void streamMF<D2Q5>(const amrex::MultiFab&, amrex::MultiFab&, const amrex::Geometry&);
template void streamMF<D2Q9>(const amrex::MultiFab&, amrex::MultiFab&, const amrex::Geometry&);
#else
template void streamMF<D3Q7>(const amrex::MultiFab&, amrex::MultiFab&, const amrex::Geometry&);
template void streamMF<D3Q15>(const amrex::MultiFab&, amrex::MultiFab&, const amrex::Geometry&);
template void streamMF<D3Q19>(const amrex::MultiFab&, amrex::MultiFab&, const amrex::Geometry&);
template void streamMF<D3Q27>(const amrex::MultiFab&, amrex::MultiFab&, const amrex::Geometry&);
#endif

} // namespace muphfasa
