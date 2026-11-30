// Collision.cpp — Implementations of LBM collision operators.
// Currently only BGK is active; the TRT and MRT stubs are placeholders
// for future extension.

#include "Collision.H"
#include "Streaming.H"
#include "Equilibrium.H"
#include "LatticeDescriptor.H"
#include "Macroscopic.H"

#ifdef AMREX_USE_EB
#include "Geometry/EBClassify.H"
#include "Geometry/GeometryHandler.H"
#endif

#include <AMReX_BLProfiler.H>
#include <AMReX_GpuLaunch.H>

namespace muphfasa {


// ── BGK::collide (single-cell kernel) ─────────────────────────────────────
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real BGK::collide(const amrex::Real f,
                         const amrex::Real feq,
                         const amrex::Real omega) noexcept
{
    return (1 - omega) * f + omega * feq;
}

// ── BGK::collideArr (array-level kernel) ──────────────────────────────────
template <typename LatticeTag>
void BGK::collideArr(const amrex::Box& box,
                     amrex::Array4<amrex::Real> const& f_arr,
                     amrex::Array4<const amrex::Real> const& feq_arr,
                     const amrex::Real omega)
{
    BL_PROFILE("BGK::collideArr()");

    amrex::ParallelFor(box, LatticeTag::Q,
                [=] AMREX_GPU_DEVICE(int i, int j, int k, int n) {
        f_arr(i, j, k, n) = BGK::collide(f_arr(i, j, k, n), feq_arr(i, j, k, n), omega);
    });
}

template <typename LatticeTag>
void BGK::collideArr(const amrex::Box& box,
                     amrex::Array4<amrex::Real> const& f_arr,
                     amrex::Array4<const amrex::Real> const& feq_arr,
                     amrex::Array4<const amrex::Real> const& vel_arr,
                     const amrex::Real omega,
                     amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& F)
{
    BL_PROFILE("BGK::collideArr(forced)");

    // F is captured by value (GpuArray is device-copyable).
    amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
        amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> u{};
        for (int d = 0; d < AMREX_SPACEDIM; ++d) { u[d] = vel_arr(i, j, k, d); }
        for (int n = 0; n < LatticeTag::Q; ++n) {
            f_arr(i, j, k, n) = BGK::collide(f_arr(i, j, k, n), feq_arr(i, j, k, n), omega)
                              + guoForceTerm<LatticeTag>(n, u, F, omega);
        }
    });
}

// ── MultiFab-level dispatch ───────────────────────────────────────────────
template <typename LatticeTag, typename CollisionModel>
void collideMF(amrex::MultiFab&       f_mf,
             const amrex::MultiFab& feq_mf,
             amrex::Real            omega)
{
    BL_PROFILE("collideMF()");

    #ifdef _OPENMP
    #pragma omp parallel
    #endif
    for (amrex::MFIter mfi(f_mf, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const auto tileBox = mfi.tilebox();

        amrex::Array4<amrex::Real> const& f_arr = f_mf[mfi].array();
        amrex::Array4<amrex::Real const> const& feq_arr = feq_mf[mfi].const_array();
        CollisionModel::template collideArr<LatticeTag>(tileBox, f_arr, feq_arr, omega);
    }

    // sync for profiling
    amrex::Gpu::streamSynchronize();
}

template <typename LatticeTag, typename CollisionModel>
void collideMF(amrex::MultiFab&       f_mf,
               const amrex::MultiFab& feq_mf,
               const amrex::MultiFab& vel_mf,
               amrex::Real            omega,
               amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& F)
{
    BL_PROFILE("collideMF(forced)");

    #ifdef _OPENMP
    #pragma omp parallel
    #endif
    for (amrex::MFIter mfi(f_mf, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const auto tileBox = mfi.tilebox();

        amrex::Array4<amrex::Real> const& f_arr = f_mf[mfi].array();
        amrex::Array4<amrex::Real const> const& feq_arr = feq_mf[mfi].const_array();
        amrex::Array4<amrex::Real const> const& vel_arr = vel_mf[mfi].const_array();
        CollisionModel::template collideArr<LatticeTag>(tileBox, f_arr, feq_arr, vel_arr, omega, F);
    }

    // sync for profiling
    amrex::Gpu::streamSynchronize();
}

// ── collideFullArr (per-tile kernel) ──────────────────────────────────────
// Fuses rho/u/feq into per-cell scratch (no intermediate MultiFabs).
template <typename LatticeTag, typename CollisionModel>
void collideFullArr(const amrex::Box& box,
                    amrex::Array4<amrex::Real> const& fstar_arr,
                    amrex::Array4<const amrex::Real> const& f_arr,
                    amrex::Real omega)
{
        BL_PROFILE("collideFullArr()");

    amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {

        // calc rho
        const amrex::Real rho = computeDensityCell<LatticeTag>(f_arr, i, j, k);

        // calc u 
#if (AMREX_SPACEDIM == 2)
        const auto u = computeVelocityCell2D<LatticeTag>(f_arr, rho, i, j, k);
#else
        const auto u = computeVelocityCell3D<LatticeTag>(f_arr, rho, i, j, k);
#endif

        // calc fstar for each comp
        for (int n = 0; n < LatticeTag::Q; ++n) {
#if (AMREX_SPACEDIM == 2)
            const amrex::Real feq = computeEquilibriumCell2D<LatticeTag>(rho, u, n);
#else
            const amrex::Real feq = computeEquilibriumCell3D<LatticeTag>(rho, u, n);
#endif
            fstar_arr(i, j, k, n) = CollisionModel::collide(f_arr(i, j, k, n), feq, omega);
        }
    });
}

// ── MultiFab-level Full Collide dispatch ──────────────────────────────────
template <typename LatticeTag, typename CollisionModel>
void collideFullMF(amrex::MultiFab&       fstar_mf,
                   const amrex::MultiFab& f_mf,
                   amrex::Real            omega)
{
    BL_PROFILE("collideFullMF()");

    #ifdef _OPENMP
    #pragma omp parallel
    #endif
    for (amrex::MFIter mfi(f_mf, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box tileBox = mfi.tilebox();

        amrex::Array4<amrex::Real> const& fstar_arr = fstar_mf[mfi].array();
        amrex::Array4<amrex::Real const> const& f_arr = f_mf[mfi].const_array();

        collideFullArr<LatticeTag, CollisionModel>(tileBox, fstar_arr, f_arr, omega);
    }

    // sync for profiling
    amrex::Gpu::streamSynchronize();
}


// ── pullCollideFused cell kernels ─────────────────────────────────────────
// Pull (stream) one cell then fuse rho/u/feq into per-cell scratch (no
// intermediate MultiFabs). Shared by the plain and the EB array kernels.
template <typename LatticeTag, typename CollisionModel>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void pullCollideFusedCell(int i, int j, int k,
                          amrex::Array4<const amrex::Real> const& fstar_in_arr,
                          amrex::Array4<amrex::Real> const& fstar_out_arr,
                          amrex::Real omega) noexcept
{
    // scratch array
    amrex::GpuArray<amrex::Real, LatticeTag::Q> f;
    // stream f*_in --> f (scratch)
    for (int n=0; n < LatticeTag::Q; ++n){
        f[n] = streamCell<LatticeTag>(fstar_in_arr, i, j, k, n);
    }

    // calc rho
    const amrex::Real rho = computeDensityCell<LatticeTag>(f);

    // calc u
#if (AMREX_SPACEDIM == 2)
    const auto u = computeVelocityCell2D<LatticeTag>(f, rho);
#else
    const auto u = computeVelocityCell3D<LatticeTag>(f, rho);
#endif

    // calc fstar for each comp
    for (int n = 0; n < LatticeTag::Q; ++n) {
#if (AMREX_SPACEDIM == 2)
        const amrex::Real feq_n = computeEquilibriumCell2D<LatticeTag>(rho, u, n);
#else
        const amrex::Real feq_n = computeEquilibriumCell3D<LatticeTag>(rho, u, n);
#endif
        fstar_out_arr(i, j, k, n) = CollisionModel::collide(f[n], feq_n, omega);
    }
}

// Forced variant: half-force-corrected velocity (Guo scheme) and Guo force
// term added after relaxation.
template <typename LatticeTag, typename CollisionModel>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void pullCollideFusedCell(int i, int j, int k,
                          amrex::Array4<const amrex::Real> const& fstar_in_arr,
                          amrex::Array4<amrex::Real> const& fstar_out_arr,
                          amrex::Real omega,
                          amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& F) noexcept
{
    // scratch array
    amrex::GpuArray<amrex::Real, LatticeTag::Q> f;
    // stream f*_in --> f (scratch)
    for (int n=0; n < LatticeTag::Q; ++n){
        f[n] = streamCell<LatticeTag>(fstar_in_arr, i, j, k, n);
    }

    // calc rho
    const amrex::Real rho = computeDensityCell<LatticeTag>(f);

    // calc u (half-force corrected, Guo scheme)
#if (AMREX_SPACEDIM == 2)
    const auto u = computeVelocityCell2D<LatticeTag>(f, rho, F);
#else
    const auto u = computeVelocityCell3D<LatticeTag>(f, rho, F);
#endif

    // calc fstar for each comp
    for (int n = 0; n < LatticeTag::Q; ++n) {
#if (AMREX_SPACEDIM == 2)
        const amrex::Real feq_n = computeEquilibriumCell2D<LatticeTag>(rho, u, n);
#else
        const amrex::Real feq_n = computeEquilibriumCell3D<LatticeTag>(rho, u, n);
#endif
        fstar_out_arr(i, j, k, n) = CollisionModel::collide(f[n], feq_n, omega)
                                  + guoForceTerm<LatticeTag>(n, u, F, omega);
    }
}

// ── pullCollideFusedArr (per-tile kernel) ──────────────────────────────────────
template <typename LatticeTag, typename CollisionModel>
void pullCollideFusedArr(const amrex::Box& box,
                    amrex::Array4<const amrex::Real> const& fstar_in_arr,
                    amrex::Array4<amrex::Real> const& fstar_out_arr,
                    amrex::Real omega)
{
    amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
        pullCollideFusedCell<LatticeTag, CollisionModel>(i, j, k, fstar_in_arr, fstar_out_arr, omega);
    });
}

template <typename LatticeTag, typename CollisionModel>
void pullCollideFusedArr(const amrex::Box& box,
                    amrex::Array4<const amrex::Real> const& fstar_in_arr,
                    amrex::Array4<amrex::Real> const& fstar_out_arr,
                    amrex::Real omega,
                    amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& F)
{
    amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
        pullCollideFusedCell<LatticeTag, CollisionModel>(i, j, k, fstar_in_arr, fstar_out_arr, omega, F);
    });
}

#ifdef AMREX_USE_EB
// EB variants: solid (covered) cells are skipped.
template <typename LatticeTag, typename CollisionModel>
void pullCollideFusedArr(const amrex::Box& box,
                    amrex::Array4<const amrex::Real> const& fstar_in_arr,
                    amrex::Array4<amrex::Real> const& fstar_out_arr,
                    amrex::Array4<amrex::EBCellFlag const> const& type,
                    amrex::Array4<amrex::Real const> const& vfrac,
                    amrex::Real omega)
{
    amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
        if (type(i, j, k).isCovered()) { return; }
        else if (type(i, j, k).isSingleValued() && ebIsSolid(vfrac(i,j,k))) { return; }
        pullCollideFusedCell<LatticeTag, CollisionModel>(i, j, k, fstar_in_arr, fstar_out_arr, omega);
    });
}

template <typename LatticeTag, typename CollisionModel>
void pullCollideFusedArr(const amrex::Box& box,
                    amrex::Array4<const amrex::Real> const& fstar_in_arr,
                    amrex::Array4<amrex::Real> const& fstar_out_arr,
                    amrex::Array4<amrex::EBCellFlag const> const& type,
                    amrex::Array4<amrex::Real const> const& vfrac,
                    amrex::Real omega,
                    amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& F)
{
    amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
        if (type(i, j, k).isCovered()) { return; }
        else if (type(i, j, k).isSingleValued() && ebIsSolid(vfrac(i,j,k))) { return; }
        pullCollideFusedCell<LatticeTag, CollisionModel>(i, j, k, fstar_in_arr, fstar_out_arr, omega, F);
    });
}
#endif // AMREX_USE_EB

// ── MultiFab-level Pull - Full Collide dispatch ──────────────────────────────────
template <typename LatticeTag, typename CollisionModel>
void pullCollideFusedMF(const amrex::MultiFab&       fin_mf,
                       amrex::MultiFab& fout_mf,
                       amrex::Real            omega)
{

    BL_PROFILE("pullCollideFusedMF()");

    #ifdef _OPENMP
    #pragma omp parallel
    #endif
    for (amrex::MFIter mfi(fin_mf, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box tileBox = mfi.tilebox();

        amrex::Array4<amrex::Real const> const& fstar_in_arr = fin_mf[mfi].const_array();
        amrex::Array4<amrex::Real> const& fstar_out_arr = fout_mf[mfi].array();

        pullCollideFusedArr<LatticeTag, CollisionModel>(tileBox, fstar_in_arr, fstar_out_arr, omega);
    }

    // sync for profiling and safety
    amrex::Gpu::streamSynchronize();
}

// ── MultiFab-level Pull - Full Collide dispatch ──────────────────────────────────
template <typename LatticeTag, typename CollisionModel>
void pullCollideFusedMF(const amrex::MultiFab&       fin_mf,
                       amrex::MultiFab& fout_mf,
                       amrex::Real     omega,
                       amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& F)
{

    BL_PROFILE("pullCollideFusedMF(forced)");

    #ifdef _OPENMP
    #pragma omp parallel
    #endif
    for (amrex::MFIter mfi(fin_mf, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box tileBox = mfi.tilebox();

        amrex::Array4<amrex::Real const> const& fstar_in_arr = fin_mf[mfi].const_array();
        amrex::Array4<amrex::Real> const& fstar_out_arr = fout_mf[mfi].array();

        pullCollideFusedArr<LatticeTag, CollisionModel>(tileBox, fstar_in_arr, fstar_out_arr, omega, F);
    }

    // sync for profiling and safety
    amrex::Gpu::streamSynchronize();
}



#ifdef AMREX_USE_EB
// ── MultiFab-level Pull - Full Collide dispatch, EB (skips solid cells) ────────
template <typename LatticeTag, typename CollisionModel>
void pullCollideFusedMF(const amrex::MultiFab&       fin_mf,
                       amrex::MultiFab& fout_mf,
                       const amrex::EBFArrayBoxFactory& factory,
                       amrex::Real            omega)
{
    BL_PROFILE("pullCollideFusedMF(EB)");

    #ifdef _OPENMP
    #pragma omp parallel
    #endif
    auto const& type = factory.getMultiEBCellFlagFab();
    auto const& volfrac = factory.getVolFrac();

    for (amrex::MFIter mfi(fin_mf, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box tileBox = mfi.tilebox();
        amrex::Array4<amrex::Real const> const& fstar_in_arr = fin_mf[mfi].const_array();
        amrex::Array4<amrex::Real> const& fstar_out_arr = fout_mf[mfi].array();

        amrex::FabType fabtype = type[mfi].getType(tileBox);
        if (fabtype == amrex::FabType::regular){
            pullCollideFusedArr<LatticeTag, CollisionModel>(tileBox, fstar_in_arr, fstar_out_arr, omega);
        }
        else if (fabtype == amrex::FabType::singlevalued){
            amrex::Array4<amrex::EBCellFlag const> const& tp = type.const_array(mfi);
            amrex::Array4<amrex::Real const> const& vfrac = volfrac.const_array(mfi);

            pullCollideFusedArr<LatticeTag, CollisionModel>(tileBox, fstar_in_arr, fstar_out_arr, tp, vfrac, omega);
        }
        else if (fabtype == amrex::FabType::covered){
            continue;
        }
        else {
            amrex::Abort("Fabtype is either unknown or multivalued. If multivalued, resolution should be increased.");
        }
    }
    amrex::Gpu::streamSynchronize();
}

template <typename LatticeTag, typename CollisionModel>
void pullCollideFusedMF(const amrex::MultiFab&       fin_mf,
                       amrex::MultiFab& fout_mf,
                       const amrex::EBFArrayBoxFactory& factory,
                       amrex::Real     omega,
                       amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& F)
{
    BL_PROFILE("pullCollideFusedMF(EB, forced)");

    #ifdef _OPENMP
    #pragma omp parallel
    #endif
    auto const& type = factory.getMultiEBCellFlagFab();
    auto const& volfrac = factory.getVolFrac();

    for (amrex::MFIter mfi(fin_mf, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box tileBox = mfi.tilebox();
        amrex::Array4<amrex::Real const> const& fstar_in_arr = fin_mf[mfi].const_array();
        amrex::Array4<amrex::Real> const& fstar_out_arr = fout_mf[mfi].array();

        amrex::FabType fabtype = type[mfi].getType(tileBox);
        if (fabtype == amrex::FabType::regular){
            pullCollideFusedArr<LatticeTag, CollisionModel>(tileBox, fstar_in_arr, fstar_out_arr, omega, F);
        }
        else if (fabtype == amrex::FabType::singlevalued){
            amrex::Array4<amrex::EBCellFlag const> const& tp = type.const_array(mfi);
            amrex::Array4<amrex::Real const> const& vfrac = volfrac.const_array(mfi);

            pullCollideFusedArr<LatticeTag, CollisionModel>(tileBox, fstar_in_arr, fstar_out_arr, tp, vfrac, omega, F);
        }
        else if (fabtype == amrex::FabType::covered){
            //skip
            return;
        }
        else {
            amrex::Abort("Fabtype is either unknown or multivalued. If multivalued, resolution should be increased.");
        }
    }
    amrex::Gpu::streamSynchronize();
}
#endif // AMREX_USE_EB

// ── Explicit instantiations — BGK ────────────────────────────────────────
template void BGK::collideArr<D2Q9>(const amrex::Box&, amrex::Array4<amrex::Real> const&, amrex::Array4<const amrex::Real> const&, const amrex::Real);
template void BGK::collideArr<D3Q15>(const amrex::Box&, amrex::Array4<amrex::Real> const&, amrex::Array4<const amrex::Real> const&, const amrex::Real);
template void BGK::collideArr<D3Q19>(const amrex::Box&, amrex::Array4<amrex::Real> const&, amrex::Array4<const amrex::Real> const&, const amrex::Real);
template void BGK::collideArr<D3Q27>(const amrex::Box&, amrex::Array4<amrex::Real> const&, amrex::Array4<const amrex::Real> const&, const amrex::Real);

template void collideMF<D2Q9, BGK> (amrex::MultiFab&, const amrex::MultiFab&, amrex::Real);
template void collideMF<D3Q15,BGK>(amrex::MultiFab&, const amrex::MultiFab&, amrex::Real);
template void collideMF<D3Q19,BGK>(amrex::MultiFab&, const amrex::MultiFab&, amrex::Real);
template void collideMF<D3Q27,BGK>(amrex::MultiFab&, const amrex::MultiFab&, amrex::Real);

// Forced variants: need cz() on 3D lattices only, so dimension-matched.
#if (AMREX_SPACEDIM == 2)
template void BGK::collideArr<D2Q9>(const amrex::Box&, amrex::Array4<amrex::Real> const&, amrex::Array4<const amrex::Real> const&, amrex::Array4<const amrex::Real> const&, const amrex::Real, amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const&);
template void collideMF<D2Q9, BGK>(amrex::MultiFab&, const amrex::MultiFab&, const amrex::MultiFab&, amrex::Real, amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const&);
#else
template void BGK::collideArr<D3Q15>(const amrex::Box&, amrex::Array4<amrex::Real> const&, amrex::Array4<const amrex::Real> const&, amrex::Array4<const amrex::Real> const&, const amrex::Real, amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const&);
template void BGK::collideArr<D3Q19>(const amrex::Box&, amrex::Array4<amrex::Real> const&, amrex::Array4<const amrex::Real> const&, amrex::Array4<const amrex::Real> const&, const amrex::Real, amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const&);
template void BGK::collideArr<D3Q27>(const amrex::Box&, amrex::Array4<amrex::Real> const&, amrex::Array4<const amrex::Real> const&, amrex::Array4<const amrex::Real> const&, const amrex::Real, amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const&);
template void collideMF<D3Q15, BGK>(amrex::MultiFab&, const amrex::MultiFab&, const amrex::MultiFab&, amrex::Real, amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const&);
template void collideMF<D3Q19, BGK>(amrex::MultiFab&, const amrex::MultiFab&, const amrex::MultiFab&, amrex::Real, amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const&);
template void collideMF<D3Q27, BGK>(amrex::MultiFab&, const amrex::MultiFab&, const amrex::MultiFab&, amrex::Real, amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const&);
#endif

// Dimension-matched only: collideFullArr/MF branch on AMREX_SPACEDIM.
#if (AMREX_SPACEDIM == 2)
template void collideFullArr<D2Q9, BGK>(const amrex::Box&, amrex::Array4<amrex::Real> const&, amrex::Array4<const amrex::Real> const&, amrex::Real);
template void pullCollideFusedArr<D2Q9, BGK>(const amrex::Box&, amrex::Array4<const amrex::Real> const&, amrex::Array4<amrex::Real> const&, amrex::Real);
template void pullCollideFusedArr<D2Q9, BGK>(const amrex::Box&, amrex::Array4<const amrex::Real> const&, amrex::Array4<amrex::Real> const&, amrex::Real, amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const&);
#else
template void collideFullArr<D3Q15,BGK>(const amrex::Box&, amrex::Array4<amrex::Real> const&, amrex::Array4<const amrex::Real> const&, amrex::Real);
template void collideFullArr<D3Q19,BGK>(const amrex::Box&, amrex::Array4<amrex::Real> const&, amrex::Array4<const amrex::Real> const&, amrex::Real);
template void collideFullArr<D3Q27,BGK>(const amrex::Box&, amrex::Array4<amrex::Real> const&, amrex::Array4<const amrex::Real> const&, amrex::Real);
template void pullCollideFusedArr<D3Q15,BGK>(const amrex::Box&, amrex::Array4<const amrex::Real> const&, amrex::Array4<amrex::Real> const&, amrex::Real);
template void pullCollideFusedArr<D3Q19,BGK>(const amrex::Box&, amrex::Array4<const amrex::Real> const&, amrex::Array4<amrex::Real> const&, amrex::Real);
template void pullCollideFusedArr<D3Q27,BGK>(const amrex::Box&, amrex::Array4<const amrex::Real> const&, amrex::Array4<amrex::Real> const&, amrex::Real);
template void pullCollideFusedArr<D3Q15,BGK>(const amrex::Box&, amrex::Array4<const amrex::Real> const&, amrex::Array4<amrex::Real> const&, amrex::Real, amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const&);
template void pullCollideFusedArr<D3Q19,BGK>(const amrex::Box&, amrex::Array4<const amrex::Real> const&, amrex::Array4<amrex::Real> const&, amrex::Real, amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const&);
template void pullCollideFusedArr<D3Q27,BGK>(const amrex::Box&, amrex::Array4<const amrex::Real> const&, amrex::Array4<amrex::Real> const&, amrex::Real, amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const&);
#endif

#if (AMREX_SPACEDIM == 2)
template void collideFullMF<D2Q9, BGK>(amrex::MultiFab&, const amrex::MultiFab&, amrex::Real);
template void pullCollideFusedMF<D2Q9,BGK>(const amrex::MultiFab&, amrex::MultiFab&, amrex::Real);
template void pullCollideFusedMF<D2Q9,BGK>(const amrex::MultiFab&, amrex::MultiFab&, amrex::Real, amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const&);
#else
template void collideFullMF<D3Q15,BGK>(amrex::MultiFab&, const amrex::MultiFab&, amrex::Real);
template void collideFullMF<D3Q19,BGK>(amrex::MultiFab&, const amrex::MultiFab&, amrex::Real);
template void collideFullMF<D3Q27,BGK>(amrex::MultiFab&, const amrex::MultiFab&, amrex::Real);
template void pullCollideFusedMF<D3Q15,BGK>(const amrex::MultiFab&, amrex::MultiFab&, amrex::Real);
template void pullCollideFusedMF<D3Q19,BGK>(const amrex::MultiFab&, amrex::MultiFab&, amrex::Real);
template void pullCollideFusedMF<D3Q27,BGK>(const amrex::MultiFab&, amrex::MultiFab&, amrex::Real);
template void pullCollideFusedMF<D3Q15,BGK>(const amrex::MultiFab&, amrex::MultiFab&, amrex::Real, amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const&);
template void pullCollideFusedMF<D3Q19,BGK>(const amrex::MultiFab&, amrex::MultiFab&, amrex::Real, amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const&);
template void pullCollideFusedMF<D3Q27,BGK>(const amrex::MultiFab&, amrex::MultiFab&, amrex::Real, amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const&);
#endif

#ifdef AMREX_USE_EB
#define MUPHFASA_INSTANTIATE_EB_PULL_COLLIDE(LAT) \
template void pullCollideFusedArr<LAT,BGK>(const amrex::Box&, amrex::Array4<const amrex::Real> const&, amrex::Array4<amrex::Real> const&, amrex::Array4<amrex::EBCellFlag const> const&, amrex::Array4<const amrex::Real> const&, amrex::Real); \
template void pullCollideFusedArr<LAT,BGK>(const amrex::Box&, amrex::Array4<const amrex::Real> const&, amrex::Array4<amrex::Real> const&, amrex::Array4<amrex::EBCellFlag const> const&, amrex::Array4<const amrex::Real> const&, amrex::Real, amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const&); \
template void pullCollideFusedMF<LAT,BGK>(const amrex::MultiFab&, amrex::MultiFab&, const amrex::EBFArrayBoxFactory&, amrex::Real); \
template void pullCollideFusedMF<LAT,BGK>(const amrex::MultiFab&, amrex::MultiFab&, const amrex::EBFArrayBoxFactory&, amrex::Real, amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const&);

#if (AMREX_SPACEDIM == 2)
MUPHFASA_INSTANTIATE_EB_PULL_COLLIDE(D2Q9)
#else
MUPHFASA_INSTANTIATE_EB_PULL_COLLIDE(D3Q15)
MUPHFASA_INSTANTIATE_EB_PULL_COLLIDE(D3Q19)
MUPHFASA_INSTANTIATE_EB_PULL_COLLIDE(D3Q27)
#endif
#undef MUPHFASA_INSTANTIATE_EB_PULL_COLLIDE
#endif // AMREX_USE_EB

} // namespace muphfasa
