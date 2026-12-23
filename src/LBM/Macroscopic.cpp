// Macroscopic.cpp — Implementations of density and velocity moment calculations.

#include "Macroscopic.H"
#include "LatticeDescriptor.H"

#include <AMReX_BLProfiler.H>
#include <AMReX_GpuLaunch.H>

namespace muphfasa {

// ── computeVelocityCell writers (Array4 destinations) ──────────────────────
template <typename LatticeTag>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void computeVelocityCell(amrex::Array4<const amrex::Real> const& f_arr,
                         const amrex::Real rho,
                         amrex::Array4<amrex::Real> const& vel_arr,
                         int i, int j, int k) noexcept
{
    const auto u = computeVelocityCell<LatticeTag>(f_arr, rho, i, j, k);
    for (int d = 0; d < AMREX_SPACEDIM; ++d) { vel_arr(i, j, k, d) = u[d]; }
}

template <typename LatticeTag>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void computeVelocityCell(amrex::Array4<const amrex::Real> const& f_arr,
                         const amrex::Real rho,
                         amrex::Array4<amrex::Real> const& vel_arr,
                         int i, int j, int k,
                         amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& F) noexcept
{
    const auto u = computeVelocityCell<LatticeTag>(f_arr, rho, i, j, k, F);
    for (int d = 0; d < AMREX_SPACEDIM; ++d) { vel_arr(i, j, k, d) = u[d]; }
}

template <typename LatticeTag>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void computeVelocityCell(amrex::GpuArray<amrex::Real, LatticeTag::Q> const& f,
                         const amrex::Real rho,
                         amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& vel_vec) noexcept
{
    vel_vec = computeVelocityCell<LatticeTag>(f, rho);
}

// ── computeDensity ────────────────────────────────────────────────────────
template <typename LatticeTag>
void computeDensity(const amrex::Box& box,
                    amrex::Array4<const amrex::Real> const& f_arr,
                    amrex::Array4<amrex::Real> const& rho_arr)

{
    BL_PROFILE("computeDensity()");

    amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
        rho_arr(i, j, k) = computeDensityCell<LatticeTag>(f_arr, i, j, k);
    });
}

// ── computeVelocity ───────────────────────────────────────────────────────
template <typename LatticeTag>
void computeVelocity(const amrex::Box& box,
                     amrex::Array4<const amrex::Real> const& f_arr,
                     amrex::Array4<const amrex::Real> const& rho_arr,
                     amrex::Array4<amrex::Real> const& vel_arr)
{
    BL_PROFILE("computeVelocity()");

    amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
        computeVelocityCell<LatticeTag>(f_arr, rho_arr(i, j, k), vel_arr, i, j, k);
    });
}

template <typename LatticeTag>
void computeVelocity(const amrex::Box& box,
                     amrex::Array4<const amrex::Real> const& f_arr,
                     amrex::Array4<const amrex::Real> const& rho_arr,
                     amrex::Array4<amrex::Real> const& vel_arr,
                     amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& F)
{
    BL_PROFILE("computeVelocity(forced)");

    amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
        computeVelocityCell<LatticeTag>(f_arr, rho_arr(i, j, k), vel_arr, i, j, k, F);
    });
}

// ── computeMacroscopic (MultiFab) ─────────────────────────────────────────
template <typename LatticeTag>
void computeMacroscopic(const amrex::MultiFab& f_mf,
                        amrex::MultiFab&       rho_mf,
                        amrex::MultiFab&       vel_mf)
{
    BL_PROFILE("computeMacroscopic()");

    #ifdef AMREX_USE_OMP
    #pragma omp parallel
    #endif
    for (amrex::MFIter mfi(f_mf, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const auto tileBox = mfi.tilebox();

        amrex::Array4<amrex::Real const> const& f_arr = f_mf[mfi].const_array();
        amrex::Array4<amrex::Real> const& rho = rho_mf[mfi].array();
        amrex::Array4<amrex::Real> const& vel = vel_mf[mfi].array();
        computeDensity<LatticeTag>(tileBox, f_arr, rho);
        computeVelocity<LatticeTag>(tileBox, f_arr, rho, vel);
    }

    amrex::Gpu::streamSynchronize();
}

template <typename LatticeTag>
void computeMacroscopic(const amrex::MultiFab& f_mf,
                        amrex::MultiFab&       rho_mf,
                        amrex::MultiFab&       vel_mf,
                        amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& F)
{
    BL_PROFILE("computeMacroscopic(forced)");

    #ifdef AMREX_USE_OMP
    #pragma omp parallel
    #endif
    for (amrex::MFIter mfi(f_mf, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const auto tileBox = mfi.tilebox();

        amrex::Array4<amrex::Real const> const& f_arr = f_mf[mfi].const_array();
        amrex::Array4<amrex::Real> const& rho = rho_mf[mfi].array();
        amrex::Array4<amrex::Real> const& vel = vel_mf[mfi].array();
        computeDensity<LatticeTag>(tileBox, f_arr, rho);
        computeVelocity<LatticeTag>(tileBox, f_arr, rho, vel, F);
    }

    amrex::Gpu::streamSynchronize();
}

void initVelCorrection(const amrex::MultiFab& rho_mf, amrex::MultiFab& vel_mf, 
                       amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& F) {

    BL_PROFILE("initVelCorrection");

    for (amrex::MFIter mfi(vel_mf, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box& bx = mfi.tilebox();
        auto const& rho_arr = rho_mf.const_array(mfi);
        auto const& vel_arr = vel_mf.array(mfi);
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
            for (int d = 0; d < AMREX_SPACEDIM; ++d) {
                vel_arr(i, j, k, d) -= amrex::Real(0.5) * F[d] / rho_arr(i, j, k);
            }
        });
    }
    amrex::Gpu::streamSynchronize();
}

// ── Explicit instantiations ───────────────────────────────────────────────
#if (AMREX_SPACEDIM == 2)
template void computeVelocityCell<D2Q5>(amrex::Array4<const amrex::Real> const&, const amrex::Real, amrex::Array4<amrex::Real> const&, int, int, int);
template void computeVelocityCell<D2Q9>(amrex::Array4<const amrex::Real> const&, const amrex::Real, amrex::Array4<amrex::Real> const&, int, int, int);
template void computeVelocityCell<D2Q5>(amrex::Array4<const amrex::Real> const&, const amrex::Real, amrex::Array4<amrex::Real> const&, int, int, int, amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const&);
template void computeVelocityCell<D2Q9>(amrex::Array4<const amrex::Real> const&, const amrex::Real, amrex::Array4<amrex::Real> const&, int, int, int, amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const&);
template void computeVelocityCell<D2Q5>(amrex::GpuArray<amrex::Real, D2Q5::Q> const&, const amrex::Real, amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>&);
template void computeVelocityCell<D2Q9>(amrex::GpuArray<amrex::Real, D2Q9::Q> const&, const amrex::Real, amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>&);
#else
template void computeVelocityCell<D3Q7>(amrex::Array4<const amrex::Real> const&, const amrex::Real, amrex::Array4<amrex::Real> const&, int, int, int);
template void computeVelocityCell<D3Q15>(amrex::Array4<const amrex::Real> const&, const amrex::Real, amrex::Array4<amrex::Real> const&, int, int, int);
template void computeVelocityCell<D3Q19>(amrex::Array4<const amrex::Real> const&, const amrex::Real, amrex::Array4<amrex::Real> const&, int, int, int);
template void computeVelocityCell<D3Q27>(amrex::Array4<const amrex::Real> const&, const amrex::Real, amrex::Array4<amrex::Real> const&, int, int, int);
template void computeVelocityCell<D3Q7>(amrex::Array4<const amrex::Real> const&, const amrex::Real, amrex::Array4<amrex::Real> const&, int, int, int, amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const&);
template void computeVelocityCell<D3Q15>(amrex::Array4<const amrex::Real> const&, const amrex::Real, amrex::Array4<amrex::Real> const&, int, int, int, amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const&);
template void computeVelocityCell<D3Q19>(amrex::Array4<const amrex::Real> const&, const amrex::Real, amrex::Array4<amrex::Real> const&, int, int, int, amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const&);
template void computeVelocityCell<D3Q27>(amrex::Array4<const amrex::Real> const&, const amrex::Real, amrex::Array4<amrex::Real> const&, int, int, int, amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const&);
template void computeVelocityCell<D3Q7>(amrex::GpuArray<amrex::Real, D3Q7::Q> const&, const amrex::Real, amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>&);
template void computeVelocityCell<D3Q15>(amrex::GpuArray<amrex::Real, D3Q15::Q> const&, const amrex::Real, amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>&);
template void computeVelocityCell<D3Q19>(amrex::GpuArray<amrex::Real, D3Q19::Q> const&, const amrex::Real, amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>&);
template void computeVelocityCell<D3Q27>(amrex::GpuArray<amrex::Real, D3Q27::Q> const&, const amrex::Real, amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>&);
#endif

#if (AMREX_SPACEDIM == 2)
template void computeDensity<D2Q5>(const amrex::Box&, amrex::Array4<const amrex::Real> const&, amrex::Array4<amrex::Real> const&);
template void computeDensity<D2Q9>(const amrex::Box&, amrex::Array4<const amrex::Real> const&, amrex::Array4<amrex::Real> const&);
#else
template void computeDensity<D3Q7>(const amrex::Box&, amrex::Array4<const amrex::Real> const&, amrex::Array4<amrex::Real> const&);
template void computeDensity<D3Q15>(const amrex::Box&, amrex::Array4<const amrex::Real> const&, amrex::Array4<amrex::Real> const&);
template void computeDensity<D3Q19>(const amrex::Box&, amrex::Array4<const amrex::Real> const&, amrex::Array4<amrex::Real> const&);
template void computeDensity<D3Q27>(const amrex::Box&, amrex::Array4<const amrex::Real> const&, amrex::Array4<amrex::Real> const&);
#endif

#if (AMREX_SPACEDIM == 2)
template void computeVelocity<D2Q5>(const amrex::Box&, amrex::Array4<const amrex::Real> const&, amrex::Array4<const amrex::Real> const&, amrex::Array4<amrex::Real> const&);
template void computeVelocity<D2Q9>(const amrex::Box&, amrex::Array4<const amrex::Real> const&, amrex::Array4<const amrex::Real> const&, amrex::Array4<amrex::Real> const&);
template void computeVelocity<D2Q5>(const amrex::Box&, amrex::Array4<const amrex::Real> const&, amrex::Array4<const amrex::Real> const&, amrex::Array4<amrex::Real> const&, amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const&);
template void computeVelocity<D2Q9>(const amrex::Box&, amrex::Array4<const amrex::Real> const&, amrex::Array4<const amrex::Real> const&, amrex::Array4<amrex::Real> const&, amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const&);
#else
template void computeVelocity<D3Q7>(const amrex::Box&, amrex::Array4<const amrex::Real> const&, amrex::Array4<const amrex::Real> const&, amrex::Array4<amrex::Real> const&);
template void computeVelocity<D3Q15>(const amrex::Box&, amrex::Array4<const amrex::Real> const&, amrex::Array4<const amrex::Real> const&, amrex::Array4<amrex::Real> const&);
template void computeVelocity<D3Q19>(const amrex::Box&, amrex::Array4<const amrex::Real> const&, amrex::Array4<const amrex::Real> const&, amrex::Array4<amrex::Real> const&);
template void computeVelocity<D3Q27>(const amrex::Box&, amrex::Array4<const amrex::Real> const&, amrex::Array4<const amrex::Real> const&, amrex::Array4<amrex::Real> const&);
template void computeVelocity<D3Q7>(const amrex::Box&, amrex::Array4<const amrex::Real> const&, amrex::Array4<const amrex::Real> const&, amrex::Array4<amrex::Real> const&, amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const&);
template void computeVelocity<D3Q15>(const amrex::Box&, amrex::Array4<const amrex::Real> const&, amrex::Array4<const amrex::Real> const&, amrex::Array4<amrex::Real> const&, amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const&);
template void computeVelocity<D3Q19>(const amrex::Box&, amrex::Array4<const amrex::Real> const&, amrex::Array4<const amrex::Real> const&, amrex::Array4<amrex::Real> const&, amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const&);
template void computeVelocity<D3Q27>(const amrex::Box&, amrex::Array4<const amrex::Real> const&, amrex::Array4<const amrex::Real> const&, amrex::Array4<amrex::Real> const&, amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const&);
#endif

#if (AMREX_SPACEDIM == 2)
template void computeMacroscopic<D2Q5>(const amrex::MultiFab&, amrex::MultiFab&, amrex::MultiFab&);
template void computeMacroscopic<D2Q9>(const amrex::MultiFab&, amrex::MultiFab&, amrex::MultiFab&);
template void computeMacroscopic<D2Q5>(const amrex::MultiFab&, amrex::MultiFab&, amrex::MultiFab&, amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const&);
template void computeMacroscopic<D2Q9>(const amrex::MultiFab&, amrex::MultiFab&, amrex::MultiFab&, amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const&);
#else
template void computeMacroscopic<D3Q7>(const amrex::MultiFab&, amrex::MultiFab&, amrex::MultiFab&);
template void computeMacroscopic<D3Q15>(const amrex::MultiFab&, amrex::MultiFab&, amrex::MultiFab&);
template void computeMacroscopic<D3Q19>(const amrex::MultiFab&, amrex::MultiFab&, amrex::MultiFab&);
template void computeMacroscopic<D3Q27>(const amrex::MultiFab&, amrex::MultiFab&, amrex::MultiFab&);
template void computeMacroscopic<D3Q7>(const amrex::MultiFab&, amrex::MultiFab&, amrex::MultiFab&, amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const&);
template void computeMacroscopic<D3Q15>(const amrex::MultiFab&, amrex::MultiFab&, amrex::MultiFab&, amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const&);
template void computeMacroscopic<D3Q19>(const amrex::MultiFab&, amrex::MultiFab&, amrex::MultiFab&, amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const&);
template void computeMacroscopic<D3Q27>(const amrex::MultiFab&, amrex::MultiFab&, amrex::MultiFab&, amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const&);
#endif

} // namespace muphfasa
