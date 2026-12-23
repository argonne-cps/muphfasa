// Collision.cpp — Definitions of the fused stream/collide kernels declared in
// Collision.H (plain and EB variants), and their explicit instantiations for
// every (lattice, collision model) pair. The per-cell relaxation
// (CollideCell<CM>, collideCell) stays inline in Collision.H, since it is also
// used by Initialization.cpp and the unit tests.
//
// The templates are defined only in this translation unit, so every
// instantiation must live here too.

#include "Collision.H"
#include "Equilibrium.H"
#include "LatticeDescriptor.H"
#include "Macroscopic.H"
#include "Streaming.H"

#ifdef AMREX_USE_EB
#include "Geometry/EBClassify.H"
#include "Geometry/GeometryHandler.H"
#endif

#include <AMReX_BLProfiler.H>
#include <AMReX_GpuLaunch.H>

namespace muphfasa {

// ── pullCollideFused cell kernel ──────────────────────────────────────────
// Pull (stream) one cell then fuse rho/u/feq into per-cell scratch (no
// intermediate MultiFabs). Shared by the plain and the EB array kernels.
// `Force` (NoForce / GuoForce, Collision.H) supplies the velocity used for feq
// and, when Force::kHasTerm, the force term; for NoForce the term is not even
// compiled.
template <typename LatticeTag, typename CollisionModel, typename Force>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void pullCollideFusedCell(int i, int j, int k,
                          amrex::Array4<const amrex::Real> const& fstar_in_arr,
                          amrex::Array4<amrex::Real> const& fstar_out_arr,
                          CollisionParams<LatticeTag, CollisionModel> const& p,
                          Force const& force) noexcept
{
    // stream f*_in --> f (scratch)
    const auto f = pullCell<LatticeTag>(fstar_in_arr, i, j, k);

    // calc rho
    const amrex::Real rho = computeDensityCell<LatticeTag>(f);

    // calc u (half-force corrected for GuoForce)
    const auto u = force.template velocity<LatticeTag>(f, rho);

    // calc fstar for each comp (feq, collision, force term; Collision.H)
    collideCell<LatticeTag, CollisionModel>(i, j, k, f, rho, u, p, force, fstar_out_arr);
}

// ── pullCollideFusedArr (per-tile kernel) ──────────────────────────────────────
template <typename LatticeTag, typename CollisionModel, typename Force>
void pullCollideFusedArr(const amrex::Box& box,
                    amrex::Array4<const amrex::Real> const& fstar_in_arr,
                    amrex::Array4<amrex::Real> const& fstar_out_arr,
                    CollisionParams<LatticeTag, CollisionModel> const& p,
                    Force const& force)
{
    amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
        pullCollideFusedCell<LatticeTag, CollisionModel>(i, j, k, fstar_in_arr, fstar_out_arr, p, force);
    });
}

#ifdef AMREX_USE_EB
// EB variant: solid (covered, or cut with vfrac <= 1/2) cells are skipped.
template <typename LatticeTag, typename CollisionModel, typename Force>
void pullCollideFusedArr(const amrex::Box& box,
                    amrex::Array4<const amrex::Real> const& fstar_in_arr,
                    amrex::Array4<amrex::Real> const& fstar_out_arr,
                    amrex::Array4<amrex::EBCellFlag const> const& type,
                    amrex::Array4<amrex::Real const> const& vfrac,
                    CollisionParams<LatticeTag, CollisionModel> const& p,
                    Force const& force)
{
    amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
        if (ebIsSolidNode(type(i, j, k), vfrac(i, j, k))) { return; }
        pullCollideFusedCell<LatticeTag, CollisionModel>(i, j, k, fstar_in_arr, fstar_out_arr, p, force);
    });
}
#endif // AMREX_USE_EB

// ── MultiFab-level Pull - Full Collide dispatch ──────────────────────────────────
template <typename LatticeTag, typename CollisionModel, typename Force>
void pullCollideFusedMF(const amrex::MultiFab&       fin_mf,
                       amrex::MultiFab& fout_mf,
                       CollisionParams<LatticeTag, CollisionModel> const& p,
                       Force const& force)
{

    BL_PROFILE(Force::kHasTerm ? "pullCollideFusedMF(forced)" : "pullCollideFusedMF()");

    #ifdef AMREX_USE_OMP
    #pragma omp parallel
    #endif
    for (amrex::MFIter mfi(fin_mf, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box tileBox = mfi.tilebox();

        amrex::Array4<amrex::Real const> const& fstar_in_arr = fin_mf[mfi].const_array();
        amrex::Array4<amrex::Real> const& fstar_out_arr = fout_mf[mfi].array();

        pullCollideFusedArr<LatticeTag, CollisionModel>(tileBox, fstar_in_arr, fstar_out_arr, p, force);
    }

    // sync for profiling and safety
    amrex::Gpu::streamSynchronize();
}

#ifdef AMREX_USE_EB
// ── MultiFab-level Pull - Full Collide dispatch, EB (skips solid cells) ────────
template <typename LatticeTag, typename CollisionModel, typename Force>
void pullCollideFusedMF(const amrex::MultiFab&       fin_mf,
                       amrex::MultiFab& fout_mf,
                       const amrex::EBFArrayBoxFactory& factory,
                       CollisionParams<LatticeTag, CollisionModel> const& p,
                       Force const& force)
{
    BL_PROFILE(Force::kHasTerm ? "pullCollideFusedMF(EB, forced)" : "pullCollideFusedMF(EB)");

    auto const& type = factory.getMultiEBCellFlagFab();
    auto const& volfrac = factory.getVolFrac();

    #ifdef AMREX_USE_OMP
    #pragma omp parallel
    #endif
    for (amrex::MFIter mfi(fin_mf, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box tileBox = mfi.tilebox();

        amrex::Array4<amrex::Real const> const& fstar_in_arr = fin_mf[mfi].const_array();
        amrex::Array4<amrex::Real> const& fstar_out_arr = fout_mf[mfi].array();

        amrex::FabType fabtype = type[mfi].getType(tileBox);

        if (fabtype == amrex::FabType::regular){
            pullCollideFusedArr<LatticeTag, CollisionModel>(tileBox, fstar_in_arr, fstar_out_arr, p, force);
        }
        else if (fabtype == amrex::FabType::singlevalued){
            amrex::Array4<amrex::EBCellFlag const> const& tp = type.const_array(mfi);
            amrex::Array4<amrex::Real const> const& vfrac = volfrac.const_array(mfi);
            pullCollideFusedArr<LatticeTag, CollisionModel>(tileBox, fstar_in_arr, fstar_out_arr, tp, vfrac, p, force);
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
#endif // AMREX_USE_EB

// ── Explicit instantiations ──────────────────────────────────────────────
// MUPHFASA_INST_COLLIDE(LAT, CM) instantiates every fused kernel for one
// (lattice, collision model): both force policies, plain and (if built) EB.
// The EB versions are separate macros because an #ifdef cannot appear inside a
// macro body.
#define MUPHFASA_INST_COLLIDE_FORCE(LAT, CM, FORCE) \
template void pullCollideFusedArr<LAT,CM,FORCE>(const amrex::Box&, amrex::Array4<const amrex::Real> const&, amrex::Array4<amrex::Real> const&, CollisionParams<LAT,CM> const&, FORCE const&); \
template void pullCollideFusedMF<LAT,CM,FORCE>(const amrex::MultiFab&, amrex::MultiFab&, CollisionParams<LAT,CM> const&, FORCE const&);

#ifdef AMREX_USE_EB
#define MUPHFASA_INST_COLLIDE_FORCE_EB(LAT, CM, FORCE) \
template void pullCollideFusedArr<LAT,CM,FORCE>(const amrex::Box&, amrex::Array4<const amrex::Real> const&, amrex::Array4<amrex::Real> const&, amrex::Array4<amrex::EBCellFlag const> const&, amrex::Array4<const amrex::Real> const&, CollisionParams<LAT,CM> const&, FORCE const&); \
template void pullCollideFusedMF<LAT,CM,FORCE>(const amrex::MultiFab&, amrex::MultiFab&, const amrex::EBFArrayBoxFactory&, CollisionParams<LAT,CM> const&, FORCE const&);

#define MUPHFASA_INST_COLLIDE(LAT, CM) \
MUPHFASA_INST_COLLIDE_FORCE(LAT, CM, NoForce) \
MUPHFASA_INST_COLLIDE_FORCE(LAT, CM, GuoForce) \
MUPHFASA_INST_COLLIDE_FORCE_EB(LAT, CM, NoForce) \
MUPHFASA_INST_COLLIDE_FORCE_EB(LAT, CM, GuoForce)
#else
#define MUPHFASA_INST_COLLIDE(LAT, CM) \
MUPHFASA_INST_COLLIDE_FORCE(LAT, CM, NoForce) \
MUPHFASA_INST_COLLIDE_FORCE(LAT, CM, GuoForce)
#endif

// Dimension-matched only: a 2D build only has D2Q5/D2Q9, a 3D build the D3Q lattices.
#if (AMREX_SPACEDIM == 2)
MUPHFASA_INST_COLLIDE(D2Q5, BGK)
MUPHFASA_INST_COLLIDE(D2Q9, BGK)
MUPHFASA_INST_COLLIDE(D2Q5, TRT)
MUPHFASA_INST_COLLIDE(D2Q9, TRT)
MUPHFASA_INST_COLLIDE(D2Q5, MRT)
MUPHFASA_INST_COLLIDE(D2Q9, MRT)
#else
MUPHFASA_INST_COLLIDE(D3Q7, BGK)
MUPHFASA_INST_COLLIDE(D3Q15, BGK)
MUPHFASA_INST_COLLIDE(D3Q19, BGK)
MUPHFASA_INST_COLLIDE(D3Q27, BGK)
MUPHFASA_INST_COLLIDE(D3Q7, TRT)
MUPHFASA_INST_COLLIDE(D3Q15, TRT)
MUPHFASA_INST_COLLIDE(D3Q19, TRT)
MUPHFASA_INST_COLLIDE(D3Q27, TRT)
MUPHFASA_INST_COLLIDE(D3Q7, MRT)
MUPHFASA_INST_COLLIDE(D3Q15, MRT)
MUPHFASA_INST_COLLIDE(D3Q19, MRT)
MUPHFASA_INST_COLLIDE(D3Q27, MRT)
#endif

} // namespace muphfasa
