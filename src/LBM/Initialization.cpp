// Initialization.cpp — Kernels and helpers of the iterative (fixed-velocity)
// initialization; see Initialization.H for the algorithm and the strategy enum.

#include "Initialization.H"
#include "Collision.H"
#include "Equilibrium.H"
#include "LatticeDescriptor.H"
#include "Macroscopic.H"
#include "Streaming.H"

#include "Geometry/GeometryHandler.H"

#ifdef AMREX_USE_EB
#include "Geometry/EBClassify.H"
#endif

#include <AMReX_BLProfiler.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_Math.H>
#include <AMReX_ParallelContext.H>
#include <AMReX_ParallelReduce.H>
#include <AMReX_Print.H>
#include <AMReX_Reduce.H>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <sstream>
#include <utility>

namespace muphfasa {

// ── Strategy parsing and loop decision ────────────────────────────────────
InitStrategy parseInitStrategy(const std::string& name)
{
    if (name == "equilibrium") { return InitStrategy::Equilibrium; }
    if (name == "relax")       { return InitStrategy::FixedVelocityRelax; }
    amrex::Abort("init.strategy: unknown value \"" + name +
                 "\" (expected \"equilibrium\" or \"relax\")");
    return InitStrategy::Equilibrium; // unreachable
}

MeanDensityMode meanDensityMode(const std::vector<std::string>& bc_names) noexcept
{
    bool outflow = false;
    for (const auto& n : bc_names) {
        if (n == "PressureOutlet" || n == "Inflow" || n == "InflowParabolic") { return MeanDensityMode::Anchored; }
        outflow = outflow || (n == "Outflow");
    }
    return outflow ? MeanDensityMode::OpenUnanchored : MeanDensityMode::Conserved;
}

std::string relaxMeanDriftWarning(MeanDensityMode mode, bool has_eb,
                                  amrex::Real window_change, int window, amrex::Real tol)
{
    // round-off floor (lattice densities are O(1)), so a tiny init.tol does not flag noise
    const amrex::Real floor = amrex::Real(1000.0) * std::numeric_limits<amrex::Real>::epsilon();
    if (!(std::abs(window_change) >= std::max(tol, floor))) { return ""; }
    std::ostringstream msg;
    msg << "init relax WARNING: the mean density is still changing (" << window_change << " over the last "
        << window << " pseudo-steps, " << window_change / std::max(window, 1)
        << " per step, >= init.tol = " << tol << "), so the relaxed state is not an exact fixed point. ";
    switch (mode) {
        case MeanDensityMode::Anchored:
            msg << "A PressureOutlet / Inflow face should make it settle: the target velocity is probably not "
                   "flux-compatible with the open faces (its net mass flux through them is not zero).";
            break;
        case MeanDensityMode::Conserved:
            msg << (has_eb ? "No face exchanges mass, so this is likely the embedded-boundary (Bouzidi) wall treatment, "
                             "which is not mass-conservative; the drift is not counted towards convergence."
                           : "No face exchanges mass and there is no embedded boundary, so this is unexpected.");
            break;
        case MeanDensityMode::OpenUnanchored:
            msg << "Mass is leaving or entering through the zero-gradient Outflow, which fixes neither the density "
                   "level nor the flux: check the target's net flux through the open faces (the drift is not "
                   "counted towards convergence), or use a PressureOutlet.";
            break;
    }
    return msg.str();
}

RelaxOutcome relaxOutcome(amrex::Real residual, amrex::Real tol,
                          int iter, int max_iter, bool run_on_max) noexcept
{
    if (residual < tol)    { return RelaxOutcome::Converged; }
    if (iter >= max_iter)  { return run_on_max ? RelaxOutcome::MaxIterPass
                                               : RelaxOutcome::MaxIterAbort; }
    return RelaxOutcome::Continue;
}

namespace {

// ── Fixed-velocity pull/collide, one cell ─────────────────────────────────
// Same as pullCollideFusedCell (Collision.cpp), sharing its pull (pullCell) and
// collide (collideCell) steps, except that u_t, not the moment of the streamed
// populations, is the velocity of feq and of the Guo term. (The Guo scheme builds
// both from the hydrodynamic velocity, so no F/(2 rho) shift is needed here; that
// shift belongs only in seeding f.) The moments of the streamed populations are
// written to rho_out / u_out as diagnostics.
template <typename LatticeTag, typename CollisionModel, typename Force>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void pullCollideFixedVelocityCell(int i, int j, int k,
                                  amrex::Array4<const amrex::Real> const& fin,
                                  amrex::Array4<amrex::Real> const& fout,
                                  amrex::Array4<const amrex::Real> const& u_target,
                                  amrex::Array4<amrex::Real> const& rho_out,
                                  amrex::Array4<amrex::Real> const& u_out,
                                  CollisionParams<LatticeTag, CollisionModel> const& p,
                                  Force const& force) noexcept
{
    const auto f = pullCell<LatticeTag>(fin, i, j, k);
    const amrex::Real rho = computeDensityCell<LatticeTag>(f);

    // diagnostics: what the streamed populations actually carry
    const auto u_act = force.template velocity<LatticeTag>(f, rho);
    rho_out(i, j, k, 0) = rho;
    for (int d = 0; d < AMREX_SPACEDIM; ++d) { u_out(i, j, k, d) = u_act[d]; }

    collideCell<LatticeTag, CollisionModel>(i, j, k, f, rho, loadVelocityCell(u_target, i, j, k),
                                            p, force, fout);
}

// ── Velocity-reset correction, one cell ───────────────────────────────────
// Which cells get a correction: those whose streamed populations all come from fluid
// cells, i.e. every source x - c_n (the rest direction gives x itself) is
//   - inside the domain, or across a periodic face (sourcesInDomain), and
//   - with EB, a fluid node (sourcesFluid, ebIsSolidNode of EBClassify.H).
// Then every delta_n lands on a population that is corrected too and sum_n delta_n = 0
// keeps the mass exact. Cells at a wall, an embedded boundary or the domain edge get
// delta = 0.
template <typename LatticeTag>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::IntVect sourceCell(const amrex::IntVect& iv, int n) noexcept
{
    return iv - LatticeTag::c(n);
}

template <typename LatticeTag>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool sourcesInDomain(const amrex::IntVect& iv, const amrex::Box& domain,
                     amrex::GpuArray<int, AMREX_SPACEDIM> const& is_periodic) noexcept
{
    for (int n = 0; n < LatticeTag::Q; ++n) {
        const amrex::IntVect src = sourceCell<LatticeTag>(iv, n);
        for (int d = 0; d < AMREX_SPACEDIM; ++d) {
            if (!is_periodic[d] && (src[d] < domain.smallEnd(d) || src[d] > domain.bigEnd(d))) { return false; }
        }
    }
    return true;
}

#ifdef AMREX_USE_EB
// flag / vfrac must cover the sources (the factory has LatticeTag::nGhost >= 1 ghost cells)
template <typename LatticeTag>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool sourcesFluid(const amrex::IntVect& iv,
                  amrex::Array4<amrex::EBCellFlag const> const& flag,
                  amrex::Array4<amrex::Real const> const& vfrac) noexcept
{
    for (int n = 0; n < LatticeTag::Q; ++n) {
        const amrex::IntVect src = sourceCell<LatticeTag>(iv, n);
        if (ebIsSolidNode(flag(src), vfrac(src))) { return false; }
    }
    return true;
}
#endif

// delta_n = feq_n(rho, u_target) - feq_n(rho, u_curr) for the streamed populations
// of the cell, where u_curr is their hydrodynamic velocity (force-aware).
template <typename LatticeTag, typename Force>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void resetDeltaCell(int i, int j, int k,
                    amrex::Array4<const amrex::Real> const& f_pulled,
                    amrex::Array4<const amrex::Real> const& u_target,
                    amrex::Array4<amrex::Real> const& delta,
                    Force const& force) noexcept
{
    amrex::GpuArray<amrex::Real, LatticeTag::Q> f;
    for (int n = 0; n < LatticeTag::Q; ++n) { f[n] = f_pulled(i, j, k, n); }

    const amrex::Real rho = computeDensityCell<LatticeTag>(f);
    const auto u_curr = force.template velocity<LatticeTag>(f, rho);
    const auto u_t = loadVelocityCell(u_target, i, j, k);
    for (int n = 0; n < LatticeTag::Q; ++n) {
        delta(i, j, k, n) = computeEquilibriumCell<LatticeTag>(rho, u_t, n)
                          - computeEquilibriumCell<LatticeTag>(rho, u_curr, n);
    }
}

// f_post(y, n) += delta(y + c_n, n): the correction goes back to the cell the
// population will be streamed from.
template <typename LatticeTag>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void applyDeltaCell(int i, int j, int k, int n,
                    amrex::Array4<amrex::Real> const& f_post,
                    amrex::Array4<const amrex::Real> const& delta) noexcept
{
    f_post(i, j, k, n) += delta(amrex::IntVect{AMREX_D_DECL(i, j, k)} + LatticeTag::c(n), n);
}

// ── Per-tile drivers ──────────────────────────────────────────────────────
template <typename LatticeTag, typename CollisionModel, typename Force>
void relaxArr(const amrex::Box& box,
              amrex::Array4<const amrex::Real> const& fin,
              amrex::Array4<amrex::Real> const& fout,
              amrex::Array4<const amrex::Real> const& u_target,
              amrex::Array4<amrex::Real> const& rho_out,
              amrex::Array4<amrex::Real> const& u_out,
              CollisionParams<LatticeTag, CollisionModel> const& p, Force const& force)
{
    amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
        pullCollideFixedVelocityCell<LatticeTag, CollisionModel>(
            i, j, k, fin, fout, u_target, rho_out, u_out, p, force);
    });
}

template <typename LatticeTag, typename Force>
void resetDeltaArr(const amrex::Box& box,
                   amrex::Array4<const amrex::Real> const& f_pulled,
                   amrex::Array4<const amrex::Real> const& u_target,
                   amrex::Array4<amrex::Real> const& delta,
                   const amrex::Box& domain,
                   amrex::GpuArray<int, AMREX_SPACEDIM> const& is_periodic,
                   Force const& force)
{
    amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
        if (!sourcesInDomain<LatticeTag>(amrex::IntVect(AMREX_D_DECL(i, j, k)), domain, is_periodic)) { return; }
        resetDeltaCell<LatticeTag>(i, j, k, f_pulled, u_target, delta, force);
    });
}

#ifdef AMREX_USE_EB
// EB variant: also skips cells with a solid source (or that are solid themselves)
template <typename LatticeTag, typename Force>
void resetDeltaArr(const amrex::Box& box,
                   amrex::Array4<const amrex::Real> const& f_pulled,
                   amrex::Array4<const amrex::Real> const& u_target,
                   amrex::Array4<amrex::Real> const& delta,
                   const amrex::Box& domain,
                   amrex::GpuArray<int, AMREX_SPACEDIM> const& is_periodic,
                   amrex::Array4<amrex::EBCellFlag const> const& flag,
                   amrex::Array4<amrex::Real const> const& vfrac,
                   Force const& force)
{
    amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
        const amrex::IntVect iv(AMREX_D_DECL(i, j, k));
        if (!sourcesInDomain<LatticeTag>(iv, domain, is_periodic)) { return; }
        if (!sourcesFluid<LatticeTag>(iv, flag, vfrac)) { return; }
        resetDeltaCell<LatticeTag>(i, j, k, f_pulled, u_target, delta, force);
    });
}
#endif

template <typename LatticeTag>
void applyDeltaArr(const amrex::Box& box,
                   amrex::Array4<amrex::Real> const& f_post,
                   amrex::Array4<const amrex::Real> const& delta)
{
    amrex::ParallelFor(box, LatticeTag::Q, [=] AMREX_GPU_DEVICE(int i, int j, int k, int n) {
        applyDeltaCell<LatticeTag>(i, j, k, n, f_post, delta);
    });
}

#ifdef AMREX_USE_EB
template <typename LatticeTag, typename CollisionModel, typename Force>
void relaxArr(const amrex::Box& box,
              amrex::Array4<const amrex::Real> const& fin,
              amrex::Array4<amrex::Real> const& fout,
              amrex::Array4<amrex::EBCellFlag const> const& type,
              amrex::Array4<amrex::Real const> const& vfrac,
              amrex::Array4<const amrex::Real> const& u_target,
              amrex::Array4<amrex::Real> const& rho_out,
              amrex::Array4<amrex::Real> const& u_out,
              CollisionParams<LatticeTag, CollisionModel> const& p, Force const& force)
{
    amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
        if (ebIsSolidNode(type(i, j, k), vfrac(i, j, k))) { return; }
        pullCollideFixedVelocityCell<LatticeTag, CollisionModel>(
            i, j, k, fin, fout, u_target, rho_out, u_out, p, force);
    });
}

#endif // AMREX_USE_EB

} // namespace

// ── MultiFab-level drivers ────────────────────────────────────────────────
template <typename LatticeTag, typename CollisionModel, typename Force>
void pullCollideFixedVelocityMF(const amrex::MultiFab& fin_mf,
                                amrex::MultiFab&       fout_mf,
                                const amrex::MultiFab& u_target_mf,
                                amrex::MultiFab&       rho_out_mf,
                                amrex::MultiFab&       u_out_mf,
                                CollisionParams<LatticeTag, CollisionModel> const&            p,
                                Force const&           force)
{
    BL_PROFILE(Force::kHasTerm ? "pullCollideFixedVelocityMF(forced)" : "pullCollideFixedVelocityMF()");

    #ifdef AMREX_USE_OMP
    #pragma omp parallel
    #endif
    for (amrex::MFIter mfi(fin_mf, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        relaxArr<LatticeTag, CollisionModel>(mfi.tilebox(),
                                             fin_mf[mfi].const_array(),
                                             fout_mf[mfi].array(),
                                             u_target_mf[mfi].const_array(),
                                             rho_out_mf[mfi].array(),
                                             u_out_mf[mfi].array(),
                                             p, force);
    }
    amrex::Gpu::streamSynchronize();
}

template <typename LatticeTag, typename Force>
void computeVelocityResetDelta(const amrex::MultiFab& f_pulled_mf,
                               const amrex::MultiFab& u_target_mf,
                               const amrex::Geometry& geom,
                               amrex::MultiFab&       delta_mf,
                               Force const&           force)
{
    BL_PROFILE(Force::kHasTerm ? "computeVelocityResetDelta(forced)" : "computeVelocityResetDelta()");

    const amrex::Box domain = geom.Domain();
    const auto is_periodic  = geom.isPeriodicArray();

    #ifdef AMREX_USE_OMP
    #pragma omp parallel
    #endif
    for (amrex::MFIter mfi(f_pulled_mf, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        resetDeltaArr<LatticeTag>(mfi.tilebox(), f_pulled_mf[mfi].const_array(),
                                  u_target_mf[mfi].const_array(), delta_mf[mfi].array(),
                                  domain, is_periodic, force);
    }
    amrex::Gpu::streamSynchronize();
}

#ifdef AMREX_USE_EB
template <typename LatticeTag, typename Force>
void computeVelocityResetDelta(const amrex::MultiFab&           f_pulled_mf,
                               const amrex::MultiFab&           u_target_mf,
                               const amrex::Geometry&           geom,
                               const amrex::EBFArrayBoxFactory& factory,
                               amrex::MultiFab&                 delta_mf,
                               Force const&                     force)
{
    BL_PROFILE(Force::kHasTerm ? "computeVelocityResetDelta(EB, forced)" : "computeVelocityResetDelta(EB)");

    const amrex::Box domain = geom.Domain();
    const auto is_periodic  = geom.isPeriodicArray();
    auto const& flag    = factory.getMultiEBCellFlagFab();
    auto const& volfrac = factory.getVolFrac();

    #ifdef AMREX_USE_OMP
    #pragma omp parallel
    #endif
    for (amrex::MFIter mfi(f_pulled_mf, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box tileBox = mfi.tilebox();
        // the sources reach one cell beyond the tile: classify the grown box
        const amrex::FabType fabtype = flag[mfi].getType(amrex::grow(tileBox, 1));
        if (fabtype == amrex::FabType::regular) {
            resetDeltaArr<LatticeTag>(tileBox, f_pulled_mf[mfi].const_array(),
                                      u_target_mf[mfi].const_array(), delta_mf[mfi].array(),
                                      domain, is_periodic, force);
        } else if (fabtype == amrex::FabType::singlevalued) {
            resetDeltaArr<LatticeTag>(tileBox, f_pulled_mf[mfi].const_array(),
                                      u_target_mf[mfi].const_array(), delta_mf[mfi].array(),
                                      domain, is_periodic, flag.const_array(mfi), volfrac.const_array(mfi),
                                      force);
        } else if (fabtype == amrex::FabType::covered) {
            continue;   // all solid: delta stays 0
        } else {
            amrex::Abort("Fabtype is either unknown or multivalued. If multivalued, resolution should be increased.");
        }
    }
    amrex::Gpu::streamSynchronize();
}
#endif // AMREX_USE_EB

template <typename LatticeTag>
void applyVelocityResetDelta(amrex::MultiFab&       f_post_mf,
                             const amrex::MultiFab& delta_mf)
{
    BL_PROFILE("applyVelocityResetDelta()");

    #ifdef AMREX_USE_OMP
    #pragma omp parallel
    #endif
    for (amrex::MFIter mfi(f_post_mf, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        applyDeltaArr<LatticeTag>(mfi.tilebox(), f_post_mf[mfi].array(), delta_mf[mfi].const_array());
    }
    amrex::Gpu::streamSynchronize();
}

#ifdef AMREX_USE_EB
template <typename LatticeTag, typename CollisionModel, typename Force>
void pullCollideFixedVelocityMF(const amrex::MultiFab& fin_mf,
                                amrex::MultiFab&       fout_mf,
                                const amrex::EBFArrayBoxFactory& factory,
                                const amrex::MultiFab& u_target_mf,
                                amrex::MultiFab&       rho_out_mf,
                                amrex::MultiFab&       u_out_mf,
                                CollisionParams<LatticeTag, CollisionModel> const&            p,
                                Force const&           force)
{
    BL_PROFILE(Force::kHasTerm ? "pullCollideFixedVelocityMF(EB, forced)" : "pullCollideFixedVelocityMF(EB)");

    auto const& type    = factory.getMultiEBCellFlagFab();
    auto const& volfrac = factory.getVolFrac();

    #ifdef AMREX_USE_OMP
    #pragma omp parallel
    #endif
    for (amrex::MFIter mfi(fin_mf, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box tileBox = mfi.tilebox();
        const amrex::FabType fabtype = type[mfi].getType(tileBox);
        if (fabtype == amrex::FabType::regular) {
            relaxArr<LatticeTag, CollisionModel>(tileBox, fin_mf[mfi].const_array(), fout_mf[mfi].array(),
                                                 u_target_mf[mfi].const_array(),
                                                 rho_out_mf[mfi].array(), u_out_mf[mfi].array(),
                                                 p, force);
        } else if (fabtype == amrex::FabType::singlevalued) {
            relaxArr<LatticeTag, CollisionModel>(tileBox, fin_mf[mfi].const_array(), fout_mf[mfi].array(),
                                                 type.const_array(mfi), volfrac.const_array(mfi),
                                                 u_target_mf[mfi].const_array(),
                                                 rho_out_mf[mfi].array(), u_out_mf[mfi].array(),
                                                 p, force);
        } else if (fabtype == amrex::FabType::covered) {
            continue;
        } else {
            amrex::Abort("Fabtype is either unknown or multivalued. If multivalued, resolution should be increased.");
        }
    }
    amrex::Gpu::streamSynchronize();
}

#endif // AMREX_USE_EB

// ── Convergence measures ──────────────────────────────────────────────────

amrex::Real relaxMaxChange(const amrex::MultiFab& a_mf, const amrex::MultiFab& b_mf)
{
    const int ncomp = a_mf.nComp();

    // create diff mf to calculate |a_mf - b_mf| and then find max
    amrex::MultiFab diff(a_mf.boxArray(), a_mf.DistributionMap(), ncomp, 0);
    amrex::MultiFab::Copy(diff, a_mf, 0, 0, ncomp, 0);
    amrex::MultiFab::Subtract(diff, b_mf, 0, 0, ncomp, 0);
    diff.abs(0, ncomp, 0);

    amrex:: Real m{-1};
    for (int i=0; i < ncomp; ++i){
        m = std::max(m, diff.max(i));
    }

    return m;
}


RelaxDensityChange relaxDensityChange(const amrex::MultiFab& rho_curr, const amrex::MultiFab& rho_prev)
{
    // pass 1: mean change over the fluid cells
    amrex::ReduceOps<amrex::ReduceOpSum, amrex::ReduceOpSum> ro1;
    amrex::ReduceData<amrex::Real, amrex::Long> rd1(ro1);
    using RT1 = typename decltype(rd1)::Type;

    for (amrex::MFIter mfi(rho_curr); mfi.isValid(); ++mfi) {
        auto const& c_arr = rho_curr.const_array(mfi);
        auto const& p_arr = rho_prev.const_array(mfi);

        ro1.eval(mfi.validbox(), rd1, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> RT1 {
            // check if solid (rho=0)
            if (c_arr(i, j, k) > amrex::Real(0.0)) { return {c_arr(i, j, k) - p_arr(i, j, k), amrex::Long(1)}; }
            return {amrex::Real(0.0), amrex::Long(0)};
        });
    }
    auto const v1 = rd1.value(ro1);
    amrex::Real sum = amrex::get<0>(v1); amrex::Long count = amrex::get<1>(v1);
    amrex::ParallelAllReduce::Sum(sum, amrex::ParallelContext::CommunicatorSub());
    amrex::ParallelAllReduce::Sum(count, amrex::ParallelContext::CommunicatorSub());

    RelaxDensityChange out;
    out.mean = (count > amrex::Long(0)) ? sum / amrex::Real(count) : amrex::Real(0.0);

    // pass 2: largest deviation of the change from its mean
    const amrex::Real mean = out.mean;
    amrex::ReduceOps<amrex::ReduceOpMax> ro2;
    amrex::ReduceData<amrex::Real> rd2(ro2);
    using RT2 = typename decltype(rd2)::Type;

    for (amrex::MFIter mfi(rho_curr); mfi.isValid(); ++mfi) {
        auto const& c_arr = rho_curr.const_array(mfi);
        auto const& p_arr = rho_prev.const_array(mfi);

        ro2.eval(mfi.validbox(), rd2, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> RT2 {
            if (c_arr(i, j, k) > amrex::Real(0.0)) {
                return {std::abs(c_arr(i, j, k) - p_arr(i, j, k, 0) - mean)};
            }
            return {amrex::Real(0.0)};
        });
    }
    amrex::Real m = amrex::get<0>(rd2.value(ro2));
    amrex::ParallelAllReduce::Max(m, amrex::ParallelContext::CommunicatorSub());
    out.fluct = m;
    return out;
}

template <typename LatticeTag>
amrex::Real relaxPopulationChange(const amrex::MultiFab& f_new_mf, const amrex::MultiFab& f_old_mf)
{
    amrex::ReduceOps<amrex::ReduceOpMax> ro;
    amrex::ReduceData<amrex::Real> rd(ro);
    using RT = typename decltype(rd)::Type;

    for (amrex::MFIter mfi(f_new_mf); mfi.isValid(); ++mfi) {
        auto const& fn = f_new_mf.const_array(mfi);
        auto const& fo = f_old_mf.const_array(mfi);

        ro.eval(mfi.validbox(), rd, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> RT {
            // quickly calc density scale difference
            amrex::Real rho_new = computeDensityCell<LatticeTag>(fn, i, j, k);
            amrex::Real rho_old = computeDensityCell<LatticeTag>(fo, i, j, k);
            const amrex::Real scale = rho_old / rho_new;

            amrex::Real m = amrex::Real(0.0);
            for (int n = 0; n < LatticeTag::Q; ++n) {
                m = std::max(m, std::abs(fn(i, j, k, n) * scale - fo(i, j, k, n)));
            }
            return {m};
        });
    }
    amrex::Real m = amrex::get<0>(rd.value(ro));
    amrex::ParallelAllReduce::Max(m, amrex::ParallelContext::CommunicatorSub());
    return m;
}

#ifdef AMREX_USE_EB
template <typename LatticeTag>
amrex::Real relaxPopulationChange(const amrex::MultiFab& f_new_mf, const amrex::MultiFab& f_old_mf,
                                  const amrex::EBFArrayBoxFactory& factory)
{
    auto const& type    = factory.getMultiEBCellFlagFab();
    auto const& volfrac = factory.getVolFrac();

    amrex::ReduceOps<amrex::ReduceOpMax> ro;
    amrex::ReduceData<amrex::Real> rd(ro);
    using RT = typename decltype(rd)::Type;

    for (amrex::MFIter mfi(f_new_mf); mfi.isValid(); ++mfi) {
        auto const& fn = f_new_mf.const_array(mfi);
        auto const& fo = f_old_mf.const_array(mfi);
        auto const& vfrac  = volfrac.const_array(mfi);
        auto const& t = type.const_array(mfi);

        ro.eval(mfi.validbox(), rd, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> RT {
            // check valid cell 
            if (ebIsSolidNode(t(i, j, k), vfrac(i, j, k))) { return {amrex::Real(0.0)}; }

            // quickly calc density scale difference
            amrex::Real rho_new = computeDensityCell<LatticeTag>(fn, i, j, k);
            amrex::Real rho_old = computeDensityCell<LatticeTag>(fo, i, j, k);
            const amrex::Real scale = rho_old / rho_new;

            amrex::Real m = amrex::Real(0.0);
            for (int n = 0; n < LatticeTag::Q; ++n) {
                m = std::max(m, std::abs(fn(i, j, k, n) * scale - fo(i, j, k, n)));
            }
            return {m};
        });
    }
    amrex::Real m = amrex::get<0>(rd.value(ro));
    amrex::ParallelAllReduce::Max(m, amrex::ParallelContext::CommunicatorSub());
    return m;
}
#endif

amrex::Real relaxMeanDensity(const amrex::MultiFab& rho)
{
    amrex::ReduceOps<amrex::ReduceOpSum, amrex::ReduceOpSum> ro;
    amrex::ReduceData<amrex::Real, amrex::Real> rd(ro);
    using RT = typename decltype(rd)::Type;
    for (amrex::MFIter mfi(rho); mfi.isValid(); ++mfi) {
        auto const& a = rho.const_array(mfi);
        ro.eval(mfi.validbox(), rd, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> RT {
            if (a(i, j, k, 0) > amrex::Real(0.0)) { return {a(i, j, k, 0), amrex::Real(1.0)}; }
            return {amrex::Real(0.0), amrex::Real(0.0)};
        });
    }
    auto const v = rd.value(ro);
    amrex::Real sum = amrex::get<0>(v), count = amrex::get<1>(v);
    amrex::ParallelAllReduce::Sum(sum, amrex::ParallelContext::CommunicatorSub());
    amrex::ParallelAllReduce::Sum(count, amrex::ParallelContext::CommunicatorSub());
    return (count > amrex::Real(0.0)) ? sum / count : amrex::Real(0.0);
}

// ── Fixed-velocity relaxation driver ──────────────────────────────────────
namespace {

// Moments of the streamed populations reported by a pseudo-step. Solid nodes (EB) are
// never written and stay zero, which masks them in the convergence measures.
struct pseudoMoments {
    amrex::MultiFab rho;
    amrex::MultiFab u;
    pseudoMoments(const amrex::BoxArray& ba, const amrex::DistributionMapping& dm)
        : rho(ba, dm, 1, 0), u(ba, dm, AMREX_SPACEDIM, 0)
    {
        rho.setVal(amrex::Real(0.0));
        u.setVal(amrex::Real(0.0));
    }
    void copyFrom(const pseudoMoments& o)
    {
        amrex::MultiFab::Copy(rho, o.rho, 0, 0, 1, 0);
        amrex::MultiFab::Copy(u, o.u, 0, 0, AMREX_SPACEDIM, 0);
    }
};

// One pseudo-step fin -> fout (pull + collide with the velocity held at u_target),
// the EB variant when the geometry has an embedded boundary.
template <typename LatticeTag, typename CollisionModel, typename Force>
void fixedVelocityStep(const amrex::MultiFab& fin, amrex::MultiFab& fout, const amrex::MultiFab& u_target,
                       const GeometryHandler<LatticeTag>& geom_handler, CollisionParams<LatticeTag, CollisionModel> const& p,
                       Force const& force, pseudoMoments& out)
{
#ifdef AMREX_USE_EB
    if (geom_handler.hasEB()) {
        pullCollideFixedVelocityMF<LatticeTag, CollisionModel>(fin, fout, geom_handler.EBFactory(), u_target,
                                                               out.rho, out.u, p, force);
        return;
    }
#endif
    amrex::ignore_unused(geom_handler);
    pullCollideFixedVelocityMF<LatticeTag, CollisionModel>(fin, fout, u_target, out.rho, out.u, p, force);
}

// One convergence check: the changes since the previous check (rho, u), over the last
// pseudo-step (populations, d_f), and the residual they make.
struct RelaxCheck {
    RelaxDensityChange d_rho;
    amrex::Real d_u             = 0;
    amrex::Real d_f             = 0;
    amrex::Real velocity_offset = 0;   // max|u_streamed - u_target|
    amrex::Real residual        = 0;
};

RelaxCheck evaluateRelaxCheck(const pseudoMoments& curr, const pseudoMoments& prev,
                              const amrex::MultiFab& u_target, amrex::Real d_f,
                              MeanDensityMode mode, bool first_step)
{
    RelaxCheck c;
    c.d_rho           = relaxDensityChange(curr.rho, prev.rho);
    c.d_u             = relaxMaxChange(curr.u, prev.u);
    c.d_f             = d_f;
    c.residual        = std::max(std::max(c.d_rho.fluct, c.d_u), c.d_f);
    c.velocity_offset = relaxMaxChange(curr.u, u_target);
    if (mode == MeanDensityMode::Anchored) { c.residual = std::max(c.residual, std::abs(c.d_rho.mean)); }

    // the streamed state of the very first pseudo-step IS the seed, the reference of the
    // first check, so a check at iteration 1 compares a state with itself: it says nothing
    if (first_step) { c.residual = std::numeric_limits<amrex::Real>::max(); }
    return c;
}

void printRelaxSettings(const RelaxControl& ctl)
{
    const char* mode = (ctl.density_mode == MeanDensityMode::Anchored)  ? "anchored (counted)"
                     : (ctl.density_mode == MeanDensityMode::Conserved) ? "conserved (drift reported)"
                                                                        : "open, unanchored (drift reported)";
    amrex::Print() << "init.strategy = relax: tol = " << ctl.tol << ", max_iter = " << ctl.max_iter
                   << ", check_interval = " << ctl.check_interval << ", mean density " << mode << "\n";
}

// checks between two progress lines: at most ~50 lines however long the run
int relaxPrintStride(const RelaxControl& ctl)
{
    const std::int64_t n_checks = (static_cast<std::int64_t>(ctl.max_iter) + ctl.check_interval - 1)
                                / ctl.check_interval;
    return std::max<int>(1, static_cast<int>(n_checks / 50));
}

void printRelaxCheck(int iter, const RelaxCheck& c)
{
    amrex::Print() << "  init relax iter " << iter << ": max|d rho - mean| = " << c.d_rho.fluct
                   << ", mean d rho = " << c.d_rho.mean
                   << ", max|d u| = " << c.d_u
                   << ", max|d f| (1 step) = " << c.d_f
                   << ", max|u_streamed - u_target| = " << c.velocity_offset << "\n";
}

// Final report: mean density seed -> relaxed, drift warning (sets res.mean_drifting) and
// the outcome. MaxIterAbort calls amrex::Abort.
void reportRelaxResult(RelaxResult& res, const RelaxControl& ctl, bool has_eb,
                       amrex::Real last_window_change, int last_window)
{
    amrex::Print() << "init relax: mean density " << res.mean_rho_seed << " (seed) -> "
                   << res.mean_rho_relaxed << " (relaxed), relative change "
                   << (res.mean_rho_relaxed - res.mean_rho_seed) / res.mean_rho_seed << "\n";
    const std::string drift = relaxMeanDriftWarning(ctl.density_mode, has_eb, last_window_change,
                                                    last_window, ctl.tol);
    res.mean_drifting = !drift.empty();
    if (res.mean_drifting) { amrex::Print() << drift << "\n"; }

    switch (res.outcome) {
        case RelaxOutcome::Converged:
            amrex::Print() << "init relax: converged after " << res.iterations
                           << " pseudo-steps (max change = " << res.residual << " < " << ctl.tol << ")\n";
            break;
        case RelaxOutcome::MaxIterPass:
            amrex::Print() << "init relax WARNING: max_iter = " << ctl.max_iter
                           << " reached without converging (max change = " << res.residual
                           << " >= tol = " << ctl.tol << "); continuing because init.run_on_max = 1\n";
            break;
        case RelaxOutcome::MaxIterAbort: {
            std::ostringstream msg;
            msg << "init relax: max_iter = " << ctl.max_iter << " reached without converging (max change = "
                << res.residual << " >= init.tol = " << ctl.tol
                << "). Raise init.max_iter, loosen init.tol, or set init.run_on_max = 1.";
            amrex::Abort(msg.str());
            break;
        }
        case RelaxOutcome::Continue:
            amrex::Abort("Something went wrong in the initialization phase: Report this to Developers.");
            break;   // unreachable: the loop only exits on a decision
    }
}

// Velocity reset: pin the hydrodynamic velocity of the streamed populations (the frame
// updateMacroscopic() and the next collide see) to u_target, keeping mass and the
// non-equilibrium part. The correction is computed on the streamed populations (in fout,
// scratch) and pushed back to the cells they were streamed from, only for cells whose
// populations all come from fluid cells, so mass stays exact. It is a no-op at an exact
// fixed point and what makes the reported velocity equal the target under forcing (the
// fixed point of a forced uniform box reports u_target + F/(omega rho), omega the momentum
// rate: BGK omega, TRT/MRT omega-). `offset` (the
// last max|u_streamed - u_target|) is only reported: round-off at a balanced target, a
// large one starts the run with a correspondingly large acoustic transient.
// fin's ghost cells must be refilled afterwards.
template <typename LatticeTag, typename Force>
void velocityResetPass(amrex::MultiFab& fin, amrex::MultiFab& fout, const amrex::MultiFab& u_target,
                       const GeometryHandler<LatticeTag>& geom_handler, Force const& force,
                       amrex::Real offset)
{
    amrex::Print() << "init relax: velocity reset, max|u_streamed - u_target| before = "
                   << offset << " (not applied next to walls, EB, domain edges)\n";
    const amrex::Geometry& geom = geom_handler.geometry();
    streamMF<LatticeTag>(fin, fout, geom);

    amrex::MultiFab delta(fin.boxArray(), fin.DistributionMap(), LatticeTag::Q, 1);
    delta.setVal(amrex::Real(0.0));
#ifdef AMREX_USE_EB
    if (geom_handler.hasEB()) {
        computeVelocityResetDelta<LatticeTag>(fout, u_target, geom, geom_handler.EBFactory(), delta, force);
    } else
#endif
    {
        computeVelocityResetDelta<LatticeTag>(fout, u_target, geom, delta, force);
    }
    delta.FillBoundary(geom.periodicity());   // ghosts outside the domain stay 0
    applyVelocityResetDelta<LatticeTag>(fin, delta);
}

} // namespace

template <typename LatticeTag, typename CollisionModel, typename Force>
RelaxResult relaxFixedVelocity(amrex::MultiFab&                   fin,
                               amrex::MultiFab&                   fout,
                               const amrex::MultiFab&             u_target,
                               const GeometryHandler<LatticeTag>& geom_handler,
                               CollisionParams<LatticeTag, CollisionModel> const&                        p,
                               Force const&                       force,
                               const RelaxControl&                ctl,
                               const std::function<void()>&       fill_ghosts)
{
    BL_PROFILE("relaxFixedVelocity()");

    pseudoMoments curr (fin.boxArray(), fin.DistributionMap());
    pseudoMoments prev(fin.boxArray(), fin.DistributionMap());
    auto pseudoStep = [&](pseudoMoments& out) {
        fixedVelocityStep<LatticeTag, CollisionModel>(fin, fout, u_target, geom_handler, p, force, out);
    };

    fill_ghosts();   // ghost cells must be valid before the first pull

    // Reference of the first check: the moments the kernel reports for the seed itself, from
    // a pseudo-step whose output in fout is discarded, so every check compares like with like.
    pseudoStep(prev);

    RelaxResult res;
    res.mean_rho_seed = relaxMeanDensity(prev.rho);
    printRelaxSettings(ctl);

    // Pseudo-time loop: no physical time passes.
    RelaxCheck chk;
    int last_check = 1;   // the reference is the state the step-1 kernel streams
    int n_checks   = 0;
    const int print_stride = relaxPrintStride(ctl);
    while (res.outcome == RelaxOutcome::Continue) {
        const int  iter      = ++res.iterations;
        const bool check_now = (iter % ctl.check_interval == 0 || iter == ctl.max_iter);
        pseudoStep(curr);
        std::swap(fin, fout);
        fill_ghosts();   // BCs and fillEB act on every pseudo-step

        if (!check_now) { continue; }
        // population change of this pseudo-step: fin = new, fout = prev/old post-collision state
        amrex::Real d_f;
#ifdef AMREX_USE_EB
        if (geom_handler.hasEB()){
            d_f = relaxPopulationChange<LatticeTag>(fin, fout, geom_handler.EBFactory());
        } else 
#endif
        {
            d_f = relaxPopulationChange<LatticeTag>(fin, fout);
        }

        // check if converged (skip first iter)
        chk = evaluateRelaxCheck(curr, prev, u_target, d_f, ctl.density_mode, iter == 1);

        prev.copyFrom(curr);

        res.residual        = chk.residual;
        res.velocity_offset = chk.velocity_offset;
        res.mean_drift      = chk.d_rho.mean / amrex::Real(std::max(iter - last_check, 1));
        res.outcome         = relaxOutcome(res.residual, ctl.tol, iter, ctl.max_iter, ctl.run_on_max);

        // print out current results
        if (n_checks++ % print_stride == 0 || res.outcome != RelaxOutcome::Continue) { printRelaxCheck(iter, chk); }
        if (res.outcome == RelaxOutcome::Continue) { last_check = iter; }
    }

    // print final report
    res.mean_rho_relaxed = relaxMeanDensity(curr.rho);
    reportRelaxResult(res, ctl, geom_handler.hasEB(), chk.d_rho.mean, res.iterations - last_check);

    if (ctl.final_reset) {
        velocityResetPass<LatticeTag>(fin, fout, u_target, geom_handler, force, res.velocity_offset);
        fill_ghosts();
    }
    return res;
}

// ── Explicit instantiations ───────────────────────────────────────────────
// One macro per (lattice, force policy), as in Collision.cpp, covering BGK, TRT and MRT.
// Collision-model dependent pieces, one (lattice, model, force) at a time.
#define MUPHFASA_INSTANTIATE_INIT_CM(LAT, CM, FORCE) \
template void pullCollideFixedVelocityMF<LAT,CM,FORCE>(const amrex::MultiFab&, amrex::MultiFab&, const amrex::MultiFab&, amrex::MultiFab&, amrex::MultiFab&, CollisionParams<LAT,CM> const&, FORCE const&); \
template RelaxResult relaxFixedVelocity<LAT,CM,FORCE>(amrex::MultiFab&, amrex::MultiFab&, const amrex::MultiFab&, const GeometryHandler<LAT>&, CollisionParams<LAT,CM> const&, FORCE const&, const RelaxControl&, const std::function<void()>&);

#define MUPHFASA_INSTANTIATE_INIT(LAT, FORCE) \
MUPHFASA_INSTANTIATE_INIT_CM(LAT, BGK, FORCE) \
MUPHFASA_INSTANTIATE_INIT_CM(LAT, TRT, FORCE) \
MUPHFASA_INSTANTIATE_INIT_CM(LAT, MRT, FORCE) \
template void computeVelocityResetDelta<LAT,FORCE>(const amrex::MultiFab&, const amrex::MultiFab&, const amrex::Geometry&, amrex::MultiFab&, FORCE const&);

#ifdef AMREX_USE_EB
#define MUPHFASA_INSTANTIATE_INIT_EB_CM(LAT, CM, FORCE) \
template void pullCollideFixedVelocityMF<LAT,CM,FORCE>(const amrex::MultiFab&, amrex::MultiFab&, const amrex::EBFArrayBoxFactory&, const amrex::MultiFab&, amrex::MultiFab&, amrex::MultiFab&, CollisionParams<LAT,CM> const&, FORCE const&);

#define MUPHFASA_INSTANTIATE_INIT_EB(LAT, FORCE) \
MUPHFASA_INSTANTIATE_INIT_EB_CM(LAT, BGK, FORCE) \
MUPHFASA_INSTANTIATE_INIT_EB_CM(LAT, TRT, FORCE) \
MUPHFASA_INSTANTIATE_INIT_EB_CM(LAT, MRT, FORCE) \
template void computeVelocityResetDelta<LAT,FORCE>(const amrex::MultiFab&, const amrex::MultiFab&, const amrex::Geometry&, const amrex::EBFArrayBoxFactory&, amrex::MultiFab&, FORCE const&);

#define MUPHFASA_INSTANTIATE_INIT_LATTICE(LAT) \
MUPHFASA_INSTANTIATE_INIT(LAT, NoForce) \
MUPHFASA_INSTANTIATE_INIT(LAT, GuoForce) \
MUPHFASA_INSTANTIATE_INIT_EB(LAT, NoForce) \
MUPHFASA_INSTANTIATE_INIT_EB(LAT, GuoForce) \
template void applyVelocityResetDelta<LAT>(amrex::MultiFab&, const amrex::MultiFab&);
#else
#define MUPHFASA_INSTANTIATE_INIT_LATTICE(LAT) \
MUPHFASA_INSTANTIATE_INIT(LAT, NoForce) \
MUPHFASA_INSTANTIATE_INIT(LAT, GuoForce) \
template void applyVelocityResetDelta<LAT>(amrex::MultiFab&, const amrex::MultiFab&);
#endif

// Dimension-matched only: a 2D build only has D2Q5/D2Q9, a 3D build the D3Q lattices.
#if (AMREX_SPACEDIM == 2)
MUPHFASA_INSTANTIATE_INIT_LATTICE(D2Q5)
MUPHFASA_INSTANTIATE_INIT_LATTICE(D2Q9)
#else
MUPHFASA_INSTANTIATE_INIT_LATTICE(D3Q7)
MUPHFASA_INSTANTIATE_INIT_LATTICE(D3Q15)
MUPHFASA_INSTANTIATE_INIT_LATTICE(D3Q19)
MUPHFASA_INSTANTIATE_INIT_LATTICE(D3Q27)
#endif

#undef MUPHFASA_INSTANTIATE_INIT_LATTICE
#undef MUPHFASA_INSTANTIATE_INIT_EB
#undef MUPHFASA_INSTANTIATE_INIT_EB_CM
#undef MUPHFASA_INSTANTIATE_INIT
#undef MUPHFASA_INSTANTIATE_INIT_CM

#if(AMREX_SPACEDIM == 2)
template amrex::Real relaxPopulationChange<D2Q5>(const amrex::MultiFab&, const amrex::MultiFab&);
#ifdef AMREX_USE_EB
template amrex::Real relaxPopulationChange<D2Q5>(const amrex::MultiFab&, const amrex::MultiFab&, const amrex::EBFArrayBoxFactory&);
#endif
#endif

} // namespace muphfasa
