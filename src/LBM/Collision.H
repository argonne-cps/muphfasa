// Collision.H — Interface for LBM collision operators.
// Collision models are compile-time tags: BGK (single relaxation time), TRT
// (two relaxation times) and MRT (multiple relaxation times on an orthogonal
// moment basis, MRTBasis.H). Each tag carries a small, trivially copyable
// Params struct with the rates its kernel needs (CollisionParams<L, CM>), and
// CollideCell<CM> holds its per-cell relaxation. Body forces are a separate
// compile-time policy (NoForce / GuoForce).

#ifndef MUPHFASA_COLLISION_H
#define MUPHFASA_COLLISION_H

#include <AMReX_Array.H>
#include <AMReX_Config.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_MultiFab.H>
#include <AMReX_REAL.H>

#include "CollisionParams.H"
#include "Equilibrium.H"
#include "Macroscopic.H"
#include "MRTBasis.H"

#include <AMReX_Array4.H>
#include <AMReX_ConstexprFor.H>

#include <type_traits>

#ifdef AMREX_USE_EB
#include <AMReX_EBCellFlag.H>
#include <AMReX_EBFabFactory.H>
#include <AMReX_FabArray.H>
#endif

namespace muphfasa {

// ── Guo body-force term ───────────────────────────────────────────────────
// F_i = (1 - omega/2) w_i cs2inv [ c_i.F + cs2inv (c_i.u)(c_i.F) - u.F ]
// (lattice units, dt = 1), added to f_i after relaxation. u is the
// half-force-corrected velocity also used for feq (Guo, Zheng & Shi, PRE 65,
// 046308, 2002). Defined inline here, like the Equilibrium.H cell kernels,
// since always_inline needs the body at every call site.
template <typename LatticeTag>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real guoForceTermCell(int n,
                             amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& u,
                             amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& F,
                             amrex::Real omega) noexcept
{
    amrex::Real cdotF = 0., cdotu = 0., udotF = 0.;
    const amrex::IntVect cn = LatticeTag::c(n);
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        cdotF += cn[d] * F[d];
        cdotu += cn[d] * u[d];
        udotF += u[d] * F[d];
    }
    return (amrex::Real(1.0) - amrex::Real(0.5) * omega) * LatticeTag::weights(n) * LatticeTag::cs2inv *
           (cdotF + LatticeTag::cs2inv * cdotu * cdotF - udotF);
}


// ── Body-force policies ───────────────────────────────────────────────────
// The fused pull/collide kernels take the force model as a compile-time
// policy, so a force-free run compiles to exactly the force-free code
//   velocity<LT>(f, rho)   hydrodynamic velocity from the streamed populations
//   term<LT>(n, u, omega)  force term added to population n after relaxation
//   kHasTerm               false: the kernels skip term() entirely (if constexpr)
struct NoForce {
    static constexpr bool kHasTerm = false;

    template <typename LatticeTag>
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>
    velocity(amrex::GpuArray<amrex::Real, LatticeTag::Q> const& f, amrex::Real rho) const noexcept
    {
        return computeVelocityCell<LatticeTag>(f, rho);
    }

    template <typename LatticeTag>
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::Real term(int, amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const&, amrex::Real) const noexcept
    {
        return amrex::Real(0.0);
    }
};

// Constant body force F (lattice units), Guo scheme: u = (sum c f + F/2)/rho
// and guoForceTerm added after relaxation.
struct GuoForce {
    static constexpr bool kHasTerm = true;

    amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> F;

    template <typename LatticeTag>
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>
    velocity(amrex::GpuArray<amrex::Real, LatticeTag::Q> const& f, amrex::Real rho) const noexcept
    {
        return computeVelocityCell<LatticeTag>(f, rho, F);
    }

    template <typename LatticeTag>
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::Real term(int n, amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& u, amrex::Real omega) const noexcept
    {
        return guoForceTermCell<LatticeTag>(n, u, F, omega);
    }
};

// ── Collision model tag types ─────────────────────────────────────────────
// Params<L> holds the rates for lattice L; only MRT's depends on L (one rate
// per moment row). The MRT matrix itself is constexpr code (MRTBasis.H).
struct BGK {   // single-relaxation-time
    static constexpr const char* name = "BGK";
    template <typename LatticeTag>
    struct Params { amrex::Real omega; };

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static amrex::Real collide(const amrex::Real f,
                               const amrex::Real feq,
                               const amrex::Real omega) noexcept
    {
        return (amrex::Real(1.0) - omega) * f + omega * feq;
    }
};

struct TRT {   // two-relaxation-time: omega+ on the even, omega- on the odd part
    static constexpr const char* name = "TRT";
    template <typename LatticeTag>
    struct Params { amrex::Real omega_plus, omega_minus; };
};

struct MRT {   // multiple-relaxation-time
    static constexpr const char* name = "MRT";
    // sn[k] = s_k / |m_k|^2 for moment row k. The density row is never relaxed
    // (sn = 0); the momentum rows relax at omega- (they only matter when the
    // collision velocity is prescribed, as in the iterative initialization).
    template <typename LatticeTag>
    struct Params { amrex::GpuArray<amrex::Real, LatticeTag::Q> sn; };
};

template <typename LatticeTag, typename CollisionModel>
using CollisionParams = typename CollisionModel::template Params<LatticeTag>;

#if (AMREX_SPACEDIM == 2)
static_assert(std::is_trivially_copyable_v<CollisionParams<D2Q9, BGK>>);
static_assert(std::is_trivially_copyable_v<CollisionParams<D2Q9, TRT>>);
static_assert(std::is_trivially_copyable_v<CollisionParams<D2Q9, MRT>>);
#else
static_assert(std::is_trivially_copyable_v<CollisionParams<D3Q27, MRT>>);
#endif

namespace mrt {
// True for the density row (its non-equilibrium part is always zero).
template <typename LatticeTag>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
constexpr bool isDensityRow(int k) noexcept
{
    return MRTBasis<LatticeTag>::kind(k) == MomentClass::Conserved && M<LatticeTag>(k, 0) == 1;
}
} // namespace mrt

// Kernel parameters from resolved rates (CollisionParams.H). The BGK and TRT
// viscous rate is rates.omega_plus = 1/tau exactly.
template <typename LatticeTag, typename CollisionModel>
CollisionParams<LatticeTag, CollisionModel> makeCollisionParams(const CollisionRates& rates)
{
    CollisionParams<LatticeTag, CollisionModel> p{};
    if constexpr (std::is_same_v<CollisionModel, BGK>) {
        p.omega = rates.omega_plus;
    } else if constexpr (std::is_same_v<CollisionModel, TRT>) {
        p.omega_plus = rates.omega_plus;
        p.omega_minus = rates.omega_minus;
    } else {
        static_assert(std::is_same_v<CollisionModel, MRT>, "unknown collision model");
        for (int k = 0; k < LatticeTag::Q; ++k) {
            const MomentClass c = MRTBasis<LatticeTag>::kind(k);
            amrex::Real s = rates.rate[static_cast<int>(c)];
            if (c == MomentClass::Conserved) {
                s = mrt::isDensityRow<LatticeTag>(k) ? amrex::Real(0.0) : rates.omega_minus;
            }
            p.sn[k] = s / amrex::Real(mrt::norm2<LatticeTag>(k));
        }
    }
    return p;
}

// ── Per-cell relaxation of each collision model ───────────────────────────
// CollideCell<CM>::apply<L>(i, j, k, f, rho, u, p, force, fout) relaxes the
// pulled populations f of cell (i,j,k) toward feq(rho, u) and writes the
// post-collision populations to fout(i,j,k,*). With S the Guo source (the
// force term without its (1 - omega/2) factor, force.term(n, u, 0)) and
// h = f - feq + S/2:
//   BGK : f* = (1 - omega) f + omega feq + (1 - omega/2) S
//   TRT : f* = f + S - omega+ h+ - omega- h-   (h+-: parts even/odd under q -> opposite(q))
//   MRT : f* = f + S - M^-1 S_hat M h          (= feq + S/2 + h', see below)
// TRT with omega+ = omega- and MRT with all rates equal reduce to BGK, and MRT
// with even rows at omega+ / odd rows at omega- reduces to TRT.
// References: Ginzburg, Verhaeghe & d'Humieres, Commun. Comput. Phys. 3, 427
// (2008); Krueger et al., The Lattice Boltzmann Method (2017), ch. 10; Guo,
// Zheng & Shi, PRE 65, 046308 (2002); Seta et al., PRE 89, 023307 (2014).
template <typename CollisionModel>
struct CollideCell;

template <>
struct CollideCell<BGK>
{
    template <typename LatticeTag, typename Force>
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static void apply(int i, int j, int k,
                      amrex::GpuArray<amrex::Real, LatticeTag::Q> const& f,
                      amrex::Real rho,
                      amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& u,
                      CollisionParams<LatticeTag, BGK> const& p,
                      Force const& force,
                      amrex::Array4<amrex::Real> const& fout_arr) noexcept
    {
        for (int n = 0; n < LatticeTag::Q; ++n) {
            const amrex::Real feq_n = computeEquilibriumCell<LatticeTag>(rho, u, n);
            amrex::Real fstar_n = BGK::collide(f[n], feq_n, p.omega);
            if constexpr (Force::kHasTerm) {
                fstar_n += force.template term<LatticeTag>(n, u, p.omega);
            }
            fout_arr(i, j, k, n) = fstar_n;
        }
    }
};

// Each pair (n, nb = opposite(n)) is relaxed once; n and nb are compile-time
// constants, so f[nb] stays in registers. The even part of S is scaled by
// (1 - omega+/2) and the odd part by (1 - omega-/2) through the h form.
template <>
struct CollideCell<TRT>
{
    template <typename LatticeTag, typename Force>
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static void apply(int i, int j, int k,
                      amrex::GpuArray<amrex::Real, LatticeTag::Q> const& f,
                      amrex::Real rho,
                      amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& u,
                      CollisionParams<LatticeTag, TRT> const& p,
                      Force const& force,
                      amrex::Array4<amrex::Real> const& fout_arr) noexcept
    {
        amrex::ignore_unused(force);
        const amrex::Real wp = p.omega_plus;
        const amrex::Real wm = p.omega_minus;

        amrex::constexpr_for<0, LatticeTag::Q>([&] (auto nn) {
            constexpr int n  = decltype(nn)::value;
            constexpr int nb = LatticeTag::opposite(n);

            // rest population: purely even/BGK
            if constexpr (nb == n) {
                const amrex::Real feq_n = computeEquilibriumCell<LatticeTag>(rho, u, n);
                amrex::Real fstar_n = BGK::collide(f[n], feq_n, wp);
                if constexpr (Force::kHasTerm) {
                    fstar_n += force.template term<LatticeTag>(n, u, wp);
                }
                fout_arr(i, j, k, n) = fstar_n;

            // all other populations
            } else if constexpr (nb > n) {
                // define non_eq pops
                amrex::Real h_n  = f[n] - computeEquilibriumCell<LatticeTag>(rho, u, n);
                amrex::Real h_nb = f[nb] - computeEquilibriumCell<LatticeTag>(rho, u, nb);

                // add forcing
                amrex::Real s_n = 0, s_nb = 0;
                if constexpr (Force::kHasTerm) {
                    s_n  = force.template term<LatticeTag>(n,  u, amrex::Real(0.0));
                    s_nb = force.template term<LatticeTag>(nb, u, amrex::Real(0.0));
                    h_n  += amrex::Real(0.5) * s_n;
                    h_nb += amrex::Real(0.5) * s_nb;
                }
                // relax plus/minus
                const amrex::Real hp = amrex::Real(0.5) * (h_n + h_nb);
                const amrex::Real hm = amrex::Real(0.5) * (h_n - h_nb);
                fout_arr(i, j, k, n)  = f[n]  + s_n  - wp * hp - wm * hm;
                fout_arr(i, j, k, nb) = f[nb] + s_nb - wp * hp + wm * hm;
            }
        });
    }
};

// Orthogonal sweep on h = f - feq + S/2: for each relaxed row r,
//   m = sum_q M(r,q) h_q,   h_q -= M(r,q) sn[r] m      (sn[r] = s_r / |m_r|^2)
// Because the rows are orthogonal, each m is unaffected by the updates of the
// rows before it, so after the sweep h' = h - M^-1 S_hat M h exactly, and
// f* = f + S - (h - h') = feq + S/2 + h'. The density row of M h is always zero
// (rho is the density of f) and is skipped. The momentum rows are zero too when
// u is the velocity of f (rho u = j + F/2), and relax at omega- when u is
// prescribed. Every M(r,q) is a compile-time integer: zeros drop out and +-1
// become an add/subtract.
template <>
struct CollideCell<MRT>
{
    template <typename LatticeTag, typename Force>
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static void apply(int i, int j, int k,
                      amrex::GpuArray<amrex::Real, LatticeTag::Q> const& f,
                      amrex::Real rho,
                      amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& u,
                      CollisionParams<LatticeTag, MRT> const& p,
                      Force const& force,
                      amrex::Array4<amrex::Real> const& fout_arr) noexcept
    {
        using L = LatticeTag;
        amrex::ignore_unused(force);

        // f is dead after this (it is a copy of the pulled populations), so h
        // takes its registers
        amrex::GpuArray<amrex::Real, L::Q> h;
        amrex::constexpr_for<0, L::Q>([&] (auto qq) {
            constexpr int q = decltype(qq)::value;
            h[q] = f[q] - computeEquilibriumCell<L>(rho, u, q);
            if constexpr (Force::kHasTerm) { h[q] += amrex::Real(0.5) * force.template term<L>(q, u, amrex::Real(0.0)); }
        });

        amrex::constexpr_for<0, L::Q>([&] (auto rr) {
            constexpr int r = decltype(rr)::value;
            if constexpr (!mrt::isDensityRow<L>(r)) {
                amrex::Real m = 0;
                amrex::constexpr_for<0, L::Q>([&] (auto qq) {
                    constexpr int q = decltype(qq)::value;
                    constexpr int c = mrt::M<L>(r, q);
                    if constexpr (c == 1)       { m += h[q]; }
                    else if constexpr (c == -1) { m -= h[q]; }
                    else if constexpr (c != 0)  { m += amrex::Real(c) * h[q]; }
                });
                const amrex::Real cr = p.sn[r] * m;
                amrex::constexpr_for<0, L::Q>([&] (auto qq) {
                    constexpr int q = decltype(qq)::value;
                    constexpr int c = mrt::M<L>(r, q);
                    if constexpr (c == 1)       { h[q] -= cr; }
                    else if constexpr (c == -1) { h[q] += cr; }
                    else if constexpr (c != 0)  { h[q] -= amrex::Real(c) * cr; }
                });
            }
        });

        amrex::constexpr_for<0, L::Q>([&] (auto qq) {
            constexpr int q = decltype(qq)::value;
            amrex::Real v = h[q] + computeEquilibriumCell<L>(rho, u, q);
            if constexpr (Force::kHasTerm) { v += amrex::Real(0.5) * force.template term<L>(q, u, amrex::Real(0.0)); }
            fout_arr(i, j, k, q) = v;
        });
    }
};

// ── Collide step of the fused kernels (one cell) ──────────────────────────
// Relaxes the pulled populations f of cell (i,j,k) toward feq(rho, u) with
// CollisionModel's rates p, including the body-force term for the same u (only
// if Force::kHasTerm), and writes the post-collision populations to
// fout(i,j,k,*). pullCollideFusedCell (CollisionKernels.H) passes the
// hydrodynamic velocity of f (force.velocity); the iterative initialization
// (Initialization.cpp) a prescribed one.
template <typename LatticeTag, typename CollisionModel, typename Force>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void collideCell(int i, int j, int k,
                 amrex::GpuArray<amrex::Real, LatticeTag::Q> const& f,
                 amrex::Real rho,
                 amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& u,
                 CollisionParams<LatticeTag, CollisionModel> const& p,
                 Force const& force,
                 amrex::Array4<amrex::Real> const& fout_arr) noexcept
{
    CollideCell<CollisionModel>::template apply<LatticeTag>(i, j, k, f, rho, u, p, force, fout_arr);
}

// ── Array-level collision (host-side) ─────────────────────────────────
// Per-tile kernel fused stream/collide: pulls (streams)
// then computes rho, u, and f^eq per cell and immediately
// relaxes f toward it into fstar_out_arr with CollisionModel's rates p.
// rho/u/feq are local per-cell scratch. `Force` is a body-force policy (NoForce
// or GuoForce, above): it sets the velocity used for feq and the force term.
template <typename LatticeTag, typename CollisionModel, typename Force>
void pullCollideFusedArr(const amrex::Box& box,
                    amrex::Array4<const amrex::Real> const& fstar_in_arr,
                    amrex::Array4<amrex::Real> const& fstar_out_arr,
                    CollisionParams<LatticeTag, CollisionModel> const& p,
                    Force const& force);

// ── MultiFab-level collision (host-side) ─────────────────────────────────
// Full stream/collision step: Pulls from f then collides
// w/ fused rho/u/feq/fstar computation in one MFIter pass, e.g.
//   pullCollideFusedMF<LT, BGK>(fin, fout, CollisionParams<LT, BGK>{omega}, NoForce{});
//   pullCollideFusedMF<LT, TRT>(fin, fout, params, GuoForce{F});   // F in lattice units
template <typename LatticeTag, typename CollisionModel, typename Force>
void pullCollideFusedMF(const amrex::MultiFab& fin_mf,
                       amrex::MultiFab& fout_mf,
                       CollisionParams<LatticeTag, CollisionModel> const& p,
                       Force const& force);

#ifdef AMREX_USE_EB
// EB variants of the fused kernels. `type` is the factory's EBCellFlag Array4:
// covered cells are solid nodes and are skipped, regular cells are fluid, and
// singlevalued cells are solid iff vfrac <= 1/2 (ebIsSolidNode, EBClassify.H). Solid cells of
// fout are not written by these kernels.
//
template <typename LatticeTag, typename CollisionModel, typename Force>
void pullCollideFusedArr(const amrex::Box& box,
                    amrex::Array4<const amrex::Real> const& fstar_in_arr,
                    amrex::Array4<amrex::Real> const& fstar_out_arr,
                    amrex::Array4<amrex::EBCellFlag const> const& type,
                    amrex::Array4<amrex::Real const> const& vfrac,
                    CollisionParams<LatticeTag, CollisionModel> const& p,
                    Force const& force);

template <typename LatticeTag, typename CollisionModel, typename Force>
void pullCollideFusedMF(const amrex::MultiFab& fin_mf,
                       amrex::MultiFab& fout_mf,
                       const amrex::EBFArrayBoxFactory& factory,
                       CollisionParams<LatticeTag, CollisionModel> const& p,
                       Force const& force);
#endif // AMREX_USE_EB

} // namespace muphfasa

#endif // MUPHFASA_COLLISION_H
