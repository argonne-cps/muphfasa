// test_forcing.cpp — Unit tests for the Guo body-force term (Collision.H) and
// the half-force velocity correction (Macroscopic.H).
// Host-only, single cell, every lattice of the active DIM.
// Verifies, for random u and F and several omega:
//   - sum_i F_i = 0, sum_i c F_i = (1-omega/2) F,
//     sum_i c_a c_b F_i = (1-omega/2)(u_a F_b + u_b F_a)
//   - the force-aware velocity of f = feq(rho,u0) is u0 + F/(2 rho)
//   - one forced BGK collision changes sum_i c f by exactly F and keeps sum_i f
//   - with F = 0 the forcing kernels are bit-identical to the plain ones
//   - the fused pull/collide kernels (pullCollideFusedMF) with the NoForce and
//     GuoForce policies: NoForce == GuoForce{0} bit for bit, and both match a
//     hand-streamed reference built from the Array4 helpers (an independent
//     code path from the GpuArray scratch the kernel uses)

#include <AMReX.H>
#include <AMReX_Arena.H>
#include <AMReX_Array.H>
#include <AMReX_Box.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_FArrayBox.H>
#include <AMReX_Loop.H>
#include <AMReX_MFIter.H>
#include <AMReX_MultiFab.H>
#include <AMReX_Print.H>

#include "LBM/Collision.H"
#include "LBM/Equilibrium.H"
#include "LBM/LatticeDescriptor.H"
#include "LBM/Macroscopic.H"

#include <algorithm>
#include <cmath>
#include <random>

using namespace muphfasa;

namespace {

// helper collide functions that takes two arrays
// one of the populations, f, and the equilib. populations, f_eq,
// and performs BGK collision using the relaxation frequency omega
// Forced variant as well
template <typename LatticeTag>
void collideArr(const amrex::Box& box,
                amrex::Array4<amrex::Real> const& f_arr,
                amrex::Array4<const amrex::Real> const& feq_arr,
                const amrex::Real omega) 
{
    amrex::ParallelFor(box, LatticeTag::Q,
                [=] AMREX_GPU_DEVICE(int i, int j, int k, int n) {
        f_arr(i, j, k, n) = BGK::collide(f_arr(i, j, k, n), feq_arr(i, j, k, n), omega);
    });
}

template <typename LatticeTag>
void collideArr(const amrex::Box& box,
                amrex::Array4<amrex::Real> const& f_arr,
                amrex::Array4<const amrex::Real> const& feq_arr,
                amrex::Array4<const amrex::Real> const& vel_arr,
                const amrex::Real omega,
                amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& F)
{
    // F is captured by value (GpuArray is device-copyable).
    amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
        amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> u{};
        for (int d = 0; d < AMREX_SPACEDIM; ++d) { u[d] = vel_arr(i, j, k, d); }
        for (int n = 0; n < LatticeTag::Q; ++n) {
            f_arr(i, j, k, n) = BGK::collide(f_arr(i, j, k, n), feq_arr(i, j, k, n), omega)
                              + GuoForce{F}.term<LatticeTag>(n, u, omega);
        }
    });
}

using Vec = amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>;

int g_failures = 0;

void check(bool ok, const char* lattice, const char* what, double err)
{
    if (!ok) {
        ++g_failures;
        amrex::Print() << "  FAIL [" << lattice << "] " << what << " (err=" << err << ")\n";
    }
}

void checkClose(double a, double b, double tol, const char* lattice, const char* what)
{
    check(std::abs(a - b) <= tol, lattice, what, std::abs(a - b));
}

template <typename LatticeTag>
amrex::Real cComp(int n, int d)
{
    if (d == 0) { return LatticeTag::cx(n); }
    if (d == 1) { return LatticeTag::cy(n); }
#if (AMREX_SPACEDIM == 3)
    return LatticeTag::cz(n);
#else
    return 0;
#endif
}

template <typename LatticeTag>
amrex::Real feqCell(amrex::Real rho, Vec const& u, int n)
{
    return computeEquilibriumCell<LatticeTag>(rho, u, n);
}

template <typename LatticeTag>
Vec velCell(amrex::Array4<const amrex::Real> const& f, amrex::Real rho)
{
    return computeVelocityCell<LatticeTag>(f, rho, 0, 0, 0);
}

template <typename LatticeTag>
Vec velCell(amrex::Array4<const amrex::Real> const& f, amrex::Real rho, Vec const& F)
{
    return computeVelocityCell<LatticeTag>(f, rho, 0, 0, 0, F);
}

template <typename LatticeTag>
void testLattice(const char* name, std::mt19937& rng)
{
    amrex::Print() << "  " << name << "\n";
    std::uniform_real_distribution<double> uni(-0.05, 0.05);
    constexpr double tol = 1e-14;
    const double omegas[3] = {0.8, 1.0, 1.5};
    constexpr int D = AMREX_SPACEDIM;

    // The second moment of the Guo term needs the 4th-order isotropy
    // sum_i w_i c_x^2 c_y^2 = cs^4, which D2Q5 does not have (no diagonals: sum = 0).
    // On such a lattice the second-moment check below does not apply (the lattice
    // is meant for advection-diffusion, not forced Navier-Stokes).
    double w_xxyy = 0;
    for (int n = 0; n < LatticeTag::Q; ++n) {
        w_xxyy += LatticeTag::weights(n) * cComp<LatticeTag>(n, 0) * cComp<LatticeTag>(n, 0)
                                         * cComp<LatticeTag>(n, 1) * cComp<LatticeTag>(n, 1);
    }
    const bool iso4 = std::abs(w_xxyy - LatticeTag::cs2 * LatticeTag::cs2) < 1e-12;
    if (!iso4) { amrex::Print() << "    (no 4th-order isotropy: skipping the second-moment check)\n"; }

    // ── 1. Guo moments ────────────────────────────────────────────────────
    for (double omega : omegas) {
        Vec u{}, F{};
        for (int d = 0; d < D; ++d) { u[d] = uni(rng); F[d] = uni(rng) * 1e-2; }

        double m0 = 0;
        double m1[D] = {};
        double m2[D][D] = {};
        for (int n = 0; n < LatticeTag::Q; ++n) {
            const double Fi = GuoForce{F}.term<LatticeTag>(n, u, omega);
            m0 += Fi;
            for (int a = 0; a < D; ++a) {
                m1[a] += cComp<LatticeTag>(n, a) * Fi;
                for (int b = 0; b < D; ++b) {
                    m2[a][b] += cComp<LatticeTag>(n, a) * cComp<LatticeTag>(n, b) * Fi;
                }
            }
        }
        const double pref = 1.0 - 0.5 * omega;
        checkClose(m0, 0.0, tol, name, "sum F_i = 0");
        for (int a = 0; a < D; ++a) {
            checkClose(m1[a], pref * F[a], tol, name, "sum c F_i = (1-w/2) F");
            for (int b = 0; iso4 && b < D; ++b) {
                checkClose(m2[a][b], pref * (u[a] * F[b] + u[b] * F[a]), tol, name,
                           "sum c c F_i = (1-w/2)(uF+Fu)");
            }
        }
    }

    // One-cell fabs for the Array4-level checks.
    const amrex::Box bx(amrex::IntVect(0), amrex::IntVect(0));
    amrex::FArrayBox f_fab(bx, LatticeTag::Q), feq_fab(bx, LatticeTag::Q), vel_fab(bx, D);

    for (double omega : omegas) {
        const double rho = 1.0 + 0.1 * uni(rng);
        Vec u0{}, F{}, uc{};
        for (int d = 0; d < D; ++d) { u0[d] = uni(rng); F[d] = uni(rng) * 1e-2; }

        auto f = f_fab.array();
        for (int n = 0; n < LatticeTag::Q; ++n) { f(0, 0, 0, n) = feqCell<LatticeTag>(rho, u0, n); }

        // ── 2. Half-force velocity ────────────────────────────────────────
        const amrex::Array4<const amrex::Real> fc = f_fab.const_array();
        const amrex::Real rho_c = computeDensityCell<LatticeTag>(fc, 0, 0, 0);
        checkClose(rho_c, rho, tol, name, "density of feq");
        auto vel = vel_fab.array();
        uc = velCell<LatticeTag>(fc, rho_c, F);
        for (int d = 0; d < D; ++d) {
            vel(0, 0, 0, d) = uc[d];
            checkClose(uc[d], u0[d] + F[d] / (2 * rho), tol, name, "u = J/rho + F/(2 rho)");
        }

        // ── 3. Single-step momentum / mass ────────────────────────────────
        auto feq = feq_fab.array();
        for (int n = 0; n < LatticeTag::Q; ++n) { feq(0, 0, 0, n) = feqCell<LatticeTag>(rho, uc, n); }
        collideArr<LatticeTag>(bx, f, feq_fab.const_array(), vel_fab.const_array(), omega, F);

        double mass = 0;
        double J[D] = {};
        for (int n = 0; n < LatticeTag::Q; ++n) {
            mass += f(0, 0, 0, n);
            for (int d = 0; d < D; ++d) { J[d] += cComp<LatticeTag>(n, d) * f(0, 0, 0, n); }
        }
        checkClose(mass, rho, tol, name, "forced collide keeps mass");
        for (int d = 0; d < D; ++d) {
            checkClose(J[d], rho * u0[d] + F[d], tol, name, "forced collide: dJ = F");
        }
    }

    // ── 4. F = 0 overloads are bit-identical to the plain kernels ─────────
    {
        const double omega = 1.3;
        const double rho = 1.02;
        Vec u0{}, zero{};
        for (int d = 0; d < D; ++d) { u0[d] = uni(rng); zero[d] = 0; }
        amrex::FArrayBox fa(bx, LatticeTag::Q), fb(bx, LatticeTag::Q);
        auto a = fa.array();
        auto b = fb.array();
        for (int n = 0; n < LatticeTag::Q; ++n) {
            a(0, 0, 0, n) = b(0, 0, 0, n) = feqCell<LatticeTag>(rho, u0, n) * (1 + 0.01 * uni(rng));
        }

        const amrex::Array4<const amrex::Real> ac = fa.const_array();
        amrex::FArrayBox v_plain(bx, D);
        auto vp = v_plain.array();
        const amrex::Real r = computeDensityCell<LatticeTag>(ac, 0, 0, 0);
        const Vec u_plain = velCell<LatticeTag>(ac, r);
        const Vec u_force = velCell<LatticeTag>(ac, r, zero);
        for (int d = 0; d < D; ++d) {
            vp(0, 0, 0, d) = u_plain[d];
            check(u_plain[d] == u_force[d], name, "F=0 velocity bit-identical", 0);
        }

        amrex::FArrayBox feq2(bx, LatticeTag::Q);
        auto fe = feq2.array();
        for (int n = 0; n < LatticeTag::Q; ++n) { fe(0, 0, 0, n) = feqCell<LatticeTag>(r, u0, n); }
        collideArr<LatticeTag>(bx, a, feq2.const_array(), omega);
        collideArr<LatticeTag>(bx, b, feq2.const_array(), v_plain.const_array(), omega, zero);
        for (int n = 0; n < LatticeTag::Q; ++n) {
            check(a(0, 0, 0, n) == b(0, 0, 0, n), name, "F=0 collide bit-identical", 0);
        }
    }
}

// ── 5. Fused pull/collide kernels with the NoForce / GuoForce policies ─────────
// The Guo term straight from the cell function (not through GuoForce).
template <typename LatticeTag>
amrex::Real guoTermRef(int n, Vec const& u, Vec const& F, amrex::Real omega)
{
    return guoForceTermCell<LatticeTag>(n, u, F, omega);
}

// Reference for one cell: stream by hand, then collide with the Array4-based
// helpers (computeDensityCell, velCell, guoForceTerm). `out` gets the Q
// post-collision populations.
template <typename LatticeTag>
void referenceCell(amrex::Array4<const amrex::Real> const& fin, int i, int j, int k,
                   amrex::Real omega, bool forced, Vec const& F, amrex::Real* out)
{
    const amrex::Box one(amrex::IntVect(0), amrex::IntVect(0));
    amrex::FArrayBox s(one, LatticeTag::Q);
    auto sa = s.array();
    for (int n = 0; n < LatticeTag::Q; ++n) {
        sa(0, 0, 0, n) = fin(i - static_cast<int>(cComp<LatticeTag>(n, 0)),
                             j - static_cast<int>(cComp<LatticeTag>(n, 1)),
                             k - static_cast<int>(cComp<LatticeTag>(n, 2)), n);
    }
    const amrex::Array4<const amrex::Real> sc = s.const_array();
    const amrex::Real rho = computeDensityCell<LatticeTag>(sc, 0, 0, 0);
    const Vec u = forced ? velCell<LatticeTag>(sc, rho, F) : velCell<LatticeTag>(sc, rho);
    for (int n = 0; n < LatticeTag::Q; ++n) {
        amrex::Real v = BGK::collide(sa(0, 0, 0, n), feqCell<LatticeTag>(rho, u, n), omega);
        if (forced) { v += guoTermRef<LatticeTag>(n, u, F, omega); }
        out[n] = v;
    }
}

template <typename LatticeTag>
void testFused(const char* name, std::mt19937& rng)
{
    amrex::Print() << "  " << name << " (fused kernels)\n";
    constexpr int D = AMREX_SPACEDIM;
    std::uniform_real_distribution<double> uni(-1.0, 1.0);

    // 2^D boxes of 2^D cells: the kernel runs once per box and its pull reads
    // the ghost layer, which is filled with random data too (no FillBoundary).
    amrex::BoxArray ba(amrex::Box(amrex::IntVect(0), amrex::IntVect(3)));
    ba.maxSize(2);
    amrex::DistributionMapping dm(ba);
    const amrex::MFInfo info = amrex::MFInfo().SetArena(amrex::The_Pinned_Arena());

    amrex::MultiFab fin(ba, dm, LatticeTag::Q, 1, info);
    for (amrex::MFIter mfi(fin); mfi.isValid(); ++mfi) {
        auto const& a = fin.array(mfi);
        amrex::LoopOnCpu(mfi.fabbox(), [&] (int i, int j, int k)
        {
            for (int n = 0; n < LatticeTag::Q; ++n) {
                a(i, j, k, n) = LatticeTag::weights(n) * (1.0 + 0.1 * uni(rng));
            }
        });
    }

    Vec F{}, zero{};
    for (int d = 0; d < D; ++d) { F[d] = 1e-3 * (d + 1); zero[d] = 0; }

    const double omegas[3] = {0.8, 1.0, 1.5};
    for (double omega : omegas) {
        amrex::MultiFab none(ba, dm, LatticeTag::Q, 0, info);
        amrex::MultiFab guo0(ba, dm, LatticeTag::Q, 0, info);
        amrex::MultiFab guoF(ba, dm, LatticeTag::Q, 0, info);
        pullCollideFusedMF<LatticeTag, BGK>(fin, none, CollisionParams<LatticeTag, BGK>{omega}, NoForce{});
        pullCollideFusedMF<LatticeTag, BGK>(fin, guo0, CollisionParams<LatticeTag, BGK>{omega}, GuoForce{zero});
        pullCollideFusedMF<LatticeTag, BGK>(fin, guoF, CollisionParams<LatticeTag, BGK>{omega}, GuoForce{F});

        long mismatch = 0;
        double err_none = 0, err_guo = 0, force_effect = 0;
        for (amrex::MFIter mfi(fin); mfi.isValid(); ++mfi) {
            auto const& fi = fin.const_array(mfi);
            auto const& an = none.const_array(mfi);
            auto const& a0 = guo0.const_array(mfi);
            auto const& af = guoF.const_array(mfi);
            amrex::LoopOnCpu(mfi.validbox(), [&] (int i, int j, int k)
            {
                amrex::Real ref[LatticeTag::Q];
                referenceCell<LatticeTag>(fi, i, j, k, omega, false, zero, ref);
                for (int n = 0; n < LatticeTag::Q; ++n) {
                    err_none = std::max(err_none, std::abs(double(an(i, j, k, n) - ref[n])));
                    if (an(i, j, k, n) != a0(i, j, k, n)) { ++mismatch; }
                }
                referenceCell<LatticeTag>(fi, i, j, k, omega, true, F, ref);
                for (int n = 0; n < LatticeTag::Q; ++n) {
                    err_guo = std::max(err_guo, std::abs(double(af(i, j, k, n) - ref[n])));
                    force_effect = std::max(force_effect, std::abs(double(af(i, j, k, n) - an(i, j, k, n))));
                }
            });
        }
        check(mismatch == 0, name, "fused NoForce == GuoForce{0} bit-identical", double(mismatch));
        check(err_none <= 1e-13, name, "fused NoForce matches the reference", err_none);
        check(err_guo <= 1e-13, name, "fused GuoForce{F} matches the reference", err_guo);
        // guards against the force being silently ignored
        check(force_effect > 1e-8, name, "fused GuoForce{F} differs from NoForce", force_effect);
    }
}

} // namespace

int main(int argc, char* argv[])
{
    amrex::Initialize(argc, argv);
    {
        amrex::Print() << "\n=== Guo forcing tests ===\n";
        std::mt19937 rng(12345);
#if (AMREX_SPACEDIM == 2)
        testLattice<D2Q5>("D2Q5", rng);
        testLattice<D2Q9>("D2Q9", rng);
        testFused<D2Q5>("D2Q5", rng);
        testFused<D2Q9>("D2Q9", rng);
#else
        testLattice<D3Q7>("D3Q7", rng);
        testLattice<D3Q15>("D3Q15", rng);
        testLattice<D3Q19>("D3Q19", rng);
        testLattice<D3Q27>("D3Q27", rng);
        testFused<D3Q7>("D3Q7", rng);
        testFused<D3Q15>("D3Q15", rng);
        testFused<D3Q19>("D3Q19", rng);
        testFused<D3Q27>("D3Q27", rng);
#endif
        if (g_failures == 0) {
            amrex::Print() << "All forcing tests passed.\n";
        } else {
            amrex::Print() << g_failures << " forcing check(s) FAILED.\n";
        }
    }
    amrex::Finalize();
    return g_failures == 0 ? 0 : 1;
}
