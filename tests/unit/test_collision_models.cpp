// test_collision_models.cpp — BGK / TRT / MRT collision kernels and the
// rate resolver (Collision.H, CollisionParams.H, MRTBasis.H).
// Host-only, single cell, every lattice of the active DIM, random
// near-equilibrium populations and random body forces. Checks:
//   - reductions: TRT(omega, omega) = BGK, MRT(all rates omega) = BGK, MRT with
//     TRT-aligned rates = TRT, each unforced and forced (to round-off)
//   - conservation for random rates: sum f* = sum f, sum c f* = sum c f + F
//   - the deviatoric second moment of f - feq relaxes by (1 - omega+), the
//     relation that makes nu = cs2 (1/omega+ - 1/2) for every model
//   - resolver defaults (magic parameter 1/4 gives omega- = 2 - omega+),
//     errors, warnings and notes
//   - ISimulation::viscosity() = cs2 (tau - 1/2) for each model
// The MRT bases are checked at compile time (static_asserts in MRTBasis.H).

#include <AMReX.H>
#include <AMReX_FArrayBox.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include "IO/InputParser.H"
#include "LBM/Collision.H"
#include "LBM/CollisionParams.H"
#include "LBM/LatticeDescriptor.H"
#include "LBM/Macroscopic.H"
#include "Simulation/ISimulation.H"
#include "Simulation/SimulationFactory.H"

#include <algorithm>
#include <cmath>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace muphfasa;

namespace {

constexpr int D = AMREX_SPACEDIM;
using Vec = amrex::GpuArray<amrex::Real, D>;
int g_failures = 0;

void check(bool ok, const std::string& what)
{
    if (!ok) {
        amrex::Print() << "    FAIL: " << what << "\n";
        ++g_failures;
    }
}

template <typename L>
amrex::Real cdir(int q, int d)
{
    if (d == 0) { return L::cx(q); }
    if (d == 1) { return L::cy(q); }
    return mrt::cz<L>(q);
}

// Post-collision populations of one cell for model CM.
template <typename L, typename CM>
std::vector<amrex::Real> collide(const amrex::GpuArray<amrex::Real, L::Q>& f_in,
                                 const CollisionParams<L, CM>& p, bool forced, const Vec& F)
{
    const amrex::GpuArray<amrex::Real, L::Q>& f = f_in;
    const amrex::Real rho = computeDensityCell<L>(f);
    const Vec u = forced ? computeVelocityCell<L>(f, rho, F) : computeVelocityCell<L>(f, rho);
    amrex::FArrayBox fab(amrex::Box(amrex::IntVect(0), amrex::IntVect(0)), L::Q, amrex::The_Cpu_Arena());
    auto out = fab.array();
    if (forced) { collideCell<L, CM>(0, 0, 0, f, rho, u, p, GuoForce{F}, out); }
    else        { collideCell<L, CM>(0, 0, 0, f, rho, u, p, NoForce{}, out); }
    std::vector<amrex::Real> r(L::Q);
    for (int q = 0; q < L::Q; ++q) { r[q] = out(0, 0, 0, q); }
    return r;
}

amrex::Real maxDiff(const std::vector<amrex::Real>& a, const std::vector<amrex::Real>& b)
{
    amrex::Real m = 0;
    for (std::size_t i = 0; i < a.size(); ++i) { m = std::max(m, std::abs(a[i] - b[i])); }
    return m;
}

// MRT parameters with one rate per class (shear = omega+).
template <typename L>
CollisionParams<L, MRT> mrtParams(amrex::Real omega_plus, amrex::Real omega_minus,
                                  const std::array<amrex::Real, kNumMomentClasses>* custom = nullptr)
{
    CollisionRates r;
    r.model = "MRT";
    r.omega_plus = omega_plus;
    r.omega_minus = omega_minus;
    for (int c = 0; c < kNumMomentClasses; ++c) {
        r.rate[c] = custom ? (*custom)[c]
                  : (isOddClass(static_cast<MomentClass>(c)) ? omega_minus : omega_plus);
    }
    r.rate[static_cast<int>(MomentClass::Shear)] = omega_plus;
    return makeCollisionParams<L, MRT>(r);
}

template <typename L>
void testLattice(std::mt19937& rng)
{
    amrex::Print() << "  " << L::name << "\n";
    std::uniform_real_distribution<double> uni(-1.0, 1.0);
    std::uniform_real_distribution<double> rate(0.3, 1.9);
    constexpr double tol = 1e-13;
    double worst_red = 0, worst_cons = 0, worst_pi = 0;

    for (int trial = 0; trial < 50; ++trial) {
        // near-equilibrium populations
        const amrex::Real rho0 = 1.0 + 0.05 * uni(rng);
        Vec u0, F;
        for (int d = 0; d < D; ++d) { u0[d] = 0.05 * uni(rng); F[d] = 1e-3 * uni(rng); }
        amrex::GpuArray<amrex::Real, L::Q> f;
        for (int q = 0; q < L::Q; ++q) {
            f[q] = computeEquilibriumCell<L>(rho0, u0, q) * (1.0 + 0.02 * uni(rng));
        }

        const amrex::Real wp = rate(rng), wm = rate(rng);
        const CollisionParams<L, BGK> pb{wp};
        const CollisionParams<L, TRT> pt_eq{wp, wp};
        const CollisionParams<L, TRT> pt{wp, wm};
        const auto pm_eq  = mrtParams<L>(wp, wp);
        const auto pm_trt = mrtParams<L>(wp, wm);
        std::array<amrex::Real, kNumMomentClasses> rnd{};
        for (auto& s : rnd) { s = rate(rng); }
        const auto pm_rnd = mrtParams<L>(wp, wm, &rnd);

        for (int forced = 0; forced < 2; ++forced) {
            const auto bgk = collide<L, BGK>(f, pb, forced, F);
            const auto trt_eq = collide<L, TRT>(f, pt_eq, forced, F);
            const auto mrt_eq = collide<L, MRT>(f, pm_eq, forced, F);
            const auto trt = collide<L, TRT>(f, pt, forced, F);
            const auto mrt_trt = collide<L, MRT>(f, pm_trt, forced, F);
            worst_red = std::max({worst_red, maxDiff(trt_eq, bgk), maxDiff(mrt_eq, bgk), maxDiff(mrt_trt, trt)});

            // conservation for TRT and random-rate MRT
            const auto mrt_rnd = collide<L, MRT>(f, pm_rnd, forced, F);
            for (const auto* post : {&trt, &mrt_rnd}) {
                amrex::Real dm = 0;
                Vec dj{};
                for (int q = 0; q < L::Q; ++q) {
                    dm += (*post)[q] - f[q];
                    for (int d = 0; d < D; ++d) { dj[d] += cdir<L>(q, d) * ((*post)[q] - f[q]); }
                }
                worst_cons = std::max(worst_cons, std::abs(dm));
                for (int d = 0; d < D; ++d) {
                    worst_cons = std::max(worst_cons, std::abs(dj[d] - (forced ? F[d] : 0.0)));
                }
            }

            // deviatoric second moment of the non-equilibrium part relaxes by (1 - omega+)
            if (!forced) {
                const amrex::Real rho = computeDensityCell<L>(f);
                const Vec u = computeVelocityCell<L>(f, rho);
                for (const auto* post : {&trt, &mrt_rnd}) {
                    amrex::Real pin[3][3] = {}, pout[3][3] = {};
                    for (int q = 0; q < L::Q; ++q) {
                        const amrex::Real fneq = f[q] - computeEquilibriumCell<L>(rho, u, q);
                        const amrex::Real gneq = (*post)[q] - computeEquilibriumCell<L>(rho, u, q);
                        for (int a = 0; a < D; ++a) {
                            for (int b = 0; b < D; ++b) {
                                pin[a][b]  += cdir<L>(q, a) * cdir<L>(q, b) * fneq;
                                pout[a][b] += cdir<L>(q, a) * cdir<L>(q, b) * gneq;
                            }
                        }
                    }
                    amrex::Real trin = 0, trout = 0;
                    for (int a = 0; a < D; ++a) { trin += pin[a][a]; trout += pout[a][a]; }
                    for (int a = 0; a < D; ++a) {
                        for (int b = 0; b < D; ++b) {
                            const amrex::Real devin  = pin[a][b]  - (a == b ? trin / D : 0.0);
                            const amrex::Real devout = pout[a][b] - (a == b ? trout / D : 0.0);
                            worst_pi = std::max(worst_pi, std::abs(devout - (1.0 - wp) * devin));
                        }
                    }
                }
            }
        }
    }
    amrex::Print() << "    reductions (TRT=BGK, MRT=BGK, MRT=TRT) max|diff| = " << worst_red << "\n"
                   << "    conservation max error                      = " << worst_cons << "\n"
                   << "    deviatoric stress relaxation max error      = " << worst_pi << "\n";
    check(worst_red < tol, std::string(L::name) + ": TRT/MRT do not reduce to BGK/TRT");
    check(worst_cons < tol, std::string(L::name) + ": mass or momentum not conserved");
    check(worst_pi < tol, std::string(L::name) + ": deviatoric stress does not relax with omega+");
}

void testResolver()
{
    amrex::Print() << "  rate resolver\n";
    const std::string lat = D == 2 ? "D2Q9" : "D3Q19";
    auto resolve = [&] (CollisionInputs in, amrex::Real tau, RateReport& rep) {
        return resolveCollisionRates(in, tau, lat, rep);
    };

    {   // TRT default: magic parameter 1/4 -> omega- = 2 - omega+
        CollisionInputs in; in.model = "TRT";
        RateReport rep;
        const auto r = resolve(in, 0.8, rep);
        check(rep.errors.empty() && rep.warnings.empty(), "TRT default: unexpected messages");
        check(std::abs(r.omega_minus - (2.0 - r.omega_plus)) < 1e-14, "TRT default: omega- != 2 - omega+");
        check(r.omega_plus == 1.0 / 0.8, "omega+ must be exactly 1/tau");
        check(r.minus_source == MinusSource::Default, "TRT default: wrong omega- source");
    }
    {   // magic parameter 3/16
        CollisionInputs in; in.model = "TRT"; in.magic_param = 0.1875;
        RateReport rep;
        const auto r = resolve(in, 1.1, rep);
        check(std::abs((r.tau_plus - 0.5) * (r.tau_minus - 0.5) - 0.1875) < 1e-14, "magic parameter not honoured");
    }
    {   // omega_minus given
        CollisionInputs in; in.model = "TRT"; in.omega_minus = 1.3;
        RateReport rep;
        const auto r = resolve(in, 0.8, rep);
        check(rep.errors.empty() && r.omega_minus == 1.3, "omega_minus not honoured");
    }
    auto expectError = [&] (CollisionInputs in, amrex::Real tau, const std::string& what) {
        RateReport rep;
        resolve(in, tau, rep);
        check(!rep.errors.empty(), "expected an error: " + what);
    };
    {
        CollisionInputs in; in.model = "TRT"; in.magic_param = 0.25; in.omega_minus = 1.0;
        expectError(in, 0.8, "both magic_param and omega_minus");
        CollisionInputs b; b.model = "TRT"; b.omega_minus = 2.0;
        expectError(b, 0.8, "omega_minus = 2");
        CollisionInputs c; c.model = "TRT"; c.magic_param = 0.0;
        expectError(c, 0.8, "magic_param = 0");
        CollisionInputs d; d.model = "TRT";
        expectError(d, 0.5, "tau = 1/2");
        CollisionInputs e; e.model = "MRT"; e.bad_mrt_keys = {"lbm.mrt.s_nu"};
        expectError(e, 0.8, "lbm.mrt.s_nu");
        CollisionInputs g; g.model = "MRT"; g.bad_mrt_keys = {"lbm.mrt.s_bogus"};
        expectError(g, 0.8, "unknown lbm.mrt key");
        CollisionInputs h; h.model = "MRT"; h.mrt[static_cast<int>(MomentClass::Qflux)] = 2.5;
        expectError(h, 0.8, "MRT rate out of range");
        CollisionInputs k; k.model = "LBGK";
        expectError(k, 0.8, "unknown collision model");
    }
    {   // warnings and notes
        CollisionInputs in; in.model = "BGK"; in.magic_param = 0.25;
        RateReport rep;
        resolve(in, 0.8, rep);
        check(rep.errors.empty() && !rep.warnings.empty(), "TRT key under BGK should warn");

        CollisionInputs m; m.model = "MRT";
        RateReport rm;
        const auto r = resolve(m, 0.8, rm);
        check(rm.errors.empty() && !rm.notes.empty(), "all-default MRT should note it equals TRT");
        check(r.rate[static_cast<int>(MomentClass::Qflux)] == r.omega_minus &&
              r.rate[static_cast<int>(MomentClass::Bulk)] == r.omega_plus, "MRT defaults are not TRT-aligned");

        CollisionInputs z; z.model = "MRT"; z.mrt[static_cast<int>(MomentClass::Zeta)] = 1.2;
        RateReport rz;
        resolve(z, 0.8, rz);
        if (D == 2) { check(!rz.warnings.empty(), "s_zeta on D2Q9 should warn"); }
    }
    {   // odd-class note: fires when the odd rates the lattice has (q, m, t) differ
        auto oddNote = [] (const RateReport& rep) {
            for (const auto& n : rep.notes) { if (n.find("odd-class") != std::string::npos) { return true; } }
            return false;
        };
        auto mrtRates = [&] (const std::string& lattice, amrex::Real sq, std::optional<amrex::Real> sm,
                             std::optional<amrex::Real> st) {
            CollisionInputs in; in.model = "MRT";
            in.mrt[static_cast<int>(MomentClass::Qflux)] = sq;
            in.mrt[static_cast<int>(MomentClass::M)] = sm;
            in.mrt[static_cast<int>(MomentClass::T)] = st;
            RateReport rep;
            resolveCollisionRates(in, 0.8, lattice, rep);
            return rep;
        };
        if (D == 2) {
            check(!oddNote(mrtRates("D2Q9", 1.2, {}, {})), "D2Q9 has one odd class: no odd-class note");
        } else {
            check(!oddNote(mrtRates("D3Q19", 1.2, 1.2, {})), "D3Q19 s_q == s_m: no odd-class note");
            check(oddNote(mrtRates("D3Q19", 1.2, 1.5, {})), "D3Q19 s_q != s_m should note");
            check(oddNote(mrtRates("D3Q27", 1.2, 1.2, 1.8)), "D3Q27 s_t != s_q should note");
            check(!oddNote(mrtRates("D3Q27", 1.2, 1.2, 1.2)), "D3Q27 equal odd rates: no odd-class note");
        }
    }
}

// SimulationImpl::viscosity() for each model.
void testViscosity()
{
    amrex::Print() << "  ISimulation::viscosity()\n";
    {
        amrex::ParmParse pp("grid");
        pp.addarr("ncells", std::vector<int>(D, 8));
        pp.add("max_grid_size", 8);
    }
    {
        amrex::ParmParse pp("geometry");
        pp.addarr("prob_lo", std::vector<amrex::Real>(D, 0.0));
        pp.addarr("prob_hi", std::vector<amrex::Real>(D, 1.0));
    }
    {
        amrex::ParmParse pp("bc");
        pp.addarr("lo_type", std::vector<std::string>(D, "Periodic"));
        pp.addarr("hi_type", std::vector<std::string>(D, "Periodic"));
    }
    {
        amrex::ParmParse pp("units");
        pp.add("Re", 10.0);
    }
    {
        amrex::ParmParse pp("sim");
        pp.add("max_step", 1);
    }
    {
        amrex::ParmParse pp("amr");
        pp.add("plot_int", 0);
        pp.add("chk_int", 0);
    }
    for (const char* model : {"BGK", "TRT", "MRT"}) {
        {
            amrex::ParmParse pp("lbm");
            pp.add("lattice_type", std::string(D == 2 ? "D2Q9" : "D3Q19"));
            pp.add("collision_model", std::string(model));
            pp.add("tau", 0.8);
        }
        InputParser params;
        auto sim = makeSimulation(params);
        const amrex::Real cs2 = amrex::Real(1.0) / amrex::Real(3.0);
        const amrex::Real expect = cs2 * (1.0 / sim->collisionRates().omega_plus - 0.5);
        check(sim->viscosity() == expect, std::string(model) + ": viscosity() != cs2 (1/omega+ - 1/2)");
        check(std::abs(sim->viscosity() - sim->units().latticeViscosity()) < 1e-14,
              std::string(model) + ": viscosity() differs from UnitConverter::latticeViscosity()");
        check(sim->collisionRates().model == model, std::string(model) + ": wrong model in collisionRates()");
    }
}

} // namespace

int main(int argc, char* argv[])
{
    amrex::Initialize(argc, argv);
    {
        amrex::Print() << "\n=== Collision model tests (DIM=" << AMREX_SPACEDIM << ") ===\n";
        std::mt19937 rng(2024);
#if (AMREX_SPACEDIM == 2)
        testLattice<D2Q5>(rng);
        testLattice<D2Q9>(rng);
#else
        testLattice<D3Q7>(rng);
        testLattice<D3Q15>(rng);
        testLattice<D3Q19>(rng);
        testLattice<D3Q27>(rng);
#endif
        testResolver();
        testViscosity();
        if (g_failures == 0) {
            amrex::Print() << "All collision model tests passed.\n";
        } else {
            amrex::Print() << g_failures << " collision model check(s) FAILED.\n";
        }
    }
    amrex::Finalize();
    return g_failures == 0 ? 0 : 1;
}
