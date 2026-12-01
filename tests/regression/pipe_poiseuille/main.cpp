// main.cpp — Regression test: body-force-driven Poiseuille flow
// bounded by EMBEDDED-BOUNDARY walls (the EB analogue of tests/regression/poiseuille).
//
// Geometry comes from the local EBFunc.cpp and the eb.* inputs:
//   2-D (inputs):   planar channel along x between two EB walls at
//                   y = eb.wall_lo / eb.wall_hi (periodic in x).
//   3-D (inputs3d): circular pipe of radius eb.radius along x, centred at
//                   eb.center (fluid inside the cylinder, periodic in x).
// A uniform body force (forcing.accel along x) drives the flow. In index units
// (cell centre = index + 1/2, origin at prob_lo) the steady analytic profile is
//   2-D:  u(y) = F/(2 nu) (y - a)(b - y),   U_max = F (b-a)^2 / (8 nu)
//   3-D:  u(r) = F/(4 nu) (R^2 - r^2),      U_max = F R^2 / (4 nu)
// with F = toLatticeAcceleration(forcing.accel[0]) and nu = (tau - 1/2)/3.
//
// The test runs to sim.max_step, then over FLUID nodes only (covered cells of
// sim->EBFactory().getMultiEBCellFlagFab() are skipped) measures against the analytic profile
// evaluated at the same nodes:
//   max |u_x - u_a| / U_max                                  (test.max_rel_err)
//   L2 error  sqrt(sum (u_x-u_a)^2 / sum u_a^2)               (test.l2_rel_err)
//   max transverse velocity / U_max                          (test.max_transverse)
//   flow-rate error |sum u_x - sum u_a| / |sum u_a|           (test.flow_rel_err)
// Steady state is checked through the drift of the mean u_x between the last
// two quarters of the sampled history, relative to U_max    (test.steady_tol).
// Prints PASS/FAIL per check (and a machine-readable RESULT line) and exits
// nonzero on any failure.

#include <AMReX.H>
#include <AMReX_EBCellFlag.H>
#include <AMReX_EBFabFactory.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_ParReduce.H>
#include <AMReX_Print.H>
#include <AMReX_Tuple.H>
#include <AMReX_TypeList.H>

#include "Geometry/EBClassify.H"
#include "IO/InputParser.H"
#include "Simulation/ISimulation.H"
#include "Simulation/SimulationFactory.H"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

using namespace muphfasa;

namespace {

using Real = amrex::Real;

// Analytic steady profile in index space (see file header).
struct Analytic {
    Real F = 0, nu = 0, umax = 0;
    Real a = 0, b = 0;            // 2-D: wall positions (index units)
    Real R = 0, cy = 0, cz = 0;   // 3-D: pipe radius and axis (index units)

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    Real operator()(int /*i*/, int j, int k) const noexcept {
#if (AMREX_SPACEDIM == 2)
        const Real y = Real(j) + Real(0.5);
        return F / (Real(2) * nu) * (y - a) * (b - y);
#else
        const Real dy = Real(j) + Real(0.5) - cy;
        const Real dz = Real(k) + Real(0.5) - cz;
        return F / (Real(4) * nu) * (R * R - (dy * dy + dz * dz));
#endif
    }
};

struct Stats {
    Real max_err = 0;    // max |u_x - u_a| over fluid nodes
    Real l2_err = 0;     // sqrt(sum (u_x-u_a)^2 / sum u_a^2) over fluid nodes
    Real max_trans = 0;  // max |u_transverse| over fluid nodes
    Real flow_err = 0;   // |sum u_x - sum u_a| / |sum u_a|
    Real mean_u = 0;     // mean u_x over fluid nodes (steady-state probe)
};

// Statistics over the valid cells that are not EB-covered.
// vel is in physical units (sim->vel() after updateMacroscopic); to_lat converts
// it to lattice units, the units of the analytic profile.
Stats measure(const amrex::MultiFab& vel, const amrex::EBFArrayBoxFactory& factory,
              const Analytic& an, amrex::Real to_lat)
{
    const auto& type = factory.getMultiEBCellFlagFab();
    const auto& volfrac = factory.getVolFrac();

    using namespace amrex;
    const auto vel_arrs  = vel.const_arrays();
    const auto type_arrs = type.const_arrays();
    const auto vfrac_arrs = volfrac.const_arrays();

    const auto r = ParReduce(
        TypeList<ReduceOpMax, ReduceOpSum, ReduceOpSum, ReduceOpSum, ReduceOpMax, ReduceOpSum, ReduceOpSum>{},
        TypeList<Real, Real, Real, Real, Real, Real, Real>{}, vel, IntVect(0),
        [=] AMREX_GPU_DEVICE(int b, int i, int j, int k) noexcept
            -> GpuTuple<Real, Real, Real, Real, Real, Real, Real> {
            // skip solid nodes: covered cells and cut cells with vfrac <= 1/2
            if (type_arrs[b](i, j, k).isCovered() || ebIsSolid(vfrac_arrs[b](i, j, k))) {
                return {Real(0), Real(0), Real(0), Real(0), Real(0), Real(0), Real(0)};
            }
            const Real ux = to_lat * vel_arrs[b](i, j, k, 0);
            const Real ua = an(i, j, k);
            Real trans = Real(0);
            for (int c = 1; c < AMREX_SPACEDIM; ++c) {
                trans = amrex::max(trans, amrex::Math::abs(to_lat * vel_arrs[b](i, j, k, c)));
            }
            return {amrex::Math::abs(ux - ua), (ux - ua) * (ux - ua), ua * ua,
                    ux, trans, ua, Real(1)};
        });
    Real max_err = get<0>(r), s_e2 = get<1>(r), s_a2 = get<2>(r), s_ux = get<3>(r);
    Real max_trans = get<4>(r), s_ua = get<5>(r), count = get<6>(r);
    ParallelDescriptor::ReduceRealMax(max_err);
    ParallelDescriptor::ReduceRealMax(max_trans);
    ParallelDescriptor::ReduceRealSum(s_e2);
    ParallelDescriptor::ReduceRealSum(s_a2);
    ParallelDescriptor::ReduceRealSum(s_ux);
    ParallelDescriptor::ReduceRealSum(s_ua);
    ParallelDescriptor::ReduceRealSum(count);
    Stats st;
    st.max_err   = max_err;
    st.l2_err    = (s_a2 > Real(0)) ? std::sqrt(s_e2 / s_a2) : Real(0);
    st.max_trans = max_trans;
    st.flow_err  = (s_ua != Real(0)) ? std::abs(s_ux - s_ua) / std::abs(s_ua) : Real(0);
    st.mean_u    = (count > Real(0)) ? s_ux / count : Real(0);
    return st;
}

bool report(const char* name, bool ok, const std::string& detail)
{
    amrex::Print() << (ok ? "PASS  " : "FAIL  ") << name << ": " << detail << "\n";
    return ok;
}

std::string fmt(const char* f, double a = 0, double b = 0)
{
    char buf[320];
    std::snprintf(buf, sizeof(buf), f, a, b);
    return buf;
}

} // namespace

int main(int argc, char* argv[])
{
    amrex::Initialize(argc, argv);
    int status = 0;
    {
        InputParser params;
        std::unique_ptr<ISimulation> sim = makeSimulation(params);
        sim->initialize();

        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(sim->hasEB(),
            "test_pipe_poiseuille: set geometry.use_eb = 1 and build with USE_EB=TRUE "
            "(GNUmake) or -Dmuphfasa_ENABLE_EB=ON (CMake)");

        const amrex::Geometry& geom = sim->geom();
        const Real dx = geom.CellSize(0);   // isotropic 
        const auto plo = geom.ProbLoArray();

        // EB geometry (physical units) -> index units
        Analytic an;
#if (AMREX_SPACEDIM == 2)
        {
            Real wall_lo = 0, wall_hi = 0;
            amrex::ParmParse pp("eb");
            pp.get("wall_lo", wall_lo);
            pp.get("wall_hi", wall_hi);
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(wall_lo < wall_hi,
                "test_pipe_poiseuille: eb.wall_lo < eb.wall_hi required");
            an.a = (wall_lo - plo[1]) / dx;
            an.b = (wall_hi - plo[1]) / dx;
        }
#else
        {
            Real radius = 0;
            std::vector<Real> center;
            amrex::ParmParse pp("eb");
            pp.get("radius", radius);
            pp.getarr("center", center);
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(static_cast<int>(center.size()) == AMREX_SPACEDIM,
                "test_pipe_poiseuille: eb.center needs AMREX_SPACEDIM entries");
            an.R  = radius / dx;
            an.cy = (center[1] - plo[1]) / dx;
            an.cz = (center[2] - plo[2]) / dx;
        }
#endif

        // Lattice scales: nu from tau, F from the physical acceleration
        const Real tau = sim->units().relaxationTime();
        const Real nu  = (tau - Real(0.5)) / Real(3.0);
        const auto accel = params.forcingAccel();
        const Real F = sim->units().toLatticeAcceleration(accel[0]);
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(F != Real(0.0),
            "test_pipe_poiseuille: forcing.accel x-component must be nonzero");
        for (int d = 1; d < AMREX_SPACEDIM; ++d) {
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(accel[d] == Real(0.0),
                "test_pipe_poiseuille: forcing.accel must point along x only");
        }
        an.F = F;
        an.nu = nu;
#if (AMREX_SPACEDIM == 2)
        const Real H = an.b - an.a;
        an.umax = F * H * H / (Real(8) * nu);
        amrex::Print() << "2-D EB channel: walls at y = " << an.a << " and " << an.b
                       << " (index units, H = " << H << ")\n";
#else
        an.umax = F * an.R * an.R / (Real(4) * nu);
        amrex::Print() << "3-D EB pipe: R = " << an.R << " cells, axis at (y,z) = ("
                       << an.cy << ", " << an.cz << ")\n";
#endif
        amrex::Print() << "tau=" << tau << " nu_lat=" << nu << " F_lat=" << F
                       << "  predicted U_max=" << an.umax
                       << " (Ma=" << an.umax * std::sqrt(Real(3)) << ")\n";

        Real max_rel_err = Real(1e-2), l2_rel_err = Real(1e-2);
        Real max_transverse = Real(1e-6), flow_rel_err = Real(1e-2), steady_tol = Real(1e-4);
        int sample_int = 0;
        {
            amrex::ParmParse pp("test");
            pp.query("max_rel_err", max_rel_err);
            pp.query("l2_rel_err", l2_rel_err);
            pp.query("max_transverse", max_transverse);
            pp.query("flow_rel_err", flow_rel_err);
            pp.query("steady_tol", steady_tol);
            pp.query("sample_int", sample_int);
        }
        const int max_step = params.maxStep();
        if (sample_int <= 0) { sample_int = std::max(1, max_step / 20); }

        const auto& factory = sim->EBFactory();
        const Real to_lat = sim->units().toLatticeVelocity(Real(1.0));
        std::vector<Real> probe;   // mean u_x per sample, for the steady-state check
        for (int step = 0; step <= max_step; ++step) {
            sim->advance();
            sim->writeOutput(step);
            if (step % sample_int == 0 || step == max_step) {
                sim->updateMacroscopic(step, /*phys=*/true);
                const Stats st = measure(sim->vel(), factory, an, to_lat);
                probe.push_back(st.mean_u);
                amrex::Print() << "step " << step
                               << ": max_err/U_max=" << st.max_err / an.umax
                               << " l2=" << st.l2_err
                               << " trans/U_max=" << st.max_trans / an.umax
                               << " flow_err=" << st.flow_err
                               << " mean_u/U_max=" << st.mean_u / an.umax << "\n";
            }
        }

        // ── final measurements and checks ───────────────────────────────────
        sim->updateMacroscopic(max_step, /*phys=*/true);
        const Stats st = measure(sim->vel(), factory, an, to_lat);

        // drift of the probe between the last two quarters of the history
        Real drift = Real(0);
        if (probe.size() >= 4) {
            const std::size_t n = probe.size();
            const std::size_t q = n / 4;
            Real m_last = 0, m_prev = 0;
            for (std::size_t m = n - q; m < n; ++m)         { m_last += probe[m]; }
            for (std::size_t m = n - 2 * q; m < n - q; ++m) { m_prev += probe[m]; }
            drift = std::abs(m_last / Real(q) - m_prev / Real(q)) / an.umax;
        }

        const Real max_rel = st.max_err / an.umax;
        const Real trans_rel = st.max_trans / an.umax;
        amrex::Print() << "\n--- pipe_poiseuille validation (" << AMREX_SPACEDIM << "D) ---\n"
                       << "max |u_x-u_a|/U_max = " << max_rel << " (tol " << max_rel_err << ")\n"
                       << "L2 rel error        = " << st.l2_err << " (tol " << l2_rel_err << ")\n"
                       << "max transverse/U_max = " << trans_rel << " (tol " << max_transverse << ")\n"
                       << "flow-rate rel error  = " << st.flow_err << " (tol " << flow_rel_err << ")\n"
                       << "steady-state drift   = " << drift << " (tol " << steady_tol << ")\n";
        amrex::Print() << "RESULT max_rel_err=" << max_rel
                       << " l2_rel_err=" << st.l2_err
                       << " max_transverse=" << trans_rel
                       << " flow_rel_err=" << st.flow_err
                       << " steady_drift=" << drift << "\n";

        bool ok = true;
        ok &= report("profile max error", max_rel < max_rel_err,
                     fmt("max |u_x-u_a|/U_max = %.3e (tol %.1e)", max_rel, max_rel_err));
        ok &= report("profile L2 error", st.l2_err < l2_rel_err,
                     fmt("L2 rel error = %.3e (tol %.1e)", st.l2_err, l2_rel_err));
        ok &= report("transverse velocity", trans_rel < max_transverse,
                     fmt("max |u_trans|/U_max = %.3e (tol %.1e)", trans_rel, max_transverse));
        ok &= report("flow rate", st.flow_err < flow_rel_err,
                     fmt("|sum u_x - sum u_a|/sum u_a = %.3e (tol %.1e)", st.flow_err, flow_rel_err));
        ok &= report("steady state", drift < steady_tol,
                     fmt("probe drift over last quarters = %.3e of U_max (tol %.1e)", drift, steady_tol));

        amrex::Print() << (ok ? "pipe_poiseuille PASSED\n" : "pipe_poiseuille FAILED\n");
        status = ok ? 0 : 1;
    }
    amrex::Finalize();
    return status;
}
