// main.cpp — Regression test: 2-D flow past a circular cylinder
// (embedded boundary, cut-cell geometry + Bouzidi wall treatment).
//
// Geometry and flow come from the inputs file (see inputs / inputs_re20 and
// EBFunc.cpp). Two modes, selected by test.mode:
//
//   shedding (Re = 100): runs to the vortex-shedding limit cycle, records the
//     transverse velocity v(t) at a wake probe, and checks that the shedding is
//     established, periodic (period scatter, amplitude constancy) and has a
//     Strouhal number St = f D / U inside [test.st_lo, test.st_hi].
//   steady (Re = 20, Schafer & Turek 1996 benchmark 2D-1 in inputs_re20): checks
//     that the wake has settled, that the recirculation bubble behind the cylinder is
//     closed with a length inside [test.lr_lo, test.lr_hi] (in D, from the rear of the
//     cylinder), optionally that C_D / C_L lie in [test.cd_lo, test.cd_hi] /
//     [test.cl_lo, test.cl_hi], and (test.symmetric = 1, default) that the wake is
//     mirror symmetric. With an InflowParabolic inlet it also checks the inflow column
//     against the parabola.
//
// Both modes integrate the force on the body with ebMomentumExchange
// (src/LBM/BCTypes/EmbeddedBoundary.H): the Ladd momentum-exchange sum over the
// wall links x -> s = x + c_n of c_n (f*(x,n) + f(s,opposite(n))), called on the
// populations right after advance(). C = 2 F / (rho U^2 D) with U the mean inflow
// velocity (bc.lox_Uin, or 2/3 of it for InflowParabolic). Prints PASS/FAIL per check
// and exits nonzero on failure.
//
// Optional: cylinder2d.csv_prefix=<p> writes <p>_history.csv (step, probe u/v, Cd, Cl)
// and <p>_centerline.csv (u/U along the wake centerline).

#include <AMReX.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include "LBM/BCTypes/EmbeddedBoundary.H"
#include "IO/InputParser.H"
#include "LBM/BoundaryConditions.H"
#include "LBM/LatticeDescriptor.H"
#include "Simulation/ISimulation.H"
#include "Simulation/SimulationFactory.H"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <memory>
#include <string>
#include <vector>

using namespace muphfasa;

static_assert(AMREX_SPACEDIM == 2, "test_cylinder2d is 2-D only");

namespace {

using Real = amrex::Real;

struct Sample
{
    int  step;
    Real time;
    Real u;    // probe velocity / U
    Real v;
    Real cd;
    Real cl;
};

// Bilinear interpolation of component `comp` of a cell-centered field at physical (x, y).
Real sampleAt(const amrex::MultiFab& mf, int comp, const amrex::Geometry& geom, Real x, Real y)
{
    const auto plo = geom.ProbLoArray();
    const auto dx  = geom.CellSizeArray();
    const Real sx = (x - plo[0]) / dx[0] - Real(0.5);
    const Real sy = (y - plo[1]) / dx[1] - Real(0.5);
    const int  i0 = static_cast<int>(std::floor(sx));
    const int  j0 = static_cast<int>(std::floor(sy));
    const Real wx = sx - i0;
    const Real wy = sy - j0;

    Real sum = Real(0.0);
    for (amrex::MFIter mfi(mf); mfi.isValid(); ++mfi) {
        const amrex::Box& vbx = mfi.validbox();
        auto const a = mf.const_array(mfi);
        for (int jj = 0; jj <= 1; ++jj) {
            for (int ii = 0; ii <= 1; ++ii) {
                const int i = i0 + ii;
                const int j = j0 + jj;
                if (vbx.contains(amrex::IntVect(i, j))) {
                    sum += (ii ? wx : Real(1.0) - wx) * (jj ? wy : Real(1.0) - wy) * a(i, j, 0, comp);
                }
            }
        }
    }
    amrex::ParallelDescriptor::ReduceRealSum(sum);
    return sum;
}

// Momentum-exchange force on the body, lattice units (Ladd form, see
// ebMomentumExchange in LBM/BCTypes/EmbeddedBoundary.H).
void bodyForce(const ISimulation& sim, Real& Fx, Real& Fy)
{
    const auto F = ebMomentumExchange<D2Q9>(sim.f(), sim.EBFactory(), sim.qval());
    Fx = F[0];
    Fy = F[1];
}

struct Window { std::size_t first; std::size_t last; };   // [first, last)

Window tailWindow(std::size_t n, Real discard)
{
    return {static_cast<std::size_t>(std::floor(discard * static_cast<Real>(n))), n};
}

Real mean(const std::vector<Real>& x, Window w)
{
    Real s = 0.0;
    for (std::size_t m = w.first; m < w.last; ++m) { s += x[m]; }
    return s / static_cast<Real>(w.last - w.first);
}

Real stddev(const std::vector<Real>& x, Window w)
{
    const Real mu = mean(x, w);
    Real s = 0.0;
    for (std::size_t m = w.first; m < w.last; ++m) { s += (x[m] - mu) * (x[m] - mu); }
    return std::sqrt(s / static_cast<Real>(w.last - w.first));
}

// Times (in steps) of upward zero crossings of x - mean, linearly interpolated.
std::vector<Real> upwardCrossings(const std::vector<Real>& t, const std::vector<Real>& x, Window w)
{
    const Real mu = mean(x, w);
    std::vector<Real> out;
    for (std::size_t m = w.first + 1; m < w.last; ++m) {
        const Real a = x[m - 1] - mu;
        const Real b = x[m] - mu;
        if (a < Real(0.0) && b >= Real(0.0)) {
            out.push_back(t[m - 1] + (t[m] - t[m - 1]) * (-a) / (b - a));
        }
    }
    return out;
}

// Half peak-to-peak amplitude of x over [first, last).
Real halfAmplitude(const std::vector<Real>& x, std::size_t first, std::size_t last)
{
    const auto lo = std::min_element(x.begin() + first, x.begin() + last);
    const auto hi = std::max_element(x.begin() + first, x.begin() + last);
    return Real(0.5) * (*hi - *lo);
}

bool report(const char* name, bool ok, const std::string& detail)
{
    amrex::Print() << (ok ? "PASS  " : "FAIL  ") << name << ": " << detail << "\n";
    return ok;
}

std::string fmt(const char* f, double a = 0, double b = 0, double c = 0, double d = 0)
{
    char buf[320];
    std::snprintf(buf, sizeof(buf), f, a, b, c, d);
    return buf;
}

void writeHistoryCsv(const std::string& path, const std::vector<Sample>& hist)
{
    if (!amrex::ParallelDescriptor::IOProcessor()) { return; }
    std::ofstream out(path);
    out << std::setprecision(17) << "step,time,u_probe,v_probe,cd,cl\n";
    for (const auto& s : hist) {
        out << s.step << ',' << s.time << ',' << s.u << ',' << s.v << ',' << s.cd << ',' << s.cl << '\n';
    }
}

void writeCenterlineCsv(const std::string& path, const std::vector<Real>& x, const std::vector<Real>& u)
{
    if (!amrex::ParallelDescriptor::IOProcessor()) { return; }
    std::ofstream out(path);
    out << std::setprecision(17) << "x,u_over_U\n";
    for (std::size_t m = 0; m < x.size(); ++m) { out << x[m] << ',' << u[m] << '\n'; }
}

} // namespace

int main(int argc, char* argv[])
{
    amrex::Initialize(argc, argv);
    bool all_ok = true;
    {
        InputParser params;
        std::unique_ptr<ISimulation> sim = makeSimulation(params);
        sim->initialize();

        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(sim->hasEB(),
            "test_cylinder2d: set geometry.use_eb = 1 and build with USE_EB=TRUE");

        // Geometry (physical units) and scales (lattice units)
        Real radius = 0.0;
        std::vector<Real> center;
        {
            amrex::ParmParse pp("eb");
            pp.get("radius", radius);
            pp.getarr("center", center);
        }
        const amrex::Geometry& geom = sim->geom();
        const Real dx_phys = geom.CellSize(0);
        const Real D_lat   = Real(2.0) * radius / dx_phys;
        // reference velocity: the mean inflow velocity (2/3 of the peak for a parabola)
        const bool parabolic = params.bcNames()[faceIndex(0, -1)] == "InflowParabolic";
        const Real U_in    = sim->units().toLatticeVelocity(params.Uinflow()[faceIndex(0, -1)][0]);
        const Real U_lat   = parabolic ? Real(2.0) / Real(3.0) * U_in : U_in;
        const Real nu_lat  = (sim->units().relaxationTime() - Real(0.5)) / Real(3.0);
        const Real Re      = U_lat * D_lat / nu_lat;
        // sim->vel() is in physical units after updateMacroscopic(step) (the
        // solver caches the per-step physical fields that writeOutput also uses)
        const Real U_phys    = sim->units().toPhysicalVelocity(U_lat);
        const Real U_in_phys = sim->units().toPhysicalVelocity(U_in);

        std::string mode = "shedding";
        std::vector<Real> probe_off{3.0, 0.0};
        int  every = 10;
        Real discard = 0.5;
        Real st_lo = 0.0, st_hi = 1.0, lr_lo = 0.0, lr_hi = 1.0e9;
        Real cd_lo = 0.0, cd_hi = 0.0, cl_lo = 0.0, cl_hi = 0.0;   // hi <= lo: not checked
        bool symmetric = true;
        Real inflow_tol = 0.02;
        std::string csv_prefix;
        {
            amrex::ParmParse pp("test");
            pp.query("mode", mode);
            pp.queryarr("probe", probe_off);
            pp.query("sample_int", every);
            pp.query("discard", discard);
            pp.query("st_lo", st_lo);
            pp.query("st_hi", st_hi);
            pp.query("lr_lo", lr_lo);
            pp.query("lr_hi", lr_hi);
            pp.query("cd_lo", cd_lo);
            pp.query("cd_hi", cd_hi);
            pp.query("cl_lo", cl_lo);
            pp.query("cl_hi", cl_hi);
            pp.query("symmetric", symmetric);
            pp.query("inflow_tol", inflow_tol);
            amrex::ParmParse pc("cylinder2d");
            pc.query("csv_prefix", csv_prefix);
        }
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(mode == "shedding" || mode == "steady",
                                         "test.mode must be shedding or steady");
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(every > 0 && probe_off.size() == 2, "bad test.sample_int / test.probe");
        const Real xp = center[0] + probe_off[0] * Real(2.0) * radius;
        const Real yp = center[1] + probe_off[1] * Real(2.0) * radius;
        const Real q_dyn = Real(0.5) * U_lat * U_lat * D_lat;   // rho = 1

        amrex::Print() << "\n--- cylinder2d (" << mode << "): D = " << D_lat << " cells, U_lat = " << U_lat
                       << ", nu_lat = " << nu_lat << ", Re = " << Re << ", "
                       << ebNumSolidCells(sim->EBFactory()) << " solid cells ---\n";

        std::vector<Sample> hist;
        auto sample = [&](int step) {
            // advance() leaves rho/vel stale; refresh them (physical units) for this step.
            sim->updateMacroscopic(step, /*phys=*/true);
            Sample s;
            s.step = step;
            s.time = sim->time();
            s.u = sampleAt(sim->vel(), 0, geom, xp, yp) / U_phys;
            s.v = sampleAt(sim->vel(), 1, geom, xp, yp) / U_phys;
            Real Fx, Fy;
            bodyForce(*sim, Fx, Fy);
            s.cd = Fx / q_dyn;
            s.cl = Fy / q_dyn;
            hist.push_back(s);
            if (hist.size() % 100 == 1) {
                amrex::Print() << "step " << step << ": probe u/U=" << s.u << " v/U=" << s.v
                               << " Cd=" << s.cd << " Cl=" << s.cl << "\n";
            }
        };

        const int max_step = params.maxStep();
        for (int step = 0; step <= max_step; ++step) {
            sim->advance();
            sim->writeOutput(step);
            if (step % every == 0 || step == max_step) { sample(step); }
        }

        // ── Checks ──────────────────────────────────────────────────────────
        std::vector<Real> t, u, v, cd, cl;
        for (const auto& s : hist) { t.push_back(s.time); u.push_back(s.u); v.push_back(s.v); cd.push_back(s.cd); cl.push_back(s.cl); }
        const Window w = tailWindow(hist.size(), discard);

        amrex::Print() << "\n--- cylinder2d validation ---\n";

        bool finite = true;
        for (const auto& s : hist) { finite = finite && std::isfinite(s.u) && std::isfinite(s.v) && std::isfinite(s.cd); }
        all_ok &= report("finite", finite, "probe velocity and drag are finite at every sample");

        const Real cd_mean = mean(cd, w);
        const Real cl_rms  = stddev(cl, w);
        all_ok &= report("drag sanity", cd_mean > Real(0.5) && cd_mean < Real(20.0),
                         fmt("<Cd> = %.4f (window), Cl rms = %.4f (reported, sane range 0.5-20)", cd_mean, cl_rms));

        if (mode == "shedding") {
            const Real amp = halfAmplitude(v, w.first, w.last);
            all_ok &= report("shedding established", amp > Real(0.05),
                             fmt("probe |v|/U amplitude = %.4f (need > 0.05)", amp));

            const std::vector<Real> cross = upwardCrossings(t, v, w);
            const bool enough = cross.size() >= 5;
            all_ok &= report("shedding periodic: enough periods", enough,
                             fmt("%.0f upward zero crossings in the analysis window (need >= 5)", double(cross.size())));
            if (enough) {
                std::vector<Real> periods;
                for (std::size_t m = 1; m < cross.size(); ++m) { periods.push_back(cross[m] - cross[m - 1]); }
                const Window pw{0, periods.size()};
                const Real T  = mean(periods, pw);
                const Real sT = stddev(periods, pw) / T;
                const Real St = D_lat / (U_lat * T);
                all_ok &= report("shedding periodic: period scatter", sT < Real(0.02),
                                 fmt("period %.1f steps, relative std %.4f (tol 0.02)", T, sT));

                const std::size_t mid = (w.first + w.last) / 2;
                const Real a1 = halfAmplitude(v, w.first, mid);
                const Real a2 = halfAmplitude(v, mid, w.last);
                const Real da = std::abs(a2 - a1) / a2;
                all_ok &= report("shedding periodic: amplitude constant", da < Real(0.05),
                                 fmt("amplitude %.4f then %.4f, change %.4f (tol 0.05)", a1, a2, da));

                all_ok &= report("Strouhal number", St > st_lo && St < st_hi,
                                 fmt("St = f D / U = %.4f (band %.3f - %.3f)", St, st_lo, st_hi));
            }
        } else {
            // steady wake: probe has stopped drifting (compare the two halves of the window)
            const std::size_t wmid = (w.first + w.last) / 2;
            const Real drift = std::abs(mean(u, Window{wmid, w.last}) - mean(u, Window{w.first, wmid}));
            const Real vstd  = stddev(v, w);
            const Real vmean = mean(v, w);
            if (symmetric) {
                all_ok &= report("steady wake settled", drift < Real(5e-3) && vstd < Real(1e-6),
                                 fmt("probe u/U drift between window halves %.2e (tol 5e-3), v/U std %.2e (tol 1e-6)", drift, vstd));
            } else {
                const Real vdrift = std::abs(mean(v, Window{wmid, w.last}) - mean(v, Window{w.first, wmid}));
                all_ok &= report("steady wake settled", drift < Real(5e-3) && vdrift < Real(5e-3),
                                 fmt("probe drift between window halves: u/U %.2e, v/U %.2e (tol 5e-3)", drift, vdrift));
            }
            if (symmetric) {
                all_ok &= report("steady wake symmetric", std::abs(vmean) < Real(1e-3) && std::abs(mean(cl, w)) < Real(1e-2),
                                 fmt("probe <v>/U = %.2e (tol 1e-3), <Cl> = %.2e (tol 1e-2)", vmean, mean(cl, w)));
            }

            // steady force coefficients: the last sample (the flow has settled)
            const Real cd_end = cd.back();
            const Real cl_end = cl.back();
            if (cd_hi > cd_lo) {
                all_ok &= report("drag coefficient", cd_end >= cd_lo && cd_end <= cd_hi,
                                 fmt("C_D = %.4f (band %.4f - %.4f)", cd_end, cd_lo, cd_hi));
            } else {
                amrex::Print() << "      C_D = " << cd_end << " (not checked)\n";
            }
            if (cl_hi > cl_lo) {
                all_ok &= report("lift coefficient", cl_end >= cl_lo && cl_end <= cl_hi,
                                 fmt("C_L = %.5f (band %.5f - %.5f)", cl_end, cl_lo, cl_hi));
            } else {
                amrex::Print() << "      C_L = " << cl_end << " (not checked)\n";
            }

            // recirculation length: first sign change of u/U on the centerline behind the body
            sim->updateMacroscopic(max_step, /*phys=*/true);
            std::vector<Real> xs, us;
            const Real x_rear = center[0] + radius;
            const int nx = geom.Domain().length(0);
            for (int i = 0; i < nx; ++i) {
                const Real x = geom.ProbLo(0) + (Real(i) + Real(0.5)) * dx_phys;
                xs.push_back(x);
                us.push_back(sampleAt(sim->vel(), 0, geom, x, center[1]) / U_phys);
            }
            Real Lr = -1.0;
            bool started = false;
            for (std::size_t i = 1; i < xs.size(); ++i) {
                if (xs[i] <= x_rear) { continue; }
                if (us[i] < Real(0.0)) { started = true; }
                if (started && us[i] >= Real(0.0)) {
                    Lr = (xs[i - 1] + (xs[i] - xs[i - 1]) * (-us[i - 1]) / (us[i] - us[i - 1]) - x_rear) / (Real(2.0) * radius);
                    break;
                }
            }
            all_ok &= report("recirculation bubble", Lr > lr_lo && Lr < lr_hi,
                             fmt("L_r/D = %.4f (L_r = %.5f) measured from the rear of the cylinder (band %.4f - %.4f)",
                                 Lr, Lr * Real(2.0) * radius, lr_lo, lr_hi));

            // inflow profile: the first column of cells vs the parabola at the cell centers
            if (parabolic) {
                const Real H = geom.ProbHi(1) - geom.ProbLo(1);
                const Real x0 = geom.ProbLo(0) + Real(0.5) * dx_phys;
                Real err = 0.0;
                for (int j = 0; j < geom.Domain().length(1); ++j) {
                    const Real y = geom.ProbLo(1) + (Real(j) + Real(0.5)) * dx_phys;
                    const Real s = y - geom.ProbLo(1);
                    const Real u_ex = U_in_phys * Real(4.0) * s * (H - s) / (H * H);
                    err = std::max(err, std::abs(sampleAt(sim->vel(), 0, geom, x0, y) - u_ex) / U_in_phys);
                }
                all_ok &= report("parabolic inflow", err < inflow_tol,
                                 fmt("max |u - U(y)| / U_max on the first column = %.2e (tol %.2e)", err, inflow_tol));
            }
            if (!csv_prefix.empty()) { writeCenterlineCsv(csv_prefix + "_centerline.csv", xs, us); }
        }

        if (!csv_prefix.empty()) { writeHistoryCsv(csv_prefix + "_history.csv", hist); }

        amrex::Print() << (all_ok ? "ALL CHECKS PASSED\n" : "SOME CHECKS FAILED\n");
    }
    amrex::Finalize();
    return all_ok ? 0 : 1;
}
