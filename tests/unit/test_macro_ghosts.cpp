// test_macro_ghosts.cpp — Ghost cells of the macroscopic fields (rho, u).
//
// updateMacroscopic() fills one ghost layer of rho/u. Outside the domain each
// face type sets the value its BC prescribes (MacroBCManager, BoundaryConditions.H):
//   NoSlip / MovingWall : rho = rho_ref, u = U_wall on the face  (g = 2V - c0)
//   Inflow              : rho zero gradient, u = U_in on the face
//   Outflow             : rho, u zero gradient                   (g = c0)
//   PressureOutlet      : rho = rho_out on the face, u linearly extrapolated (g = 2 c0 - c1)
// Edges take the face with the higher priority (walls over inflow/outlets) and
// read interior cells only: the mirror goes through the edge in both directions.
// The flow is driven (inflow, moving lid) and run a few steps so the values
// are not trivially uniform, then every outside-domain ghost cell is checked
// against these formulas, which are written out here independently.
// Two configurations cover all five types: x = Inflow/PressureOutlet with
// y = NoSlip/MovingWall, and x = Inflow/Outflow with y = NoSlip/NoSlip.
// In 3D, z is periodic.

#include <AMReX.H>
#include <AMReX_Loop.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include "IO/InputParser.H"
#include "LBM/Units.H"
#include "Simulation/ISimulation.H"
#include "Simulation/SimulationFactory.H"

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace muphfasa;

namespace {

constexpr int D = AMREX_SPACEDIM;
constexpr int kN = 12;
constexpr int kSteps = 60;
constexpr amrex::Real kUin = 0.5;     // physical, along +x
constexpr amrex::Real kUlid = 0.4;    // physical, along +x, on the y-hi wall
constexpr amrex::Real kRhoOut = 1.01; // physical, PressureOutlet density

void expect(bool ok, const std::string& what)
{
    if (!ok) { throw std::runtime_error(what); }
}

void setupInputs(const std::string& xhi, const std::string& yhi)
{
    {
        amrex::ParmParse pp("grid");
        pp.addarr("ncells", std::vector<int>(D, kN));
        pp.add("max_grid_size", 6);   // several boxes: box-to-box ghosts too
    }
    {
        amrex::ParmParse pp("sim");
        pp.add("max_step", kSteps);
        pp.add("stop_time", -1.0);
    }
    {
        amrex::ParmParse pp("lbm");
        pp.add("lattice_type", std::string(D == 2 ? "D2Q9" : "D3Q19"));
        pp.add("u_lat", 0.1);
    }
    {
        amrex::ParmParse pp("units");
        pp.add("ref_length", 1.0);
        pp.add("ref_velocity", 1.0);
        pp.add("ref_density", 1.0);
        pp.add("Re", 10.0);
    }
    {
        amrex::ParmParse pp("bc");
        std::vector<std::string> lo = {"Inflow", "NoSlip"};
        std::vector<std::string> hi = {xhi, yhi};
        if (D == 3) { lo.push_back("Periodic"); hi.push_back("Periodic"); }
        pp.addarr("lo_type", lo);
        pp.addarr("hi_type", hi);
        std::vector<amrex::Real> uin(D, 0.0), lid(D, 0.0);
        uin[0] = kUin;
        lid[0] = kUlid;
        pp.addarr("lox_Uin", uin);
        pp.addarr("hiy_Uwall", lid);
        pp.add("hix_rho", kRhoOut);
    }
    {
        amrex::ParmParse pp("geometry");
        pp.addarr("prob_lo", std::vector<amrex::Real>(D, 0.0));
        pp.addarr("prob_hi", std::vector<amrex::Real>(D, 1.0));
    }
    {
        amrex::ParmParse pp("amr");
        pp.add("plot_int", 0);
        pp.add("chk_int", 0);
    }
}

void runCase(const char* tag, const std::string& xhi, const std::string& yhi)
{
    setupInputs(xhi, yhi);
    InputParser params;
    std::unique_ptr<ISimulation> sim = makeSimulation(params);
    sim->initialize();
    for (int step = 0; step < kSteps; ++step) { sim->advance(); }
    sim->updateMacroscopic(kSteps, /*phys=*/false);   // lattice units

    const UnitConverter& u = sim->units();
    const amrex::Real uin  = u.toLatticeVelocity(kUin);
    const amrex::Real ulid = (yhi == "MovingWall") ? u.toLatticeVelocity(kUlid) : 0.0;
    const amrex::Real rref = u.toLatticeDensity(params.refDensity());
    const amrex::Real rout = u.toLatticeDensity(kRhoOut);

    const amrex::MultiFab& rho = sim->rho();
    const amrex::MultiFab& vel = sim->vel();
    expect(rho.nGrow() == 1 && vel.nGrow() == 1, "rho/vel must carry one ghost layer");
    const int lo = 0, hi = kN - 1;

    int nchecked = 0;
    amrex::Real umax = 0, maxerr = 0;
    for (amrex::MFIter mfi(rho); mfi.isValid(); ++mfi) {
        auto const r = rho.const_array(mfi);
        auto const v = vel.const_array(mfi);
        const amrex::Box gbx = mfi.fabbox();
        amrex::LoopOnCpu(gbx, [&] (int i, int j, int k)
        {
            const amrex::IntVect iv(AMREX_D_DECL(i, j, k));
            const bool outx = i < lo || i > hi;
            const bool outy = j < lo || j > hi;
            if (!outx && !outy) { return; }   // valid, box-to-box or periodic ghost

            auto R = [&] (int ii, int jj) { return r(ii, jj, k); };
            auto V = [&] (int ii, int jj, int n) { return v(ii, jj, k, n); };
            auto check = [&] (amrex::Real got, amrex::Real want, const char* what) {
                const amrex::Real err = std::abs(got - want);
                maxerr = std::max(maxerr, err);
                if (err > 1e-13) {
                    throw std::runtime_error(std::string(tag) + ": " + what + " ghost wrong at (" +
                                             std::to_string(i) + "," + std::to_string(j) + ")");
                }
                ++nchecked;
            };

            if (outy) {
                // y walls (also win at the x/y edges): mirror through the face,
                // and at the edges through x as well (an interior corner cell).
                const int jm = (j < lo) ? lo : hi;
                const int im = (i < lo) ? lo : (i > hi ? hi : i);
                const amrex::Real U0 = (j > hi) ? ulid : 0.0;   // NoSlip lo, NoSlip/MovingWall hi
                check(R(i, j), 2 * rref - R(im, jm), "wall rho");
                for (int n = 0; n < D; ++n) {
                    check(V(i, j, n), 2 * (n == 0 ? U0 : 0.0) - V(im, jm, n), "wall u");
                }
            } else if (i < lo) {
                check(R(i, j), R(lo, j), "inflow rho");
                for (int n = 0; n < D; ++n) {
                    check(V(i, j, n), 2 * (n == 0 ? uin : 0.0) - V(lo, j, n), "inflow u");
                }
            } else if (xhi == "PressureOutlet") {
                check(R(i, j), 2 * rout - R(hi, j), "pressure-outlet rho");
                for (int n = 0; n < D; ++n) {
                    check(V(i, j, n), 2 * V(hi, j, n) - V(hi - 1, j, n), "pressure-outlet u");
                }
            } else {
                check(R(i, j), R(hi, j), "outflow rho");
                for (int n = 0; n < D; ++n) { check(V(i, j, n), V(hi, j, n), "outflow u"); }
            }
            for (int n = 0; n < D; ++n) { umax = std::max(umax, std::abs(V(i, j, n))); }
        });
    }
    expect(nchecked > 0, std::string(tag) + ": no outside-domain ghost cells were checked");
    expect(umax > 1e-4, std::string(tag) + ": flow too weak for a meaningful check");
    amrex::Print() << "  " << tag << ": " << nchecked << " ghost values checked, max |err| = "
                   << maxerr << "\n";
}

} // namespace

int main(int argc, char* argv[])
{
    amrex::Initialize(argc, argv);
    int rc = 0;
    {
        amrex::Print() << "\n=== Macroscopic ghost cells (DIM=" << D << ") ===\n";
        try {
            runCase("Inflow/PressureOutlet x, NoSlip/MovingWall y", "PressureOutlet", "MovingWall");
            runCase("Inflow/Outflow x, NoSlip/NoSlip y", "Outflow", "NoSlip");
            amrex::Print() << "All macroscopic ghost tests passed.\n";
        } catch (const std::exception& e) {
            amrex::Print() << "FAILED: " << e.what() << "\n";
            rc = 1;
        }
    }
    amrex::Finalize();
    return rc;
}
