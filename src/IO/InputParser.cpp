// InputParser.cpp — ParmParse-backed implementation of InputParser.
// Each accessor queries the AMReX ParmParse database (populated from the
// input file) and returns a typed value, applying a default if the key
// is absent.  Required keys throw if missing.

#include "InputParser.H"

#include <AMReX_BLassert.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Vector.H>

#include <vector>

namespace {

// Shared by InputParser::Uwall()/Uinflow(): reads one GpuArray<Real,SPACEDIM>
// per face from ParmParse keys `param_names`, leaving a face zero-filled if
// its key is absent. If `enforce_normal_zero` is set, aborts when a face's
// component along its own normal direction is nonzero (used by Uwall(),
// where a nonzero normal component would imply an expanding/contracting
// wall; not used by Uinflow(), where that component is expected).
amrex::GpuArray<amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>, 2 * AMREX_SPACEDIM>
readPerFaceVelocity(amrex::ParmParse& pp,
                     const std::vector<std::string>& param_names,
                     bool enforce_normal_zero,
                     bool enforce_tangent_zero)
{
    amrex::GpuArray<amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>, 2 * AMREX_SPACEDIM> U{};

    for (int dir=0; dir < 2 * AMREX_SPACEDIM; ++dir) {
        std::vector<amrex::Real> curr_U{};
        pp.queryarr(param_names[dir], curr_U);
        if (curr_U.empty()) continue; // velocity not specified for this face

        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            static_cast<int>(curr_U.size()) == AMREX_SPACEDIM,
            ("InputParser: " + param_names[dir] + " must list exactly "
             "AMREX_SPACEDIM components").c_str());

        const int normal_dim = dir / 2;
        for (int dim=0; dim < AMREX_SPACEDIM; ++dim){
            if (enforce_normal_zero && dim == normal_dim) {
                AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
                    curr_U[dim] == 0.,
                    ("InputParser: " + param_names[dir] + " has a nonzero "
                     "component along the wall normal (component " + std::to_string(dim) +
                     "), which implies an expanding/contracting wall. Only wall "
                     "velocities tangential to the face are supported for Moving walls.").c_str());
            }
            else if (enforce_tangent_zero && dim != normal_dim) {
                AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
                    curr_U[dim] == 0.,
                    ("InputParser: " + param_names[dir] + " has a nonzero "
                     "component tangent to the wall (component " + std::to_string(dim) +
                     "), which implies a moving Inflow/outflow. Only "
                     "velocities normal to the face are supported for Inflows.").c_str());

            }
            U[dir][dim] = curr_U[dim];
        }
    }

    return U;
}

} // namespace

namespace muphfasa {

InputParser::InputParser()
{
    // ParmParse reads from the file already loaded by AMReX::Initialize.
}

std::vector<int> InputParser::ncells() const
{
    amrex::ParmParse pp("grid");
    amrex::Vector<int> n(AMREX_SPACEDIM);
    pp.getarr("ncells", n, 0, AMREX_SPACEDIM);

    return n;
}

int InputParser::maxGridSize() const
{
    amrex::ParmParse pp("grid");
    int val = 64;
    pp.query("max_grid_size", val);
    return val;
}

int InputParser::maxStep() const
{
    amrex::ParmParse pp("sim");
    int val = 0;
    pp.get("max_step", val);
    return val;
}

amrex::Real InputParser::stopTime() const
{
    amrex::ParmParse pp("sim");
    amrex::Real val = -amrex::Real(1.0);
    pp.query("stop_time", val);
    return val;
}

std::string InputParser::latticeType() const
{
    amrex::ParmParse pp("lbm");
    std::string val = "D3Q19";
    pp.query("lattice_type", val);
    return val;
}

std::string InputParser::collisionModel() const
{
    amrex::ParmParse pp("lbm");
    std::string val = "BGK";
    pp.query("collision_model", val);
    return val;
}

std::optional<amrex::Real> InputParser::relaxationTime() const
{
    amrex::ParmParse pp("lbm");
    amrex::Real val{};
    if (pp.query("tau", val)) { return val; }
    return std::nullopt;
}

std::optional<amrex::Real> InputParser::latticeVelocity() const
{
    amrex::ParmParse pp("lbm");
    amrex::Real val{};
    if (pp.query("u_lat", val)) { return val; }
    return std::nullopt;
}

std::optional<amrex::Real> InputParser::reynoldsNumber() const
{
    amrex::ParmParse pp("units");
    amrex::Real val{};
    if (pp.query("Re", val)) { return val; }
    return std::nullopt;
}

amrex::Real InputParser::refLength() const
{
    amrex::ParmParse pp("units");
    amrex::Real val = amrex::Real(1.0);
    pp.query("ref_length", val);
    return val;
}

amrex::Real InputParser::refVelocity() const
{
    amrex::ParmParse pp("units");
    amrex::Real val = amrex::Real(1.0);
    pp.query("ref_velocity", val);
    return val;
}

std::optional<amrex::Real> InputParser::physViscosity() const
{
    amrex::ParmParse pp("units");
    amrex::Real val{};
    if (pp.query("nu_phys", val)) { return val; }
    return std::nullopt;
}

amrex::Real InputParser::refDensity() const
{
    amrex::ParmParse pp("units");
    amrex::Real val = amrex::Real(1.0);
    pp.query("ref_density", val);
    return val;
}

std::vector<amrex::Real> InputParser::geometryProbLo() const
{
    amrex::ParmParse pp("geometry");

    std::vector<amrex::Real> prob_lo(AMREX_SPACEDIM);
    pp.getarr("prob_lo", prob_lo, 0, AMREX_SPACEDIM);

    return prob_lo;
}

std::vector<amrex::Real> InputParser::geometryProbHi() const
{
    amrex::ParmParse pp("geometry");

    std::vector<amrex::Real> prob_hi(AMREX_SPACEDIM);
    pp.getarr("prob_hi", prob_hi, 0, AMREX_SPACEDIM);

    return prob_hi;
}

bool InputParser::useEB() const
{
    amrex::ParmParse pp("geometry");
    int val = 0;
    pp.query("use_eb", val);
    return val != 0;
}

std::string InputParser::ebWallModel() const
{
    amrex::ParmParse pp("eb");
    std::string val = "bouzidi";
    pp.query("wall_model", val);
    return val;
}

std::array<std::string, 2 * AMREX_SPACEDIM> InputParser::bcNames() const
{
    // bc.lo_type = NoSlip Inflow Periodic   (one name per direction: x [y [z]])
    // bc.hi_type = NoSlip Outflow Periodic
    amrex::ParmParse pp("bc");

    std::vector<std::string> lo, hi;
    pp.getarr("lo_type", lo);
    pp.getarr("hi_type", hi);

    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        static_cast<int>(lo.size()) == AMREX_SPACEDIM &&
        static_cast<int>(hi.size()) == AMREX_SPACEDIM,
        "InputParser::bcNames: bc.lo_type and bc.hi_type must each list "
        "exactly AMREX_SPACEDIM names (one per direction)");

    // Order matches muphfasa::faceIndex(dir, bound): [xlo, xhi, ylo, yhi,
    // zlo, zhi].
    std::array<std::string, 2 * AMREX_SPACEDIM> names{};
    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
        names[2 * dir]     = lo[dir];
        names[2 * dir + 1] = hi[dir];

        // check periodic bounds match
        if (lo[dir] == "Periodic" || hi[dir] == "Periodic"){
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(lo[dir] == hi[dir],
                "Periodic boundary types need to match at the lo and hi side");
        }
    }
    return names;
}

amrex::GpuArray<amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>, 2 * AMREX_SPACEDIM> InputParser::Uwall() const {
    amrex::ParmParse pp("bc");
    static const std::vector<std::string> param_Uwall = {"lox_Uwall", "hix_Uwall",
                                                          "loy_Uwall", "hiy_Uwall",
                                                          "loz_Uwall", "hiz_Uwall"};
    return readPerFaceVelocity(pp, param_Uwall, true, false);
}

amrex::GpuArray<amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>, 2 * AMREX_SPACEDIM> InputParser::Uinflow() const {
    amrex::ParmParse pp("bc");
    static const std::vector<std::string> param_Uin = {"lox_Uin", "hix_Uin",
                                                        "loy_Uin", "hiy_Uin",
                                                        "loz_Uin", "hiz_Uin"};
    return readPerFaceVelocity(pp, param_Uin, false, true);
}

std::array<amrex::Real, 2 * AMREX_SPACEDIM> InputParser::faceDensity() const {
    amrex::ParmParse pp("bc");
    static const char* keys[6] = {"lox_rho", "hix_rho", "loy_rho", "hiy_rho", "loz_rho", "hiz_rho"};
    std::array<amrex::Real, 2 * AMREX_SPACEDIM> rho{};
    for (int i = 0; i < 2 * AMREX_SPACEDIM; ++i) {
        rho[i] = refDensity();
        pp.query(keys[i], rho[i]);
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(rho[i] > 0., "InputParser: bc.<face>_rho must be positive");
    }
    return rho;
}

amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> InputParser::forcingAccel() const
{
    amrex::ParmParse pp("forcing");
    amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> accel{};
    std::vector<amrex::Real> vals{};
    pp.queryarr("accel", vals);
    if (vals.empty()) { return accel; } // no forcing

    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        static_cast<int>(vals.size()) == AMREX_SPACEDIM,
        "InputParser: forcing.accel must list exactly AMREX_SPACEDIM components");
    for (int d = 0; d < AMREX_SPACEDIM; ++d) { accel[d] = vals[d]; }
    return accel;
}

int InputParser::plotInterval() const
{
    amrex::ParmParse pp("amr");
    int val = 100;
    pp.query("plot_int", val);
    return val;
}

int InputParser::checkpointInterval() const
{
    amrex::ParmParse pp("amr");
    int val = 1000;
    pp.query("chk_int", val);
    return val;
}

std::string InputParser::plotfilePrefix() const
{
    amrex::ParmParse pp("amr");
    std::string val = "plt";
    pp.query("plot_file", val);
    return val;
}

std::string InputParser::checkpointPrefix() const
{
    amrex::ParmParse pp("amr");
    std::string val = "chk";
    pp.query("check_file", val);
    return val;
}

std::string InputParser::restartFile() const
{
    amrex::ParmParse pp("amr");
    std::string val;
    pp.query("restart", val);
    return val;
}

int InputParser::insituInterval() const
{
    amrex::ParmParse pp("insitu");
    int val = 0;
    pp.query("interval", val);
    return val;
}

std::string InputParser::insituActionsFile() const
{
    amrex::ParmParse pp("insitu");
    std::string val = "ascent_actions.yaml";
    pp.query("actions_file", val);
    return val;
}

std::string InputParser::insituBackend() const
{
    amrex::ParmParse pp("insitu");
    std::string val;
    pp.query("backend", val);
    return val;
}

} // namespace muphfasa
