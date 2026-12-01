// Units.cpp — Implementation of physical-to-lattice unit conversion.
// Derives dx and dt from the reference scales and lattice resolution,
// then expresses all conversions as multiplicative scale factors.

#include "Units.H"

#include <AMReX_Print.H>
#include <AMReX_Array.H>
#include <AMReX_BLassert.H>

#include <cmath>

namespace muphfasa {

namespace {
// Relative tolerance for the square lattice check.
constexpr amrex::Real kConsistencyTol = amrex::Real(1.0e-12);
}

UnitConverter::UnitConverter(amrex::Real L_ref,
                             amrex::Real U_ref,
                             amrex::Real rho_ref,
                             std::vector<int> N,
                             std::vector<amrex::Real> domLo,
                             std::vector<amrex::Real> domHi,
                             amrex::Real cs2,
                             std::optional<amrex::Real> Re,
                             std::optional<amrex::Real> nu_phys,
                             std::optional<amrex::Real> u_lat,
                             std::optional<amrex::Real> tau,
                             bool inspect_only)
    : m_L_ref(L_ref), m_U_ref(U_ref),  m_rho_ref(rho_ref), m_cs2(cs2)
{
    // calc domain resolution
    setGridResolution(N, domLo, domHi);

    // set nu_phys/Re by inputs. check only one specified
    if (nu_phys) {
        m_nu_phys = *nu_phys;
        m_Re = m_U_ref * m_L_ref / m_nu_phys;
        
        if (Re) {
                AMREX_ALWAYS_ASSERT_WITH_MESSAGE(false,
                  "UnitConverter: Both units.Re and units.nu_phys were specified."
                  "specify only one and let the other be derived.");
        }
    }
    else if (Re) {
        m_Re = *Re;
        m_nu_phys = m_U_ref * m_L_ref / m_Re;
    }
    else {
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(false,
                "UnitConverter: Neither units.Re nor units.nu_phys were specified."
                "specify one to determine physical kinetamic viscosity.");
    }

    // Define lattice velocity from inputs or default
    if (tau) {
        // Solve for the u_lat implied by the requested relaxation time:
        // nu_lat = (tau-0.5)*cs2, and nu_lat = nu_ref*u_lat/(U_ref*dx).
        const amrex::Real nu_lat_from_tau = (*tau - amrex::Real(0.5)) * cs2;
        const amrex::Real u_lat_from_tau  = nu_lat_from_tau * m_U_ref * m_dx / m_nu_phys;

        if (u_lat) {
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(false,
                "UnitConverter: lbm.u_lat and lbm.tau were both specified."
                "specify only one and let the other be derived.");
        }
        m_u_lat = u_lat_from_tau;
    } else if (u_lat) {
        m_u_lat = *u_lat;
    } else {
        m_u_lat = unit_limits::u_lat_default;
    }

    // set time converstion
    m_dt     = m_u_lat * m_dx / m_U_ref;

    // set lattice viscosity
    m_nu_lat = m_nu_phys * m_dt / (m_dx * m_dx);

    // set tau
    m_tau = 0.5 + m_nu_lat / m_cs2;

    // diagnostic callers check the limits and report on them themselves
    if (inspect_only) { return; }

    // warn if tau or u_lat close to stability bounds
    if ((m_tau > unit_limits::tau_ideal_hi) || (m_tau < unit_limits::tau_ideal_lo)){
    amrex::Print() << "Warning: the value of tau: " << m_tau <<
                      " is outside ideal range of 0.6 < tau < 1.5\n";

    }
    if (m_u_lat > unit_limits::u_lat_ideal_hi) {
    amrex::Print() << "Warning: the value of u_lat: " << m_u_lat <<
                      " is close to violating low Mach number constraint\n";

    }

    // confirm stability
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE((m_tau > unit_limits::tau_hard_lo) &&
                                     (m_tau < unit_limits::tau_hard_hi),
                "tau is not within the stability range 0.5 < tau < 2.0."
                "Alter lbm.tau or lbm.u_lat to fix.");

    AMREX_ALWAYS_ASSERT_WITH_MESSAGE((m_u_lat < unit_limits::u_lat_hard_hi),
                "u_lat does not satisfy low Mach number limit"
                "Alter lbm.u_lat to fix.");

    
    // Print Unit settings
    amrex::Print() << "Physical Inputs:" << std::endl
                   << "Re: " << reynoldsNumber() << std::endl 
                   << "U_phys: " << m_U_ref << std::endl
                   << "L_phys: " << m_L_ref << std::endl
                   << "nu_phys: " << m_nu_phys << std::endl
                   << "L_domain: " << m_L_dom << std::endl
    
                   << "Starting Simulation with Lattice Units:" << std::endl
                   << "Ngrid: " << m_N_grid << std::endl
                   << "U_lat: " << m_u_lat << std::endl
                   << "L_lat: " << toLatticeLength(m_L_ref) << std::endl
                   << "nu_lat: " << m_nu_lat << std::endl
                   << "tau: " << relaxationTime() << std::endl
                   << "Ma: " << machNumber() << std::endl
                   << "C_x: " << dx() << std::endl
                   << "C_t: " << dt() << std::endl;
}

void UnitConverter::setGridResolution(std::vector<int> Ncells,
                             std::vector<amrex::Real> probLo,
                             std::vector<amrex::Real> probHi) {

    // get Ncells in largest direction
    int max_N = Ncells[0];
    for (auto n : Ncells) { max_N = (n > max_N) ? n : max_N; }

    // get domain length
    std::vector<amrex::Real> domLength{AMREX_D_DECL(0., 0., 0.)};
    std::vector<amrex::Real> gridRes{AMREX_D_DECL(0., 0., 0.)};
    amrex::Real max_L = -1;
    for (int i=0; i < AMREX_SPACEDIM; ++i){
        domLength[i] = probHi[i] - probLo[i];
        max_L = (domLength[i] > max_L) ? domLength[i] : max_L;

        gridRes[i] = domLength[i] / amrex::Real(Ncells[i]);
    }

    // check lattice is square
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            std::abs(gridRes[0] - gridRes[1]) < kConsistencyTol,
                                "Lattice must be sqaure (Lx/Nx == Ly/Ny)");
#if (AMREX_SPACEDIM == 3)
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            std::abs(gridRes[0] - gridRes[2]) < kConsistencyTol,
                                "Lattice must be sqaure (Lx/Nx == Lz/Nz)");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            std::abs(gridRes[1] - gridRes[2]) < kConsistencyTol,
                                "Lattice must be sqaure (Ly/Ny == Lz/Nz)");
#endif

    // set values
    m_L_dom = max_L;
    m_N_grid = max_N;
    m_dx = max_L/amrex::Real(max_N);
}

amrex::Real UnitConverter::toLatticeLength   (amrex::Real x_phys)   const noexcept { return x_phys / m_dx; }
amrex::Real UnitConverter::toLatticeVelocity (amrex::Real u_phys)   const noexcept { return u_phys * m_dt / m_dx; }
amrex::Real UnitConverter::toLatticeTime     (amrex::Real t_phys)   const noexcept { return t_phys / m_dt; }
amrex::Real UnitConverter::toLatticeViscosity(amrex::Real nu_phys)  const noexcept { return nu_phys * m_dt / (m_dx * m_dx); }
amrex::Real UnitConverter::toLatticeAcceleration(amrex::Real a_phys) const noexcept { return a_phys * m_dt * m_dt / m_dx; }
amrex::Real UnitConverter::toLatticeEnergy(amrex::Real a_phys) const noexcept { return a_phys * (m_dt * m_dt) / (m_dx * m_dx)/ m_rho_ref; }
amrex::Real UnitConverter::toLatticeDensity    (amrex::Real rho_phys) const noexcept { return rho_phys / m_rho_ref; }

amrex::Real UnitConverter::toPhysicalLength   (amrex::Real x_lat)   const noexcept { return x_lat * m_dx; }
amrex::Real UnitConverter::toPhysicalVelocity (amrex::Real u_lat)   const noexcept { return u_lat * m_dx / m_dt; }
amrex::Real UnitConverter::toPhysicalTime     (amrex::Real t_lat)   const noexcept { return t_lat * m_dt; }
amrex::Real UnitConverter::toPhysicalViscosity(amrex::Real nu_lat)  const noexcept { return nu_lat * m_dx * m_dx / m_dt; }
amrex::Real UnitConverter::toPhysicalAcceleration(amrex::Real a_lat) const noexcept { return a_lat * m_dx / (m_dt * m_dt); }
amrex::Real UnitConverter::toPhysicalEnergy(amrex::Real a_phys) const noexcept { return a_phys * (m_dx * m_dx) / (m_dt * m_dt) * m_rho_ref; }
amrex::Real UnitConverter::toPhysicalDensity  (amrex::Real rho_lat) const noexcept { return rho_lat * m_rho_ref; }

void UnitConverter::toPhysical(amrex::MultiFab& rho, amrex::MultiFab& vel) const noexcept
{
    toPhysicalDensity(rho);
    toPhysicalVelocity(vel);
}

void UnitConverter::toPhysicalDensity(amrex::MultiFab& rho) const noexcept
{
    rho.mult(m_rho_ref, 0, rho.nComp(), rho.nGrow());
}

void UnitConverter::toPhysicalVelocity(amrex::MultiFab& vel) const noexcept
{
    vel.mult(m_dx / m_dt, 0, vel.nComp(), vel.nGrow());
}

amrex::Real UnitConverter::machNumber() const noexcept
{
    return m_u_lat / std::sqrt(m_cs2);
}

} // namespace muphfasa
