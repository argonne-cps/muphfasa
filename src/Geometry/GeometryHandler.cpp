// GeometryHandler.cpp — AMReX geometry and optional EB setup.
// Constructs the Geometry from ParmParse inputs, creates the BoxArray
// by chopping the domain into tiles, and builds the DistributionMapping.

#include "GeometryHandler.H"
#include "IO/InputParser.H"
#include "EBFunc.H"

#ifdef AMREX_USE_EB
#include "EBClassify.H"
#include <AMReX_EB2.H>
#include <AMReX_EBFabFactory.H>
#include <AMReX_EBCellFlag.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_Reduce.H>
#endif

#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

namespace muphfasa {

GeometryHandler::GeometryHandler(const InputParser& params)
{
    // create comp boundary 0 to n-1
    const auto n_cells = params.ncells();
    amrex::IntVect dom_hi;
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        dom_hi[d] = n_cells[d] - 1;
    }
    const amrex::Box domain(amrex::IntVect(0), dom_hi);

    // init physical boundary
    std::vector<amrex::Real> prob_lo_in = params.geometryProbLo();
    std::vector<amrex::Real> prob_hi_in = params.geometryProbHi();
    amrex::Array<amrex::Real, AMREX_SPACEDIM> prob_lo{};
    amrex::Array<amrex::Real, AMREX_SPACEDIM> prob_hi{};
    for (int dim=0; dim < AMREX_SPACEDIM; ++dim) {
        prob_lo[dim] = prob_lo_in[dim];
        prob_hi[dim] = prob_hi_in[dim];
    }

    const amrex::RealBox real_box(prob_lo, prob_hi);

    // check for periodicity
    amrex::Array<int, AMREX_SPACEDIM> is_periodic{};
    auto const bc_names = params.bcNames();
    for (int dim=0; dim < AMREX_SPACEDIM; ++dim){
        if (bc_names[2*dim] == "Periodic"){
            is_periodic[dim] = 1;
        } else {
            is_periodic[dim] = 0;
        }
        
    }

    m_geom.define(domain, real_box, amrex::CoordSys::cartesian, is_periodic);
}

void GeometryHandler::initEB()
{
#ifdef AMREX_USE_EB
    // EB2::Build keeps its own data on a global IndexSpace stack; ngrow only
    // has to cover the ghost depth requested later by buildEBFactory().
    EBFunc(EBBuilder(m_geom, /*ngrow=*/4));
    m_has_eb = true;
#else
    amrex::Abort(
        "GeometryHandler::initEB: muphfasa was built without EB support; "
        "rebuild with USE_EB=TRUE (GNUMake) or -Dmuphfasa_ENABLE_EB=ON (CMake)");
#endif
}

void GeometryHandler::buildEBFactory(int nghost)
{
#ifdef AMREX_USE_EB
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_has_eb && m_ba.size() > 0,
        "buildEBFactory: call initEB() and buildBoxArray() first");

    const amrex::Vector<int> ngrow{nghost, nghost, nghost};
    m_EBfactory = amrex::makeEBFabFactory(m_geom, m_ba, m_dm, ngrow, amrex::EBSupport::full);

    // Each rank classifies only the boxes it owns; the max-reduction makes the
    // list of fluid boxes identical on every rank. A box is fluid if any
    // valid cell has vfrac > 0.5 (center rule, EBClassify.H).
    amrex::Vector<int> has_fluid(m_ba.size(), 0);
    const auto& vfrac = m_EBfactory->getVolFrac();
    for (amrex::MFIter mfi(vfrac); mfi.isValid(); ++mfi) {
        auto const& vf = vfrac.const_array(mfi);
        const amrex::Box& vbx = mfi.validbox();

        // setup Max Reduction
        amrex::ReduceOps<amrex::ReduceOpMax> ro;
        amrex::ReduceData<amrex::Real> rd(ro);
        using RT = typename decltype(rd)::Type;

        // Find max
        ro.eval(vbx, rd, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept -> RT {
            return vf(i,j,k);
        });

        // value() returns GpuTuple; get() returns value
        amrex::Real maxvf = amrex::get<0>(rd.value(ro));

        // any volfrac over 1/2 indicates fluid
        if (!ebIsSolid(maxvf)) { has_fluid[mfi.index()] = 1; }
    }
    
    // collect is fluid flags
    amrex::ParallelDescriptor::ReduceIntMax(has_fluid.data(), static_cast<int>(has_fluid.size()));

    // collect fluid boxes
    amrex::BoxList fluid_boxes;
    for (int b = 0; b < static_cast<int>(m_ba.size()); ++b) {
        if (has_fluid[b] != 0) { fluid_boxes.push_back(m_ba[b]); }
    }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(fluid_boxes.size() > 0,
        "buildEBFactory: the embedded boundary covers the entire domain");

    const int n_removed = static_cast<int>(m_ba.size() - fluid_boxes.size());
    if (n_removed > 0) {
        amrex::Print() << "Embedded boundary: removed " << n_removed << " of " << m_ba.size()
                       << " boxes that are fully solid (vfrac <= 0.5)\n";
        m_ba = amrex::BoxArray(std::move(fluid_boxes));
        m_dm = amrex::DistributionMapping(m_ba);
        m_EBfactory = amrex::makeEBFabFactory(m_geom, m_ba, m_dm, ngrow, amrex::EBSupport::full);
    }
#else
    amrex::ignore_unused(nghost);
    amrex::Abort("GeometryHandler::buildEBFactory: built without EB support");
#endif
}

void GeometryHandler::buildBoxArray(int max_grid_size)
{
    m_ba = amrex::BoxArray(m_geom.Domain());
    m_ba.maxSize(max_grid_size);
    m_dm = amrex::DistributionMapping(m_ba);
}

amrex::RealBox GeometryHandler::physDomain() const noexcept
{
    return m_geom.ProbDomain();
}

} // namespace muphfasa
