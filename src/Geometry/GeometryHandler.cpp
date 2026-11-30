// GeometryHandler.cpp — AMReX geometry and optional EB setup.
// Constructs the Geometry from ParmParse inputs, creates the BoxArray
// by chopping the domain into tiles, and builds the DistributionMapping.

#include "GeometryHandler.H"
#include "IO/InputParser.H"
#include "EBFunc.H"
#include "LBM/LatticeDescriptor.H"

#ifdef AMREX_USE_EB
#include "EBClassify.H"
#include "LBM/BCTypes/EmbeddedBoundary.H"
#include <AMReX_EB2.H>
#include <AMReX_EBFabFactory.H>
#include <AMReX_EBCellFlag.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_Reduce.H>
#endif

#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

namespace muphfasa {

template <typename LatticeTag>
GeometryHandler<LatticeTag>::GeometryHandler(const InputParser& params)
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

    
#ifdef AMREX_USE_EB
    // define wall model
    // embedded boundary: node types (vfrac center rule) and Bouzidi q interp 
    m_wm = ebParseWallModel(params.ebWallModel());
#endif 

}

template <typename LatticeTag>
void GeometryHandler<LatticeTag>::initEB()
{
#ifdef AMREX_USE_EB
    // EB2::Build keeps its own data on a global IndexSpace stack; ngrow only
    // has to cover the ghost depth requested later by buildEBFactory().
    EBFunc(EBBuilder(m_geom, /*ngrow=*/4));
    m_has_eb = true;

    // build factory
    buildEBFactory();

    // qval: one wall fraction per lattice direction (+ the link marker in comp 0),
    // allocated on the singlevalued fabs of the factory's cell flags
    m_qval.define(m_ba, m_dm, LatticeTag::Q, LatticeTag::nGhost, m_EBfactory->getMultiEBCellFlagFab());

    // fill qval
    fillQ();

#else
    amrex::Abort(
        "GeometryHandler::initEB: muphfasa was built without EB support; "
        "rebuild with USE_EB=TRUE (GNUMake) or -Dmuphfasa_ENABLE_EB=ON (CMake)");
#endif
}

#ifdef AMREX_USE_EB
template <typename LatticeTag>
void GeometryHandler<LatticeTag>::buildEBFactory()
{
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_has_eb && m_ba.size() > 0,
        "buildEBFactory: call initEB() and buildBoxArray() first");

    const int nghost = LatticeTag::nGhost;
    const amrex::Vector<int> ngrow{nghost, nghost, nghost};
    m_EBfactory = amrex::makeEBFabFactory(m_geom, m_ba, m_dm, ngrow, amrex::EBSupport::full);
}
#endif

template <typename LatticeTag>
void GeometryHandler<LatticeTag>::buildBoxArray(int max_grid_size)
{
    m_ba = amrex::BoxArray(m_geom.Domain());
    m_ba.maxSize(max_grid_size);
    m_dm = amrex::DistributionMapping(m_ba);
}

template <typename LatticeTag>
amrex::RealBox GeometryHandler<LatticeTag>::physDomain() const noexcept
{
    return m_geom.ProbDomain();
}

#ifdef AMREX_USE_EB
template <typename LatticeTag>
void GeometryHandler<LatticeTag>::setSolid(amrex::MultiFab& mf, amrex::Real val) const
{
    const int ncomp = mf.nComp();
    const auto& flag = m_EBfactory->getMultiEBCellFlagFab();
    const auto& vfrac = m_EBfactory->getVolFrac();

    for (amrex::MFIter mfi(mf); mfi.isValid(); ++mfi) {
        // skip over fully fluid boxes
        const auto bx = mfi.validbox();
        if (amrex::FabType::regular == flag[mfi].getType(bx)) { continue;}

        auto const& t = flag.const_array(mfi);
        auto const& vf = vfrac.const_array(mfi);

        auto const& a = mf.array(mfi);
        amrex::ParallelFor(bx, ncomp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
        {
            if (t(i, j, k).isCovered()) { a(i, j, k, n) = val; }
            else if (t(i, j, k).isSingleValued() && ebIsSolid(vf(i,j,k))) { a(i, j, k, n) = val; }
        });
    }
    amrex::Gpu::streamSynchronize();
}

template <typename LatticeTag>
void GeometryHandler<LatticeTag>::fillQ()
{
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_EBfactory != nullptr, "fillQ: build the EB factory first");

    const EBLinkStats st = ebFillQ<LatticeTag>(*m_EBfactory, m_qval, m_wm);

    amrex::Print() << "Embedded boundary (" << ebWallModelName(m_wm) << "): "
                   << ebNumSolidCells(*m_EBfactory) << " solid cells, "
                   << st.nLinks << " wall links";
    if (st.nFallback > 0) {
        amrex::Print() << ", " << st.nFallback << " q < 1/2 links without a second fluid node use q = 1/2";
    }
    if (st.nClamp > 0) {
        amrex::Print() << ", " << st.nClamp << " links without a usable plane crossing use q = 1/2";
    }
    amrex::Print() << "\n";
}
#endif

#if (AMREX_SPACEDIM == 2)
template class GeometryHandler<D2Q9>;
#else
template class GeometryHandler<D3Q15>;
template class GeometryHandler<D3Q19>;
template class GeometryHandler<D3Q27>;
#endif
} // namespace muphfasa
