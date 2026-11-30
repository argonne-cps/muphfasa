// GeometryHandler.cpp — AMReX geometry and optional EB setup.
// Constructs the Geometry from ParmParse inputs, creates the BoxArray
// by chopping the domain into tiles, and builds the DistributionMapping.

#include "GeometryHandler.H"
#include "IO/InputParser.H"
#include "EBFunc.H"
#include "LBM/LatticeDescriptor.H"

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

    // init qval with cell flag
    m_qval.define(m_ba, m_dm, 1, LatticeTag::nGhost, m_EBfactory->getMultiEBCellFlagFab());

    // fill qval
    fillQ();

#else
    amrex::Abort(
        "GeometryHandler::initEB: muphfasa was built without EB support; "
        "rebuild with USE_EB=TRUE (GNUMake) or -Dmuphfasa_ENABLE_EB=ON (CMake)");
#endif
}

template <typename LatticeTag>
void GeometryHandler<LatticeTag>::buildEBFactory()
{
#ifdef AMREX_USE_EB
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_has_eb && m_ba.size() > 0,
        "buildEBFactory: call initEB() and buildBoxArray() first");

    int nghost = LatticeTag::nGhost;
    const amrex::Vector<int> ngrow{nghost, nghost, nghost};
    m_EBfactory = amrex::makeEBFabFactory(m_geom, m_ba, m_dm, ngrow, amrex::EBSupport::full);

#else
    amrex::ignore_unused(nghost);
    amrex::Abort("GeometryHandler::buildEBFactory: built without EB support");
#endif
}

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
    AMREX_ASSERT_WITH_MESSAGE(m_has_eb, "buildEBFactory: call initEB() and buildBoxArray() first");

    amrex::ReduceOps<amrex::ReduceOpSum, amrex::ReduceOpSum, amrex::ReduceOpSum> ro;
    amrex::ReduceData<amrex::Long, amrex::Long, amrex::Long> rd(ro);
    using RT = typename decltype(rd)::Type;

    auto const& flags = m_EBfactory->getMultiEBCellFlagFab();
    auto const& vfrac = m_EBfactory->getVolFrac();

    auto const& bndCentroid = m_EBfactory->getBndryCent();
    auto const& bndNormal = m_EBfactory->getBndryNormal();

    // set default qval negativ (no link)
    m_qval.setVal(kNoLink);

    for (amrex::MFIter mfi(flags, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box tileBox = mfi.tilebox();
        // skip boxes w/o cut cells
        if (amrex::FabType::singlevalued != flags[mfi].getType(tileBox)) { continue;}

        auto const& t  = flags.const_array(mfi);

        auto const& vf = vfrac.const_array(mfi);
        auto const& qv = m_qval.array(mfi);

        auto const& bc = bndCentroid.const_array(mfi);
        auto const& bn = bndNormal.const_array(mfi);

        EBWallModel wm = m_wm;
        // Only the thread of fluid node x writes (x, n) and (x + c_n, n): no races.
        ro.eval(tileBox, rd, [=] AMREX_GPU_DEVICE (amrex::IntVect iv) noexcept -> RT
        {
            // track for diag
            amrex::Long nlinks = 0, nfallback = 0, nclamp = 0;

            // define whether x is solid node and src are 
            // neighboring fluid cells. Or x is fluid node and src is solid.
            if (t(iv).isSingleValued()){

                bool linkSolid = false;
                if (ebIsSolid(vf(iv))) {
                    // links attach to fluid nodes
                    linkSolid = false;
                }
                else {
                    // links attach to solid nodes
                    linkSolid = true;
                }

                for (int n = 1; n < LatticeTag::Q; ++n) {
                    const amrex::IntVect cn{AMREX_D_DECL(LatticeTag::cx(n),
                                                         LatticeTag::cy(n),
                                                         LatticeTag::cz(n))};

                    // check src matches link (solid==solid or fluid==fluid)
                    const amrex::IntVect src = iv + cn;
                    if (ebIsSolid(vf(src)) != linkSolid) { continue; }

                    ++nlinks;

                    if (wm == EBWallModel::Halfway) {
                        qv(iv, n) = amrex::Real(0.5);
                    }
                    else if (wm == EBWallModel::Bouzidi){

                        amrex::Real q =  planeQ(linkSolid, bc, bn, iv, cn, nclamp);
                    
                        // check if interpolation will run into another solid wall
                        // at x-c. If so, fallback to halfway bounceback
                        if (q < amrex::Real(0.5)) {
                            const amrex::IntVect xinv = iv - cn;
                            if (ebIsSolid(vf(xinv))) {
                                q = amrex::Real(0.5);
                                ++nfallback;
                            }
                        }
                        qv(iv, n) = q;
                    }
                }
            }
            return {nlinks, nfallback, nclamp};
        });
    }

    auto const hv = rd.value(ro);
    amrex::Long nLinks    = amrex::get<0>(hv);
    amrex::Long nFallback = amrex::get<1>(hv);
    amrex::Long nClamp    = amrex::get<2>(hv);
    amrex::ParallelAllReduce::Sum(nLinks, amrex::ParallelContext::CommunicatorSub());
    amrex::ParallelAllReduce::Sum(nFallback, amrex::ParallelContext::CommunicatorSub());

    int numSolidCells;
    // print out EB diagnostics
    amrex::Print() << "Embedded boundary (" << ebWallModelName(m_wm) << "): "
                   << numSolidCells << " solid cells, "
                   << nLinks << " wall links";

    if (nFallback > 0 || nClamp > 0) {
        amrex::Print() << " (" << nFallback << " q < 1/2 links without a second fluid node use q=1/2)";
        amrex::Print() << " (" << nClamp << " links which fell outside q-range (0-1). reverted to q=1/2";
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
