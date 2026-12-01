// test_eb_links.cpp — embedded-boundary node types, wall links, q storage,
// fillEB and momentum exchange for the factory + qval design
// (GeometryHandler owns the EB factory and the qval MultiCutFab; see
// src/LBM/BCTypes/EmbeddedBoundary.H). Everything here needs an EB-enabled
// build; without AMREX_USE_EB it only prints a notice.
//
// Ground truth is the factory's own vfrac: a node is solid iff
// ebIsSolid(vfrac) (vfrac <= 1/2). The generic checker (checkGeneric) runs on
// every (factory, qval, stats) triple built in this file and checks
//   * every link x -> s = x + c_n (x a valid fluid node, s solid, s anywhere
//     incl. ghosts / outside the domain) is stored exactly once in x's fab:
//     qval(x,n) in (0,1/2] at the fluid node XOR qval(s,n) in [1/2,1] at a
//     solid cut (singlevalued) cell,
//   * the ownership rule of the header (fluid-owned q < 1/2 only at a cut x
//     whose plane puts the wall in x's half and whose x2 = x - c_n is fluid;
//     fluid-owned q = 1/2 only as fallback or with a covered s; solid-owned
//     only when x does not own it) and the q values against an independent
//     evaluation of the AMReX planes,
//   * no orphan entries, comp 0 == kHasLinks iff the cell stores an entry,
//   * nLinks / nFallback / nClamp and ebNumSolidCells against brute force.
//
// Cases: tilted PlaneIF walls (exact q against the analytic crossing), the
// same planes with several boxes and periodic tangential directions,
// grid-aligned walls (plane on a cell face, BoxIF on cell faces: all q = 1/2),
// curved bodies (spheres, incl. one cut by a periodic seam), the default
// EBFunc body through the real GeometryHandler flow (exact q on straight box
// faces), fillEB on a pattern field (solid cells start as NaN, so every pulled
// solid population must be written), momentum exchange at rest, and
// full-simulation closed-box mass conservation.

#include <AMReX.H>
#include <AMReX_Config.H>
#include <AMReX_Box.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_FArrayBox.H>
#include <AMReX_Geometry.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_Loop.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include "Geometry/EBClassify.H"
#include "Geometry/GeometryHandler.H"
#include "IO/InputParser.H"
#include "LBM/BCTypes/EmbeddedBoundary.H"
#include "LBM/LatticeDescriptor.H"
#include "Simulation/ISimulation.H"
#include "Simulation/SimulationFactory.H"

#ifdef AMREX_USE_EB
#include <AMReX_EB2.H>
#include <AMReX_EB2_IF.H>
#include <AMReX_EBCellFlag.H>
#include <AMReX_EBFabFactory.H>
#include <AMReX_MultiCutFab.H>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace muphfasa;

#ifdef AMREX_USE_EB

using amrex::IntVect;
using amrex::Real;
using amrex::Long;
using Key = std::array<int, 4>;   // i, j, k, n

static void require(bool ok, const std::string& msg)
{
    if (!ok) { throw std::runtime_error(msg); }
}

static std::string str(const IntVect& iv)
{
    std::ostringstream os;
    os << "(" << iv[0];
    for (int d = 1; d < AMREX_SPACEDIM; ++d) { os << "," << iv[d]; }
    os << ")";
    return os.str();
}

static std::string num(Real v)
{
    std::ostringstream os;
    os.precision(15);
    os << v;
    return os.str();
}

static Key key(const IntVect& iv, int n)
{
#if (AMREX_SPACEDIM == 3)
    return {iv[0], iv[1], iv[2], n};
#else
    return {iv[0], iv[1], 0, n};
#endif
}

template <typename LT>
static IntVect cvec(int n)
{
#if (AMREX_SPACEDIM == 3)
    return IntVect{LT::cx(n), LT::cy(n), LT::cz(n)};
#else
    return IntVect{LT::cx(n), LT::cy(n)};
#endif
}

// Pops the EB2 index space pushed by a case when it goes out of scope. Declare
// it before the factory / qval / GeometryHandler so those die first.
struct PopGuard
{
    bool armed = false;
    PopGuard() = default;
    explicit PopGuard(bool a) : armed(a) {}
    PopGuard(const PopGuard&) = delete;
    PopGuard& operator=(const PopGuard&) = delete;
    ~PopGuard() { if (armed) { amrex::EB2::IndexSpace::pop(); } }
};

static amrex::Geometry makeGeometry(int N, Real prob_lo, const IntVect& periodic)
{
    amrex::RealBox rb(AMREX_D_DECL(prob_lo, prob_lo, prob_lo),
                      AMREX_D_DECL(prob_lo + 1., prob_lo + 1., prob_lo + 1.));
    amrex::Array<int, AMREX_SPACEDIM> per{};
    for (int d = 0; d < AMREX_SPACEDIM; ++d) { per[d] = periodic[d]; }
    amrex::Geometry geom;
    geom.define(amrex::Box(IntVect(0), IntVect(N - 1)), rb, amrex::CoordSys::cartesian, per);
    return geom;
}

// Map a cell back into the domain across periodic faces.
static IntVect wrapCell(const amrex::Geometry& geom, IntVect c)
{
    const amrex::Box& dom = geom.Domain();
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        if (geom.isPeriodic(d)) {
            const int L = dom.length(d);
            c[d] = dom.smallEnd(d) + (((c[d] - dom.smallEnd(d)) % L) + L) % L;
        }
    }
    return c;
}

//==============================================================================
// Host copies of one fab of the factory data and qval (no unified memory
// assumed). bc/bn/q are zero / kNoLink filled where the device fab does not
// exist (fab type not singlevalued).
//==============================================================================

template <class SRC, class FAB>
static void copyToHost(const SRC& src, FAB& dst)
{
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, src.dataPtr(), src.dataPtr() + src.size(),
                     dst.dataPtr());
}

template <typename LT>
struct HostEB
{
    amrex::Box vbx;
    amrex::EBCellFlagFab tf;
    amrex::FArrayBox vff, bcf, bnf, qf;
    bool has_q = false;

    HostEB(const amrex::EBFArrayBoxFactory& fac, const amrex::MultiCutFab& qval,
           const amrex::MFIter& mfi)
        : vbx(mfi.validbox())
    {
        const auto& flags = fac.getMultiEBCellFlagFab()[mfi];
        tf.resize(flags.box(), flags.nComp(), amrex::The_Pinned_Arena());
        copyToHost(flags, tf);
        tf.setType(flags.getType());

        const auto& vfd = fac.getVolFrac()[mfi];
        vff.resize(vfd.box(), vfd.nComp(), amrex::The_Pinned_Arena());
        copyToHost(vfd, vff);

        const amrex::Box gbx = amrex::grow(vbx, 1);
        has_q = qval.ok(mfi);
        if (has_q) {
            const auto& q = qval[mfi];
            qf.resize(q.box(), q.nComp(), amrex::The_Pinned_Arena());
            copyToHost(q, qf);
            const auto& bc = fac.getBndryCent()[mfi];
            const auto& bn = fac.getBndryNormal()[mfi];
            bcf.resize(bc.box(), bc.nComp(), amrex::The_Pinned_Arena());
            bnf.resize(bn.box(), bn.nComp(), amrex::The_Pinned_Arena());
            copyToHost(bc, bcf);
            copyToHost(bn, bnf);
        } else {
            qf.resize(gbx, LT::Q, amrex::The_Pinned_Arena());
            qf.setVal<amrex::RunOn::Host>(kNoLink);
            bcf.resize(gbx, AMREX_SPACEDIM, amrex::The_Pinned_Arena());
            bnf.resize(gbx, AMREX_SPACEDIM, amrex::The_Pinned_Arena());
            bcf.setVal<amrex::RunOn::Host>(0.0);
            bnf.setVal<amrex::RunOn::Host>(0.0);
        }
        require(tf.box().contains(gbx) && vff.box().contains(gbx) && qf.box().contains(gbx) &&
                bcf.box().contains(gbx) && bnf.box().contains(gbx),
                "HostEB: factory / qval fab does not cover valid box + 1 ghost");
    }

    amrex::Array4<amrex::EBCellFlag const> t()  const { return tf.const_array(); }
    amrex::Array4<Real const>              vf() const { return vff.const_array(); }
    amrex::Array4<Real const>              bc() const { return bcf.const_array(); }
    amrex::Array4<Real const>              bn() const { return bnf.const_array(); }
    amrex::Array4<Real const>              q()  const { return qf.const_array(); }
    bool solid(const IntVect& iv) const { return ebIsSolid(vf()(iv)); }
};

// Independent evaluation of a cell's AMReX plane n.(p - bcent) = 0 (bnorm into
// the body, cell units from the centre of `cell`): the crossing parameter t of
// p = base + t c, where base is the cell centre (from_solid = false: link from
// this fluid cell) or the fluid node one link back (from_solid = true: this is
// the solid end). NaN if the link is (nearly) tangential to the plane.
static Real planeCrossing(const amrex::Array4<Real const>& bc, const amrex::Array4<Real const>& bn,
                          const IntVect& cell, const IntVect& c, bool from_solid)
{
    Real nc = 0, nb = 0;
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        nc += bn(cell, d) * Real(c[d]);
        nb += bn(cell, d) * bc(cell, d);
    }
    if (!(nc > Real(1e-12))) { return std::numeric_limits<Real>::quiet_NaN(); }
    return from_solid ? Real(1.0) + nb / nc : nb / nc;
}

template <typename LT>
struct Link
{
    IntVect x;          // valid fluid node
    int     n;          // s = x + c_n is solid
    Real    q;
    bool    fluid_owned;
};

// All links of one fab, each found in exactly one storage slot (throws otherwise).
template <typename LT>
static std::vector<Link<LT>> collectLinks(const std::string& name, const HostEB<LT>& h)
{
    std::vector<Link<LT>> out;
    auto const q = h.q();
    amrex::LoopOnCpu(h.vbx, [&] (int i, int j, int k)
    {
        const IntVect x{AMREX_D_DECL(i, j, k)};
        amrex::ignore_unused(k);
        if (h.solid(x)) { return; }
        for (int n = 1; n < LT::Q; ++n) {
            const IntVect s = x + cvec<LT>(n);
            if (!h.solid(s)) { continue; }
            const Real ef = q(x, n);
            const Real es = q(s, n);
            const std::string where = " link x=" + str(x) + " n=" + std::to_string(n) +
                                      " s=" + str(s) + " (vfrac x=" + num(h.vf()(x)) +
                                      ", s=" + num(h.vf()(s)) + ")";
            require((ef >= Real(0.0)) != (es >= Real(0.0)),
                    name + ": link not stored exactly once (fluid entry " + num(ef) +
                    ", solid entry " + num(es) + ")" + where);
            if (ef >= Real(0.0)) {
                require(ef > Real(0.0) && ef <= Real(0.5),
                        name + ": fluid-owned q=" + num(ef) + " outside (0,1/2]" + where);
                out.push_back({x, n, ef, true});
            } else {
                require(es >= Real(0.5) && es <= Real(1.0),
                        name + ": solid-owned q=" + num(es) + " outside [1/2,1]" + where);
                require(h.t()(s).isSingleValued(),
                        name + ": solid-owned entry at a solid cell that is not a cut cell" + where);
                out.push_back({x, n, es, false});
            }
        }
    });
    return out;
}

struct GenericCounts
{
    Long nlinks = 0, nsolid = 0, nfallback = 0, nclamp = 0, nfluid_owned = 0, nsolid_owned = 0;
};

// The generic checker (see file header).
template <typename LT>
static GenericCounts checkGeneric(const std::string& name, const amrex::EBFArrayBoxFactory& fac,
                                  const amrex::MultiCutFab& qval, const EBLinkStats& st,
                                  EBWallModel wm)
{
    const bool bouzidi = (wm == EBWallModel::Bouzidi);
    GenericCounts gc;
    for (amrex::MFIter mfi(fac.getMultiEBCellFlagFab()); mfi.isValid(); ++mfi) {
        HostEB<LT> h(fac, qval, mfi);
        auto const t  = h.t();
        auto const vf = h.vf();
        auto const bc = h.bc();
        auto const bn = h.bn();
        auto const q  = h.q();
        const amrex::Box gbx = amrex::grow(h.vbx, 1);

        // ground-truth sanity: flags and vfrac agree
        amrex::LoopOnCpu(gbx, [&] (int i, int j, int k)
        {
            const IntVect iv{AMREX_D_DECL(i, j, k)};
            amrex::ignore_unused(k);
            if (t(iv).isCovered()) {
                require(vf(iv) == Real(0.0), name + ": covered cell with vfrac != 0 at " + str(iv));
            } else if (t(iv).isRegular()) {
                require(vf(iv) == Real(1.0), name + ": regular cell with vfrac != 1 at " + str(iv));
            } else {
                require(t(iv).isSingleValued(), name + ": multivalued cell at " + str(iv));
            }
            if (h.vbx.contains(iv) && h.solid(iv)) { ++gc.nsolid; }
        });

        const auto links = collectLinks<LT>(name, h);
        require(h.has_q || links.empty(),
                name + ": fab without qval storage has wall links");

        std::set<Key> stored;   // storage slots used by links
        for (const auto& L : links) {
            const IntVect c  = cvec<LT>(L.n);
            const IntVect s  = L.x + c;
            const IntVect x2 = L.x - c;
            const std::string where = " link x=" + str(L.x) + " n=" + std::to_string(L.n) +
                                      " q=" + num(L.q);
            const bool xcut = t(L.x).isSingleValued();
            const Real tx = xcut ? planeCrossing(bc, bn, L.x, c, false)
                                 : std::numeric_limits<Real>::quiet_NaN();
            const bool x_owns = bouzidi && xcut && tx > Real(0.0) && tx < Real(0.5);
            ++gc.nlinks;
            if (L.fluid_owned) {
                ++gc.nfluid_owned;
                stored.insert(key(L.x, L.n));
                if (!bouzidi) {
                    require(L.q == Real(0.5), name + ": halfway q != 1/2" + where);
                    require(!t(s).isSingleValued(),
                            name + ": halfway link stored at x although s is a cut cell" + where);
                } else if (L.q < Real(0.5)) {
                    require(x_owns, name + ": fluid-owned q < 1/2 without x's plane crossing in (0,1/2)" + where);
                    require(std::abs(L.q - tx) <= Real(1e-12),
                            name + ": fluid-owned q != x's plane crossing " + num(tx) + where);
                    require(!h.solid(x2),
                            name + ": q < 1/2 link with a solid second node x2=" + str(x2) +
                            " (fallback missing)" + where);
                } else if (x_owns) {
                    require(h.solid(x2),
                            name + ": fluid-owned q=1/2 although x's plane gives " + num(tx) +
                            " and x2 is fluid" + where);
                    ++gc.nfallback;
                } else {
                    require(t(s).isCovered(),
                            name + ": fluid-owned q=1/2 (no plane at x) although s is a cut cell" + where);
                    // clamped only if x's own plane missed; regular x / covered s is exactly 1/2
                    if (xcut) { ++gc.nclamp; }
                }
            } else {
                ++gc.nsolid_owned;
                stored.insert(key(s, L.n));
                if (!bouzidi) {
                    require(L.q == Real(0.5), name + ": halfway q != 1/2" + where);
                } else {
                    require(!x_owns, name + ": solid-owned link although x's plane crossing " +
                            num(tx) + " is in x's half" + where);
                    const Real ts = planeCrossing(bc, bn, s, c, true);
                    const bool usable = ts >= Real(0.5) && ts <= Real(1.0);
                    const Real want = usable ? ts : Real(0.5);
                    if (!usable) { ++gc.nclamp; }
                    require(std::abs(L.q - want) <= Real(1e-12),
                            name + ": solid-owned q != s's plane crossing " + num(want) + where);
                }
            }
        }
        require(stored.size() == links.size(), name + ": two links share one storage slot");

        if (!h.has_q) { continue; }
        // no orphans; comp 0 marks exactly the cells that store an entry
        amrex::LoopOnCpu(gbx, [&] (int i, int j, int k)
        {
            const IntVect iv{AMREX_D_DECL(i, j, k)};
            amrex::ignore_unused(k);
            bool has = false;
            for (int n = 1; n < LT::Q; ++n) {
                const Real e = q(iv, n);
                if (e < Real(0.0)) {
                    require(e == kNoLink, name + ": negative qval entry != kNoLink at " + str(iv));
                    continue;
                }
                has = true;
                require(stored.count(key(iv, n)) == 1,
                        name + ": orphan qval entry " + num(e) + " at " + str(iv) + " n=" +
                        std::to_string(n) + " (vfrac " + num(vf(iv)) + ", " +
                        (h.vbx.contains(iv) ? "valid" : "ghost") + ")");
            }
            require(q(iv, 0) == (has ? kHasLinks : kNoLink),
                    name + ": qval comp 0 = " + num(q(iv, 0)) + " at " + str(iv) +
                    (has ? " (cell stores entries)" : " (cell stores no entry)"));
        });
    }
    amrex::ParallelDescriptor::ReduceLongSum(gc.nlinks);
    amrex::ParallelDescriptor::ReduceLongSum(gc.nsolid);
    amrex::ParallelDescriptor::ReduceLongSum(gc.nfallback);
    amrex::ParallelDescriptor::ReduceLongSum(gc.nclamp);
    amrex::ParallelDescriptor::ReduceLongSum(gc.nfluid_owned);
    amrex::ParallelDescriptor::ReduceLongSum(gc.nsolid_owned);

    require(gc.nlinks == st.nLinks, name + ": brute-force links " + std::to_string(gc.nlinks) +
            " != stats.nLinks " + std::to_string(st.nLinks));
    require(gc.nfallback == st.nFallback, name + ": fallback links " + std::to_string(gc.nfallback) +
            " != stats.nFallback " + std::to_string(st.nFallback));
    require(gc.nclamp == st.nClamp, name + ": clamped links " + std::to_string(gc.nclamp) +
            " != stats.nClamp " + std::to_string(st.nClamp));
    const Long ns = ebNumSolidCells(fac);
    require(ns == gc.nsolid, name + ": ebNumSolidCells " + std::to_string(ns) +
            " != brute force " + std::to_string(gc.nsolid));
    return gc;
}

//==============================================================================
// fillEB on a pattern field
//==============================================================================

static Real pattern(const IntVect& c, int n)
{
#if (AMREX_SPACEDIM == 3)
    const int k = c[2];
#else
    const int k = 0;
#endif
    return Real(1.0) + Real(1e-3) * (c[0] + 7 * c[1] + 31 * k + 101 * n);
}

static bool same(Real a, Real b)
{
    return (std::isnan(a) && std::isnan(b)) || a == b;
}

// Fluid cells (valid + ghost) hold the pattern of their periodic image, solid
// cells NaN. After FillBoundary + fillEB: every link target f(s, opp n) equals
// the formula of its owner, every other value is untouched, and every pull
// source of every valid fluid cell (in or out of the domain) is finite.
template <typename LT>
static void checkFill(const std::string& name, const amrex::Geometry& geom,
                      const amrex::EBFArrayBoxFactory& fac, const amrex::MultiCutFab& qval)
{
    const auto& ba = fac.getMultiEBCellFlagFab().boxArray();
    const auto& dm = fac.getMultiEBCellFlagFab().DistributionMap();
    const Real nan = std::numeric_limits<Real>::quiet_NaN();
    amrex::MultiFab f(ba, dm, LT::Q, 1, amrex::MFInfo().SetArena(amrex::The_Pinned_Arena()));

    auto init = [&] (const HostEB<LT>& h, const IntVect& c, int n) {
        return h.solid(c) ? nan : pattern(wrapCell(geom, c), n);
    };

    for (amrex::MFIter mfi(f); mfi.isValid(); ++mfi) {
        HostEB<LT> h(fac, qval, mfi);
        auto const a = f.array(mfi);
        amrex::LoopOnCpu(mfi.fabbox(), [&] (int i, int j, int k)
        {
            const IntVect iv{AMREX_D_DECL(i, j, k)};
            amrex::ignore_unused(k);
            for (int n = 0; n < LT::Q; ++n) { a(iv, n) = init(h, iv, n); }
        });
    }

    f.FillBoundary(geom.periodicity());
    fillEB<LT>(f, fac, qval);

    Long nchecked = 0;
    for (amrex::MFIter mfi(f); mfi.isValid(); ++mfi) {
        HostEB<LT> h(fac, qval, mfi);
        auto const a = f.const_array(mfi);
        std::set<Key> targets;
        for (const auto& L : collectLinks<LT>(name, h)) {
            const IntVect c   = cvec<LT>(L.n);
            const int     opp = LT::opposite(L.n);
            const IntVect s   = L.x + c;
            const IntVect x2  = L.x - c;
            targets.insert(key(s, opp));
            const Real fx = pattern(wrapCell(geom, L.x), L.n);
            Real want;
            if (L.fluid_owned) {
                if (L.q < Real(0.5)) {
                    want = Real(2.0) * L.q * fx +
                           (Real(1.0) - Real(2.0) * L.q) * pattern(wrapCell(geom, x2), L.n);
                } else {
                    want = fx;
                }
            } else {
                const Real inv2q = Real(1.0) / (Real(2.0) * L.q);
                want = inv2q * fx + (Real(1.0) - inv2q) * pattern(wrapCell(geom, L.x), opp);
            }
            const Real got = a(s, opp);
            require(std::abs(got - want) < Real(1e-12),
                    name + ": f(s, opp n) does not match the " +
                    (L.fluid_owned ? std::string("fluid-owner") : std::string("solid-owner")) +
                    " formula on link x=" + str(L.x) + " n=" + std::to_string(L.n) + " q=" +
                    num(L.q) + ": got " + num(got) + " want " + num(want));
            ++nchecked;
        }

        amrex::LoopOnCpu(mfi.fabbox(), [&] (int i, int j, int k)
        {
            const IntVect iv{AMREX_D_DECL(i, j, k)};
            amrex::ignore_unused(k);
            for (int n = 0; n < LT::Q; ++n) {
                if (targets.count(key(iv, n))) { continue; }
                require(same(a(iv, n), init(h, iv, n)),
                        name + ": fillEB wrote a non-link value at " + str(iv) + " comp " +
                        std::to_string(n) + (h.solid(iv) ? " (solid)" : " (fluid)"));
            }
        });

        amrex::LoopOnCpu(h.vbx, [&] (int i, int j, int k)
        {
            const IntVect x{AMREX_D_DECL(i, j, k)};
            amrex::ignore_unused(k);
            if (h.solid(x)) { return; }
            for (int m = 0; m < LT::Q; ++m) {
                const IntVect src = x - cvec<LT>(m);
                require(std::isfinite(a(src, m)),
                        name + ": pull source " + str(src) + " comp " + std::to_string(m) +
                        " of fluid cell " + str(x) + " not filled after FillBoundary + fillEB");
            }
        });
    }
    amrex::ParallelDescriptor::ReduceLongSum(nchecked);
    require(nchecked > 0, name + ": fill check saw no links");
}

//==============================================================================
// Momentum exchange on a uniform at-rest field
//==============================================================================

template <typename LT>
static void checkMomentumAtRest(const std::string& name, const amrex::Geometry& geom,
                                const amrex::EBFArrayBoxFactory& fac,
                                const amrex::MultiCutFab& qval)
{
    const auto& ba = fac.getMultiEBCellFlagFab().boxArray();
    const auto& dm = fac.getMultiEBCellFlagFab().DistributionMap();
    amrex::MultiFab f(ba, dm, LT::Q, 1, amrex::MFInfo().SetArena(amrex::The_Pinned_Arena()));
    for (amrex::MFIter mfi(f); mfi.isValid(); ++mfi) {
        auto const a = f.array(mfi);
        amrex::LoopOnCpu(mfi.fabbox(), [&] (int i, int j, int k)
        {
            for (int n = 0; n < LT::Q; ++n) { a(i, j, k, n) = LT::weights(n); }
        });
    }
    f.FillBoundary(geom.periodicity());
    fillEB<LT>(f, fac, qval);
    const auto F = ebMomentumExchange<LT>(f, fac, qval);

    Real scale = 0.0;
    for (amrex::MFIter mfi(fac.getMultiEBCellFlagFab()); mfi.isValid(); ++mfi) {
        HostEB<LT> h(fac, qval, mfi);
        for (const auto& L : collectLinks<LT>(name, h)) {
            const IntVect c = cvec<LT>(L.n);
            Real cn = 0.0;
            for (int d = 0; d < AMREX_SPACEDIM; ++d) { cn += Real(c[d]) * c[d]; }
            scale += std::sqrt(cn) * Real(2.0) * LT::weights(L.n);
        }
    }
    amrex::ParallelDescriptor::ReduceRealSum(scale);
    require(scale > 0.0, name + ": zero force scale");
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        require(std::abs(F[d]) <= Real(1e-12) * scale,
                name + ": |F[" + std::to_string(d) + "]|=" + num(F[d]) +
                " exceeds 1e-12 * scale=" + num(scale));
    }
}

//==============================================================================
// Arbitrary implicit functions, built directly through EB2
//==============================================================================

struct Direct
{
    int     N        = 16;
    Real    prob_lo  = 0.0;
    IntVect periodic = IntVect(0);
    int     max_grid = 8;
    bool    extend   = false;   // eb2 extend_domain_face
    EBWallModel wm   = EBWallModel::Bouzidi;
};

using ExtraCheck = std::function<void(const amrex::Geometry&, const amrex::EBFArrayBoxFactory&,
                                      const amrex::MultiCutFab&, const GenericCounts&)>;

static std::string describe(const Direct& D)
{
    std::string s = std::string(" [") + ebWallModelName(D.wm) + ", mg " + std::to_string(D.max_grid);
    if (D.periodic != IntVect(0)) {
        s += ", periodic ";
        for (int d = 0; d < AMREX_SPACEDIM; ++d) { s += D.periodic[d] ? "1" : "0"; }
    }
    s += D.extend ? ", extend_face" : "";
    return s + "]";
}

template <typename LT, typename IF>
static std::string runDirect(const std::string& name, const IF& impf, const Direct& D,
                             const ExtraCheck& extra, bool check_fill = true)
{
    const amrex::Geometry geom = makeGeometry(D.N, D.prob_lo, D.periodic);
    amrex::EB2::Build(amrex::EB2::makeShop(impf), geom, 0, 0, 4, true, D.extend);
    PopGuard pop(true);

    amrex::BoxArray ba(geom.Domain());
    ba.maxSize(D.max_grid);
    amrex::DistributionMapping dm(ba);
    auto factory = amrex::makeEBFabFactory(geom, ba, dm, {1, 1, 1}, amrex::EBSupport::full);
    amrex::MultiCutFab qval(ba, dm, LT::Q, 1, factory->getMultiEBCellFlagFab());
    const EBLinkStats st = ebFillQ<LT>(*factory, qval, D.wm);

    const std::string full = name + describe(D);
    require(st.nLinks > 0, full + ": no wall links");
    const GenericCounts gc = checkGeneric<LT>(full, *factory, qval, st, D.wm);
    if (extra) { extra(geom, *factory, qval, gc); }
    if (check_fill) { checkFill<LT>(full, geom, *factory, qval); }

    std::ostringstream os;
    os << ba.size() << " boxes, " << gc.nsolid << " solid, " << gc.nlinks << " links ("
       << gc.nfluid_owned << " at x, " << gc.nsolid_owned << " at s), " << gc.nfallback
       << " fallback, " << gc.nclamp << " clamp";
    return os.str();
}

// Every link q equals the exact crossing of the plane n.(p - point) = 0 along
// the link, except (a) fallback links (q < 1/2 crossing, solid x2 -> q = 1/2),
// (b) with extend_domain_face, links whose solid end lies outside a
// non-periodic face (AMReX extrudes the ghost geometry there, so its plane is
// not the analytic one), (c) links whose exact crossing lies beyond the solid
// node (t > 1, only possible through vfrac roundoff for a straight wall:
// required q = 1/2 and reported). Expects at least one exactly checked link.
template <typename LT>
static void checkPlaneQ(const std::string& name, const amrex::Geometry& geom,
                        const amrex::EBFArrayBoxFactory& fac, const amrex::MultiCutFab& qval,
                        const amrex::RealArray& point, const amrex::RealArray& normal,
                        bool extend, std::string& summary)
{
    const Real dx = geom.CellSize(0);
    const auto plo = geom.ProbLoArray();
    const amrex::Box& dom = geom.Domain();
    Long nexact = 0, nfallback = 0, noutside = 0, nbeyond = 0;
    for (amrex::MFIter mfi(fac.getMultiEBCellFlagFab()); mfi.isValid(); ++mfi) {
        HostEB<LT> h(fac, qval, mfi);
        for (const auto& L : collectLinks<LT>(name, h)) {
            const IntVect c  = cvec<LT>(L.n);
            const IntVect s  = L.x + c;
            const IntVect x2 = L.x - c;
            const std::string where = " at x=" + str(L.x) + " n=" + std::to_string(L.n) +
                                      " q=" + num(L.q);
            bool s_outside = false;
            for (int d = 0; d < AMREX_SPACEDIM; ++d) {
                if (!geom.isPeriodic(d) && (s[d] < dom.smallEnd(d) || s[d] > dom.bigEnd(d))) {
                    s_outside = true;
                }
            }
            Real nc = 0.0, nump = 0.0;
            for (int d = 0; d < AMREX_SPACEDIM; ++d) {
                const Real Xd = plo[d] + (L.x[d] + Real(0.5)) * dx;
                nc   += normal[d] * c[d];
                nump += normal[d] * (point[d] - Xd);
            }
            if (extend && s_outside) { ++noutside; continue; }
            require(nc > Real(1e-12), name + ": link against the plane normal" + where);
            const Real t = nump / (dx * nc);
            if (L.fluid_owned && L.q == Real(0.5) && h.solid(x2) && t < Real(0.5)) {
                ++nfallback;
                continue;
            }
            require(t > Real(0.0), name + ": exact crossing " + num(t) + " behind the fluid node" + where);
            if (t > Real(1.0) + Real(1e-12)) {
                require(L.q == Real(0.5), name + ": crossing beyond the solid node (t=" + num(t) +
                        ") but q != 1/2" + where);
                ++nbeyond;
                continue;
            }
            require(std::abs(L.q - t) <= Real(1e-10),
                    name + ": q != exact plane crossing t=" + num(t) + where);
            ++nexact;
        }
    }
    amrex::ParallelDescriptor::ReduceLongSum(nexact);
    amrex::ParallelDescriptor::ReduceLongSum(nfallback);
    amrex::ParallelDescriptor::ReduceLongSum(noutside);
    amrex::ParallelDescriptor::ReduceLongSum(nbeyond);
    require(nexact > 0, name + ": no link checked against the exact crossing");
    summary = std::to_string(nexact) + " exact, " + std::to_string(nfallback) + " fallback, " +
              std::to_string(noutside) + " skipped (s outside, extruded), " +
              std::to_string(nbeyond) + " beyond";
}

// All links q == 1/2 (grid-aligned walls: no cut cell has a usable crossing).
template <typename LT>
static void checkAllHalf(const std::string& name, const amrex::EBFArrayBoxFactory& fac,
                         const amrex::MultiCutFab& qval)
{
    for (amrex::MFIter mfi(fac.getMultiEBCellFlagFab()); mfi.isValid(); ++mfi) {
        HostEB<LT> h(fac, qval, mfi);
        for (const auto& L : collectLinks<LT>(name, h)) {
            require(L.q == Real(0.5), name + ": grid-aligned wall link q=" + num(L.q) +
                    " != 1/2 at x=" + str(L.x) + " n=" + std::to_string(L.n));
        }
    }
}

static amrex::RealArray unit(amrex::RealArray v)
{
    Real nrm = 0.0;
    for (int d = 0; d < AMREX_SPACEDIM; ++d) { nrm += v[d] * v[d]; }
    nrm = std::sqrt(nrm);
    for (int d = 0; d < AMREX_SPACEDIM; ++d) { v[d] /= nrm; }
    return v;
}

template <typename LT>
static std::string runPlane(const std::string& name, const amrex::RealArray& point,
                            amrex::RealArray normal, const Direct& D)
{
    normal = unit(normal);
    std::string summary;
    const std::string full = "plane " + name + describe(D);
    std::string res = runDirect<LT>("plane " + name, amrex::EB2::PlaneIF(point, normal), D,
        [&] (const amrex::Geometry& geom, const amrex::EBFArrayBoxFactory& fac,
             const amrex::MultiCutFab& qval, const GenericCounts&)
        {
            if (D.wm == EBWallModel::Bouzidi) {
                checkPlaneQ<LT>(full, geom, fac, qval, point, normal, D.extend, summary);
            }
        });
    return res + (summary.empty() ? "" : "; " + summary);
}


//==============================================================================
// Default EBFunc body through the real GeometryHandler / simulation flow
//==============================================================================

// Half width of the default EBFunc body as a fraction of the domain length
// (src/Geometry/EBFunc.cpp; the domain length is 1 in all tests here).
static constexpr Real kBodyHalfFrac = Real(0.15);

// Inputs use a unit-length domain starting at prob_lo (the body [-h,h]^d spans
// the domain centre for prob_lo = -0.5, the low corner for 0). Output is
// disabled (plot_int = chk_int = 0).
static void setupEBInputs(int N, int max_grid, const std::string& lattice,
                          bool periodic = false, Real prob_lo = -0.5,
                          const std::string& wall_model = "bouzidi")
{
    {
        amrex::ParmParse pp("grid");
        pp.addarr("ncells", std::vector<int>(AMREX_SPACEDIM, N));
        pp.add("max_grid_size", max_grid);
        pp.add("n_ghost", 1);
    }
    {
        amrex::ParmParse pp("sim");
        pp.add("max_step", 50);
        pp.add("stop_time", -1.0);
    }
    {
        amrex::ParmParse pp("lbm");
        pp.add("lattice_type", lattice);
        pp.add("tau", 1.0);
    }
    {
        amrex::ParmParse pp("units");
        pp.add("ref_length", 1.0);
        pp.add("ref_velocity", 1.0);
        pp.add("Re", 1.0);
        pp.add("ref_density", 1.0);
    }
    {
        amrex::ParmParse pp("bc");
        const std::string type = periodic ? "Periodic" : "NoSlip";
        pp.addarr("lo_type", std::vector<std::string>(AMREX_SPACEDIM, type));
        pp.addarr("hi_type", std::vector<std::string>(AMREX_SPACEDIM, type));
    }
    {
        amrex::ParmParse pp("geometry");
        pp.addarr("prob_lo", std::vector<Real>(AMREX_SPACEDIM, prob_lo));
        pp.addarr("prob_hi", std::vector<Real>(AMREX_SPACEDIM, prob_lo + 1.0));
        pp.add("type", std::string("box"));
        pp.add("use_eb", 1);
    }
    {
        amrex::ParmParse pp("eb");
        pp.add("wall_model", wall_model);
    }
    {
        // A quiescent uniform state is a fixed point of the scheme, so drive
        // a flow into the walls and the body: otherwise the mass check is vacuous.
        amrex::ParmParse pp("forcing");
        std::vector<Real> accel(AMREX_SPACEDIM, 20.0);
        accel[AMREX_SPACEDIM - 1] = -10.0;
        pp.addarr("accel", accel);
    }
    {
        amrex::ParmParse pp("amr");
        pp.add("plot_int", 0);
        pp.add("chk_int", 0);
        pp.add("plot_file", std::string("plt"));
        pp.add("check_file", std::string("chk"));
    }
}

// The handler's qval must be what ebFillQ produces from its factory (also
// gives the stats, which the handler does not keep).
template <typename LT>
static EBLinkStats recomputeAndCompare(const std::string& name, const amrex::EBFArrayBoxFactory& fac,
                                       const amrex::MultiCutFab& qval, EBWallModel wm)
{
    const auto& flags = fac.getMultiEBCellFlagFab();
    amrex::MultiCutFab q2(flags.boxArray(), flags.DistributionMap(), LT::Q, 1, flags);
    const EBLinkStats st = ebFillQ<LT>(fac, q2, wm);
    for (amrex::MFIter mfi(flags); mfi.isValid(); ++mfi) {
        require(qval.ok(mfi) == q2.ok(mfi), name + ": qval allocation differs from a fresh ebFillQ");
        if (!qval.ok(mfi)) { continue; }
        HostEB<LT> a(fac, qval, mfi);
        HostEB<LT> b(fac, q2, mfi);
        const auto qa = a.q();
        const auto qb = b.q();
        amrex::LoopOnCpu(amrex::grow(mfi.validbox(), 1), [&] (int i, int j, int k)
        {
            for (int n = 0; n < LT::Q; ++n) {
                require(qa(i, j, k, n) == qb(i, j, k, n),
                        name + ": handler qval differs from a fresh ebFillQ");
            }
        });
    }
    return st;
}

// Exact wall fraction for axis links on a straight face of the default box
// body, away from the box corners/edges (there the AMReX plane of a
// multi-face cut cell is an average; checkGeneric covers those links).
// Candidate walls are the body faces at -h / +h and, across a periodic
// direction, the seam faces (the body is not periodic, so a periodic seam
// through it is a grid-aligned wall).
template <typename LT>
static Long checkBoxQ(const std::string& name, const amrex::Geometry& geom,
                      const amrex::EBFArrayBoxFactory& fac, const amrex::MultiCutFab& qval)
{
    const Real dx  = geom.CellSize(0);
    const Real plo = geom.ProbLo(0);
    const Real h   = kBodyHalfFrac;
    const Real eps = Real(1e-9);
    Long nexact = 0;
    for (amrex::MFIter mfi(fac.getMultiEBCellFlagFab()); mfi.isValid(); ++mfi) {
        HostEB<LT> heb(fac, qval, mfi);
        for (const auto& L : collectLinks<LT>(name, heb)) {
            const IntVect c = cvec<LT>(L.n);
            int d = -1;
            for (int e = 0; e < AMREX_SPACEDIM; ++e) {
                if (c[e] != 0) { if (d >= 0) { d = -2; break; } d = e; }
            }
            if (d < 0) { continue; }                  // diagonal link
            const int sigma = c[d];
            const Real X = plo + (L.x[d] + Real(0.5)) * dx;
            Real t = -1.0; bool found = false; bool seam = false;
            auto consider = [&] (Real fpos, bool is_seam) {
                const Real tc = (fpos - X) / (sigma * dx);
                if (tc > Real(0.0) && tc <= Real(1.0)) {
                    require(!found, name + ": ambiguous wall crossing on an axis link");
                    found = true; t = tc; seam = is_seam;
                }
            };
            consider(-h, false);
            consider( h, false);
            if (geom.isPeriodic(d)) {
                consider(plo,           true);
                consider(plo + Real(1), true);
            }
            const std::string where = " at x=" + str(L.x) + " n=" + std::to_string(L.n) +
                                      " q=" + num(L.q);
            auto touchesOtherFace = [&] (const IntVect& cell) {
                for (int e = 0; e < AMREX_SPACEDIM; ++e) {
                    if (e == d) { continue; }
                    const Real lo = plo + cell[e] * dx;
                    const Real hi = lo + dx;
                    if (!(lo > -h + eps && hi < h - eps)) { return true; }
                }
                return false;
            };
            if (!found) {
                // only a corner/edge cell (vfrac just above 1/2, centre inside
                // the body box) can be a fluid node without a crossing
                require(touchesOtherFace(L.x),
                        name + ": axis link with no wall crossing in (0,1]" + where);
                continue;
            }
            const IntVect x2 = L.x - c;
            if (L.fluid_owned && L.q == Real(0.5) && heb.solid(x2) && t < Real(0.5)) {
                continue;                             // fallback
            }
            if (seam) {
                require(std::abs(L.q - t) <= Real(1e-10),
                        name + ": seam link q != seam crossing " + num(t) + where);
                ++nexact;
                continue;
            }
            // straight-face condition: the cell holding the crossing does not
            // touch another box face
            const IntVect occ = (t >= Real(0.5)) ? IntVect(L.x + c) : L.x;
            if (!touchesOtherFace(occ)) {
                require(std::abs(L.q - t) <= Real(1e-10),
                        name + ": q != exact straight-face crossing t=" + num(t) + where);
                ++nexact;
            }
        }
    }
    amrex::ParallelDescriptor::ReduceLongSum(nexact);
    require(nexact > 0, name + ": no straight-face link was checked for exact q");
    return nexact;
}

template <typename LT>
static std::string runDefaultBody(const char* lattice, const std::string& name, int N,
                                  int max_grid, bool periodic, Real prob_lo,
                                  const std::string& wall_model = "bouzidi",
                                  bool momentum = false)
{
    setupEBInputs(N, max_grid, lattice, periodic, prob_lo, wall_model);
    InputParser params;
    PopGuard pop;
    GeometryHandler<LT> gh(params);
    gh.buildBoxArray(params.maxGridSize());
    gh.initEB();
    pop.armed = true;

    require(gh.hasEB(), name + ": hasEB() false after initEB()");
    require(gh.EBFactory().getMultiEBCellFlagFab().boxArray() == gh.boxArray(),
            name + ": factory not on the handler BoxArray");
    const std::string full = name + " [" + wall_model + ", mg " + std::to_string(max_grid) + "]";
    const EBLinkStats st = recomputeAndCompare<LT>(full, gh.EBFactory(), gh.qval(), gh.wallModel());
    require(st.nLinks > 0, full + ": no wall links");
    const GenericCounts gc = checkGeneric<LT>(full, gh.EBFactory(), gh.qval(), st, gh.wallModel());
    Long nexact = 0;
    if (gh.wallModel() == EBWallModel::Bouzidi) {
        nexact = checkBoxQ<LT>(full, gh.geometry(), gh.EBFactory(), gh.qval());
    }
    checkFill<LT>(full, gh.geometry(), gh.EBFactory(), gh.qval());
    if (momentum) { checkMomentumAtRest<LT>(full, gh.geometry(), gh.EBFactory(), gh.qval()); }

    std::ostringstream os;
    os << gh.boxArray().size() << " boxes, " << gc.nsolid << " solid, " << gc.nlinks
       << " links (" << gc.nfluid_owned << " at x, " << gc.nsolid_owned << " at s), "
       << gc.nfallback << " fallback, " << gc.nclamp << " clamp, " << nexact
       << " exact straight-face" << (momentum ? ", momentum at rest ~ 0" : "");
    return os.str();
}

// Fluid mass and max speed over valid cells with !ebIsSolid(vfrac), from
// pinned host copies.
static void fluidStats(const ISimulation& sim, Real& mass, Real& umax)
{
    const auto& fac = sim.EBFactory();
    const auto& ba = sim.rho().boxArray();
    const auto& dm = sim.rho().DistributionMap();
    const amrex::MFInfo pinned = amrex::MFInfo().SetArena(amrex::The_Pinned_Arena());
    amrex::MultiFab rho(ba, dm, 1, 0, pinned), vel(ba, dm, AMREX_SPACEDIM, 0, pinned),
                    vf(ba, dm, 1, 0, pinned);
    amrex::MultiFab::Copy(rho, sim.rho(), 0, 0, 1, 0);
    amrex::MultiFab::Copy(vel, sim.vel(), 0, 0, AMREX_SPACEDIM, 0);
    amrex::MultiFab::Copy(vf, fac.getVolFrac(), 0, 0, 1, 0);
    amrex::Gpu::streamSynchronize();
    mass = 0.0; umax = 0.0;
    for (amrex::MFIter mfi(rho); mfi.isValid(); ++mfi) {
        auto const r = rho.const_array(mfi);
        auto const v = vel.const_array(mfi);
        auto const f = vf.const_array(mfi);
        amrex::LoopOnCpu(mfi.validbox(), [&] (int i, int j, int k)
        {
            if (ebIsSolid(f(i, j, k))) { return; }
            mass += r(i, j, k);
            Real u2 = 0.0;
            for (int d = 0; d < AMREX_SPACEDIM; ++d) { u2 += v(i, j, k, d) * v(i, j, k, d); }
            umax = std::max(umax, std::sqrt(u2));
        });
    }
    amrex::ParallelDescriptor::ReduceRealSum(mass);
    amrex::ParallelDescriptor::ReduceRealMax(umax);
}

template <typename LT>
static std::string runEBMassTest(const std::string& name, int N, int max_grid,
                                 const std::string& lattice)
{
    setupEBInputs(N, max_grid, lattice);
    InputParser params;
    require(params.plotInterval() <= 0 && params.checkpointInterval() <= 0,
            name + ": output must be disabled");
    PopGuard pop;
    std::unique_ptr<ISimulation> sim = makeSimulation(params);
    pop.armed = true;
    sim->initialize();

    require(sim->hasEB(), name + ": hasEB() false with geometry.use_eb=1");
    const auto& fac = sim->EBFactory();
    const EBLinkStats st = recomputeAndCompare<LT>(name, fac, sim->qval(), EBWallModel::Bouzidi);
    const GenericCounts gc = checkGeneric<LT>(name, fac, sim->qval(), st, EBWallModel::Bouzidi);
    require(gc.nsolid > 0, name + ": default EBFunc produced no solid cells");
    require(gc.nlinks > 0, name + ": no wall links");

    // lattice units; distinct step indices because updateMacroscopic caches per step
    sim->updateMacroscopic(0, /*phys=*/false);
    Real m0, u0;
    fluidStats(*sim, m0, u0);
    for (int step = 0; step < 50; ++step) { sim->advance(); }
    sim->updateMacroscopic(50, /*phys=*/false);
    Real m1, umax;
    fluidStats(*sim, m1, umax);
    const Real rel = std::abs(m1 - m0) / std::abs(m0);
    require(umax > 1e-4 && std::isfinite(umax), name + ": flow did not develop (umax=" + num(umax) + ")");
    // linear Bouzidi (q != 1/2 on the cut cells of the default box) is not exactly conservative
    require(std::isfinite(m1) && rel <= 1e-7, name + ": fluid mass drift " + num(rel) +
            " (m0=" + num(m0) + " m1=" + num(m1) + ")");
    std::ostringstream os;
    os << gc.nsolid << " solid, " << gc.nlinks << " links, umax=" << umax << ", rel drift=" << rel;
    return os.str();
}

//==============================================================================
// Case runner
//==============================================================================

struct Results
{
    int pass = 0, fail = 0;
    std::vector<std::string> failures;
};

static Results g_results;

static void runCase(const std::string& label, const std::function<std::string()>& fn)
{
    try {
        const std::string info = fn();
        ++g_results.pass;
        amrex::Print() << "  [PASS] " << label << ": " << info << "\n";
    } catch (const std::exception& e) {
        ++g_results.fail;
        g_results.failures.push_back(label + ": " + e.what());
        amrex::Print() << "  [FAIL] " << label << ": " << e.what() << "\n";
    }
}

template <typename LT>
static void runAll(const char* lat)
{
    const std::string L = lat;
    const IntVect none(0);
    const IntVect all(1);
    const Real h = kBodyHalfFrac;
    const auto BZ = EBWallModel::Bouzidi;
    const auto HW = EBWallModel::Halfway;
    auto D = [] (int mg, IntVect per, bool ext, EBWallModel wm) {
        Direct d; d.max_grid = mg; d.periodic = per; d.extend = ext; d.wm = wm; return d;
    };

    amrex::Print() << "\n=== " << L << ": tilted / straight PlaneIF walls (exact q) ===\n";
#if (AMREX_SPACEDIM == 2)
    struct P { std::string name; amrex::RealArray point, normal; IntVect tang_per; };
    const std::vector<P> planes = {
        {"n=(1,0) x=0.3",       {0.3, 0.5}, {1.0, 0.0},  IntVect(0, 1)},
        {"n=(1,0) x=0.27",      {0.27, 0.5}, {1.0, 0.0}, IntVect(0, 1)},
        {"n=(1,2)/sqrt5",       {0.5, 0.5}, {1.0, 2.0},  IntVect(0, 0)},
        {"n=(-0.6,0.8)",        {0.5, 0.4}, {-0.6, 0.8}, IntVect(0, 0)},
        {"n=(3,-1)/sqrt10",     {0.53, 0.5}, {3.0, -1.0}, IntVect(0, 0)},
    };
#else
    struct P { std::string name; amrex::RealArray point, normal; IntVect tang_per; };
    const std::vector<P> planes = {
        {"n=(1,0,0) x=0.3",     {0.3, 0.5, 0.5},   {1.0, 0.0, 0.0},  IntVect(0, 1, 1)},
        {"n=(1,0,0) x=0.27",    {0.27, 0.5, 0.5},  {1.0, 0.0, 0.0},  IntVect(0, 1, 1)},
        {"n=(1,2,2)/3",         {0.5, 0.5, 0.5},   {1.0, 2.0, 2.0},  IntVect(0, 0, 0)},
        {"n=(-0.6,0.8,0)",      {0.5, 0.4, 0.5},   {-0.6, 0.8, 0.0}, IntVect(0, 0, 1)},
        {"n=(3,-1,2)/sqrt14",   {0.45, 0.55, 0.5}, {3.0, -1.0, 2.0}, IntVect(0, 0, 0)},
    };
#endif
    for (const auto& p : planes) {
        for (const bool ext : {false, true}) {
            runCase(L + " plane " + p.name + describe(D(8, none, ext, BZ)),
                    [&] { return runPlane<LT>(p.name, p.point, p.normal, D(8, none, ext, BZ)); });
        }
        runCase(L + " plane " + p.name + describe(D(8, none, false, HW)),
                [&] { return runPlane<LT>(p.name, p.point, p.normal, D(8, none, false, HW)); });
        // several boxes, owners in other boxes / ghost layers
        runCase(L + " plane " + p.name + describe(D(4, none, false, BZ)),
                [&] { return runPlane<LT>(p.name, p.point, p.normal, D(4, none, false, BZ)); });
        if (p.tang_per != none) {
            for (const int mg : {4, 8}) {
                runCase(L + " plane " + p.name + describe(D(mg, p.tang_per, false, BZ)),
                        [&] { return runPlane<LT>(p.name, p.point, p.normal, D(mg, p.tang_per, false, BZ)); });
            }
            runCase(L + " plane " + p.name + describe(D(4, p.tang_per, true, BZ)),
                    [&] { return runPlane<LT>(p.name, p.point, p.normal, D(4, p.tang_per, true, BZ)); });
        }
    }

    amrex::Print() << "\n=== " << L << ": grid-aligned walls (all q = 1/2) ===\n";
    {
        amrex::RealArray pt{AMREX_D_DECL(Real(0.25), Real(0.5), Real(0.5))};
        amrex::RealArray nx{AMREX_D_DECL(Real(1.0), Real(0.0), Real(0.0))};
        IntVect tang(1); tang[0] = 0;
        auto half = [] (const amrex::Geometry&, const amrex::EBFArrayBoxFactory& fac,
                        const amrex::MultiCutFab& qval, const GenericCounts&)
        { checkAllHalf<LT>("grid-aligned", fac, qval); };
        for (const auto& dd : {D(4, none, false, BZ), D(4, none, true, BZ), D(8, tang, false, BZ),
                               D(4, tang, true, BZ)}) {
            runCase(L + " plane on cell face x=0.25" + describe(dd), [&] {
                return runDirect<LT>("plane on cell face", amrex::EB2::PlaneIF(pt, nx), dd, half);
            });
        }
        // body cells 4..9 per direction: faces on cell faces
        amrex::RealArray lo{AMREX_D_DECL(Real(0.25), Real(0.25), Real(0.25))};
        amrex::RealArray hi{AMREX_D_DECL(Real(0.625), Real(0.625), Real(0.625))};
        for (const auto& dd : {D(4, none, false, BZ), D(8, all, false, BZ), D(16, none, true, BZ),
                               D(4, none, false, HW)}) {
            runCase(L + " BoxIF on cell faces" + describe(dd), [&] {
                return runDirect<LT>("BoxIF on cell faces", amrex::EB2::BoxIF(lo, hi, false), dd, half);
            });
        }
        // box sticking out through the low faces (cells -4..4 per direction)
        amrex::RealArray lo2{AMREX_D_DECL(Real(-0.25), Real(-0.25), Real(-0.25))};
        amrex::RealArray hi2{AMREX_D_DECL(Real(0.3125), Real(0.3125), Real(0.3125))};
        for (const auto& dd : {D(4, none, false, BZ), D(4, none, true, BZ), D(8, all, false, BZ)}) {
            runCase(L + " BoxIF through the low faces" + describe(dd), [&] {
                return runDirect<LT>("BoxIF through the low faces", amrex::EB2::BoxIF(lo2, hi2, false), dd, half);
            });
        }
    }

    amrex::Print() << "\n=== " << L << ": curved bodies (generic checks + fill) ===\n";
    {
        amrex::RealArray c1{AMREX_D_DECL(Real(0.47), Real(0.52), Real(0.5))};
        for (const auto& dd : {D(8, none, false, BZ), D(4, none, false, BZ), D(4, none, false, HW)}) {
            runCase(L + " sphere r=0.3" + describe(dd), [&] {
                return runDirect<LT>("sphere r=0.3", amrex::EB2::SphereIF(0.3, c1, false), dd, nullptr);
            });
        }
        // sphere cut by the periodic seam at x = 0 (the body is not periodic,
        // so the seam is a wall) and touching the non-periodic faces
        amrex::RealArray c2{AMREX_D_DECL(Real(0.08), Real(0.5), Real(0.5))};
        for (const auto& dd : {D(4, all, false, BZ), D(8, none, true, BZ), D(8, none, false, BZ)}) {
            runCase(L + " sphere across the x=0 face" + describe(dd), [&] {
                return runDirect<LT>("sphere across x=0", amrex::EB2::SphereIF(0.27, c2, false), dd, nullptr);
            });
        }
    }

    amrex::Print() << "\n=== " << L << ": one-cell fluid slab (fallback links) ===\n";
    {
        // fluid only for x in (6.3, 7.2) cells: cell 6 is the only fluid
        // column (vfrac 0.7), cell 7 a solid cut cell (vfrac 0.2). Links
        // 6 -> 5 cross at q = 0.2 with x2 = 7 solid (fallback -> 1/2), links
        // 6 -> 7 are owned by the solid cut cell (q = 0.7).
        const Real a = Real(6.3) / 16, b = Real(7.2) / 16;
        amrex::RealArray pa{AMREX_D_DECL(a, Real(0.5), Real(0.5))};
        amrex::RealArray pb{AMREX_D_DECL(b, Real(0.5), Real(0.5))};
        amrex::RealArray na{AMREX_D_DECL(Real(-1.0), Real(0.0), Real(0.0))};
        amrex::RealArray nb{AMREX_D_DECL(Real(1.0), Real(0.0), Real(0.0))};
        IntVect tang(1); tang[0] = 0;
        auto need_fallback = [] (const amrex::Geometry&, const amrex::EBFArrayBoxFactory&,
                                 const amrex::MultiCutFab&, const GenericCounts& gc)
        {
            require(gc.nfallback > 0 && gc.nsolid_owned > 0,
                    "slab: expected fallback and solid-owned links (got " +
                    std::to_string(gc.nfallback) + " fallback, " +
                    std::to_string(gc.nsolid_owned) + " solid-owned)");
        };
        for (const auto& dd : {D(8, none, false, BZ), D(4, tang, false, BZ), D(4, tang, false, HW)}) {
            runCase(L + " one-cell slab" + describe(dd), [&] {
                auto body = amrex::EB2::makeUnion(amrex::EB2::PlaneIF(pa, na), amrex::EB2::PlaneIF(pb, nb));
                return runDirect<LT>("one-cell slab", body, dd,
                                     dd.wm == BZ ? ExtraCheck(need_fallback) : ExtraCheck());
            });
        }
    }

    amrex::Print() << "\n=== " << L << ": default EBFunc body via GeometryHandler (h=" << h << ") ===\n";
    // N = 18: the body faces cut cells 6 and 11 with vfrac 0.3 -> solid cut
    // cells own the face links (q = 0.8)
    runCase(L + " centered body N=18, max_grid 4", [&] {
        return runDefaultBody<LT>(lat, "centered body N=18, mg 4", 18, 4, false, -0.5, "bouzidi", true); });
    runCase(L + " body at the low corner N=18, non-periodic, max_grid 5", [&] {
        return runDefaultBody<LT>(lat, "low-corner body N=18 non-periodic, mg 5", 18, 5, false, 0.0); });
    runCase(L + " centered body, one box", [&] {
        return runDefaultBody<LT>(lat, "centered body, one box", 16, 64, false, -0.5, "bouzidi", true); });
    runCase(L + " centered body, max_grid 4", [&] {
        return runDefaultBody<LT>(lat, "centered body, mg 4", 16, 4, false, -0.5, "bouzidi", true); });
    runCase(L + " centered body, max_grid 3 (seams through the body)", [&] {
        return runDefaultBody<LT>(lat, "centered body, mg 3", 16, 3, false, -0.5, "bouzidi", true); });
    runCase(L + " centered body, periodic, max_grid 5", [&] {
        return runDefaultBody<LT>(lat, "centered body periodic, mg 5", 16, 5, true, -0.5); });
    runCase(L + " centered body, halfway, max_grid 4", [&] {
        return runDefaultBody<LT>(lat, "centered body halfway, mg 4", 16, 4, false, -0.5, "halfway", true); });
    runCase(L + " body at the low corner, periodic, max_grid 4", [&] {
        return runDefaultBody<LT>(lat, "low-corner body periodic, mg 4", 16, 4, true, 0.0); });
    runCase(L + " body at the low corner, non-periodic, max_grid 4", [&] {
        return runDefaultBody<LT>(lat, "low-corner body non-periodic, mg 4", 16, 4, false, 0.0); });
    runCase(L + " body at the low corner, non-periodic, max_grid 5", [&] {
        return runDefaultBody<LT>(lat, "low-corner body non-periodic, mg 5", 16, 5, false, 0.0); });
}

#endif // AMREX_USE_EB

int main(int argc, char* argv[])
{
    amrex::Initialize(argc, argv);
    int status = 0;
    {
#ifdef AMREX_USE_EB
        amrex::Print() << "\n=== EB links / q storage / fillEB (DIM=" << AMREX_SPACEDIM << ") ===\n";
#if (AMREX_SPACEDIM == 2)
        runAll<D2Q9>("D2Q9");
#else
        runAll<D3Q15>("D3Q15");
        runAll<D3Q19>("D3Q19");
        runAll<D3Q27>("D3Q27");
#endif

        amrex::Print() << "\n=== Closed box + default body: fluid mass conservation ===\n";
#if (AMREX_SPACEDIM == 2)
        runCase("D2Q9 mass, single box 16x16", [] { return runEBMassTest<D2Q9>("mass 16x16 mg 64", 16, 64, "D2Q9"); });
        runCase("D2Q9 mass, multi box 16x16",  [] { return runEBMassTest<D2Q9>("mass 16x16 mg 4", 16, 4, "D2Q9"); });
        runCase("D2Q9 mass, 20x20 mg 3",       [] { return runEBMassTest<D2Q9>("mass 20x20 mg 3", 20, 3, "D2Q9"); });
        runCase("D2Q9 mass, 18x18 mg 4 (solid cut cells)", [] { return runEBMassTest<D2Q9>("mass 18x18 mg 4", 18, 4, "D2Q9"); });
#else
        runCase("D3Q19 mass, single box 16^3", [] { return runEBMassTest<D3Q19>("mass 16^3 mg 64", 16, 64, "D3Q19"); });
        runCase("D3Q19 mass, multi box 16^3",  [] { return runEBMassTest<D3Q19>("mass 16^3 mg 8", 16, 8, "D3Q19"); });
        runCase("D3Q15 mass, 16^3 mg 4",       [] { return runEBMassTest<D3Q15>("mass 16^3 mg 4", 16, 4, "D3Q15"); });
        runCase("D3Q27 mass, 16^3 mg 8",       [] { return runEBMassTest<D3Q27>("mass 16^3 mg 8", 16, 8, "D3Q27"); });
        runCase("D3Q19 mass, 18^3 mg 6 (solid cut cells)", [] { return runEBMassTest<D3Q19>("mass 18^3 mg 6", 18, 6, "D3Q19"); });
#endif
        amrex::Print() << "\n=== Summary: " << g_results.pass << " passed, " << g_results.fail
                       << " failed ===\n";
        for (const auto& f : g_results.failures) { amrex::Print() << "  FAIL " << f << "\n"; }
        if (g_results.fail == 0) { amrex::Print() << "All EB tests passed.\n"; }
        status = (g_results.fail == 0) ? 0 : 1;
#else
        amrex::Print() << "(built without EB: nothing to test)\n";
#endif
    }
    amrex::Finalize();
    return status;
}
