// BoundaryConditions.H — ghost-cell fills for the physical (non-periodic)
// domain boundaries, as GPU-callable functors for
// amrex::PhysBCFunct<amrex::GpuBndryFuncFab<...>>.
//
//   BCManager                 shared base: per-face BC type / rho / U, the
//                             resolved table for faces, edges and corners, and
//                             the lookup from a ghost cell to its resolved BC
//   LatBCManager<LatticeTag>  the LBM distribution MultiFab (lattice kernels)
//   MacroBCManager            the macroscopic fields rho, u (BCTypes/MacroKernels.H)
//
// Lattice ghost population rule: for ghost g, population n is needed iff g + c_n is
// inside geom.Domain(); source cell is g + c_n; BounceBack: f(g,n)=f(src,opp)+contrib,
// Outflow: f(g,n)=f(src,n), PressureOutlet: anti-bounce-back at fixed density.
// This covers faces, edges, and corners uniformly
//
// InflowParabolic: Inflow with a parabolic face profile, U = Uin * profile(x)
// (see BCTypes/InflowProfileKernel.H); Uin is the peak velocity.
//
// Priority resolution at edges/corners: NoSlip(3) > MovingWall(2) >
// Inflow = InflowParabolic(1) > Outflow = PressureOutlet(0). Winner type among
// touching faces determines BC; rho/U are averaged over faces of the winning
// type only. Two different inflow/outflow types (Inflow, InflowParabolic,
// Outflow, PressureOutlet) meeting at one edge/corner abort.
//
// The managers are copied by value into device kernels, so the base class has
// no virtual functions: each derived class supplies its own operator().

#ifndef MUPHFASA_BOUNDARY_CONDITIONS_H
#define MUPHFASA_BOUNDARY_CONDITIONS_H

#include "BCTypes/MovingWallKernel.H"
#include "BCTypes/NoSlipKernel.H"
#include "BCTypes/InflowKernel.H"
#include "BCTypes/InflowProfileKernel.H"
#include "BCTypes/OutflowKernel.H"
#include "BCTypes/PressureOutletKernel.H"
#include "BCTypes/MacroKernels.H"

#include <AMReX_Array.H>
#include <AMReX_BCRec.H>
#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>
#include <AMReX_Print.H>
#include <AMReX_REAL.H>

#include <array>
#include <string>

namespace muphfasa {

// Shared face-index convention: [xlo, xhi, ylo, yhi, zlo, zhi].
inline constexpr int faceIndex(int dir, int bound) noexcept {
    return 2 * dir + (bound < 0 ? 0 : 1);
}

enum class lbmBCtype { MovingWall, NoSlip, Inflow, InflowParabolic, Outflow, PressureOutlet, Periodic };

inline constexpr int kCustomBCSentinel = amrex::BCType::user_1;
static_assert(kCustomBCSentinel != amrex::BCType::int_dir &&
              kCustomBCSentinel != amrex::BCType::ext_dir &&
              kCustomBCSentinel != amrex::BCType::foextrap &&
              kCustomBCSentinel != amrex::BCType::hoextrap &&
              kCustomBCSentinel != amrex::BCType::hoextrapcc &&
              kCustomBCSentinel != amrex::BCType::reflect_even &&
              kCustomBCSentinel != amrex::BCType::reflect_odd,
              "custom BC sentinel must not collide with a semantically-defined amrex::BCType");

// ── helpers for 3^D resolved BC indexing ────────────────────────────────
namespace detail {
inline constexpr int numCodes() noexcept {
#if (AMREX_SPACEDIM == 2)
    return 9;
#else
    return 27;
#endif
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
constexpr int ipow3(int d) noexcept {
    int r = 1;
    for (int i = 0; i < d; ++i) r *= 3;
    return r;
}

// get index of m_resolved_bc for ghost cell
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
int ghostClass(const amrex::IntVect& code) noexcept {
    int idx = 0;
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        idx += (code[d] + 1) * ipow3(d);
    }
    return idx;
}
} // namespace detail

// ── Priority resolution ────────────────────────────────────────────────
inline int bcRank(lbmBCtype t) noexcept {
    switch (t) {
        case lbmBCtype::NoSlip:     return 3;
        case lbmBCtype::MovingWall: return 2;
        case lbmBCtype::Inflow:     return 1;
        case lbmBCtype::InflowParabolic: return 1;
        case lbmBCtype::Outflow:    return 0;
        case lbmBCtype::PressureOutlet: return 0;
        case lbmBCtype::Periodic:   return -1;
    }
    return -1;
}

// Result of resolving touching faces at an edge/corner ghost.
struct ResolvedFaceBC {
    lbmBCtype type{lbmBCtype::Periodic};
    amrex::Real rho{1.0};
    amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> U{AMREX_D_DECL(0.,0.,0.)};
};

// Resolve touching faces to a single BC. Host-side, unit-testable.
// face_types/rho/U are parallel arrays of length nfaces (faces that meet at ghost).
// Aborts if two of Inflow/Outflow/PressureOutlet are present.
ResolvedFaceBC resolveBC(
    const amrex::Vector<lbmBCtype>& face_types,
    const amrex::Vector<amrex::Real>& face_rho,
    const amrex::Vector<amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>>& face_U,
    const amrex::Vector<std::string>& face_names = {});

bool hasConflictingBC(const amrex::Vector<lbmBCtype>& face_types) noexcept;

using ResolvedTable = amrex::GpuArray<ResolvedFaceBC, detail::numCodes()>;

// Resolve every ghost class (code) from the per-face BCs with resolveBC.
// Purely periodic classes stay Periodic. Used by BCManager::finalize().
ResolvedTable resolveFaceTable(
    const amrex::GpuArray<lbmBCtype, 2 * AMREX_SPACEDIM>& face_bc,
    const amrex::GpuArray<amrex::Real, 2 * AMREX_SPACEDIM>& face_rho,
    const amrex::GpuArray<amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>, 2 * AMREX_SPACEDIM>& face_vel);

namespace detail {
// Ghost position relative to the domain, code[d] in {-1,0,+1}. Periodic dims
// are 0: FillBoundary already filled them. (Use the geometry, not bcr:
// PhysBCFunct hands us a per-box BCRec where sides interior to the domain are int_dir.)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::IntVect boundaryCode(const amrex::IntVect& iv, amrex::GeometryData const& geom) noexcept
{
    const amrex::Box& domain = geom.Domain();
    amrex::IntVect code{AMREX_D_DECL(0,0,0)};
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        if (geom.isPeriodic(d)) { continue; }
        if (iv[d] < domain.smallEnd(d))    { code[d] = -1; }
        else if (iv[d] > domain.bigEnd(d)) { code[d] = 1; }
    }
    return code;
}
} // namespace detail

// Shared base: per-face BC description and the table resolving every ghost
// class (face, edge, corner) to a single BC. Set the faces, call finalize(),
// then pass a derived manager to GpuBndryFuncFab.
class BCManager
{
public:
    BCManager() { m_face_bc.fill(lbmBCtype::Periodic); }

    void setFaceBC(int dir, int bound, lbmBCtype kind) {
        m_face_bc[faceIndex(dir, bound)] = kind;
    }
    void setFaceDensity(int dir, int bound, amrex::Real rho) {
        m_face_rho[faceIndex(dir, bound)] = rho;
    }
    void setFaceVel(int dir, int bound, amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> U) {
        m_face_vel[faceIndex(dir, bound)] = U;
    }

    // Must be called after all setFace* and before use on device
    void finalize() { m_resolved = resolveFaceTable(m_face_bc, m_face_rho, m_face_vel); }

protected:
    // Resolved BC for the ghost at iv, with its position code relative to the
    // domain; nullptr for periodic-only ghosts (FillBoundary filled them).
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    const ResolvedFaceBC* resolve(const amrex::IntVect& iv, amrex::GeometryData const& geom,
                                  amrex::IntVect& code) const noexcept
    {
        code = detail::boundaryCode(iv, geom);
        if (code == amrex::IntVect::TheZeroVector()) { return nullptr; }
        const ResolvedFaceBC& rbc = m_resolved[detail::ghostClass(code)];
        return (rbc.type == lbmBCtype::Periodic) ? nullptr : &rbc;
    }

    amrex::GpuArray<lbmBCtype, 2 * AMREX_SPACEDIM> m_face_bc{};
    amrex::GpuArray<amrex::Real, 2 * AMREX_SPACEDIM> m_face_rho{};
    amrex::GpuArray<amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>, 2 * AMREX_SPACEDIM> m_face_vel{};
    ResolvedTable m_resolved{};
};

// Ghost fill for the LBM distribution functions: the lattice BC kernels.
template <typename LatticeTag>
class LatBCManager : public BCManager
{
public:
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    void operator()(const amrex::IntVect& iv,
                     amrex::Array4<amrex::Real> const& dest,
                     const int dcomp,
                     const int numcomp,
                     amrex::GeometryData const& geom,
                     const amrex::Real time,
                     const amrex::BCRec* bcr,
                     const int bcomp,
                     const int orig_comp) const
    {
        amrex::ignore_unused(dcomp, numcomp, time, bcr, bcomp, orig_comp);

        amrex::IntVect code;
        const ResolvedFaceBC* rbc = resolve(iv, geom, code);
        if (rbc == nullptr) { return; }
        const amrex::Box& domain = geom.Domain();

        switch (rbc->type) {
            case lbmBCtype::MovingWall:
                MovingWallKernel<LatticeTag>::apply(iv, dest, domain, rbc->rho, rbc->U);
                break;
            case lbmBCtype::NoSlip:
                NoSlipKernel<LatticeTag>::apply(iv, dest, domain);
                break;
            case lbmBCtype::Inflow:
                InflowKernel<LatticeTag>::apply(iv, dest, domain, rbc->rho, rbc->U);
                break;
            case lbmBCtype::InflowParabolic:
                InflowProfileKernel<LatticeTag, ParabolicProfile>::apply(iv, dest, domain, geom, code,
                                                                         rbc->rho, rbc->U);
                break;
            case lbmBCtype::Outflow:
                OutflowKernel<LatticeTag>::apply(iv, dest, domain);
                break;
            case lbmBCtype::PressureOutlet:
                PressureOutletKernel<LatticeTag>::apply(iv, dest, domain, rbc->rho);
                break;
            default:
                amrex::Abort("LatBCManager: unrecognized lbmBCtype");
                break;
        }
    }
};

// Ghost fill for the macroscopic fields, one instance per field (rho, or u with
// AMREX_SPACEDIM components). It expresses what each BC means rather than its
// bounce-back mechanics; prescribed values sit on the cell face (halfway
// between ghost and interior centres), as in the lattice kernels:
//
//   resolved type    rho                     u
//   NoSlip           rho on the face         0 on the face
//   MovingWall       rho on the face         U_wall on the face
//   Inflow           zero gradient           U_in on the face
//   InflowParabolic  zero gradient           U_in * profile on the face
//   Outflow          zero gradient           zero gradient
//   PressureOutlet   rho_out on the face     linear extrapolation
//
// rho / U are the per-face values (rho_ref for walls, rho_out for
// PressureOutlet), set as for LatBCManager. Rules: BCTypes/MacroKernels.H.
class MacroBCManager : public BCManager
{
public:
    explicit MacroBCManager(bool velocity = false) : m_velocity(velocity) {}

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    void operator()(const amrex::IntVect& iv,
                     amrex::Array4<amrex::Real> const& dest,
                     const int dcomp,
                     const int numcomp,
                     amrex::GeometryData const& geom,
                     const amrex::Real time,
                     const amrex::BCRec* bcr,
                     const int bcomp,
                     const int orig_comp) const
    {
        amrex::ignore_unused(time, bcr, bcomp, orig_comp);

        amrex::IntVect code;
        const ResolvedFaceBC* rbc = resolve(iv, geom, code);
        if (rbc == nullptr) { return; }
        const amrex::Box& domain = geom.Domain();
        const amrex::Real* face_value = m_velocity ? rbc->U.data() : &rbc->rho;

        switch (rbc->type) {
            case lbmBCtype::NoSlip:
            case lbmBCtype::MovingWall:
                macro::faceValue(iv, code, domain, dest, dcomp, numcomp, face_value);
                break;
            case lbmBCtype::Inflow:
                if (m_velocity) { macro::faceValue(iv, code, domain, dest, dcomp, numcomp, face_value); }
                else            { macro::zeroGradient(iv, code, domain, dest, dcomp, numcomp); }
                break;
            case lbmBCtype::InflowParabolic:
                if (m_velocity) { macro::faceParabola(iv, code, domain, geom, dest, dcomp, numcomp, face_value); }
                else            { macro::zeroGradient(iv, code, domain, dest, dcomp, numcomp); }
                break;
            case lbmBCtype::Outflow:
                macro::zeroGradient(iv, code, domain, dest, dcomp, numcomp);
                break;
            case lbmBCtype::PressureOutlet:
                if (m_velocity) { macro::linearExtrap(iv, code, domain, dest, dcomp, numcomp); }
                else            { macro::faceValue(iv, code, domain, dest, dcomp, numcomp, face_value); }
                break;
            default:
                amrex::Abort("MacroBCManager: unrecognized lbmBCtype");
                break;
        }
    }

private:
    bool m_velocity = false;   // true: dest holds AMREX_SPACEDIM velocity components
};

lbmBCtype parselbmBCtype(const std::string& name);

amrex::Vector<amrex::BCRec> makeBCRecVector(
    const std::array<std::string, 2 * AMREX_SPACEDIM>& names, int ncomp);

} // namespace muphfasa

#endif // MUPHFASA_BOUNDARY_CONDITIONS_H
