// BoundaryConditions.H — BCManager<LatticeTag>: the GPU-callable functor
// plugged into amrex::PhysBCFunct<amrex::GpuBndryFuncFab<...>> that fills
// ghost cells for the LBM distribution MultiFab.
//
// Ghost population rule: for ghost g, population n is needed iff g + c_n is
// inside geom.Domain(); source cell is g + c_n; BounceBack: f(g,n)=f(src,opp)+contrib,
// Outflow: f(g,n)=f(src,n), PressureOutlet: anti-bounce-back at fixed density.
// This covers faces, edges, and corners uniformly
//
// Priority resolution at edges/corners: NoSlip(3) > MovingWall(2) > Inflow(1) >
// Outflow = PressureOutlet(0). Winner type among touching faces determines BC;
// rho/U are averaged over faces of the winning type only. Inflow, Outflow and
// PressureOutlet meeting at one edge/corner (any two of them) aborts.
//
// MacroBCManager is the same machinery for the macroscopic fields (rho, u):
// same face types, priority and resolved table, with the per-type rules in
// BCTypes/MacroKernels.H.

#ifndef MUPHFASA_BOUNDARY_CONDITIONS_H
#define MUPHFASA_BOUNDARY_CONDITIONS_H

#include "BCTypes/MovingWallKernel.H"
#include "BCTypes/NoSlipKernel.H"
#include "BCTypes/InflowKernel.H"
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

enum class lbmBCtype { MovingWall, NoSlip, Inflow, Outflow, PressureOutlet, Periodic };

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
// Purely periodic classes stay Periodic. Shared by BCManager and MacroBCManager.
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

template <typename LatticeTag>
class BCManager
{
public:
    BCManager() { m_face_bc.fill(lbmBCtype::Periodic); }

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

        const amrex::Box& domain = geom.Domain();
        const amrex::IntVect code = detail::boundaryCode(iv, geom);

        // All zero => periodic-only ghost, already filled by FillBoundary
        if (code == amrex::IntVect::TheZeroVector()) return;

        const ResolvedFaceBC& rbc = m_resolved[detail::ghostClass(code)];

        // Periodic entries are never used (FillBoundary handled them) but
        // may appear in the resolved table for debugging — just return.
        if (rbc.type == lbmBCtype::Periodic) return;

        switch (rbc.type) {
            case lbmBCtype::MovingWall:
                MovingWallKernel<LatticeTag>::apply(iv, dest, domain, rbc.rho, rbc.U);
                break;
            case lbmBCtype::NoSlip:
                NoSlipKernel<LatticeTag>::apply(iv, dest, domain);
                break;
            case lbmBCtype::Inflow:
                InflowKernel<LatticeTag>::apply(iv, dest, domain, rbc.rho, rbc.U);
                break;
            case lbmBCtype::Outflow:
                OutflowKernel<LatticeTag>::apply(iv, dest, domain);
                break;
            case lbmBCtype::PressureOutlet:
                PressureOutletKernel<LatticeTag>::apply(iv, dest, domain, rbc.rho);
                break;
            case lbmBCtype::Periodic:
                return;
            default:
                amrex::Abort("BCManager: unrecognized lbmBCtype");
                break;
        }
    }

    void setFaceBC(int dir, int bound, lbmBCtype kind) {
        m_face_bc[faceIndex(dir, bound)] = kind;
    }
    void setFaceDensity(int dir, int bound, amrex::Real rho) {
        m_face_rho_wall[faceIndex(dir, bound)] = rho;
    }
    void setFaceVel(int dir, int bound, amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> Uwall) {
        m_face_vel[faceIndex(dir, bound)] = Uwall;
    }

    // Must be called after all setFace* and before use on device
    void finalize();

private:
    amrex::GpuArray<lbmBCtype, 2 * AMREX_SPACEDIM> m_face_bc{};
    amrex::GpuArray<amrex::Real, 2 * AMREX_SPACEDIM> m_face_rho_wall{};
    amrex::GpuArray<amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>, 2 * AMREX_SPACEDIM> m_face_vel{};
    ResolvedTable m_resolved{};
};

// Ghost-cell fill for the macroscopic fields outside the domain, in the same
// form as BCManager: same face types, per-face rho/U, priority resolution at
// edges/corners and resolved table. One instance per field (rho, or u with
// AMREX_SPACEDIM components). It expresses what each BC means rather than its
// bounce-back mechanics; prescribed values sit on the cell face (halfway
// between ghost and interior centres), as in the lattice kernels:
//
//   resolved type    rho                     u
//   NoSlip           rho on the face         0 on the face
//   MovingWall       rho on the face         U_wall on the face
//   Inflow           zero gradient           U_in on the face
//   Outflow          zero gradient           zero gradient
//   PressureOutlet   rho_out on the face     linear extrapolation
//
// rho / U are the per-face values set for BCManager (rho_ref for walls,
// rho_out for PressureOutlet). Rules: BCTypes/MacroKernels.H.
class MacroBCManager
{
public:
    explicit MacroBCManager(bool velocity = false) : m_velocity(velocity) {
        m_face_bc.fill(lbmBCtype::Periodic);
    }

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

        const amrex::Box& domain = geom.Domain();
        const amrex::IntVect code = detail::boundaryCode(iv, geom);

        // All zero => periodic-only ghost, already filled by FillBoundary
        if (code == amrex::IntVect::TheZeroVector()) return;

        const ResolvedFaceBC& rbc = m_resolved[detail::ghostClass(code)];
        const amrex::Real* face_value = m_velocity ? rbc.U.data() : &rbc.rho;

        switch (rbc.type) {
            case lbmBCtype::NoSlip:
            case lbmBCtype::MovingWall:
                macro::faceValue(iv, code, domain, dest, dcomp, numcomp, face_value);
                break;
            case lbmBCtype::Inflow:
                if (m_velocity) { macro::faceValue(iv, code, domain, dest, dcomp, numcomp, face_value); }
                else            { macro::zeroGradient(iv, code, domain, dest, dcomp, numcomp); }
                break;
            case lbmBCtype::Outflow:
                macro::zeroGradient(iv, code, domain, dest, dcomp, numcomp);
                break;
            case lbmBCtype::PressureOutlet:
                if (m_velocity) { macro::linearExtrap(iv, code, domain, dest, dcomp, numcomp); }
                else            { macro::faceValue(iv, code, domain, dest, dcomp, numcomp, face_value); }
                break;
            case lbmBCtype::Periodic:
                return;
            default:
                amrex::Abort("MacroBCManager: unrecognized lbmBCtype");
                break;
        }
    }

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

private:
    bool m_velocity = false;   // true: dest holds AMREX_SPACEDIM velocity components
    amrex::GpuArray<lbmBCtype, 2 * AMREX_SPACEDIM> m_face_bc{};
    amrex::GpuArray<amrex::Real, 2 * AMREX_SPACEDIM> m_face_rho{};
    amrex::GpuArray<amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>, 2 * AMREX_SPACEDIM> m_face_vel{};
    ResolvedTable m_resolved{};
};

lbmBCtype parselbmBCtype(const std::string& name);

amrex::Vector<amrex::BCRec> makeBCRecVector(
    const std::array<std::string, 2 * AMREX_SPACEDIM>& names, int ncomp);

} // namespace muphfasa

#endif // MUPHFASA_BOUNDARY_CONDITIONS_H
