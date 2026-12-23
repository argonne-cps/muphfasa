// MRTBasis.H — Orthogonal moment bases for the MRT collision model.
//
// For each lattice, row k of the transformation matrix M is a polynomial
// m_k(cx, cy, cz) with integer coefficients, evaluated on the lattice's own
// velocity set: M(k, q) = m_k(c_q). The rows are mutually orthogonal
// (sum_q M(k,q) M(l,q) = 0 for k != l), so M^-1 = M^T diag(1 / |m_k|^2) and
// only M and the row norms are needed. Everything is constexpr and callable
// on the device; the kernels fold every matrix entry into an immediate.
//
// Each row is purely even or purely odd under c -> -c, and has a moment
// class (conserved, shear, bulk, energy flux, ghost, ...) that selects its
// relaxation rate. Even rows relaxed at omega+ and odd rows at omega- make
// MRT identical to TRT, and all rows at omega make it BGK.
//
// Bases (P2(a) = 3a^2 - 2, c^2 = cx^2 + cy^2 + cz^2), for the lattices of the
// build dimension (LatticeDescriptor.H defines only those):
//   D2Q5  : rho, j, e and one shear row (no cx*cy moment on D2Q5)
//   D2Q9  : Lallemand & Luo, PRE 61, 6546 (2000)
//   D3Q7  : rho, j, e and the two diagonal shear rows (no cx*cy etc. on D3Q7)
//   D3Q15 : d'Humieres et al., Phil. Trans. R. Soc. A 360, 437 (2002)
//   D3Q19 : d'Humieres et al. (2002)
//   D3Q27 : tensor-product basis {1, c, 3c^2-2}^3, regrouped into isotropic
//           combinations so the bulk row is separate from the five shear rows
// The static_asserts at the end of this file check orthogonality, parity,
// the conserved rows and the class counts for every lattice at compile time.

#ifndef MUPHFASA_MRT_BASIS_H
#define MUPHFASA_MRT_BASIS_H

#include "LatticeDescriptor.H"

#include <AMReX_GpuQualifiers.H>

namespace muphfasa {

// Relaxation class of a moment row. Conserved rows (rho, j) are never relaxed.
enum class MomentClass : int {
    Conserved = 0,
    Shear,   // second-order deviatoric stress: sets the shear viscosity
    Bulk,    // second-order trace (energy e): bulk viscosity
    Eps,     // fourth-order isotropic (epsilon)
    Pi,      // fourth-order anisotropic (pi)
    Zeta,    // sixth-order (D3Q27)
    Qflux,   // third-order energy flux (q)
    M,       // third-order m / xyz rows
    T,       // fifth-order (D3Q27)
    Count
};
inline constexpr int kNumMomentClasses = static_cast<int>(MomentClass::Count);

// Parity of the rows in each class (odd: q, m, t).
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
constexpr bool isOddClass(MomentClass c) noexcept
{
    return c == MomentClass::Qflux || c == MomentClass::M || c == MomentClass::T;
}

template <typename LatticeTag>
struct MRTBasis;

#if (AMREX_SPACEDIM == 2)
// ── D2Q5 ──────────────────────────────────────────────────────────────────
//  k : 0    1   2   3       4
//      rho  jx  jy  e       pxx
//      1    cx  cy  5c2-4   cx2-cy2
// D2Q5 has no cx*cy moment, so only one shear row (see LatticeDescriptor.H:
// the lattice is meant for advection-diffusion, not the Navier-Stokes stress).
template <>
struct MRTBasis<D2Q5>
{
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static constexpr int poly(int k, int x, int y, int /*z*/) noexcept {
        const int c2 = x * x + y * y;
        switch (k) {
            case 0: return 1;
            case 1: return x;
            case 2: return y;
            case 3: return 5 * c2 - 4;
            case 4: return x * x - y * y;
            default: return 0;
        }
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static constexpr MomentClass kind(int k) noexcept {
        constexpr MomentClass d[5] = {
            MomentClass::Conserved, MomentClass::Conserved, MomentClass::Conserved,
            MomentClass::Bulk, MomentClass::Shear
        };
        return d[k];
    }
};

// ── D2Q9 ──────────────────────────────────────────────────────────────────
//  k : 0    1      2                   3   4            5   6            7        8
//      rho  e      eps                 jx  qx           jy  qy           pxx      pxy
//      1    3c2-4  (9c4-21c2+8)/2      cx  (3c2-5)cx    cy  (3c2-5)cy    cx2-cy2  cxcy
template <>
struct MRTBasis<D2Q9>
{
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static constexpr int poly(int k, int x, int y, int /*z*/) noexcept {
        const int c2 = x * x + y * y;
        switch (k) {
            case 0: return 1;
            case 1: return 3 * c2 - 4;
            case 2: return (9 * c2 * c2 - 21 * c2 + 8) / 2;
            case 3: return x;
            case 4: return (3 * c2 - 5) * x;
            case 5: return y;
            case 6: return (3 * c2 - 5) * y;
            case 7: return x * x - y * y;
            case 8: return x * y;
            default: return 0;
        }
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static constexpr MomentClass kind(int k) noexcept {
        constexpr MomentClass d[9] = {
            MomentClass::Conserved, MomentClass::Bulk, MomentClass::Eps,
            MomentClass::Conserved, MomentClass::Qflux,
            MomentClass::Conserved, MomentClass::Qflux,
            MomentClass::Shear, MomentClass::Shear
        };
        return d[k];
    }
};

#else
// ── D3Q7 ──────────────────────────────────────────────────────────────────
//  k : 0    1   2   3   4       5         6
//      rho  jx  jy  jz  e       3pxx      pww
//      1    cx  cy  cz  7c2-6   3cx2-c2   cy2-cz2
// D3Q7 has no cx*cy, cy*cz, cx*cz moments, so only the two diagonal shear rows
// (see LatticeDescriptor.H: the lattice is meant for advection-diffusion, not
// the Navier-Stokes stress).
template <>
struct MRTBasis<D3Q7>
{
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static constexpr int poly(int k, int x, int y, int z) noexcept {
        const int c2 = x * x + y * y + z * z;
        switch (k) {
            case 0: return 1;
            case 1: return x;
            case 2: return y;
            case 3: return z;
            case 4: return 7 * c2 - 6;
            case 5: return 3 * x * x - c2;
            case 6: return y * y - z * z;
            default: return 0;
        }
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static constexpr MomentClass kind(int k) noexcept {
        constexpr MomentClass d[7] = {
            MomentClass::Conserved,
            MomentClass::Conserved, MomentClass::Conserved, MomentClass::Conserved,
            MomentClass::Bulk, MomentClass::Shear, MomentClass::Shear
        };
        return d[k];
    }
};

// ── D3Q15 ─────────────────────────────────────────────────────────────────
//  0 rho: 1            1 e: c2-2          2 eps: (15c4-55c2+32)/2
//  3,5,7 j: cx,cy,cz   4,6,8 q: (5c2-13)c/2
//  9 3pxx: 3cx2-c2     10 pww: cy2-cz2    11-13 pxy,pyz,pxz: cxcy,cycz,cxcz
//  14 mxyz: cxcycz
template <>
struct MRTBasis<D3Q15>
{
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static constexpr int poly(int k, int x, int y, int z) noexcept {
        const int c2 = x * x + y * y + z * z;
        switch (k) {
            case 0:  return 1;
            case 1:  return c2 - 2;
            case 2:  return (15 * c2 * c2 - 55 * c2 + 32) / 2;
            case 3:  return x;
            case 4:  return (5 * c2 - 13) * x / 2;
            case 5:  return y;
            case 6:  return (5 * c2 - 13) * y / 2;
            case 7:  return z;
            case 8:  return (5 * c2 - 13) * z / 2;
            case 9:  return 3 * x * x - c2;
            case 10: return y * y - z * z;
            case 11: return x * y;
            case 12: return y * z;
            case 13: return x * z;
            case 14: return x * y * z;
            default: return 0;
        }
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static constexpr MomentClass kind(int k) noexcept {
        constexpr MomentClass d[15] = {
            MomentClass::Conserved, MomentClass::Bulk, MomentClass::Eps,
            MomentClass::Conserved, MomentClass::Qflux,
            MomentClass::Conserved, MomentClass::Qflux,
            MomentClass::Conserved, MomentClass::Qflux,
            MomentClass::Shear, MomentClass::Shear,
            MomentClass::Shear, MomentClass::Shear, MomentClass::Shear,
            MomentClass::M
        };
        return d[k];
    }
};

// ── D3Q19 ─────────────────────────────────────────────────────────────────
//  0 rho: 1              1 e: 19c2-30          2 eps: (21c4-53c2+24)/2
//  3,5,7 j: cx,cy,cz     4,6,8 q: (5c2-9)c
//  9 3pxx: 3cx2-c2       10 3pixx: (3c2-5)(3cx2-c2)
//  11 pww: cy2-cz2       12 piww: (3c2-5)(cy2-cz2)
//  13-15 pxy,pyz,pxz     16-18 m: (cy2-cz2)cx, (cz2-cx2)cy, (cx2-cy2)cz
template <>
struct MRTBasis<D3Q19>
{
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static constexpr int poly(int k, int x, int y, int z) noexcept {
        const int c2 = x * x + y * y + z * z;
        switch (k) {
            case 0:  return 1;
            case 1:  return 19 * c2 - 30;
            case 2:  return (21 * c2 * c2 - 53 * c2 + 24) / 2;
            case 3:  return x;
            case 4:  return (5 * c2 - 9) * x;
            case 5:  return y;
            case 6:  return (5 * c2 - 9) * y;
            case 7:  return z;
            case 8:  return (5 * c2 - 9) * z;
            case 9:  return 3 * x * x - c2;
            case 10: return (3 * c2 - 5) * (3 * x * x - c2);
            case 11: return y * y - z * z;
            case 12: return (3 * c2 - 5) * (y * y - z * z);
            case 13: return x * y;
            case 14: return y * z;
            case 15: return x * z;
            case 16: return (y * y - z * z) * x;
            case 17: return (z * z - x * x) * y;
            case 18: return (x * x - y * y) * z;
            default: return 0;
        }
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static constexpr MomentClass kind(int k) noexcept {
        constexpr MomentClass d[19] = {
            MomentClass::Conserved, MomentClass::Bulk, MomentClass::Eps,
            MomentClass::Conserved, MomentClass::Qflux,
            MomentClass::Conserved, MomentClass::Qflux,
            MomentClass::Conserved, MomentClass::Qflux,
            MomentClass::Shear, MomentClass::Pi,
            MomentClass::Shear, MomentClass::Pi,
            MomentClass::Shear, MomentClass::Shear, MomentClass::Shear,
            MomentClass::M, MomentClass::M, MomentClass::M
        };
        return d[k];
    }
};

// ── D3Q27 ─────────────────────────────────────────────────────────────────
//  0 rho: 1                 1-3 j: cx, cy, cz           4 e: c2-2
//  5 3pxx: 3cx2-c2          6 pww: cy2-cz2              7-9 pxy, pyz, pxz
//  10-12 q: cx(3(cy2+cz2)-4) and cyclic                 13-15 m: cx(cy2-cz2) and cyclic
//  16 r: cxcycz             17 eps: P2x P2y + P2y P2z + P2z P2x
//  18 pixx: 2 P2y P2z - P2z P2x - P2x P2y               19 piww: P2z P2x - P2x P2y
//  20-22 pi: P2x cy cz, P2y cx cz, P2z cx cy            23-25 t: cx P2y P2z and cyclic
//  26 zeta: P2x P2y P2z
template <>
struct MRTBasis<D3Q27>
{
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static constexpr int poly(int k, int x, int y, int z) noexcept {
        const int c2 = x * x + y * y + z * z;
        const int px = 3 * x * x - 2;
        const int py = 3 * y * y - 2;
        const int pz = 3 * z * z - 2;
        switch (k) {
            case 0:  return 1;
            case 1:  return x;
            case 2:  return y;
            case 3:  return z;
            case 4:  return c2 - 2;
            case 5:  return 3 * x * x - c2;
            case 6:  return y * y - z * z;
            case 7:  return x * y;
            case 8:  return y * z;
            case 9:  return x * z;
            case 10: return x * (3 * (y * y + z * z) - 4);
            case 11: return y * (3 * (z * z + x * x) - 4);
            case 12: return z * (3 * (x * x + y * y) - 4);
            case 13: return x * (y * y - z * z);
            case 14: return y * (z * z - x * x);
            case 15: return z * (x * x - y * y);
            case 16: return x * y * z;
            case 17: return px * py + py * pz + pz * px;
            case 18: return 2 * py * pz - pz * px - px * py;
            case 19: return pz * px - px * py;
            case 20: return px * y * z;
            case 21: return py * x * z;
            case 22: return pz * x * y;
            case 23: return x * py * pz;
            case 24: return y * pz * px;
            case 25: return z * px * py;
            case 26: return px * py * pz;
            default: return 0;
        }
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static constexpr MomentClass kind(int k) noexcept {
        constexpr MomentClass d[27] = {
            MomentClass::Conserved,
            MomentClass::Conserved, MomentClass::Conserved, MomentClass::Conserved,
            MomentClass::Bulk,
            MomentClass::Shear, MomentClass::Shear,
            MomentClass::Shear, MomentClass::Shear, MomentClass::Shear,
            MomentClass::Qflux, MomentClass::Qflux, MomentClass::Qflux,
            MomentClass::M, MomentClass::M, MomentClass::M,
            MomentClass::M,
            MomentClass::Eps,
            MomentClass::Pi, MomentClass::Pi,
            MomentClass::Pi, MomentClass::Pi, MomentClass::Pi,
            MomentClass::T, MomentClass::T, MomentClass::T,
            MomentClass::Zeta
        };
        return d[k];
    }
};

#endif // AMREX_SPACEDIM

// ── Matrix access (generic over the lattice) ──────────────────────────────
namespace mrt {

template <typename LatticeTag>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
constexpr int cz(int q) noexcept
{
    if constexpr (LatticeTag::D == 3) { return LatticeTag::cz(q); }
    else { return 0; }
}

// M(k, q) = m_k(c_q)
template <typename LatticeTag>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
constexpr int M(int k, int q) noexcept
{
    return MRTBasis<LatticeTag>::poly(k, LatticeTag::cx(q), LatticeTag::cy(q), cz<LatticeTag>(q));
}

// |m_k|^2 = sum_q M(k, q)^2
template <typename LatticeTag>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
constexpr int norm2(int k) noexcept
{
    int s = 0;
    for (int q = 0; q < LatticeTag::Q; ++q) { s += M<LatticeTag>(k, q) * M<LatticeTag>(k, q); }
    return s;
}

// Bit c is set if the lattice has rows of MomentClass c.
template <typename LatticeTag>
constexpr unsigned classMask() noexcept
{
    unsigned mask = 0;
    for (int k = 0; k < LatticeTag::Q; ++k) {
        mask |= 1u << static_cast<int>(MRTBasis<LatticeTag>::kind(k));
    }
    return mask;
}

template <typename LatticeTag>
constexpr int classCount(MomentClass c) noexcept
{
    int n = 0;
    for (int k = 0; k < LatticeTag::Q; ++k) { n += (MRTBasis<LatticeTag>::kind(k) == c) ? 1 : 0; }
    return n;
}

// Compile-time self-check of a basis: rows pairwise orthogonal and non-zero,
// every row purely even or odd under q -> opposite(q) with the parity its class
// implies, conserved rows exactly rho = 1 and j = (cx, cy, cz), one bulk row
// and D(D+1)/2 - 1 shear rows (D - 1 on the lattices without diagonals).
template <typename LatticeTag>
constexpr bool basisIsValid() noexcept
{
    using L = LatticeTag;
    for (int k = 0; k < L::Q; ++k) {
        if (norm2<L>(k) == 0) { return false; }
        for (int l = k + 1; l < L::Q; ++l) {
            int dot = 0;
            for (int q = 0; q < L::Q; ++q) { dot += M<L>(k, q) * M<L>(l, q); }
            if (dot != 0) { return false; }
        }
        const MomentClass c = MRTBasis<L>::kind(k);
        bool even = true, odd = true;
        for (int q = 0; q < L::Q; ++q) {
            const int a = M<L>(k, q), b = M<L>(k, L::opposite(q));
            even = even && (a == b);
            odd  = odd && (a == -b);
        }
        if (c != MomentClass::Conserved) {
            if (isOddClass(c) ? !odd : !even) { return false; }
        } else {
            // rho row is even and equals 1; j rows are odd and equal one velocity component
            bool is_rho = true, is_jx = true, is_jy = true, is_jz = (L::D == 3);
            for (int q = 0; q < L::Q; ++q) {
                const int a = M<L>(k, q);
                is_rho = is_rho && (a == 1);
                is_jx  = is_jx && (a == L::cx(q));
                is_jy  = is_jy && (a == L::cy(q));
                is_jz  = is_jz && (a == cz<L>(q));
            }
            if (!(is_rho || is_jx || is_jy || is_jz)) { return false; }
        }
    }
    // Lattices without diagonals (D2Q5, D3Q7: Q = 2D + 1) lack the off-diagonal
    // c_a*c_b moments, so they only have the D - 1 diagonal shear rows.
    const int n_shear = (L::Q == 2 * L::D + 1) ? L::D - 1 : L::D * (L::D + 1) / 2 - 1;
    return classCount<L>(MomentClass::Conserved) == 1 + L::D &&
           classCount<L>(MomentClass::Bulk) == 1 &&
           classCount<L>(MomentClass::Shear) == n_shear;
}

} // namespace mrt

} // namespace muphfasa

#endif // MUPHFASA_MRT_BASIS_H
