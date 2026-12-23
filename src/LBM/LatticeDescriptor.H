// LatticeDescriptor.H — Compile-time descriptors for LBM velocity sets.
// Provides D2Q5, D2Q9, D3Q7, D3Q15, D3Q19, and D3Q27 lattices: discrete velocities,
// quadrature weights, opposite-direction indices, and the lattice sound speed.
// All data is accessible from both host and GPU device code via indexed
// accessors:  LatticeTag::cx(q),  LatticeTag::weights(q),  etc.
// LatticeTag::c(q) returns the whole velocity c_q as an amrex::IntVect, for
// index arithmetic (e.g. iv + LatticeTag::c(q) = the node that streams into iv).

#ifndef MUPHFASA_LATTICE_DESCRIPTOR_H
#define MUPHFASA_LATTICE_DESCRIPTOR_H

#include <AMReX_GpuQualifiers.H>
#include <AMReX_IntVect.H>
#include <AMReX_REAL.H>

namespace muphfasa {

// ── Primary template (specialisations below) ───────────────────────────────
template <int NDIM, int NQ>
struct LatticeDescriptor
{
    static_assert(NDIM == AMREX_SPACEDIM,
                  "Lattice dimension mismatch: D2Q5/D2Q9 require DIM=2; D3Q7/D3Q15/D3Q19/D3Q27 require DIM=3");
    static_assert(NDIM != AMREX_SPACEDIM,
                  "No LatticeDescriptor specialization for this D,Q in this build");
};

// ── IntVect velocity accessor (CRTP helper) ────────────────────────────────
// Explicit specialisations below do not inherit from the primary template, so
// c() is provided by this base instead of being repeated in every lattice.
template <typename Derived>
struct LatticeCVelocity
{
    // c(q): velocity c_q as an IntVect (AMREX_SPACEDIM components), so that
    // `iv + c(q)` / `iv - c(q)` is the neighbour a population streams from/to.
    // AMREX_D_DECL selects the components for the enforced lattice dimension.
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static amrex::IntVect c(int q) noexcept
    {
        return amrex::IntVect{AMREX_D_DECL(Derived::cx(q), Derived::cy(q), Derived::cz(q))};
    }
};

#if (AMREX_SPACEDIM == 2)

// ── D2Q5 ──────────────────────────────────────────────────────────────────
// Rest + 4 axis-aligned velocities, no diagonals. Its 4th-order moment
// sum_q w_q c_x^2 c_y^2 is 0 (not cs^4) and the shear flux sum_q c_x c_y f_q
// vanishes identically, so it does not recover the Navier-Stokes stress (a moving
// wall drives no tangential flow). Intended for advection-diffusion-type work
// (scalar transport), not for the momentum field.
//   q:  0   1   2   3   4
// (cx): 0   1   0  -1   0
// (cy): 0   0   1   0  -1
template <>
struct LatticeDescriptor<2, 5>
    : LatticeCVelocity<LatticeDescriptor<2, 5>>
{
    static constexpr const char* name = "D2Q5";
    static constexpr int D = 2;
    static constexpr int Q = 5;
    static constexpr amrex::Real cs2    = amrex::Real(1.0) / amrex::Real(3.0);
    static constexpr amrex::Real cs2inv = amrex::Real(3.0);
    static constexpr int nGhost = 1;

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static constexpr int cx(int q) noexcept {
        constexpr int d[5] = { 0, 1, 0, -1, 0 };
        return d[q];
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static constexpr int cy(int q) noexcept {
        constexpr int d[5] = { 0, 0, 1, 0, -1 };
        return d[q];
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static constexpr amrex::Real weights(int q) noexcept {
        constexpr amrex::Real d[5] = {
            amrex::Real(1.0/3.0),
            amrex::Real(1.0/6.0),  amrex::Real(1.0/6.0),
            amrex::Real(1.0/6.0),  amrex::Real(1.0/6.0),
        };
        return d[q];
    }

    // opposite[q]: index r such that c_r = -c_q  (used in bounce-back BCs)
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static constexpr int opposite(int q) noexcept {
        constexpr int d[5] = { 0, 3, 4, 1, 2 };
        return d[q];
    }
};

// ── D2Q9 ──────────────────────────────────────────────────────────────────
//   q:  0   1   2   3   4   5   6   7   8
// (cx): 0   1   0  -1   0   1  -1  -1   1
// (cy): 0   0   1   0  -1   1   1  -1  -1
template <>
struct LatticeDescriptor<2, 9>
    : LatticeCVelocity<LatticeDescriptor<2, 9>>
{
    static constexpr const char* name = "D2Q9";
    static constexpr int D = 2;
    static constexpr int Q = 9;
    static constexpr amrex::Real cs2    = amrex::Real(1.0) / amrex::Real(3.0);
    static constexpr amrex::Real cs2inv = amrex::Real(3.0);
    static constexpr int nGhost = 1;

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static constexpr int cx(int q) noexcept {
        constexpr int d[9] = { 0, 1, 0, -1, 0, 1, -1, -1, 1 };
        return d[q];
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static constexpr int cy(int q) noexcept {
        constexpr int d[9] = { 0, 0, 1, 0, -1, 1, 1, -1, -1 };
        return d[q];
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static constexpr amrex::Real weights(int q) noexcept {
        constexpr amrex::Real d[9] = {
            amrex::Real(4.0/9.0),
            amrex::Real(1.0/9.0),  amrex::Real(1.0/9.0),
            amrex::Real(1.0/9.0),  amrex::Real(1.0/9.0),
            amrex::Real(1.0/36.0), amrex::Real(1.0/36.0),
            amrex::Real(1.0/36.0), amrex::Real(1.0/36.0)
        };
        return d[q];
    }

    // opposite[q]: index r such that c_r = -c_q  (used in bounce-back BCs)
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static constexpr int opposite(int q) noexcept {
        constexpr int d[9] = { 0, 3, 4, 1, 2, 7, 8, 5, 6 };
        return d[q];
    }
};

#else

// ── D3Q7 ──────────────────────────────────────────────────────────────────
// Rest + 6 axis-aligned (face) velocities, no edges or corners: the 3-D
// counterpart of D2Q5, with the same caveats. Its 4th-order moments
// sum_q w_q c_a^2 c_b^2 (a != b) are 0 and the shear fluxes sum_q c_a c_b f_q
// vanish identically, so it does not recover the Navier-Stokes stress. Intended
// for small test cases and advection-diffusion-type work (scalar transport),
// not for the momentum field.
// With face velocities only, sum_q w_q c_x^2 = 2 w_face = cs2, so cs2 = 1/3
// would force w0 = 0. This uses the standard advection-diffusion weights
// w0 = 1/4, w_face = 1/8, hence cs2 = 1/4 (not 1/3 as on the other lattices;
// everything downstream reads LatticeTag::cs2, so nu = cs2 (tau - 1/2) = (tau - 1/2)/4).
//   q:  0   1   2   3   4   5   6
// (cx): 0   1  -1   0   0   0   0
// (cy): 0   0   0   1  -1   0   0
// (cz): 0   0   0   0   0   1  -1
template <>
struct LatticeDescriptor<3, 7>
    : LatticeCVelocity<LatticeDescriptor<3, 7>>
{
    static constexpr const char* name = "D3Q7";
    static constexpr int D = 3;
    static constexpr int Q = 7;
    static constexpr amrex::Real cs2    = amrex::Real(1.0) / amrex::Real(4.0);
    static constexpr amrex::Real cs2inv = amrex::Real(4.0);
    static constexpr int nGhost = 1;

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static constexpr int cx(int q) noexcept {
        constexpr int d[7] = { 0, 1, -1, 0, 0, 0, 0 };
        return d[q];
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static constexpr int cy(int q) noexcept {
        constexpr int d[7] = { 0, 0, 0, 1, -1, 0, 0 };
        return d[q];
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static constexpr int cz(int q) noexcept {
        constexpr int d[7] = { 0, 0, 0, 0, 0, 1, -1 };
        return d[q];
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static constexpr amrex::Real weights(int q) noexcept {
        constexpr amrex::Real d[7] = {
            amrex::Real(1.0/4.0),                        // q=0: rest
            amrex::Real(1.0/8.0),  amrex::Real(1.0/8.0),  // q=1,2: ±x
            amrex::Real(1.0/8.0),  amrex::Real(1.0/8.0),  // q=3,4: ±y
            amrex::Real(1.0/8.0),  amrex::Real(1.0/8.0)   // q=5,6: ±z
        };
        return d[q];
    }

    // opposite[q]: index r such that c_r = -c_q  (used in bounce-back BCs)
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static constexpr int opposite(int q) noexcept {
        constexpr int d[7] = { 0, 2, 1, 4, 3, 6, 5 };
        return d[q];
    }
};

// ── D3Q15 ─────────────────────────────────────────────────────────────────
// Krueger Table 3.4 — D3Q15 velocity set in explicit form
//   q:  0   1   2   3   4   5   6   7   8   9  10  11  12  13  14
// (cx): 0   1  -1   0   0   0   0   1  -1   1  -1   1  -1  -1   1
// (cy): 0   0   0   1  -1   0   0   1  -1   1  -1  -1   1   1  -1
// (cz): 0   0   0   0   0   1  -1   1  -1  -1   1   1  -1   1  -1
//  Velocities: 1 rest, 6 face (±1,0,0),(0,±1,0),(0,0,±1), 8 corners (±1,±1,±1)
//  Weights: w0=2/9, w1-6=1/9, w7-14=1/72
template <>
struct LatticeDescriptor<3, 15>
    : LatticeCVelocity<LatticeDescriptor<3, 15>>
{
    static constexpr const char* name = "D3Q15";
    static constexpr int D = 3;
    static constexpr int Q = 15;
    static constexpr amrex::Real cs2    = amrex::Real(1.0) / amrex::Real(3.0);
    static constexpr amrex::Real cs2inv = amrex::Real(3.0);
    static constexpr int nGhost = 1;

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static constexpr int cx(int q) noexcept {
        constexpr int d[15] = { 0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, -1, 1 };
        return d[q];
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static constexpr int cy(int q) noexcept {
        constexpr int d[15] = { 0, 0, 0, 1, -1, 0, 0, 1, -1, 1, -1, -1, 1, 1, -1 };
        return d[q];
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static constexpr int cz(int q) noexcept {
        constexpr int d[15] = { 0, 0, 0, 0, 0, 1, -1, 1, -1, -1, 1, 1, -1, 1, -1 };
        return d[q];
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static constexpr amrex::Real weights(int q) noexcept {
        constexpr amrex::Real d[15] = {
            amrex::Real(2.0/9.0),                    // q=0: rest
            amrex::Real(1.0/9.0),  amrex::Real(1.0/9.0),  // q=1,2: ±x
            amrex::Real(1.0/9.0),  amrex::Real(1.0/9.0),  // q=3,4: ±y
            amrex::Real(1.0/9.0),  amrex::Real(1.0/9.0),  // q=5,6: ±z
            amrex::Real(1.0/72.0), amrex::Real(1.0/72.0), // q=7,8: (-1,-1,-1), (1,1,1)
            amrex::Real(1.0/72.0), amrex::Real(1.0/72.0), // q=9,10: (-1,-1,1), (1,1,-1)
            amrex::Real(1.0/72.0), amrex::Real(1.0/72.0), // q=11,12: (-1,1,-1), (1,-1,1)
            amrex::Real(1.0/72.0), amrex::Real(1.0/72.0)  // q=13,14: (1,-1,-1), (-1,1,1)
        };
        return d[q];
    }

    // opposite[q]: index r such that c_r = -c_q  (used in bounce-back BCs)
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static constexpr int opposite(int q) noexcept {
        constexpr int d[15] = { 0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13 };
        return d[q];
    }
};

// ── D3Q19 ─────────────────────────────────────────────────────────────────
// Krueger Table 3.5 — D3Q19 velocity set in explicit form
//   q:  0   1   2   3   4   5   6   7   8   9  10  11  12  13  14  15  16  17  18
// (cx): 0   1  -1   0   0   0   0   1  -1   1  -1   0   0   1  -1   1  -1   0   0
// (cy): 0   0   0   1  -1   0   0   1  -1   0   0   1  -1  -1   1   0   0   1  -1
// (cz): 0   0   0   0   0   1  -1   0   0   1  -1   1  -1   0   0  -1   1  -1   1
//  Velocities: 1 rest, 6 face (±1,0,0),(0,±1,0),(0,0,±1), 12 edge (all permutations)
//  Weights: w0=1/3, w1-6=1/18, w7-18=1/36
template <>
struct LatticeDescriptor<3, 19>
    : LatticeCVelocity<LatticeDescriptor<3, 19>>
{
    static constexpr const char* name = "D3Q19";
    static constexpr int D = 3;
    static constexpr int Q = 19;
    static constexpr amrex::Real cs2    = amrex::Real(1.0) / amrex::Real(3.0);
    static constexpr amrex::Real cs2inv = amrex::Real(3.0);
    static constexpr int nGhost = 1;

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static constexpr int cx(int q) noexcept {
        constexpr int d[19] = { 0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 0, 0, 1, -1, 1, -1, 0, 0 };
        return d[q];
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static constexpr int cy(int q) noexcept {
        constexpr int d[19] = { 0, 0, 0, 1, -1, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 1, -1 };
        return d[q];
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static constexpr int cz(int q) noexcept {
        constexpr int d[19] = { 0, 0, 0, 0, 0, 1, -1, 0, 0, 1, -1, 1, -1, 0, 0, -1, 1, -1, 1 };
        return d[q];
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static constexpr amrex::Real weights(int q) noexcept {
        constexpr amrex::Real d[19] = {
            amrex::Real(1.0/3.0),                        // q=0: rest
            amrex::Real(1.0/18.0), amrex::Real(1.0/18.0), // q=1,2: ±x
            amrex::Real(1.0/18.0), amrex::Real(1.0/18.0), // q=3,4: ±y
            amrex::Real(1.0/18.0), amrex::Real(1.0/18.0), // q=5,6: ±z
            amrex::Real(1.0/36.0), amrex::Real(1.0/36.0), // q=7,8: (-1,-1,0), (1,1,0)
            amrex::Real(1.0/36.0), amrex::Real(1.0/36.0), // q=9,10: (-1,0,-1), (1,0,1)
            amrex::Real(1.0/36.0), amrex::Real(1.0/36.0), // q=11,12: (0,-1,-1), (0,1,1)
            amrex::Real(1.0/36.0), amrex::Real(1.0/36.0), // q=13,14: (-1,1,0), (1,-1,0)
            amrex::Real(1.0/36.0), amrex::Real(1.0/36.0), // q=15,16: (-1,0,1), (1,0,-1)
            amrex::Real(1.0/36.0), amrex::Real(1.0/36.0)  // q=17,18: (0,-1,1), (0,1,-1)
        };
        return d[q];
    }

    // opposite[q]: index r such that c_r = -c_q  (used in bounce-back BCs)
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static constexpr int opposite(int q) noexcept {
        constexpr int d[19] = { 0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17 };
        return d[q];
    }
};

// ── D3Q27 ─────────────────────────────────────────────────────────────────
// Krueger Table 3.6 — D3Q27 velocity set in explicit form
// i:     0  1  2  3  4  5  6  7  8  9  10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26
// cix:   0  1 -1  0  0  0  0  1 -1  1 -1  0  0  1 -1  1 -1  0  0  1 -1  1 -1  1 -1 -1  1
// ciy:   0  0  0  1 -1  0  0  1 -1  0  0  1 -1 -1  1  0  0  1 -1  1 -1  1 -1 -1  1  1 -1
// ciz:   0  0  0  0  0  1 -1  0  0  1 -1  1 -1  0  0 -1  1 -1  1  1 -1 -1  1  1 -1  1 -1
//  Velocities: 1 rest, 6 face (±x,±y,±z), 12 edge, 8 corners (full 3x3x3 cube)
//  Weights: w0=8/27, w1-6=2/27, w7-18=1/54, w19-26=1/216
template <>
struct LatticeDescriptor<3, 27>
    : LatticeCVelocity<LatticeDescriptor<3, 27>>
{
    static constexpr const char* name = "D3Q27";
    static constexpr int D = 3;
    static constexpr int Q = 27;
    static constexpr amrex::Real cs2    = amrex::Real(1.0) / amrex::Real(3.0);
    static constexpr amrex::Real cs2inv = amrex::Real(3.0);
    static constexpr int nGhost = 1;

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static constexpr int cx(int q) noexcept {
        constexpr int d[27] = {
            0,                                  // q=0: rest
            1, -1, 0, 0, 0, 0,                  // q=1-6: face (+x,-x,+y,-y,+z,-z)
            1, -1, 1, -1, 0, 0, 1, -1, 1, -1, 0, 0,  // q=7-18: edge
            1, -1, 1, -1, 1, -1, -1, 1          // q=19-26: corners
        };
        return d[q];
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static constexpr int cy(int q) noexcept {
        constexpr int d[27] = {
            0,                                  // q=0: rest
            0, 0, 1, -1, 0, 0,                  // q=1-6: face
            1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 1, -1,  // q=7-18: edge
            1, -1, 1, -1, -1, 1, 1, -1           // q=19-26: corners
        };
        return d[q];
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static constexpr int cz(int q) noexcept {
        constexpr int d[27] = {
            0,                                  // q=0: rest
            0, 0, 0, 0, 1, -1,                  // q=1-6: face
            0, 0, 1, -1, 1, -1, 0, 0, -1, 1, -1, 1,  // q=7-18: edge
            1, -1, -1, 1, 1, -1, 1, -1          // q=19-26: corners
        };
        return d[q];
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static constexpr amrex::Real weights(int q) noexcept {
        constexpr amrex::Real d[27] = {
            amrex::Real(8.0/27.0),                        // q=0: rest
            amrex::Real(2.0/27.0), amrex::Real(2.0/27.0), // q=1,2: -x,+x
            amrex::Real(2.0/27.0), amrex::Real(2.0/27.0), // q=3,4: -y,+y
            amrex::Real(2.0/27.0), amrex::Real(2.0/27.0), // q=5,6: -z,+z
            amrex::Real(1.0/54.0), amrex::Real(1.0/54.0), // q=7,8: (1,1,0), (-1,-1,0)
            amrex::Real(1.0/54.0), amrex::Real(1.0/54.0), // q=9,10: (1,0,1), (-1,0,-1)
            amrex::Real(1.0/54.0), amrex::Real(1.0/54.0), // q=11,12: (0,1,1), (0,-1,-1)
            amrex::Real(1.0/54.0), amrex::Real(1.0/54.0), // q=13,14: (1,-1,0), (-1,1,0)
            amrex::Real(1.0/54.0), amrex::Real(1.0/54.0), // q=15,16: (1,0,-1), (-1,0,1)
            amrex::Real(1.0/54.0), amrex::Real(1.0/54.0), // q=17,18: (0,1,-1), (0,-1,1)
            amrex::Real(1.0/216.0), amrex::Real(1.0/216.0), // q=19,20: (1,1,1), (-1,-1,-1)
            amrex::Real(1.0/216.0), amrex::Real(1.0/216.0), // q=21,22: (1,1,-1), (-1,-1,1)
            amrex::Real(1.0/216.0), amrex::Real(1.0/216.0), // q=23,24: (1,-1,1), (-1,1,-1)
            amrex::Real(1.0/216.0), amrex::Real(1.0/216.0)  // q=25,26: (-1,1,1), (1,-1,-1)
        };
        return d[q];
    }

    // opposite[q]: index r such that c_r = -c_q  (used in bounce-back BCs)
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static constexpr int opposite(int q) noexcept {
        constexpr int d[27] = {
            0,  2,  1,  4,  3,  6,  5,  // q=0-6: rest, (-x↔+x), (-y↔+y), (-z↔+z)
            8,  7, 10,  9, 12, 11, 14, 13, 16, 15, 18, 17,  // q=7-18: edge opposites
            20, 19, 22, 21, 24, 23, 26, 25                   // q=19-26: corner opposites
        };
        return d[q];
    }
};

#endif

// ── Convenience aliases ────────────────────────────────────────────────────
#if (AMREX_SPACEDIM == 2)
using D2Q5  = LatticeDescriptor<2,  5>;
using D2Q9  = LatticeDescriptor<2,  9>;
#else
using D3Q7  = LatticeDescriptor<3,  7>;
using D3Q15 = LatticeDescriptor<3, 15>;
using D3Q19 = LatticeDescriptor<3, 19>;
using D3Q27 = LatticeDescriptor<3, 27>;
#endif

} // namespace muphfasa

#endif // MUPHFASA_LATTICE_DESCRIPTOR_H
