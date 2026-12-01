// ISimulation.H — Non-templated interface implemented by SimulationImpl<LatticeTag>.
// Lets callers (main.cpp) drive the simulation without knowing which
// LatticeTag was selected at runtime; see SimulationFactory.H for how that
// selection happens.

#ifndef MUPHFASA_ISIMULATION_H
#define MUPHFASA_ISIMULATION_H

#include <AMReX_MultiFab.H>
#include <AMReX_REAL.H>

#include <LBM/Units.H>

#ifdef AMREX_USE_EB
#include <AMReX_EBFabFactory.H>
#include <AMReX_MultiCutFab.H>
#endif

namespace muphfasa {

class ISimulation
{
public:
    virtual ~ISimulation() = default;

    // ── Lifecycle ─────────────────────────────────────────────────────────
    virtual void initialize() = 0;
    virtual void advance() = 0;
    virtual void updateMacroscopic(int step, bool phys) = 0;
    virtual void writeOutput(int step) = 0;

    // ── State accessors ───────────────────────────────────────────────────
    virtual const amrex::MultiFab& f()   const noexcept = 0;
    virtual const amrex::MultiFab& rho() const noexcept = 0;
    virtual const amrex::MultiFab& vel() const noexcept = 0;

    virtual amrex::Real time() const noexcept = 0;

    // First step index the main loop should run: 0 for a fresh start, or the
    // step after the checkpoint's when restarting (amr.restart).
    virtual int startStep() const noexcept = 0;

    // BGK relaxation parameter actually in use (omega = 1/tau), derived from
    // UnitConverter::relaxationTime<LatticeTag>() -- see SimulationImpl's
    // constructor.
    virtual amrex::Real omega() const noexcept = 0;
    virtual const UnitConverter& units() const noexcept = 0;
    virtual const amrex::Geometry& geom() const noexcept = 0;
    virtual bool hasEB() const noexcept = 0;
#ifdef AMREX_USE_EB
    // Valid only if hasEB(): the EB factory (node types, vfrac) and the
    // per-link wall fractions (see LBM/BCTypes/EmbeddedBoundary.H).
    virtual const amrex::EBFArrayBoxFactory& EBFactory() const noexcept = 0;
    virtual const amrex::MultiCutFab& qval() const noexcept = 0;
#endif
};

} // namespace muphfasa

#endif // MUPHFASA_ISIMULATION_H
