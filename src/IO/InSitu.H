// InSitu.H — In situ visualization / analysis hook (Ascent).
// Called from the simulation's output step: hands density and velocity (in
// physical units)  to Ascent through AMReX's
// Conduit Blueprint converter, then runs the actions in an Ascent actions
// file (slices, contours, pseudocolor renders, ...). Synchronous: the solver
// waits for Ascent to finish.
//
// Needs a build with Ascent (-Dmuphfasa_ENABLE_ASCENT=ON, or GNUMake
// USE_CONDUIT=TRUE USE_ASCENT=TRUE). Without it the class is inert as long as
// insitu.interval is 0 and aborts with a rebuild hint otherwise.

#ifndef MUPHFASA_INSITU_H
#define MUPHFASA_INSITU_H

#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>
#include <AMReX_REAL.H>

#include <memory>
#include <string>

namespace muphfasa {

class InputParser;

class InSitu
{
public:
    // Reads insitu.interval / actions_file / backend. Aborts if the interval is
    // positive but Ascent is not built in, or the actions file is missing.
    explicit InSitu(const InputParser& params);
    ~InSitu();

    InSitu(const InSitu&)            = delete;
    InSitu& operator=(const InSitu&) = delete;

    // True on steps where execute() should run (interval > 0 and step % interval == 0).
    bool due(int step) const noexcept { return m_interval > 0 && step % m_interval == 0; }

    int interval() const noexcept { return m_interval; }

    // Publish the fields to Ascent and run its actions. rho_phys: 1 component,
    // vel_phys: AMREX_SPACEDIM components, same layout and ghost width. Ghost
    // cells, if any, must be filled: Ascent's filters (gradient, vorticity) read them.
    // Variables seen by Ascent: density, vx, vy[, vz].
    void execute(const amrex::MultiFab& rho_phys,
                 const amrex::MultiFab& vel_phys,
                 const amrex::Geometry& geom,
                 amrex::Real            t_phys,
                 int                    step);

private:
    struct Impl;

    int                   m_interval = 0;
    std::string           m_actions_file;
    std::string           m_backend;
    std::unique_ptr<Impl> m_impl;
};

} // namespace muphfasa

#endif // MUPHFASA_INSITU_H
