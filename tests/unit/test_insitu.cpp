// test_insitu.cpp — InSitu hook: input parsing, cadence, and the behaviour that
// differs between builds with and without Ascent.
//   - defaults: interval 0, never due, constructing the hook is harmless
//   - insitu.interval = N is due on multiples of N only (negative = off)
//   - without Ascent: a positive interval aborts with a rebuild hint
//   - with Ascent: a missing actions file aborts, an existing one is accepted
// The Ascent rendering itself is exercised by running the solver, not here.

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include "IO/InSitu.H"
#include "IO/InputParser.H"

#include <cstdio>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <string>

using namespace muphfasa;

namespace {

void expect(bool ok, const std::string& what)
{
    if (!ok) { throw std::runtime_error(what); }
}

// ParmParse queries return the last definition, so add() shadows earlier values.
void setInsitu(int interval, const std::string& actions)
{
    amrex::ParmParse pp("insitu");
    pp.add("interval", interval);
    pp.add("actions_file", actions);
}

// True if constructing InSitu aborts (amrex.throw_exception turns Abort into an exception).
bool constructionAborts(const InputParser& params, std::string* msg = nullptr)
{
    try {
        InSitu hook(params);
    } catch (const std::exception& e) {
        if (msg) { *msg = e.what(); }
        return true;
    }
    return false;
}

void testDefaults()
{
    const InputParser params;
    expect(params.insituInterval() == 0, "default insitu.interval must be 0");
    expect(params.insituActionsFile() == "ascent_actions.yaml", "default actions file name");
    expect(params.insituBackend().empty(), "default insitu.backend must be empty");

    InSitu hook(params);
    for (int step : {0, 1, 5, 100}) { expect(!hook.due(step), "interval 0 must never be due"); }
    amrex::Print() << "  defaults ........................ ok\n";
}

void testCadence(const std::string& actions)
{
    setInsitu(5, actions);
    const InputParser params;
    expect(params.insituInterval() == 5, "insitu.interval not parsed");
    expect(params.insituActionsFile() == actions, "insitu.actions_file not parsed");
#ifdef AMREX_USE_ASCENT
    InSitu hook(params);
    expect(hook.interval() == 5, "interval accessor");
    for (int step : {0, 5, 10, 500}) { expect(hook.due(step), "must be due on multiples of 5"); }
    for (int step : {1, 4, 6, 99})   { expect(!hook.due(step), "must not be due off the interval"); }
#endif

    // a negative interval is treated as off
    setInsitu(-3, actions);
    const InputParser neg;
    InSitu off(neg);
    expect(!off.due(0) && !off.due(3) && off.interval() == 0, "negative interval must disable in situ");
    amrex::Print() << "  cadence ......................... ok\n";
}

void testBuildDependent(const std::string& actions)
{
#ifndef AMREX_USE_ASCENT
    setInsitu(5, actions);
    std::string msg;
    expect(constructionAborts(InputParser(), &msg), "interval > 0 without Ascent must abort");
    expect(msg.find("without Ascent") != std::string::npos, "abort message should mention the missing Ascent build");
    amrex::Print() << "  interval > 0, no Ascent ......... aborts as expected\n";
#else
    setInsitu(5, "no_such_actions_file.yaml");
    std::string msg;
    expect(constructionAborts(InputParser(), &msg), "missing actions file must abort");
    expect(msg.find("not found") != std::string::npos, "abort message should say the actions file was not found");

    setInsitu(5, actions);
    expect(!constructionAborts(InputParser()), "existing actions file must be accepted");
    amrex::Print() << "  actions file check .............. ok\n";
#endif
}

} // namespace

int main(int argc, char* argv[])
{
    amrex::Initialize(argc, argv, std::function<void()>([] {
        amrex::ParmParse pp("amrex");
        pp.add("throw_exception", 1);
    }));
    int rc = 0;
    {
        amrex::Print() << "\n=== InSitu hook (DIM=" << AMREX_SPACEDIM << ") ===\n";
        const std::string actions = "test_insitu_actions.yaml";
        if (amrex::ParallelDescriptor::IOProcessor()) { std::ofstream(actions) << "# empty\n"; }
        amrex::ParallelDescriptor::Barrier();
        try {
            testDefaults();
            testCadence(actions);
            testBuildDependent(actions);
            amrex::Print() << "All in situ tests passed.\n";
        } catch (const std::exception& e) {
            amrex::Print() << "FAILED: " << e.what() << "\n";
            rc = 1;
        }
        amrex::ParallelDescriptor::Barrier();
        if (amrex::ParallelDescriptor::IOProcessor()) { std::remove(actions.c_str()); }
    }
    amrex::Finalize();
    return rc;
}
