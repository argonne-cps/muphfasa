#!/usr/bin/env python3
"""convergence.py — Grid study of the Schafer & Turek (1996) 2D-1 benchmark (Re = 20, EB, Bouzidi walls).

Runs the steady cylinder-in-channel benchmark of inputs_re20 (2.2 m x 0.41 m channel,
D = 0.1 m cylinder at (0.2, 0.2), parabolic inflow with Um = 0.3 m/s, Re = 20) at
D/dx = 20, 30, 40 cells (default; D must be a multiple of 10 so the channel height
4.1 D is a whole number of cells). Every length is fixed in metres, so the geometry
is identical at each resolution and the cylinder center falls on a cell corner.

Quantities (steady state):
  Cd, Cl    drag / lift coefficients 2 F / (rho U_mean^2 D) by momentum exchange over
            the EB links (mean of the last --tail fraction of the run)
  Lr/D      recirculation length x_r - x_rear on the line y = 0.2 m, in D
  u_probe   u/U_mean at the wake probe (test.probe)
  u(x)      the profile u/U_mean along y = 0.2 m (fine profile interpolated to the
            coarse cell centers), L2-normalised
and the benchmark intervals (Schafer & Turek 1996, Table 3): Cd 5.57 - 5.59,
Cl 0.0104 - 0.0110, Lr = x_r - 0.25 m 0.0842 - 0.0852 m (0.842 - 0.852 D).

Observed order from three resolutions h1 > h2 > h3 (any ratios): with q(h) = q* + C h^p
the differences d12 = |q(h2) - q(h1)|, d23 = |q(h3) - q(h2)| satisfy
    d12 / d23 = (h1^p - h2^p) / (h2^p - h3^p),
solved for p by bisection. The Richardson-extrapolated value uses p = 2 from the two
finest grids. The exit code is nonzero when an extrapolated benchmark quantity falls
outside its interval (widened by --band-slack, default 0) or when the worst observed
order of the --check quantities (default Cd) is below --min-order (default 1.5).

Resolution scaling: lbm.tau is pinned (diffusive scaling), so nu_lat is the same at
every D, u_lat falls as 1/D and the run length (--conv-times convective times
D/U_mean, default 100) grows as D^2.

Usage:
    cd tests/regression/cylinder2d
    python3 convergence.py --exe <cmake-built test_cylinder2d> --launcher "mpirun -np 8"
    python3 convergence.py --diameters 20 40 80
    python3 convergence.py --wall-model halfway   # first-order reference for comparison
    python3 convergence.py --reuse                # re-analyze existing runs

Requires numpy (and matplotlib for the plot).
"""

import argparse
import csv
import math
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
CS2 = 1.0 / 3.0

QUANTITIES = ("cd", "cl", "lr", "u_probe", "u_axis")
SCALARS = ("cd", "cl", "lr", "u_probe")
LABELS = {"cd": "Cd", "cl": "Cl", "lr": "Lr/D", "u_probe": "u_probe/U", "u_axis": "u(x) axis L2"}
# Schafer & Turek (1996), benchmark 2D-1 (Lr in D = 0.1 m)
BENCHMARK = {"cd": (5.57, 5.59), "cl": (0.0104, 0.0110), "lr": (0.842, 0.852)}

BUILD_HELP = (
    "Build it first, either\n"
    "  cd tests/regression/cylinder2d && make -j DIM=2        (GNUmake; USE_EB=TRUE is set there)\n"
    "or\n"
    "  cmake -S . -B build2d -Dmuphfasa_DIM=2 -Dmuphfasa_ENABLE_EB=ON -Dmuphfasa_BUILD_TESTS=ON\n"
    "  cmake --build build2d -j --target test_cylinder2d\n"
    "and/or point to the executable with --exe or $CYLINDER2D_EXE.")


def find_solver(explicit=None) -> Path:
    """--exe, then $CYLINDER2D_EXE, then a GNUmake build here, then a CMake build."""
    if explicit is None and os.environ.get("CYLINDER2D_EXE"):
        explicit = os.environ["CYLINDER2D_EXE"]
    if explicit is not None:
        exe = Path(explicit).expanduser().resolve()
        if not exe.is_file():
            raise FileNotFoundError(f"solver executable not found: {exe}")
        return exe
    candidates = sorted(HERE.glob("test_cylinder2d*2d*.ex")) + sorted(
        REPO_ROOT.glob("build*/tests/test_cylinder2d"))
    if not candidates:
        raise FileNotFoundError("no test_cylinder2d executable found.\n" + BUILD_HELP)
    return candidates[0]


def input_value(inputs_path: Path, key: str, overrides=()) -> list:
    """Whitespace-split value of `key` from an AMReX inputs file; the last matching
    key=value in `overrides` wins (same rule as the command line)."""
    for item in reversed(list(overrides)):
        k, _, v = item.partition("=")
        if k.strip() == key:
            return v.split()
    text = Path(inputs_path).read_text()
    m = re.search(rf"^\s*{re.escape(key)}\s*=\s*([^\n#]+)", text, re.MULTILINE)
    if not m:
        raise ValueError(f"could not find {key!r} in {inputs_path}")
    return m.group(1).split()


def input_float(inputs_path: Path, key: str, overrides=()) -> float:
    return float(input_value(inputs_path, key, overrides)[0])


def run_solver(exe: Path, inputs_path: Path, run_dir: Path, overrides, launcher=()) -> int:
    """Run the solver in run_dir; nonzero just means one of the test's own checks failed."""
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "run.log", "w") as log:
        proc = subprocess.run([*launcher, str(exe), str(inputs_path), *overrides],
                              cwd=run_dir, stdout=log, stderr=subprocess.STDOUT)
    return proc.returncode


def read_csv(path: Path) -> dict:
    data = np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True))
    return {name: np.asarray(data[name], dtype=float) for name in data.dtype.names}


def recirculation_length(x: np.ndarray, u: np.ndarray, x_rear: float, diameter: float) -> float:
    """Lr/D: first return to u >= 0 after the reversed flow behind the body (as in test_cylinder2d)."""
    started = False
    for i in range(1, len(x)):
        if x[i] <= x_rear:
            continue
        if u[i] < 0.0:
            started = True
        if started and u[i] >= 0.0:
            return (x[i - 1] + (x[i] - x[i - 1]) * (-u[i - 1]) / (u[i] - u[i - 1]) - x_rear) / diameter
    return float("nan")


def run_one(D: int, args, solver_exe: Path, inputs: Path, base_overrides: list) -> dict:
    tau = input_float(inputs, "lbm.tau", base_overrides)
    Lx, Ly = (float(v) for v in input_value(inputs, "geometry.prob_hi", base_overrides))
    radius = input_float(inputs, "eb.radius", base_overrides)
    cx = float(input_value(inputs, "eb.center", base_overrides)[0])
    Dphys = 2.0 * radius
    # units.Re = U_ref * Lx / nu with U_ref the inflow peak (bc.lox_Uin); U_mean = 2/3 of it
    Re_peak_D = input_float(inputs, "units.Re", base_overrides) * Dphys / Lx
    Nx, Ny = round(Lx / Dphys * D), round(Ly / Dphys * D)
    if abs(Nx * Dphys / D - Lx) > 1e-9 * Lx or abs(Ny * Dphys / D - Ly) > 1e-9 * Ly:
        raise ValueError(f"D = {D} does not give a whole number of cells for the {Lx} x {Ly} domain")
    u_peak = (tau - 0.5) * CS2 * Re_peak_D / D
    u_mean = 2.0 / 3.0 * u_peak
    steps = max(1, math.ceil(args.conv_times * D / u_mean))
    sample_int = max(1, steps // args.samples)

    run_dir = args.run_dir / f"D{D}"
    if not args.reuse:
        overrides = [
            *base_overrides,
            f"grid.ncells={Nx} {Ny}",
            f"grid.max_grid_size={4 * D}",
            f"sim.max_step={steps}",
            f"test.sample_int={sample_int}",
            "cylinder2d.csv_prefix=cyl",
            "amr.plot_int=0",   # <= 0 disables plotfiles and checkpoints: no output files
            "amr.chk_int=0",
        ]
        print(f"D={D:4d}  grid={Nx}x{Ny}  steps={steps:8d}  u_peak={u_peak:.4g}  "
              f"Ma={u_peak * math.sqrt(3):.3f}  -> {run_dir}", flush=True)
        rc = run_solver(solver_exe, inputs, run_dir, overrides, shlex.split(args.launcher))
        if rc != 0:
            print(f"  note: test_cylinder2d exited {rc} (its benchmark bands are not met at this "
                  f"resolution; recording results anyway)")

    hist = read_csv(run_dir / "cyl_history.csv")
    axis = read_csv(run_dir / "cyl_centerline.csv")
    n_tail = max(2, int(args.tail * len(hist["cd"])))
    cd_tail = hist["cd"][-n_tail:]
    row = {
        "D": D,
        "dx": Dphys / D,
        "steps": int(hist["step"][-1]),
        "u_peak": u_peak,
        "Ma": u_peak * math.sqrt(3.0),
        "cd": float(np.mean(cd_tail)),
        "cl": float(np.mean(hist["cl"][-n_tail:])),
        "cd_drift": float(abs(cd_tail[-1] - cd_tail[0]) / abs(np.mean(cd_tail))),
        "u_probe": float(np.mean(hist["u_probe"][-n_tail:])),
        "lr": recirculation_length(axis["x"], axis["u_over_U"], cx + radius, Dphys),
    }
    row["_axis"] = axis
    return row


def observed_order(d12: float, d23: float, h1: float, h2: float, h3: float):
    """p with d12/d23 = (h1^p - h2^p)/(h2^p - h3^p); None if no root in (0.05, 12)."""
    if d12 <= 0 or d23 <= 0:
        return None
    target = d12 / d23
    f = lambda p: (h1 ** p - h2 ** p) / (h2 ** p - h3 ** p) - target
    lo, hi = 0.05, 12.0
    if f(lo) * f(hi) > 0:
        return None
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f(lo) * f(mid) <= 0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def self_convergence(rows: list) -> None:
    """Fill d_<q> (difference to the next-coarser grid) and order_<q>."""
    for i, row in enumerate(rows):
        if i == 0:
            continue
        coarse = rows[i - 1]
        for q in SCALARS:
            row[f"d_{q}"] = abs(row[q] - coarse[q])
        u_f = np.interp(coarse["_axis"]["x"], row["_axis"]["x"], row["_axis"]["u_over_U"])
        u_c = coarse["_axis"]["u_over_U"]
        row["d_u_axis"] = float(np.sqrt(np.mean((u_f - u_c) ** 2)) / np.max(np.abs(u_c)))
    for i, row in enumerate(rows):
        if i < 2:
            continue
        a, b = rows[i - 2], rows[i - 1]
        for q in QUANTITIES:
            p = observed_order(b[f"d_{q}"], row[f"d_{q}"], a["dx"], b["dx"], row["dx"])
            if p is not None:
                row[f"order_{q}"] = p


def richardson(rows: list, order: float = 2.0) -> dict:
    if len(rows) < 2:
        return {}
    fine, coarse = rows[-1], rows[-2]
    r = fine["D"] / coarse["D"]
    return {q: fine[q] + (fine[q] - coarse[q]) / (r ** order - 1.0) for q in SCALARS}


def print_tables(rows: list, extrap: dict) -> None:
    head = f"{'D/dx':>5}{'steps':>9}{'Ma':>7}{'Cd':>10}{'Cl':>10}{'Lr/D':>10}{'u_probe':>10}{'Cd drift':>10}"
    print("\n" + head)
    print("-" * len(head))
    for r in rows:
        print(f"{r['D']:>5}{r['steps']:>9}{r['Ma']:>7.3f}{r['cd']:>10.5f}{r['cl']:>10.6f}"
              f"{r['lr']:>10.5f}{r['u_probe']:>10.5f}{r['cd_drift']:>10.1e}")
    if len(rows) < 2:
        return
    print("\nSelf-convergence: difference to the next-coarser grid  [observed order]")
    head = f"{'D/dx':>5}" + "".join(f"{LABELS[q]:>18}" for q in QUANTITIES)
    print(head)
    print("-" * len(head))
    for r in rows[1:]:
        cells = []
        for q in QUANTITIES:
            s = f"{r[f'd_{q}']:.2e}"
            o = r.get(f"order_{q}")
            s += f" [{o:4.2f}]" if o is not None else "        "
            cells.append(f"{s:>18}")
        print(f"{r['D']:>5}" + "".join(cells))
    print(f"\nRichardson (p=2) extrapolation from D/dx = {rows[-2]['D']}, {rows[-1]['D']}"
          f" vs Schafer & Turek (1996):")
    for q, v in extrap.items():
        band = BENCHMARK.get(q)
        if band:
            mid = 0.5 * (band[0] + band[1])
            fine = rows[-1][q]
            print(f"  {LABELS[q]:>6}: finest {fine:.5f} ({(fine - mid) / mid:+.2%}), extrapolated {v:.5f} "
                  f"({(v - mid) / mid:+.2%})   benchmark {band[0]} - {band[1]}")
        else:
            print(f"  {LABELS[q]:>6}: extrapolated {v:.5f}")


def plot_convergence(rows: list, extrap: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a_self, a_val) = plt.subplots(1, 2, figsize=(12, 4.8))
    if len(rows) >= 2:
        dx_c = [p["dx"] for p in rows[:-1]]
        d0 = None
        for q in QUANTITIES:
            vals = [r[f"d_{q}"] for r in rows[1:]]
            a_self.loglog(dx_c, vals, "o-", label=LABELS[q])
            d0 = d0 or (dx_c[0], vals[0])
        a_self.loglog(dx_c, [d0[1] * (d / d0[0]) ** 2 for d in dx_c], "k--", label="2nd-order reference")
        a_self.invert_xaxis()
    a_self.set_xlabel("coarse-grid dx of the pair  [m]")
    a_self.set_ylabel("|q(D/dx) - q(D/(2dx))|")
    a_self.set_title("self-convergence")
    a_self.legend(fontsize=8)
    a_self.grid(True, which="both", ls=":")

    dx = [r["dx"] for r in rows]
    for q, c in (("cd", "C0"), ("cl", "C1"), ("lr", "C2")):
        lo, hi = BENCHMARK[q]
        mid = 0.5 * (lo + hi)
        a_val.loglog(dx, [max(abs(r[q] - mid) / mid, 1e-6) for r in rows], "o-", color=c,
                     label=f"{LABELS[q]} vs benchmark midpoint {mid:g}")
        a_val.axhline(0.5 * (hi - lo) / mid, color=c, ls=":", lw=1)
    if rows:
        e0 = max(abs(rows[0]["cd"] - 5.58) / 5.58, 1e-6)
        a_val.loglog(dx, [e0 * (d / dx[0]) ** 2 for d in dx], "k--", label="2nd-order reference")
    a_val.invert_xaxis()
    a_val.set_xlabel("dx  [m]")
    a_val.set_ylabel("relative distance to the benchmark (dotted: half interval)")
    a_val.set_title("Schafer & Turek 2D-1")
    a_val.legend(fontsize=8)
    a_val.grid(True, which="both", ls=":")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exe", type=Path, default=None,
                        help="2-D test_cylinder2d executable (default: auto-detect)")
    parser.add_argument("--inputs", type=Path, default=HERE / "inputs_re20",
                        help="base inputs file (default: ./inputs_re20)")
    parser.add_argument("--diameters", type=int, nargs="+", default=[20, 30, 40],
                        help="resolutions D/dx, multiples of 10 (default: 20 30 40)")
    parser.add_argument("--launcher", default="",
                        help='prefix for the solver command, e.g. --launcher "mpirun -np 4" '
                             "(MPI builds only; default: run serially)")
    parser.add_argument("--wall-model", choices=("bouzidi", "halfway"), default=None,
                        help="eb.wall_model for every run (default: the solver default, bouzidi)")
    parser.add_argument("--conv-times", type=float, default=100.0,
                        help="run length in convective times D/U_mean (default: 100)")
    parser.add_argument("--samples", type=int, default=400,
                        help="history samples per run (default: 400)")
    parser.add_argument("--tail", type=float, default=0.05,
                        help="fraction of the history averaged for Cd, Cl and u_probe (default: 0.05)")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                        help="extra inputs override, e.g. --set lbm.tau=0.6 (repeatable)")
    parser.add_argument("--run-dir", type=Path, default=HERE / "convergence_runs",
                        help="where runs go, one D<n>/ subdirectory each")
    parser.add_argument("--reuse", action="store_true",
                        help="don't run the solver; analyze the CSVs already in --run-dir")
    parser.add_argument("--min-order", type=float, default=1.5,
                        help="exit non-zero when the worst observed order of the --check quantities "
                             "falls below this (default: 1.5)")
    parser.add_argument("--check", nargs="+", choices=QUANTITIES, default=["cd"],
                        help="quantities the order check applies to (default: cd; Lr and Cl are not "
                             "cleanly second order at D = 20-40, see README.md)")
    parser.add_argument("--band-slack", type=float, default=0.0,
                        help="relative widening of the benchmark intervals for the pass/fail check "
                             "of the extrapolated values (default: 0)")
    parser.add_argument("--csv", type=Path, default=HERE / "cylinder2d_convergence.csv",
                        help="where to write the results table")
    parser.add_argument("--plot", type=Path, default=HERE / "cylinder2d_convergence.png",
                        help="where to write the convergence plot")
    parser.add_argument("--no-plot", action="store_true", help="skip the matplotlib plot")
    args = parser.parse_args()

    Ds = sorted(set(args.diameters))
    if any(D % 10 for D in Ds):
        parser.error("--diameters must be multiples of 10 (the channel height is 4.1 D)")

    overrides = list(args.overrides)
    if args.wall_model:
        overrides.append(f"eb.wall_model={args.wall_model}")

    solver_exe = None if args.reuse else find_solver(args.exe)
    inputs = args.inputs.resolve()
    args.run_dir = args.run_dir.resolve()

    rows = [run_one(D, args, solver_exe, inputs, overrides) for D in Ds]
    self_convergence(rows)
    extrap = richardson(rows)
    print_tables(rows, extrap)

    keys = []
    for r in rows:
        keys += [k for k in r if not k.startswith("_") and k not in keys]
    with open(args.csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys, restval="")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: v for k, v in r.items() if not k.startswith("_")})
    print(f"\nWrote {args.csv}")

    if not args.no_plot:
        plot_convergence(rows, extrap, args.plot)

    ok = True
    for q, (lo, hi) in BENCHMARK.items():
        if q not in extrap:
            continue
        slack = args.band_slack * 0.5 * (lo + hi)
        inside = lo - slack <= extrap[q] <= hi + slack
        ok &= inside
        print(f"{'PASS' if inside else 'FAIL'}  benchmark {LABELS[q]}: extrapolated {extrap[q]:.5f} "
              f"(interval {lo} - {hi}" + (f", slack {args.band_slack:.1%}" if slack else "") + ")")

    orders = {q: rows[-1].get(f"order_{q}") for q in args.check}
    if len(rows) < 3 or any(v is None for v in orders.values()):
        print("note: the order check needs at least three resolutions with monotone differences; not checked")
        return 0 if ok else 1
    worst_q = min(orders, key=orders.get)
    worst = orders[worst_q]
    good = worst >= args.min_order
    ok &= good
    print(f"{'PASS' if good else 'FAIL'}  convergence: worst observed order {worst:.2f} "
          f"({LABELS[worst_q]}; require >= {args.min_order})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
