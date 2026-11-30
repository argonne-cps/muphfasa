#!/usr/bin/env python3
"""convergence.py — resolution study for the EB pipe_poiseuille regression test.

Runs test_pipe_poiseuille at three cross-section resolutions n (default 2-D:
16 32 64; 3-D: 20 30 40), keeping the *physical* problem fixed: the EB walls
(eb.wall_lo/hi in 2-D, eb.radius/center in 3-D) stay put while dx = 1/n
shrinks, so the geometry is self-similar and only finer. lbm.tau is pinned
(default 0.8 from the inputs), so nu_lat is constant (diffusive scaling), and
forcing.accel is scaled like 1/dx so U_max (and hence Ma ~ 0.086) stays
constant. Every run lasts --time-factor H^2/nu_lat (2-D, H = wall separation)
or R^2/nu_lat (3-D), i.e. the same number of diffusive times, so all
resolutions are compared at steady state.

The observed order of the L2 profile error is
    p = log(e(n_prev) / e(n)) / log(n / n_prev)
reported per consecutive pair for l2_rel_err and max_rel_err (parsed from the
RESULT line of the solver log). The script exits nonzero when the worst l2
order falls below --min-order (default 1.7; ~2 expected for Bouzidi, but the
pair-wise order fluctuates with the wall fraction q, see README.md).

Usage:
    cd tests/regression/pipe_poiseuille
    python3 convergence.py --exe /tmp/build_pipe2d/tests/test_pipe_poiseuille
    python3 convergence.py --exe /tmp/build_pipe3d/tests/test_pipe_poiseuille --dim 3
    python3 convergence.py --exe ... --wall-model halfway      # first-order reference
    python3 convergence.py --exe ... --set sim.max_step=100    # any inputs override

Writes convergence_runs/<dim>d_N<n>/run.log per resolution and a CSV table.
Requires only the Python standard library.
"""

import argparse
import csv
import math
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CS2 = 1.0 / 3.0
RESULT_RE = re.compile(
    r"RESULT max_rel_err=(\S+) l2_rel_err=(\S+) max_transverse=(\S+) "
    r"flow_rel_err=(\S+) steady_drift=(\S+)")

# Physical setup read from the inputs files (kept fixed across resolutions).
WALL_LO, WALL_HI = 0.07, 0.96     # 2-D channel walls [physical]
RADIUS = 0.4                      # 3-D pipe radius [physical]


def lattice_nu(tau: float) -> float:
    return (tau - 0.5) * CS2


def run_one(n: int, dim: int, tau: float, time_factor: float, exe: Path,
            base_inputs: Path, run_dir: Path, extra_overrides: list) -> dict:
    nu = lattice_nu(tau)
    nx = max(4, n // 5)                       # keep the x extent modest (periodic, uniform)
    dx = 1.0 / n
    if dim == 2:
        h_lat = (WALL_HI - WALL_LO) / dx       # wall separation in cells
        steps = max(1, round(time_factor * h_lat * h_lat / nu))
        accel = 0.0125 * n                     # keeps U_max ~ 0.0495 at every n
        ncells = f"{nx} {n}"
        prob_hi = f"{nx / n:.17g} 1.0"
        accel_str = f"{accel:.17g} 0.0"
    else:
        r_lat = RADIUS / dx                    # pipe radius in cells
        steps = max(1, round(time_factor * r_lat * r_lat / nu))
        accel = 0.03125 * n                    # keeps U_max ~ 0.05 at every n
        ncells = f"{nx} {n} {n}"
        prob_hi = f"{nx / n:.17g} 1.0 1.0"
        accel_str = f"{accel:.17g} 0.0 0.0"

    overrides = [
        f"grid.ncells={ncells}",
        f"grid.max_grid_size={max(32, n)}",
        f"geometry.prob_hi={prob_hi}",
        f"lbm.tau={tau}",
        f"sim.max_step={steps}",
        f"forcing.accel={accel_str}",
        "amr.plot_int=0",   # <= 0 disables plotfiles and checkpoints: no output files
        "amr.chk_int=0",
        "test.max_rel_err=1e9", "test.l2_rel_err=1e9", "test.max_transverse=1e9",
        "test.flow_rel_err=1e9", "test.steady_tol=1e9",
        *extra_overrides,
    ]

    work = run_dir / f"{dim}d_N{n}"
    work.mkdir(parents=True, exist_ok=True)
    print(f"N={n:4d}  cells={ncells}  steps={steps:7d}  dx={dx:.5f}  "
          f"accel={accel:.4g}  -> {work}", flush=True)
    with open(work / "run.log", "w") as log:
        subprocess.run([str(exe), str(base_inputs), *overrides],
                       cwd=work, stdout=log, stderr=subprocess.STDOUT, check=False)

    text = (work / "run.log").read_text()
    m = RESULT_RE.search(text)
    if not m:
        raise RuntimeError(f"no RESULT line in {work / 'run.log'}")
    return {"N": n, "dx": dx, "steps": steps, "accel": accel,
            "max_rel_err": float(m.group(1)), "l2_rel_err": float(m.group(2)),
            "max_transverse": float(m.group(3)), "flow_rel_err": float(m.group(4)),
            "steady_drift": float(m.group(5))}


def observed_orders(rows: list) -> None:
    for i, row in enumerate(rows):
        row["order_l2"] = row["order_max"] = None
        if i == 0:
            continue
        prev = rows[i - 1]
        ratio = row["N"] / prev["N"]
        for key, okey in (("l2_rel_err", "order_l2"), ("max_rel_err", "order_max")):
            if prev[key] > 0 and row[key] > 0:
                row[okey] = math.log(prev[key] / row[key]) / math.log(ratio)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exe", type=Path, required=True,
                        help="test_pipe_poiseuille executable (CMake or GNUmake build)")
    parser.add_argument("--dim", type=int, choices=(2, 3), default=2)
    parser.add_argument("--n-list", type=int, nargs="+", default=None,
                        help="cross-section resolutions (default: 16 32 64 in 2-D, 20 30 40 in 3-D)")
    parser.add_argument("--base-inputs", type=Path, default=None,
                        help="inputs file (default: ./inputs for --dim 2, ./inputs3d for --dim 3)")
    parser.add_argument("--tau", type=float, default=0.8, help="lbm.tau (default: 0.8)")
    parser.add_argument("--time-factor", type=float, default=2.5,
                        help="run length in units of H^2/nu or R^2/nu (default: 2.5)")
    parser.add_argument("--wall-model", choices=("bouzidi", "halfway"), default=None,
                        help="eb.wall_model for every run (default: the inputs value, bouzidi)")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                        help="extra inputs override (repeatable); later --set wins")
    parser.add_argument("--run-dir", type=Path, default=HERE / "convergence_runs")
    parser.add_argument("--csv", type=Path, default=None)
    parser.add_argument("--min-order", type=float, default=1.7,
                        help="exit nonzero if the worst observed l2 order is below this "
                             "(default: 1.7; ~2 expected for Bouzidi, but the pair-wise order "
                             "fluctuates with q, see README.md)")
    args = parser.parse_args()

    ns = args.n_list or ([16, 32, 64] if args.dim == 2 else [20, 30, 40])
    if len(ns) < 2 or any(b <= a for a, b in zip(ns, ns[1:])):
        parser.error("--n-list must be strictly increasing (at least two values)")
    base_inputs = args.base_inputs or HERE / ("inputs" if args.dim == 2 else "inputs3d")
    csv_path = args.csv or HERE / f"pipe_poiseuille{args.dim}d_convergence.csv"
    exe = args.exe.resolve()
    if not exe.is_file():
        parser.error(f"executable not found: {exe}")

    overrides = list(args.overrides)
    if args.wall_model:
        overrides.append(f"eb.wall_model={args.wall_model}")

    rows = [run_one(n, args.dim, args.tau, args.time_factor, exe, base_inputs,
                    args.run_dir.resolve(), overrides) for n in sorted(ns)]
    observed_orders(rows)

    header = f"{'N':>5}{'dx':>10}{'steps':>9}{'l2_rel_err':>13}{'order_l2':>10}{'max_rel_err':>14}{'order_max':>11}{'flow_rel_err':>13}"
    print("\n" + header)
    print("-" * len(header))
    for r in rows:
        ol = f"{r['order_l2']:.2f}" if r["order_l2"] is not None else "-"
        om = f"{r['order_max']:.2f}" if r["order_max"] is not None else "-"
        print(f"{r['N']:>5}{r['dx']:>10.5f}{r['steps']:>9}{r['l2_rel_err']:>13.6e}{ol:>10}"
              f"{r['max_rel_err']:>14.6e}{om:>11}{r['flow_rel_err']:>13.6e}")

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nWrote {csv_path}")

    orders = [r["order_l2"] for r in rows if r["order_l2"] is not None]
    if len(orders) < 1:
        print("note: the order check needs at least two resolutions; nothing checked")
        return 0
    worst = min(orders)
    ok = worst >= args.min_order
    print(f"{'PASS' if ok else 'FAIL'}  l2 self-convergence: worst observed order {worst:.2f} "
          f"(require >= {args.min_order})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
