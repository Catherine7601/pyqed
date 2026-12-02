"""Subotnik's Model X, Eq. 33 and Figs. 2–3 (doi:10.1021/jp206557h)."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from pyqed.models.tully import ScatteringModel
from pyqed.namd import FSSH

CHANNELS = ("T_lower", "R_lower", "T_middle", "R_middle", "T_upper", "R_upper")
MOMENTA = (*range(3, 9), *np.arange(9, 16, 0.5), *range(16, 31))


class TabulatedModelX:
    """Cubic interpolation of the analytic surfaces and NACs for an ensemble."""

    def __init__(self, spacing=0.005):
        self.model = ScatteringModel("subotnikx")
        self.mass = self.model.mass
        self.pairs = np.triu_indices(3, 1)
        grid = np.linspace(-16, 16, round(32 / spacing) + 1)
        e, g, d = self.model.evaluate_batch(grid[:, None])
        i, j = self.pairs
        data = np.column_stack((e, g[:, :, 0], d[:, i, j, 0]))
        self.table = CubicSpline(grid, data, extrapolate=False)

    def evaluate_batch(self, x):
        data = self.table(x[:, 0])
        d = np.zeros((len(x), 3, 3, 1))
        i, j = self.pairs
        d[:, i, j, 0] = data[:, 6:]
        d[:, j, i, 0] = -data[:, 6:]
        return data[:, :3], data[:, 3:6, None], d


def simulate(task):
    method, k, samples, dt, seed, phase = task
    model = TabulatedModelX()
    start = np.full((samples, 1), -12.0)
    incoming = np.full_like(start, k)
    solver = FSSH(model, model.mass, decoherence=None if method == "fssh" else "afssh",
                  electronic_phase=phase)
    sim = solver.run_batch(
        start, incoming, state=1, dt=dt, nt=int(np.ceil(200000 / dt)), seed=seed,
        stop=lambda x, p, a: (abs(x[:, 0]) >= 12) & (x[:, 0] * p[:, 0] > 0),
    )
    if not sim.finished.all():
        raise RuntimeError(f"{method}, k={k}: {np.count_nonzero(~sim.finished)} still inside")
    channel = 2 * sim.active + (sim.x[:, 0] < 0)
    counts = np.bincount(channel, minlength=6)
    return {
        "method": method, "k": k, "n": samples, "dt": dt, "seed": seed, "phase": phase,
        **dict(zip(CHANNELS, counts)), "hops": sim.accepted.sum(),
        "frustrated": sim.frustrated.sum(), "collapses": sim.collapsed.sum(),
        "limited": sim.limited.sum(), "max_dE": sim.max_energy_error.max(),
        "max_norm_error": np.max(abs(np.sum(abs(sim.c)**2, axis=1) - 1)),
        "last_exit_au": sim.time.max(),
    }


def save_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--momenta", type=float, nargs="+", default=MOMENTA)
    parser.add_argument("--methods", nargs="+", choices=("fssh", "afssh"), default=("fssh", "afssh"))
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument("--dt", type=float, default=0.3)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2011)
    parser.add_argument("--phase", choices=("standard", "shenvi"), default="standard")
    parser.add_argument("--output", type=Path, required=True, help="Directory for this scattering scan.")
    args = parser.parse_args()
    if (not np.isfinite([*args.momenta, args.dt]).all() or min(args.momenta) <= 0
            or args.dt <= 0 or min(args.workers, args.samples) < 1):
        parser.error("Momenta, time step, worker count and sample count must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "scattering.csv"
    rows = []
    if path.exists():
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            row.setdefault("phase", "standard")
        if any(r["phase"] != args.phase or int(r["n"]) != args.samples or float(r["dt"]) != args.dt
               or int(r["seed"]) != args.seed + round(float(r["k"]) * 1000) for r in rows):
            parser.error("Use a separate --output directory for different sampling parameters.")
    tasks = [(m, k, args.samples, args.dt, args.seed + round(k * 1000), args.phase)
             for k in args.momenta for m in args.methods]
    completed = {(r["method"], float(r["k"]), int(r["n"]), float(r["dt"]), int(r["seed"]), r["phase"])
                 for r in rows}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(simulate, task) for task in tasks if task not in completed]
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            rows.sort(key=lambda r: (float(r["k"]), r["method"]))
            tmp = path.with_suffix(".tmp")
            save_rows(tmp, rows)
            tmp.replace(path)
            print(row, flush=True)


if __name__ == "__main__":
    main()
