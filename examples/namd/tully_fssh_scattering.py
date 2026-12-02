"""Reproduce the FSSH scattering observables in Tully (1990), Figs. 4–6.

Run from the project root with PYTHONPATH=. and one BLAS thread per worker.
The CSV stores all four exit channels in the adiabatic basis, including
channels omitted from the original panels. Each trajectory has unit weight.
"""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from pyqed.models.tully import ScatteringModel
from pyqed.namd import FSSH


MODELS = ("simple", "dual", "extended")
BOUNDS = {"simple": 10.0, "dual": 14.0, "extended": 18.0}
CHANNELS = ("T0", "R0", "T1", "R1")


def grid():
    simple = [2, 4, 4.45, 4.5, 5.5, 6, 7, 7.7, 8, 8.25, 8.5, 8.8, 9, 10, 12, 14, 16, 20, 24, 28, 32]
    # The horizontal axis of Fig. 5 is ln(E_kin / hartree).
    dual = np.sqrt(
        4000
        * np.exp(
            np.array(
                [
                    -3.7,
                    -3.5,
                    -3.25,
                    -3.1,
                    -3,
                    -2.9,
                    -2.8,
                    -2.65,
                    -2.5,
                    -2.35,
                    -2.2,
                    -2,
                    -1.8,
                    -1.65,
                    -1.5,
                    -1.35,
                    -1.25,
                    -1.1,
                    -1,
                    -0.85,
                    -0.7,
                    -0.5,
                    -0.3,
                    -0.1,
                    0.1,
                    0.35,
                    0.55,
                    0.75,
                ]
            )
        )
    )
    # Reflected channels in Fig. 6 oscillate rapidly near the upper-surface threshold.
    extended = np.unique(np.r_[np.arange(4, 21, 0.25), np.arange(21, 28.5, 0.125), 29, 30, 32])
    for model, momenta in zip(MODELS, (simple, dual, extended)):
        for k in momenta:
            yield model, float(k), "fixed"
    for k in [5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 28, 29, 30, 32]:
        yield "extended", float(k), "gaussian"


def scatter(task, initial_x=None):
    model_name, k, sampling, n, seed, dt_scale = task
    model = ScatteringModel(model_name)
    bound = BOUNDS[model_name]
    x = np.full((n, 1), -bound if initial_x is None else float(initial_x))
    p = np.full_like(x, k)
    initial_rng, hop_rng = np.random.SeedSequence(seed).spawn(2)
    if sampling == "gaussian":
        # |Fourier[exp(-(x/a)^2)]|^2 has standard deviation 1/a, a=20/k in Eq. 20.
        p[:, 0] = np.random.default_rng(initial_rng).normal(k, k / 20, n)
    dt = dt_scale * min(2.0, 40.0 / k)
    sim = FSSH(model, model.mass).run_batch(
        x,
        p,
        dt=dt,
        nt=int(np.ceil(1200000 / dt)),
        state=0,
        seed=hop_rng,
        stop=lambda x, p, a: abs(x[:, 0]) >= bound,
    )
    if not np.all(sim.finished):
        raise RuntimeError(f"{model_name} k={k}: {sum(~sim.finished)} unfinished trajectories")
    channel = 2 * sim.active + (sim.x[:, 0] < 0)
    counts = np.bincount(channel, minlength=4)
    return dict(
        model=model_name,
        k=k,
        sampling=sampling,
        n=n,
        seed=seed,
        dt=dt,
        **dict(zip(CHANNELS, counts)),
        accepted=int(sum(sim.accepted)),
        frustrated=int(sum(sim.frustrated)),
        limited=int(sum(sim.limited)),
        max_energy_drift=max(sim.max_energy_error),
        max_final_norm_error=max(abs(np.sum(abs(sim.c) ** 2, axis=1) - 1)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--trajectories", type=int, default=2000)
    parser.add_argument("--dt-scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=1990)
    parser.add_argument("--resume", action="store_true", help="Continue a matching partial CSV.")
    parser.add_argument(
        "--extended-start",
        type=float,
        help="Repeat only model III from this finite launch position (bohr).",
    )
    args = parser.parse_args()
    if args.workers < 1 or args.trajectories < 1 or args.dt_scale <= 0:
        parser.error("workers, trajectories and dt-scale must be positive")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tasks = [
        (*job, args.trajectories, args.seed + i, args.dt_scale) for i, job in enumerate(grid())
    ]
    if args.extended_start is not None:
        if not -BOUNDS["extended"] <= args.extended_start < 0:
            parser.error("The finite launch point must be within the left scattering region.")
        tasks = [t for t in tasks if t[0] == "extended"]
    tmp = args.output.with_suffix(".partial.csv")
    done = 0
    if args.resume and tmp.exists():
        with tmp.open(newline="") as stream:
            for row in csv.DictReader(stream):
                model, k, sampling, n, seed, dt_scale = tasks[done]
                expected = (model, k, sampling, n, seed, dt_scale * min(2.0, 40.0 / k))
                saved = (
                    row["model"],
                    float(row["k"]),
                    row["sampling"],
                    int(row["n"]),
                    int(row["seed"]),
                    float(row["dt"]),
                )
                if saved != expected or sum(int(row[ch]) for ch in CHANNELS) != n:
                    raise ValueError("Partial CSV configuration or counts do not match this run.")
                if (float(row["initial_x"]) if "initial_x" in row else None) != args.extended_start:
                    raise ValueError("Partial CSV has a different launch position.")
                done += 1
    with (
        ProcessPoolExecutor(max_workers=args.workers) as pool,
        tmp.open("a" if done else "w", newline="") as stream,
    ):
        writer = None
        run = partial(scatter, initial_x=args.extended_start)
        for i, row in enumerate(pool.map(run, tasks[done:]), done + 1):
            if args.extended_start is not None:
                row["initial_x"] = args.extended_start
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                if not done:
                    writer.writeheader()
            writer.writerow(row)
            stream.flush()
            if i % 20 == 0 or i == len(tasks):
                print(f"{i}/{len(tasks)} momentum ensembles", flush=True)
    tmp.replace(args.output)


if __name__ == "__main__":
    main()
