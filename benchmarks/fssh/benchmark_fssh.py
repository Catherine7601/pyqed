"""Time the public FSSH ensemble driver and compare trajectories with a saved implementation."""

import argparse
import csv
import importlib.util
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from check_afssh_model_x import TabulatedModelX

from pyqed.models.tully import ScatteringModel
from pyqed.namd import FSSH


class CartesianModel:
    """One coupled coordinate and common harmonic spectators in D Cartesian coordinates."""

    def __init__(self, model, ndim):
        self.model = model
        self.mass = model.mass
        self.axis = np.arange(1., ndim + 1)
        self.axis /= np.linalg.norm(self.axis)

    def evaluate_batch(self, x):
        q = (x @ self.axis)[:, None]
        e, g, d = self.model.evaluate_batch(q)
        # Adding a common harmonic potential gives the same spectator force
        # on all surfaces; the spatial NAC is the chain rule along q.
        force_constant = 2.e-6
        e = e + (0.5 * force_constant * np.sum(x**2, axis=1))[:, None]
        return e, g * self.axis + force_constant * x[:, None, :], d * self.axis


def load_baseline(path):
    spec = importlib.util.spec_from_file_location("fssh_baseline", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_trajectory(reference, current):
    for name in ("active", "accepted", "frustrated", "collapsed", "limited", "finished", "time"):
        np.testing.assert_array_equal(getattr(reference, name), getattr(current, name))
    errors = {}
    for name in ("x", "p", "c", "energy", "max_energy_error"):
        a, b = getattr(reference, name), getattr(current, name)
        np.testing.assert_allclose(a, b, rtol=2e-11, atol=2e-11)
        errors[name] = float(np.max(abs(a - b)))
    return errors


def plot_timings(rows, path, style):
    import matplotlib.pyplot as plt

    if style:
        plt.style.use(style)
    labels = {
        "fixed_3state_fssh": "Fixed, three states · PC-FSSH",
        "fixed_3state_afssh": "Fixed, three states · PC-A-FSSH",
        "fixed_3state_standard_afssh": "Fixed, three states · A-FSSH",
        "spread_3state_afssh": "Spread, three states · PC-A-FSSH",
        "spread_2state_fssh": "Spread, two states · PC-FSSH",
        "spread_2state_afssh": "Spread, two states · PC-A-FSSH",
        "cartesian_9_2state": "9 coordinates, two states · PC-A-FSSH",
        "cartesian_30_3state": "30 coordinates, three states · PC-A-FSSH",
        "cartesian_90_3state": "90 coordinates, three states · PC-A-FSSH",
        "native_fixed": "Fixed incidence · Native Model X",
        "native_spread": "Spread incidence · Native Model X",
    }
    labels = {case: label for case, label in labels.items() if any(r["case"] == case for r in rows)}
    fig, ax = plt.subplots(figsize=(8.1, 2.6 if len(labels) == 2 else 3.8), constrained_layout=True)
    for y, case in enumerate(labels):
        data = [r for r in rows if r["case"] == case]
        for step, key, label, color, marker in (
            (-0.09, "before_s", "Before", "#67727a", "s"),
            (0.09, "after_s", "Optimized", "#216883", "o"),
        ):
            values = [float(r[key]) for r in data]
            center = median(values)
            ax.errorbar(center, y + step, xerr=[[center - min(values)], [max(values) - center]],
                        fmt=marker, color=color, ms=5, capsize=2.5, lw=1.1,
                        label=label if y == 0 else None)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels.values())
    ax.invert_yaxis()
    ax.set_xlim(left=0)
    ax.set_xlabel("Wall time (s)")
    compact_set = any(case.startswith(("cartesian_", "native_")) for case in labels)
    legend_position = "upper right" if compact_set else "lower right"
    ax.legend(frameon=False, loc=legend_position, fontsize=11)
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    baseline = parser.add_mutually_exclusive_group()
    baseline.add_argument("--baseline", type=Path, help="Pre-change copy of fssh.py.")
    baseline.add_argument(
        "--model-baseline", type=Path,
        help="Compare two native Model X providers with the same FSSH solver.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plot-only", action="store_true", help="Read timings from the output CSV.")
    parser.add_argument("--cartesian", action="store_true", help="Measure 9, 30 and 90 coordinate ensembles.")
    parser.add_argument("--style", type=Path, help="Matplotlib publication style.")
    parser.add_argument("--samples", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=350)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.plot_only:
        with args.output.open(newline="", encoding="utf-8") as stream:
            plot_timings(list(csv.DictReader(stream)), args.output, args.style)
        return
    if args.baseline is None and args.model_baseline is None:
        parser.error("Supply --baseline or --model-baseline for a timing run.")
    if args.cartesian and args.model_baseline:
        parser.error("--model-baseline measures the native one-coordinate model.")
    if min(args.samples, args.steps, args.repeats) < 1:
        parser.error("Samples, steps, and repeats must be positive.")
    rng = np.random.default_rng(2011)
    n = args.samples
    model = ScatteringModel("subotnikx") if args.model_baseline else TabulatedModelX()
    model2d = ScatteringModel("subotnik2d")
    fixed = np.full((n, 1), -7.2)
    incoming = np.full((n, 1), 18.)
    spread = rng.normal(-7.2, 0.4, (n, 1))
    x2d = rng.normal([-1, 0], 0.5, (n, 2))
    p2d = rng.normal([10, 0], 1., (n, 2))
    cases = (
        ("fixed_3state_fssh", model, fixed, incoming, None, "shenvi"),
        ("fixed_3state_afssh", model, fixed, incoming, "afssh", "shenvi"),
        ("fixed_3state_standard_afssh", model, fixed, incoming, "afssh", "standard"),
        ("spread_3state_afssh", model, spread, incoming, "afssh", "shenvi"),
        ("spread_2state_fssh", model2d, x2d, p2d, None, "shenvi"),
        ("spread_2state_afssh", model2d, x2d, p2d, "afssh", "shenvi"),
    )
    original_model = None
    before = FSSH
    if args.model_baseline:
        original_model = load_baseline(args.model_baseline).ScatteringModel("subotnikx")
        cases = (("native_fixed", model, fixed, incoming, "afssh", "shenvi"),
                 ("native_spread", model, spread, incoming, "afssh", "shenvi"))
    else:
        before = load_baseline(args.baseline).FSSH
    if args.cartesian:
        cases = []
        for ndim, states, base, q0 in ((9, 2, ScatteringModel("simple"), -0.6),
                                       (30, 3, model, -7.2), (90, 3, model, -7.2)):
            cartesian = CartesianModel(base, ndim)
            x = rng.normal(0, 0.15, (n, ndim)) + q0 * cartesian.axis
            p = rng.normal(0, 0.3, (n, ndim)) + 18 * cartesian.axis
            cases.append((f"cartesian_{ndim}_{states}state", cartesian, x, p, "afssh", "shenvi"))
    solvers = {"before": before, "after": FSSH}
    rows = []
    for name, driver, x, p, decoherence, phase in cases:
        timings = {"before": [], "after": []}
        for rep in range(args.repeats):
            results = {}
            order = ("after", "before") if rep % 2 else ("before", "after")
            for key in order:
                provider = original_model if key == "before" and original_model is not None else driver
                start = perf_counter()
                results[key] = solvers[key](provider, provider.mass, decoherence=decoherence,
                                            electronic_phase=phase).run_batch(
                    x, p, state=1, dt=0.3, nt=args.steps, seed=20011
                )
                timings[key].append(perf_counter() - start)
            errors = check_trajectory(results["before"], results["after"])
            rows.append({"case": name, "repeat": rep + 1, "n": n, "steps": args.steps,
                         "before_s": timings["before"][-1], "after_s": timings["after"][-1],
                         **{f"max_delta_{k}": v for k, v in errors.items()}})
        before, after = median(timings["before"]), median(timings["after"])
        print(f"{name}: {before:.4f} -> {after:.4f} s, {before/after:.3f}x", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    plot_timings(rows, args.output, args.style)


if __name__ == "__main__":
    main()
