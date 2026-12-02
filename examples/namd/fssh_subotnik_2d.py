"""The 2D wave-packet separation model of J. E. Subotnik (2011), Eq. 35.

doi:10.1021/jp206557h. Sample the central initial packet in Fig. 7 and compare
standard FSSH with the Granucci–Persico energy-based decoherence correction.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from pyqed.models.tully import ScatteringModel
from pyqed.namd import FSSH


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trajectories", type=int, default=2000)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    n = args.trajectories
    rng = np.random.default_rng(2011)
    x0 = rng.normal([-4, 0], 0.5, (n, 2))
    p0 = rng.normal([10, 0], 1.0, (n, 2))
    model = ScatteringModel("subotnik2d")
    fig, axes = plt.subplots(
        1, 2, figsize=(8, 4), sharex=True, sharey=True, constrained_layout=True
    )
    fields = {}
    for ax, correction, label in zip(axes, (None, "edc"), ("FSSH", "FSSH + EDC")):
        sim = FSSH(model, model.mass, decoherence=correction).run_batch(
            x0, p0, dt=2300 / 7667, nt=7667, state=1, seed=2026
        )
        for index, color, name in [(0, "#246e88", "Lower"), (1, "#bd663a", "Upper")]:
            points = sim.x[sim.active == index]
            ax.scatter(*points.T, s=3, alpha=0.55, color=color, label=name, linewidths=0)
        frac = np.mean(sim.active == 0)
        ax.set(title=f"{label}   $P_0$ = {frac:.3f}", xlabel="$x$ (bohr)", aspect="equal")
        key = correction or "fssh"
        for field in ("x", "p", "c", "active", "accepted", "frustrated", "max_energy_error"):
            fields[f"{key}_{field}"] = getattr(sim, field)
        print(
            label,
            "lower fraction",
            frac,
            "hops",
            sum(sim.accepted),
            "frustrated",
            sum(sim.frustrated),
            "limited",
            sum(sim.limited),
            flush=True,
        )
    axes[0].set_ylabel("$y$ (bohr)")
    axes[0].legend(frameon=False, markerscale=3)
    fig.suptitle("Subotnik 2D  /  final nuclear positions at 2300 a.u.")
    fig.savefig(args.output / "subotnik_2d.png", dpi=160)
    plt.close(fig)
    np.savez_compressed(args.output / "subotnik_2d.npz", x0=x0, p0=p0, **fields)


if __name__ == "__main__":
    main()
