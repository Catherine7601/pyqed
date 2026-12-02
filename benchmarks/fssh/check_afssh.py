"""Small A-FSSH ensemble checks on Subotnik's model and molecular H3+."""

import argparse
import csv
from functools import partial
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pyqed.models.tully import ScatteringModel
from pyqed.namd import FSSH

# Subotnik, doi:10.1021/jp206557h, Table 1. The third column is a signed error.
REFERENCE = {
    -2: (0.9146, 0.0009), -1: (0.7425, 0.0261), 0: (0.5581, 0.0581),
    1: (0.4525, 0.0882), 2: (0.5117, 0.0752),
}
# Table 1 lower-surface spatial populations in the standard-phase, NAC column.
FRAGMENTS = {
    -2: (0.1360, 0.0495, 0.0237, 0.7034), -1: (0.1435, 0.1465, 0.0799, 0.3970),
    0: (0.1340, 0.1893, 0.0925, 0.1890), 1: (0.1560, 0.1413, 0.1002, 0.1408),
    2: (0.1682, 0.0983, 0.1187, 0.1946),
}
# Same table, A-FSSH (phase-corr.), NAC-parallel: total signed error and
# the four published fragment fractions (exact population + signed error).
PHASE_REFERENCE = {
    -2: (0.0168, (0.1454, 0.0402, 0.0200, 0.7127)),
    -1: (0.0449, (0.1441, 0.1362, 0.0769, 0.4290)),
    0: (0.0691, (0.1352, 0.1845, 0.0968, 0.2035)),
    1: (0.1077, (0.1593, 0.1460, 0.1010, 0.1496)),
    2: (0.1013, (0.1768, 0.1053, 0.1276, 0.1959)),
}


def write_table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def wilson(fraction, samples):
    z2 = 1.96**2
    center = (fraction + z2 / (2 * samples)) / (1 + z2 / samples)
    width = 1.96 * np.sqrt(fraction * (1 - fraction) / samples + z2 / (4 * samples**2))
    width /= 1 + z2 / samples
    return center - width, center + width


def model_check(output, samples, y_values, step, phase):
    model = ScatteringModel("subotnik2d")
    rows, arrays = [], {}
    for y in y_values:
        # Use the same centered Wigner samples at each incoming position.
        rng = np.random.default_rng(2011)
        x = rng.normal([-4, y], 0.5, (samples, 2))
        p = rng.normal([10, 0], 1.0, (samples, 2))
        end = 2650 if y == 2 else 2300  # Article footnote 44.
        steps = int(np.ceil(end / step))
        sim = FSSH(model, model.mass, decoherence="afssh", electronic_phase=phase).run_batch(
            x, p, state=1, dt=end / steps, nt=steps, seed=2026
        )
        exact, difference = REFERENCE[y]
        if phase == "shenvi":
            difference = PHASE_REFERENCE[y][0]
        lower = np.count_nonzero(sim.active == 0)
        row = {
            "y0": y, "end_au": end, "dt": end / steps, "samples": samples, "lower": lower, "phase": phase,
            "fraction": lower / samples, "paper_afssh": exact + difference, "paper_exact": exact,
            "hops": int(sim.accepted.sum()), "frustrated": int(sim.frustrated.sum()),
            "collapses": int(sim.collapsed.sum()), "max_dE": float(sim.max_energy_error.max()),
            "max_norm_error": float(np.max(abs(np.sum(abs(sim.c)**2, axis=1) - 1))),
        }
        rows.append(row)
        for key, values in (("x0", x), ("p0", p), ("x", sim.x), ("p", sim.p),
                            ("c", sim.c), ("active", sim.active), ("collapsed", sim.collapsed)):
            arrays[f"y{y}_{key}"] = values
        print(row, flush=True)

    np.savez_compressed(output / "subotnik_afssh.npz", **arrays)
    write_table(output / "subotnik_afssh.csv", rows)
    plot_model(output, rows, arrays, phase)


def plot_model(output, rows, arrays, phase):
    y_values = [r["y0"] for r in rows]
    samples = rows[0]["samples"]
    # Fixed nearest-center partition, in bohr, read approximately from Fig. 7.
    # The paper does not specify its fragment integration boundaries. Our labels
    # assign all lower-state endpoints, including tails between fragments.
    centers = np.array([[-6, 15], [7, 14], [-3, 8], [18, 0]])
    fragments = []
    for y in y_values:
        points = arrays[f"y{y}_x"][arrays[f"y{y}_active"] == 0]
        closest = np.argmin(np.sum((points[:, None] - centers)**2, axis=2), axis=1)
        for j, name in enumerate("ABCD"):
            count = np.count_nonzero(closest == j)
            low, high = wilson(count / samples, samples)
            fragments.append({
                "y0": y, "fragment": name, "samples": samples, "count": count,
                "fraction": count / samples, "ci95_low": low, "ci95_high": high,
                "paper_afssh": PHASE_REFERENCE[y][1][j] if phase == "shenvi" else FRAGMENTS[y][j],
            })
    write_table(output / "subotnik_fragments.csv", fragments)
    has_center = 0 in y_values
    fig, axes = plt.subplots(1, 2 if has_center else 1, squeeze=False,
                             figsize=(8.2 if has_center else 4.4, 3.9), constrained_layout=True)
    ax = axes[0, 0]
    y = np.array(y_values)
    fraction = np.array([r["fraction"] for r in rows])
    low, high = wilson(fraction, samples)
    ax.plot(y, [r["paper_exact"] for r in rows], "s--", color="0.5", label="Quantum (paper)")
    method = "PC-A-FSSH" if phase == "shenvi" else "A-FSSH"
    ax.plot(y, [r["paper_afssh"] for r in rows], "D-", color="#bf5d39", label=f"{method} (paper)")
    ax.errorbar(y + 0.06, fraction, yerr=np.maximum([fraction - low, high - fraction], 0),
                fmt="o", capsize=3, color="#236888", label="PyQED (95% CI)")
    ax.set(xlabel=r"Initial $y_0$ (bohr)", ylabel="Lower-state fraction", xticks=y)
    ax.legend(frameon=False, fontsize=11)
    if has_center:
        ax = axes[0, 1]
        points = arrays["y0_x"][arrays["y0_active"] == 0]
        ax.scatter(*points.T, s=7, color="#236888", alpha=0.55, edgecolors="none")
        # Labels follow Fig. 7. The article does not specify integration masks.
        for label, pos in zip("ABCD", [(-7, 18), (8, 18), (-6, 6), (18, 3)]):
            ax.annotate(label, pos, fontsize=12, weight="bold")
        ax.set(xlabel="Final x (bohr)", ylabel="Final y (bohr)", aspect="equal",
               title=r"Lower surface, $y_0=0$", xlim=(-12, 24), ylim=(-9, 23))
    fig.savefig(output / "subotnik_afssh.png", dpi=300, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)


def molecular_check(output, samples, step, steps, casscf_cycles, project_orbitals, phase):
    from examples.namd.h3plus_sacasscf_fssh import (
        MolecularSurfaces,
        electronic_point,
        initial_conditions,
    )
    from pyqed.units import au2fs, proton_mass

    x, p = initial_conditions()
    provider = MolecularSurfaces(
        partial(electronic_point, casscf_max_cycle=casscf_cycles), project_orbitals=project_orbitals
    )
    time = np.arange(steps + 1) * step * au2fs
    rows = []
    arrays = {"time_fs": time, "seeds": np.arange(samples), "x0": x, "p0": p}
    for method in (None, "edc", "afssh"):
        states, electronic, counts, collapse_history = [], [], [], []
        energy_drift = 0.0
        for seed in range(samples):
            sim = FSSH(provider.pyqed_scanner(), proton_mass, decoherence=method, electronic_phase=phase).run(
                x, p, state=1, dt=step, nt=steps, seed=seed, nout=1
            )
            states.append([frame["active"][0] for frame in sim.history])
            electronic.append([abs(frame["c"][0])**2 for frame in sim.history])
            counts.append([sim.accepted[0], sim.frustrated[0], sim.collapsed[0]])
            collapse_history.append([frame["collapsed"][0] for frame in sim.history])
            energy_drift = max(energy_drift, sim.max_energy_error[0])
        states, electronic, counts = np.array(states), np.array(electronic), np.array(counts)
        key = method or "fssh"
        arrays[key + "_active"] = states
        arrays[key + "_electronic"] = electronic
        arrays[key + "_events"] = counts
        arrays[key + "_cumulative_collapses"] = np.array(collapse_history)
        rows.append({
            "method": key, "phase": phase, "samples": samples, "hops": int(counts[:, 0].sum()),
            "frustrated": int(counts[:, 1].sum()), "collapses": int(counts[:, 2].sum()),
            "final_active_S1": np.mean(states[:, -1] == 0),
            "final_electronic_S1": electronic[:, -1, 0].mean(), "max_dE": energy_drift,
            "max_norm_error": np.max(abs(electronic.sum(axis=2) - 1)),
        })
        print(rows[-1], flush=True)
    np.savez_compressed(output / "h3plus_afssh.npz", **arrays)
    write_table(output / "h3plus_afssh.csv", rows)
    plot_molecule(output, arrays, phase)
    print(f"{len(provider.frames)} distinct electronic frames", flush=True)


def plot_molecule(output, arrays, phase):
    time = arrays["time_fs"]
    marker_stride = max(6, len(time) // 8)
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.85), sharey=True, constrained_layout=True)
    for offset, (key, label, color, marker) in enumerate((
        ("fssh", "FSSH", "#444444", "o"), ("edc", "EDC", "#bd663a", "s"),
        ("afssh", "A-FSSH", "#236888", "^"),
    )):
        if phase == "shenvi":
            label = {"fssh": "PC-FSSH", "edc": "PC-FSSH + EDC", "afssh": "PC-A-FSSH"}[key]
        states = arrays[key + "_active"]
        electronic = arrays[key + "_electronic"]
        for state, ax in enumerate(axes):
            active = (states == state).mean(axis=0)
            ax.step(time, active, where="post", color=color)
            marks = slice(offset * marker_stride // 3, None, marker_stride)
            ax.plot(time[marks], active[marks], ls="none", label=label, marker=marker,
                    color=color, markerfacecolor="white", markersize=4, zorder=5)
            ax.plot(time, electronic[:, :, state].mean(axis=0), ls="--", color=color)
            ax.set(title=rf"$S_{state + 1}$", xlabel="Time (fs)", ylim=(-0.04, 1.04))
    collapses = arrays["afssh_cumulative_collapses"]
    if len(collapses) == 1:
        times = time[1:][np.diff(collapses[0]) > 0]
        for ax in axes:
            for i, t in enumerate(times):
                ax.axvline(t, color="#236888", ls=":", lw=1,
                           label="A-FSSH collapse" if i == 0 else None)
    axes[0].set_ylabel("Population")
    axes[1].legend(frameon=False, fontsize=11)
    active_label = "Active-state indicator" if len(collapses) == 1 else "Active fractions"
    fig.suptitle(f"H$_3^+$   {active_label} (solid) and electronic populations (dashed)", fontsize=13)
    fig.savefig(output / "h3plus_afssh.png", dpi=300, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("model", "molecule"))
    parser.add_argument("--output", type=Path, required=True, help="Directory for the selected ensemble.")
    parser.add_argument("--phase", "--model-phase", choices=("standard", "shenvi"), default="standard",
                        help="Electronic phase used in the selected benchmark.")
    parser.add_argument("--samples", type=int)
    parser.add_argument("--dt", type=float)
    parser.add_argument("--y0", type=int, nargs="+", choices=REFERENCE, default=list(REFERENCE))
    parser.add_argument("--steps", type=int, default=32, help="Nuclear steps for H3+.")
    parser.add_argument("--casscf-cycles", type=int, default=100, help="Maximum CASSCF macroiterations per geometry.")
    parser.add_argument("--project-orbitals", action="store_true",
                        help="Start molecular CASSCF from the preceding geometry's projected orbitals.")
    parser.add_argument("--style", type=Path, help="Path to a Matplotlib publication style.")
    args = parser.parse_args()
    if args.style:
        plt.style.use(args.style)
    if (args.samples is not None and args.samples < 1) or (
        args.dt is not None and (not np.isfinite(args.dt) or args.dt <= 0)
    ) or args.steps < 1 or args.casscf_cycles < 1:
        parser.error("--samples, --dt, --steps and --casscf-cycles must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.case == "model":
        model_check(args.output, args.samples or 256, args.y0, args.dt or 0.3, args.phase)
    else:
        molecular_check(args.output, args.samples or 32, args.dt or 0.5, args.steps,
                        args.casscf_cycles, args.project_orbitals, args.phase)


if __name__ == "__main__":
    main()
