"""Plot active and electronic S1/S2 populations from the two FSSH ensembles."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_populations(folder, style):
    with np.load(folder / "ensemble.npz") as data:
        time = data["time_fs"]
        active = data["active"]
        electronic_s1 = data["populations"]
        seeds = data["seeds"]

    if active.shape != (2, len(seeds), len(time)) or electronic_s1.shape != active.shape:
        raise ValueError("Expected both programs, one trajectory per seed, and a shared time grid.")
    if not np.isin(active, [0, 1]).all() or not np.isfinite(electronic_s1).all():
        raise ValueError("The archive must contain two-state trajectories with finite populations.")

    # Archive axes are program, trajectory, time. Electronic S1 is stored explicitly.
    active_means = np.stack([(active == state).mean(axis=1) for state in (0, 1)], axis=1)
    s1 = electronic_s1.mean(axis=1)
    electronic_means = np.stack((s1, 1 - s1), axis=1)
    np.testing.assert_allclose(active_means.sum(axis=1), 1, atol=1e-14, rtol=0)

    stem = "h3plus_s1_s2_populations"
    programs = ("PyQED", "Mudslide")
    columns = [time]
    header = ["time_fs"]
    for quantity, means in (("active", active_means), ("electronic", electronic_means)):
        for program, series in zip(programs, means):
            for state, curve in enumerate(series, start=1):
                header.append(f"{program.lower()}_{quantity}_S{state}")
                columns.append(curve)
    np.savetxt(folder / f"{stem}.csv", np.column_stack(columns), delimiter=",",
               comments="", header=",".join(header), fmt="%.12g")

    plt.style.use(style)
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(7.2, 3.65),
                             constrained_layout=False)
    fig.subplots_adjust(left=0.105, right=0.96, bottom=0.18, top=0.69, wspace=0.15)
    fig.suptitle(rf"$\mathrm{{H}}_3^+$ FSSH populations, {len(seeds)} trajectories per program",
                 fontsize=16, y=0.985)
    panels = (("a   Active-state populations", active_means),
              ("b   Mean electronic populations", electronic_means))
    for axis, (title, means) in zip(axes, panels):
        for state, (color, marker) in enumerate((("#0072B2", "o"), ("#00856A", "s"))):
            label = rf"$S_{{{state + 1}}}$"
            axis.plot(time, means[0, state], color=color, lw=1.9, label=f"PyQED {label}")
            axis.plot(time, means[1, state], color=color, ls="none", marker=marker, ms=4.4,
                      markerfacecolor="none", markeredgewidth=0.9, label=f"Mudslide {label}")
        axis.set_title(title, loc="left", fontsize=13, pad=8)
        axis.set(xlabel="Time (fs)", xlim=(-0.008, 0.40), ylim=(-0.035, 1.035),
                 xticks=[0, 0.1, 0.2, 0.3, 0.4], yticks=[0, 0.25, 0.5, 0.75, 1])
    axes[0].set_ylabel("Population")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc="upper center", bbox_to_anchor=(0.53, 0.895),
               fontsize=12, columnspacing=1.15, handlelength=1.7, handletextpad=0.4)

    for ext in ("png", "pdf", "svg"):
        fig.savefig(folder / f"{stem}.{ext}", dpi=600)
    fig.savefig(folder / f"{stem}_preview.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True, help="Directory containing ensemble.npz.")
    parser.add_argument("--style", type=Path, required=True)
    args = parser.parse_args()
    plot_populations(args.folder, args.style)
