"""Draw the common initial H3+ geometry and nuclear velocities for the FSSH comparison."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_initial_conditions(results, style):
    output = results / "mudslide_comparison"
    with np.load(results / "h3plus_fssh_trajectory.npz") as original:
        mass = original["mass"].item()
    with np.load(output / "seed7.npz") as paired:
        positions = paired["x"][:, 0].reshape(2, 3, 3)
        velocities = paired["p"][:, 0].reshape(2, 3, 3) / mass
    np.testing.assert_allclose(positions[0], positions[1], atol=1e-13, rtol=0)
    np.testing.assert_allclose(velocities[0], velocities[1], atol=1e-13, rtol=0)
    np.testing.assert_allclose(positions[0, :, 1], 0, atol=1e-13)
    np.testing.assert_allclose(velocities[0, :, 1:], 0, atol=1e-13)
    x, _, z = positions[0].T
    vx = velocities[0, :, 0]

    plt.style.use(style)
    fig, ax = plt.subplots(figsize=(5.7, 4.5), constrained_layout=False)
    fig.subplots_adjust(left=0.16, right=0.975, bottom=0.16, top=0.90)
    ax.set(aspect="equal", xlim=(-1.54, 1.25), ylim=(-0.40, 1.93),
           xlabel=r"$x$ (bohr)", ylabel=r"$z$ (bohr)",
           xticks=[-1.5, -1, -0.5, 0, 0.5, 1], yticks=[0, 0.5, 1, 1.5])
    ax.set_title(r"Initial nuclear velocities of $\mathrm{H}_3^+$ on $S_2$", fontsize=15, pad=9)
    ring = [0, 1, 2, 0]
    ax.plot(x[ring], z[ring], color="#9AA1A5", lw=1.6, zorder=1)
    blue = "#0072B2"
    # One common display scale keeps the three velocity arrows proportional.
    arrow_dx = vx * 60
    ax.quiver(x, z, arrow_dx, np.zeros_like(vx), color=blue, angles="xy",
              scale_units="xy", scale=1, width=0.009, headwidth=4.0, zorder=2)
    ax.scatter(x, z, s=72, facecolor="white", edgecolor="#242424", linewidth=1.4, zorder=3)
    for i, (xi, zi, dx, speed) in enumerate(zip(x, z, arrow_dx, vx)):
        offset = (-20, 5) if i == 2 else (0, -15)
        ax.annotate(rf"$\mathrm{{H}}_{{{i+1}}}$", (xi, zi), xytext=offset,
                    textcoords="offset points", ha="center", va="center", fontsize=13)
        label_x = xi + (0.6 if i == 2 else 0.98) * dx
        ax.annotate(f"{speed:+.3f} a.u.", (label_x, zi), xytext=(0, 7),
                    textcoords="offset points", ha="center", va="bottom", fontsize=11, color=blue)
    fig.savefig(output / "h3plus_initial_conditions.pdf")
    fig.savefig(output / "h3plus_initial_conditions.png", dpi=250)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True, help="Directory containing the H3+ trajectory.")
    parser.add_argument("--style", type=Path, required=True)
    args = parser.parse_args()
    plot_initial_conditions(args.results, args.style)
