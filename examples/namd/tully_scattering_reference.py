"""Quantum scattering and plots for Tully's Figs. 3–6 (JCP 93, 1061, 1990).

Compute two-channel stationary scattering with outgoing boundary conditions and
a Numerov spatial discretization. Average flux probabilities over the incident
Gaussian momentum distribution of Eq. 20. This gives an independent quantum
benchmark for the FSSH ensembles (the paper used time-dependent wave packets).
"""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.linalg import solve_banded

from pyqed.models.tully import ScatteringModel

if __package__:
    from .tully_fssh_scattering import BOUNDS, CHANNELS, MODELS, grid, scatter
else:
    from tully_fssh_scattering import BOUNDS, CHANNELS, MODELS, grid, scatter


# Approximate readings of the trajectory data (solid markers/curve) in the
# original scanned Figs. 4c, 5c, 6a. The Fig. 5 abscissae are ln(Ekin/Eh).
PAPER_POINTS = {
    ("simple", "T1"): [(16.1, 0.37), (19.7, 0.515), (27.9, 0.69), (32.0, 0.77)],
    ("dual", "T1"): [(-1.80, 0.40), (-1.57, 0.625), (-1.35, 0.65), (-0.38, 0.01), (0.70, 0.74)],
    ("extended", "T0"): [(8.0, 0.77), (16.0, 0.68), (20.0, 0.66), (24.0, 0.64), (32.0, 0.62)],
}


def quantum_channels(model, k, dx=0.015, *, incoming=0):
    """Return alternating transmitted/reflected fluxes for plane-wave incidence from the left."""
    mass = model.mass[0]
    # Keep the shortest local wavelength resolved even in the high-energy tail.
    h = min(dx, 0.38 / np.sqrt(k * k + 2 * mass * 0.45))
    x = np.linspace(-26, 26, int(np.ceil(52 / h)) + 1)
    h = x[1] - x[0]
    v = model.diabatic(x[:, None])
    lead_energies, lead_vectors = np.linalg.eigh(v[[0, -1]])
    energy = lead_energies[0, incoming] + k * k / (2 * mass)
    weight = mass * h * h / 6
    # phi = [I - h^2 M (V - E)/6] psi gives phi[n-1] - B[n]phi[n] + phi[n+1] = 0.
    s = v.shape[-1]
    ident = np.eye(s)
    f = (1 + weight * energy) * ident - weight * v
    band = np.zeros((2 * s + 1, s * len(x)), dtype=complex)
    if s == 2:
        # Explicit two-state inverse for the original dense momentum quadrature.
        det = f[:, 0, 0] * f[:, 1, 1] - f[:, 0, 1]**2
        band[2, 0::2] = 10 - 12 * f[:, 1, 1] / det
        band[2, 1::2] = 10 - 12 * f[:, 0, 0] / det
        band[1, 1::2] = band[3, 0::2] = 12 * f[:, 0, 1] / det
    else:
        onsite = 10 * ident - 12 * np.linalg.inv(f)
        for i, j in np.ndindex(s, s):
            band[s + i - j, j::s] = onsite[:, i, j]
    band[0, s:] = band[-1, :-s] = 1.0
    cos = 6 / (1 - weight * (lead_energies - energy)) - 5
    propagating = lead_energies < energy
    phase = np.empty_like(cos, dtype=complex)
    phase[propagating] = np.exp(1j * np.arccos(np.clip(cos[propagating], -1, 1)))
    evanescent = cos[~propagating]
    phase[~propagating] = 1 / (evanescent + np.sqrt(np.maximum(0, evanescent**2 - 1)))
    for side, start in enumerate((0, s * (len(x) - 1))):
        surface = (lead_vectors[side] * phase[side]) @ lead_vectors[side].T
        for i, j in np.ndindex(s, s):
            band[s + i - j, start + j] += surface[i, j]
    rhs = np.zeros(s * len(x), dtype=complex)
    incident_flux = phase[0, incoming].imag
    rhs[:s] = 2j * incident_flux * lead_vectors[0, :, incoming]
    phi = solve_banded((s, s), band, rhs, overwrite_ab=True, overwrite_b=True, check_finite=False)
    reflected = lead_vectors[0].T @ phi[:s] - ident[incoming]
    transmitted = lead_vectors[1].T @ phi[-s:]
    r = abs(reflected) ** 2 * phase[0].imag / incident_flux
    t = abs(transmitted) ** 2 * phase[1].imag / incident_flux
    return np.column_stack((t, r)).ravel()


def packet_channels(model, k, dx=0.015, nodes=321):
    z = np.linspace(-5, 5, nodes)
    weights = np.exp(-z * z / 2)
    weights[[0, -1]] *= 0.5
    data = [quantum_channels(model, k * (1 + zi / 20), dx) for zi in z]
    return np.average(data, axis=0, weights=weights)


def reference(path):
    with path.open("w", newline="") as stream:
        out = csv.writer(stream)
        out.writerow(["model", "k", *CHANNELS])
        for name in MODELS:
            model = ScatteringModel(name)
            if name == "extended":
                momenta = np.arange(4.0, 33.0)
            else:
                momenta = [k for m, k, sampling in grid() if m == name and sampling == "fixed"]
            for k in momenta:
                values = packet_channels(model, k)
                if abs(values.sum() - 1) > 1e-7:
                    raise ArithmeticError(f"Quantum flux mismatch at {name}, k={k}")
                out.writerow([name, k, *values])


def _check(task):
    label, scatter_args, start = task
    return dict(check=label, initial_x=start, **scatter(scatter_args, initial_x=start))


def convergence_checks(folder, workers):
    tasks = []
    with (folder / "scattering.csv").open(newline="") as stream:
        fixed = [r for r in csv.DictReader(stream) if r["sampling"] == "fixed"]
    picks = {
        "simple": [8.5, 20.0],
        "dual": list(np.sqrt(4000 * np.exp([-1.35, -0.5]))),
        "extended": [10.0, 20.0, 27.875, 32.0],
    }
    for r in fixed:
        name, k = r["model"], float(r["k"])
        if np.any(np.isclose(k, picks[name], rtol=0, atol=1e-10)):
            case = (name, k, "fixed", int(r["n"]), int(r["seed"]) + 10000, 0.5)
            tasks.append(("half_dt", case, -BOUNDS[name]))
    for k in (8.0, 16.0, 24.0, 32.0):
        for start in (-8.0, -10.0, -18.0) if k == 32.0 else (-8.0, -18.0):
            tasks.append(("launch", ("extended", k, "fixed", 6000, 1990, 0.5), start))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(_check, tasks))
    with (folder / "checks.csv").open("w", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def plots(folder):
    import matplotlib.pyplot as plt

    fssh = np.genfromtxt(
        folder / "scattering.csv", names=True, dtype=None, encoding="utf8", delimiter=","
    )
    exact = np.genfromtxt(
        folder / "quantum.csv", names=True, dtype=None, encoding="utf8", delimiter=","
    )
    launch_file = folder / "extended_xminus8.csv"
    finite = None
    if launch_file.exists():
        data = np.genfromtxt(launch_file, names=True, dtype=None, encoding="utf8", delimiter=",")
        finite = data[data["sampling"] == "fixed"]
    fig, axes = plt.subplots(3, 3, figsize=(12, 7.9), sharey=True, constrained_layout=True)
    titles = (
        "I   Simple avoided crossing",
        "II   Dual avoided crossing",
        "III   Extended coupling",
    )
    color, qcolor, avgcolor, papercolor = "#226f85", "#29272c", "#b96128", "#8a4c89"
    for j, name in enumerate(MODELS):
        rows = fssh[(fssh["model"] == name) & (fssh["sampling"] == "fixed")]
        quant = exact[exact["model"] == name]

        def abscissa(k):
            return np.log(k * k / 4000) if name == "dual" else k

        for i, ch in enumerate(("T0", "R0", "R1" if name == "extended" else "T1")):
            ax = axes[i, j]
            n = rows["n"]
            phat = rows[ch] / n
            z = 1.96
            mid = (phat + z * z / (2 * n)) / (1 + z * z / n)
            half = z * np.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / (1 + z * z / n)
            ax.fill_between(
                abscissa(rows["k"]), mid - half, mid + half, color=color, alpha=0.2, lw=0
            )
            ax.plot(
                abscissa(rows["k"]),
                phat,
                ".-",
                color=color,
                markersize=2.8,
                lw=1.2,
                label="FSSH, fixed momentum",
            )
            ax.plot(abscissa(quant["k"]), quant[ch], color=qcolor, lw=1.5, label="Quantum packet")
            if name == "extended":
                avg = fssh[(fssh["model"] == name) & (fssh["sampling"] == "gaussian")]
                ax.plot(
                    avg["k"],
                    avg[ch] / avg["n"],
                    "--",
                    color=avgcolor,
                    lw=1.6,
                    label="FSSH, Gaussian momenta",
                )
                if i == 0 and finite is not None:
                    ax.plot(
                        finite["k"],
                        finite[ch] / finite["n"],
                        ":",
                        lw=1.4,
                        color="#73864a",
                        label="FSSH, launch at −8 bohr",
                    )
            ax.set_ylim(-0.045, 1.045)
            if (name, ch) in PAPER_POINTS:
                px, py = np.array(PAPER_POINTS[name, ch]).T
                ax.plot(
                    px,
                    py,
                    "D",
                    ms=4,
                    mfc="none",
                    mec=papercolor,
                    label="Tully FSSH (read from plot)",
                )
            ax.text(
                0.96,
                0.88,
                {
                    "T0": "Transmit lower",
                    "T1": "Transmit upper",
                    "R0": "Reflect lower",
                    "R1": "Reflect upper",
                }[ch],
                ha="right",
                transform=ax.transAxes,
                fontsize=9,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 1},
            )
            if i == 0:
                ax.set_title(titles[j], fontsize=11, loc="left")
            if i == 2:
                ax.set_xlabel(
                    r"$\ln(E_{\rm kin}/E_h)$" if name == "dual" else "Incident momentum (a.u.)"
                )
            if j == 0:
                ax.set_ylabel("Probability")
        if j == 2:
            axes[0, j].legend(loc="lower left", fontsize=7.5, frameon=False)
    fig.savefig(folder / "tully_scattering.png", dpi=190)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.2), constrained_layout=True)
    x = np.linspace(-10, 10, 1201)
    for ax, name, title in zip(axes, MODELS, titles):
        e, _, d = ScatteringModel(name).evaluate_batch(x[:, None])
        ax.plot(x, e[:, 0], color=color)
        ax.plot(x, e[:, 1], color=qcolor)
        twin = ax.twinx()
        twin.plot(x, abs(d[:, 0, 1, 0]), "--", color=avgcolor, alpha=0.85)
        ax.set(xlabel="Position (bohr)", title=title, ylabel="Energy (hartree)")
        twin.set_ylabel(r"$|d_{01}|$ (bohr$^{-1}$)", color=avgcolor)
    fig.savefig(folder / "tully_potentials.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--checks-only", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.checks_only:
        convergence_checks(args.output, args.workers)
        raise SystemExit(0)
    if not args.plot_only:
        reference(args.output / "quantum.csv")
    plots(args.output)
