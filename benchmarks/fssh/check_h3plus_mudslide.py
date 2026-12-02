"""Compare PyQED and upstream Mudslide FSSH on the same molecular surfaces."""

import argparse
from pathlib import Path

import mudslide
import numpy as np
from mudslide.models.electronics import ElectronicModel_

from examples.namd.h3plus_sacasscf_fssh import MolecularSurfaces, initial_conditions
from pyqed.namd import FSSH
from pyqed.units import au2fs, proton_mass


class MudslideMolecule(ElectronicModel_):
    """Translate PyQED energy, gradient and ETF NAC to Mudslide's model interface."""

    def __init__(self, surfaces):
        super().__init__(nstates=2, ndims=3, nparticles=3, atom_types=["H"] * 3)
        self.surfaces = surfaces
        self.mass = np.full(self.ndof, proton_mass)

    def compute(self, X, couplings=None, gradients=None, reference=None):
        self._reference, (energies, grad, nac) = self.surfaces.evaluate(reference, X)
        self._position = X.copy()
        self._hamiltonian = np.diag(energies)
        self._force = -grad.reshape(2, 9)
        self._derivative_coupling = nac.reshape(2, 2, 9)
        self._forces_available = np.ones(2, dtype=bool)
        self._derivative_couplings_available = np.ones((2, 2), dtype=bool)


def pyqed_path(surfaces, dt, steps, seed):
    x, p = initial_conditions()
    calculation = FSSH(surfaces.pyqed_scanner(), proton_mass).run(
        x, p, state=1, dt=dt, nt=steps, seed=seed, nout=1)
    rows = calculation.history
    active = np.array([r["active"][0] for r in rows])
    pop = np.array([abs(r["c"][0])**2 for r in rows])
    old = active[:-1]
    i = np.arange(steps)
    # For two states the integrated target current equals its population change.
    g = (pop[i+1, 1-old] - pop[i, 1-old]) / pop[i, old]
    return dict(active=active, pop=pop[:, 0], prob=np.r_[0, np.clip(g, 0, 1)],
                x=np.array([r["x"][0].ravel() for r in rows]),
                p=np.array([r["p"][0].ravel() for r in rows]),
                energy=np.array([r["energy"][0] for r in rows]),
                frustrated=int(calculation.frustrated[0]))


def mudslide_path(surfaces, dt, steps, seed, stay_on_upper=False):
    x, p = initial_conditions()
    options = {"zeta_list": [1.0] * steps} if stay_on_upper else {}
    calculation = mudslide.SurfaceHoppingMD(
        MudslideMolecule(surfaces), x.ravel(), p.ravel() / proton_mass, 1,
        dt=dt, max_steps=steps, seed_sequence=seed, trace_every=1, report_file=None,
        hopping_method="instantaneous", hopping_probability="tully",
        electronic_integration="exp", **options)
    trace = calculation.simulate()
    rows = list(trace)
    return dict(active=np.array([r["active"] for r in rows]),
                pop=np.array([r["density_matrix"][0, 0].real for r in rows]),
                prob=np.array([r["hopping"] for r in rows]),
                x=np.array([r["position"] for r in rows]),
                p=proton_mass * np.array([r["velocity"] for r in rows]),
                energy=np.array([r["energy"] for r in rows]),
                frustrated=len(trace.events.get("frustrated_hop", [])))


def ensemble(output, dt, steps, samples):
    surfaces = MolecularSurfaces()
    time = np.arange(steps + 1) * dt * au2fs
    example = [run(surfaces, dt, steps, 7) for run in (pyqed_path, mudslide_path)]
    example_data = {name: np.stack([sample[name] for sample in example])
                    for name in example[0]}
    np.savez_compressed(output / "seed7.npz", time_fs=time, **example_data)
    print("Seed 7 hop steps:", [np.where(np.diff(s["active"]))[0] + 1 for s in example], flush=True)
    active = np.empty((2, samples, steps + 1), dtype=np.int8)
    populations = np.empty_like(active, dtype=float)
    frustrated = np.zeros((2, samples), dtype=int)
    for seed in range(samples):
        for j, run in enumerate((pyqed_path, mudslide_path)):
            result = example[j] if seed == 7 else run(surfaces, dt, steps, seed)
            active[j, seed] = result["active"]
            populations[j, seed] = result["pop"]
            frustrated[j, seed] = result["frustrated"]
        if seed + 1 in (1, 8, 32, 64, 128, 256, 512, samples):
            print(seed+1, "paired full trajectories,", len(surfaces.frames), "unique electronic points", flush=True)
    np.savez_compressed(output / "ensemble.npz", time_fs=time, dt=dt, seeds=np.arange(samples),
                        active=active, populations=populations, frustrated=frustrated,
                        electronic_points=len(surfaces.frames), reuse_bohr=surfaces.largest_reuse_distance)
    write_ensemble_table(output, time, active, populations)


def write_ensemble_table(output, time, active, populations):
    samples = active.shape[1]
    fractions = (active == 0).mean(axis=1)
    pairs = (active[1] == 0).astype(float) - (active[0] == 0)
    paired_se = pairs.std(axis=0, ddof=1) / np.sqrt(samples)
    np.savetxt(output / "ensemble.csv",
               np.column_stack((time, fractions.T, populations.mean(axis=1).T, pairs.mean(axis=0), paired_se)),
               delimiter=",", comments="",
               header="time_fs,pyqed_active_S1,mudslide_active_S1,pyqed_electronic_S1,mudslide_electronic_S1,mudslide_minus_pyqed,paired_standard_error")


def first_hop(output, dt, steps):
    surfaces = MolecularSurfaces()
    mud = mudslide_path(surfaces, dt, steps, 0, stay_on_upper=True)
    assert np.all(mud["active"] == 1) and np.all(mud["prob"] < 1)
    # Select a no-hop realization to read PyQED's conditional upper-branch flux.
    # Both programs' stochastic ensembles above use every seed without selection.
    seeds = range(512)
    margins = [np.min(np.random.default_rng(s).random(steps) - mud["prob"][1:]) for s in seeds]
    for s in np.argsort(margins)[::-1]:
        py = pyqed_path(surfaces, dt, steps, int(s))
        if np.all(py["active"] == 1):
            break
    else:
        raise ArithmeticError("No unbranched PyQED trajectory found.")
    np.testing.assert_allclose(py["x"], mud["x"], rtol=0, atol=2e-12)
    cdfs = [1 - np.cumprod(1 - r["prob"]) for r in (py, mud)]
    table = np.column_stack((np.arange(steps + 1) * dt * au2fs, py["prob"], mud["prob"], *cdfs))
    np.savetxt(output / f"first_hop_dt{dt:g}.csv", table, delimiter=",", comments="",
               header="time_fs,pyqed_step_probability,mudslide_step_probability,pyqed_first_hop_cdf,mudslide_first_hop_cdf")
    print("dt", dt, "end first-hop probabilities", cdfs[0][-1], cdfs[1][-1], flush=True)


def plot(output, style):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.style.use(style)
    with np.load(output / "ensemble.npz") as data:
        time, active = data["time_fs"], data["active"]
        write_ensemble_table(output, time, active, data["populations"])
    n = active.shape[1]
    frac = (active == 0).mean(axis=1)
    fig, (ax, lower) = plt.subplots(2, 1, figsize=(7, 6.8), sharex=True, constrained_layout=False)
    fig.subplots_adjust(left=0.15, right=0.97, top=0.94, bottom=0.11, hspace=0.32)
    z = 1.95996398454
    den = 1 + z*z/n
    center = (frac[0] + z*z/(2*n)) / den
    radius = z * np.sqrt(frac[0]*(1-frac[0])/n + z*z/(4*n*n)) / den
    band = ax.fill_between(time, center - radius, center + radius, color="#0072B2", alpha=0.16,
                           linewidth=0, label="PyQED 95% interval")
    line_py, = ax.plot(time, frac[0], color="#0072B2", label="PyQED")
    dots, = ax.plot(time, frac[1], ls="none", marker="o", ms=5.7, mec="#222222", mfc="none",
                    markevery=2, label="Mudslide")
    ax.legend(handles=[line_py, dots, band], loc="upper left")
    ax.set(ylim=(-0.025, 1.04), ylabel=r"$N_{S_1}/N$",
           title=f"a   Active-state fraction ({n} trajectories per code)")
    for dt, color, line in [(0.5, "#0072B2", "-"), (0.25, "#C85C00", "--"), (0.125, "#00856A", "-.")]:
        series = np.genfromtxt(output / f"first_hop_dt{dt:g}.csv", names=True, delimiter=",")
        difference = 100 * (series["mudslide_first_hop_cdf"] - series["pyqed_first_hop_cdf"])
        lower.plot(series["time_fs"], difference, color=color, ls=line, label=f"{dt:g} a.u.")
    lower.axhline(0, color="0.55", linewidth=0.7, zorder=0)
    lower.set(ylabel="Difference (pp)", xlabel="Time (fs)", xlim=(-0.006, 0.40),
              xticks=[0, 0.1, 0.2, 0.3, 0.4], title="b   First-hop probability, Mudslide minus PyQED")
    lower.legend(loc="best", fontsize=13)
    for axis in (ax, lower):
        axis.tick_params(which="both", direction="in", top=False, right=False)
    for ext in ("png", "svg"):
        fig.savefig(output / f"h3plus_mudslide_fssh.{ext}", dpi=600)
    fig.savefig(output / "h3plus_mudslide_fssh_preview.png", dpi=180)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("ensemble", "first-hop", "plot"))
    p.add_argument("--dt", type=float, default=0.5)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--samples", type=int, default=512)
    p.add_argument("--output", type=Path, required=True, help="Directory for the Mudslide comparison.")
    p.add_argument("--style", type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.task == "ensemble":
        ensemble(args.output, args.dt, args.steps, args.samples)
    elif args.task == "first-hop":
        first_hop(args.output, args.dt, args.steps)
    else:
        if args.style is None:
            p.error("plot requires --style")
        plot(args.output, args.style)


if __name__ == "__main__":
    main()
