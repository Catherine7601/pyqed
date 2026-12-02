"""A single on-the-fly FSSH trajectory through a distorted H3+ triangle.

Run from the project root with PYTHONPATH=. and one BLAS thread. All electronic
points use PyQED integrals, RHF and equally weighted singlet SA3-CASSCF(2,3).
The trajectory propagates on the first two excited surfaces, S1 and S2.
"""

import argparse
import csv
from copy import copy
from functools import partial
from pathlib import Path

import numpy as np

from pyqed.namd import FSSH
from pyqed.qchem import Molecule, SecondOrderCASSCF
from pyqed.qchem.nac.sacasscf import SACASSCFScanner
from pyqed.units import au2fs, proton_mass


def initial_conditions():
    coords = np.array([[-0.9, 0, 0], [0.9, 0, 0], [-0.13, 0, 0.9 * np.sqrt(3) + 0.045]])
    velocity = np.zeros((3, 3))
    velocity[:, 0] = [-0.006, -0.006, 0.012]
    return coords, proton_mass * velocity


def electronic_point(coords, *, casscf_max_cycle=100, previous=None):
    mol = Molecule(
        atom=[("H", r.tolist()) for r in coords],
        basis="631g",
        spin=0,
        charge=1,
        unit="bohr",
    )
    # The small dense reference integral path also works on an uncompiled checkout.
    mol.build(
        eri="dense",
        workers=1,
        options={"eri_backend": "python", "one_electron_cache": False},
    )
    mf = mol.RHF(verbose=0).run(max_cycle=100)
    if not mf.converged:
        raise RuntimeError("RHF failed to converge at a trajectory geometry.")
    mc = SecondOrderCASSCF(
        mf,
        ncas=3,
        nelecas=2,
        coupling="full",
        max_cycle=casscf_max_cycle,
        conv_tol=1e-11,
        conv_tol_grad=2e-7,
        conv_tol_grad_relaxed=5e-7,
        verbose=0,
    ).state_average([1 / 3] * 3)
    mc.fix_spin(ss=0, shift=2)
    guess = previous.project_orbitals(mol) if previous is not None else None
    return mc.run(nstates=3, mo_coeff=guess)


class MolecularSurfaces:
    """Reuse a molecular result only for the same geometry and preceding history."""

    def __init__(self, point_builder=electronic_point, *, project_orbitals=False):
        self.initial = SACASSCFScanner(point_builder, state_ids=(1, 2), nac_gauge="etfs")
        self.project_orbitals = project_orbitals
        self.frames = []
        self.children = {}
        self.largest_reuse_distance = 0.0

    def evaluate(self, parent, coords):
        coords = np.reshape(coords, (3, 3))
        for idx in self.children.get(parent, ()):
            saved, _, data = self.frames[idx]
            distance = np.max(abs(saved - coords))
            if distance <= 2e-13:
                self.largest_reuse_distance = max(self.largest_reuse_distance, distance)
                return idx, data
        scanner = copy(self.initial if parent is None else self.frames[parent][1])
        if self.project_orbitals and scanner.frame is not None:
            scanner.point_builder = partial(self.initial.point_builder, previous=scanner.frame)
        data = scanner(coords)
        idx = len(self.frames)
        self.frames.append((coords.copy(), scanner, data))
        self.children.setdefault(parent, []).append(idx)
        return idx, data

    def pyqed_scanner(self):
        parent = None

        def evaluate(coords):
            nonlocal parent
            parent, data = self.evaluate(parent, coords)
            return data

        return evaluate


def trajectory(*, dt=0.5, steps=32, seed=7, nac_gauge="etfs"):
    scanner = SACASSCFScanner(electronic_point, state_ids=(1, 2), nac_gauge=nac_gauge)
    surfaces, gradients, couplings, overlaps = [], [], [], []

    def evaluate(coords):
        e, g, d = scanner(coords)
        surfaces.append(e)
        gradients.append(g)
        couplings.append(d)
        overlaps.append(scanner.diagonal_overlaps)
        return e, g, d

    x0, p0 = initial_conditions()
    sim = FSSH(evaluate, proton_mass).run(
        x0, p0, state=1, dt=dt, nt=steps, seed=seed, nout=1
    )
    data = {
        key: np.stack([row[key][0] for row in sim.history])
        for key in ("time", "x", "p", "active", "c", "energy")
    }
    data.update(
        surfaces=np.array(surfaces),
        gradients=np.array(gradients),
        nac=np.array(couplings),
        overlaps=np.array(overlaps),
        mass=proton_mass,
        dt=dt,
        seed=seed,
        nac_gauge=nac_gauge,
        accepted=int(sim.accepted[0]),
        frustrated=int(sim.frustrated[0]),
        limited=int(sim.limited[0]),
        root_ids=np.array([1, 2]),
    )
    # Reconstruct the Verlet momentum at the same geometry immediately before rescaling.
    a = data["active"][:-1]
    rows = np.arange(steps)
    p_pre = data["p"][:-1] - 0.5 * dt * (
        data["gradients"][rows, a] + data["gradients"][rows + 1, a]
    )
    data["p_pre"] = np.concatenate(([p0], p_pre))
    impulse = data["p"] - data["p_pre"]
    data["hop_delta_P"] = impulse.sum(axis=1)
    data["hop_delta_L"] = np.cross(data["x"], impulse).sum(axis=1)
    return data


def save_results(data, output):
    import matplotlib.pyplot as plt

    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "h3plus_fssh_trajectory.npz", **data)
    t, active = data["time"], data["active"]
    pop, surfaces = abs(data["c"]) ** 2, data["surfaces"]
    kinetic = np.sum(data["p"] ** 2, axis=(1, 2)) / (2 * data["mass"])
    pre = np.sum(data["p_pre"] ** 2, axis=(1, 2)) / (2 * data["mass"])
    nac_norm = np.linalg.norm(data["nac"][:, 0, 1].reshape(len(t), -1), axis=1)
    events = np.flatnonzero(np.diff(active)) + 1
    # In two-state FSSH without decoherence, the integrated current equals
    # the other state's population change. Replay this single trajectory's draws.
    row = np.arange(len(t) - 1)
    other = 1 - active[:-1]
    change = pop[row + 1, other] - pop[row, other]
    hop_probability = np.clip(change / pop[row, active[:-1]], 0, 1)
    uniform = np.random.default_rng(int(data["seed"])).random(len(row))
    with (output / "h3plus_fssh_trajectory.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                "step",
                "t_au",
                "t_fs",
                "active_root",
                "E_S1_Eh",
                "E_S2_Eh",
                "pop_S1",
                "pop_S2",
                "K_before_rescale_Eh",
                "K_Eh",
                "total_Eh",
                "norm_d12_per_bohr",
                "min_abs_diagonal_overlap",
                "hop_probability_to_other",
                "uniform_draw_from_seed",
                "hop_delta_Px", "hop_delta_Py", "hop_delta_Pz",
                "hop_delta_Lx", "hop_delta_Ly", "hop_delta_Lz",
            )
        )
        for i in range(len(t)):
            writer.writerow(
                (
                    i,
                    t[i],
                    t[i] * au2fs,
                    data["root_ids"][active[i]],
                    *surfaces[i],
                    *pop[i],
                    pre[i],
                    kinetic[i],
                    data["energy"][i],
                    nac_norm[i],
                    min(data["overlaps"][i]),
                    hop_probability[i - 1] if i else "",
                    uniform[i - 1] if i else "",
                    *data["hop_delta_P"][i],
                    *data["hop_delta_L"][i],
                )
            )
    fig, (ax, bx, cx) = plt.subplots(
        3, 1, sharex=True, figsize=(7.6, 7), constrained_layout=True
    )
    time_fs = t * au2fs
    for i, color in enumerate(("#266b86", "#b05428")):
        ax.plot(time_fs, surfaces[:, i], c=color, label=f"S{i + 1}")
        bx.plot(time_fs, pop[:, i], c=color, label=f"S{i + 1}")
    ax.scatter(
        time_fs,
        surfaces[np.arange(len(t)), active],
        color="#282828",
        s=9,
        label="Active",
    )
    ax.legend(ncol=3)
    ax.set(
        ylabel="Potential energy (hartree)",
        title=f"H$_3^+$   SA3-CASSCF(2,3)/6-31G   ·   FSSH ({data['nac_gauge'].upper()})",
    )
    bx.set(ylabel="Electronic population", ylim=(-0.04, 1.04))
    cx.plot(time_fs, (data["energy"] - data["energy"][0]) * 1e6, color="#266b86")
    cx.set(xlabel="Time (fs)", ylabel="Total energy drift (µhartree)")
    for i in events:
        for axis in (ax, bx, cx):
            axis.axvline(time_fs[i], c="0.4", ls=":", lw=1)
        old, new = active[i - 1], active[i]
        gap = surfaces[i, new] - surfaces[i, old]
        delta_k = kinetic[i] - pre[i]
        print(
            f"step {i}, t={t[i]:.3f} au, S{old + 1}->S{new + 1}: "
            f"g={hop_probability[i - 1]:.8f}, u={uniform[i - 1]:.8f}, "
            f"dV={gap:+.10f} Eh, dK={delta_k:+.10f} Eh, balance={delta_k + gap:+.3e} Eh"
        )
        print(f"  delta P (au) = {data['hop_delta_P'][i]}, delta L (au) = {data['hop_delta_L'][i]}")
    fig.savefig(output / "h3plus_fssh_trajectory.png", dpi=165)
    plt.close(fig)
    print(
        f"{len(t)} electronic points; accepted={data['accepted']}, frustrated={data['frustrated']}, "
        f"limited={data['limited']}; max |E-E0|={max(abs(data['energy'] - data['energy'][0])):.3e} Eh"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Directory for the trajectory and plot.")
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument(
        "--dt", type=float, default=0.5, help="Nuclear time step in atomic units."
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--nac-gauge", choices=("etfs", "full"), default="etfs")
    args = parser.parse_args()
    data = trajectory(dt=args.dt, steps=args.steps, seed=args.seed, nac_gauge=args.nac_gauge)
    save_results(data, args.output)
