"""Independent numerical checks of the saved two-state H3+ ETF trajectory."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
import numpy as np
from pyscf import fci, gto, mcscf, scf
from pyscf.nac.sacasscf import NonAdiabaticCouplings
from scipy.constants import physical_constants
from scipy.linalg import expm


EH_EV = physical_constants["Hartree energy in eV"][0]
AU_FS = physical_constants["atomic unit of time"][0] * 1e15


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def mean_field(coords, basis):
    mol = gto.M(atom=[("H", r.tolist()) for r in coords], unit="bohr", basis=basis,
                charge=1, spin=0, verbose=0, max_memory=1800)
    mf = scf.RHF(mol).run(conv_tol=1e-13)
    if not mf.converged:
        raise ArithmeticError("The reference RHF did not converge.")
    return mf


def fci_energies(mf):
    solver = fci.FCI(mf, singlet=True)
    solver.conv_tol, solver.max_cycle = 1e-12, 150
    e, _ = solver.kernel(nroots=3)
    if not np.all(solver.converged):
        raise ArithmeticError("The reference singlet FCI did not converge.")
    return np.asarray(e)


def high_basis_energies(coords):
    return fci_energies(mean_field(coords, "aug-cc-pVTZ"))


class ReferenceScanner:
    """Each history tracks its singlet phases using PySCF AO/CI overlaps."""

    def __init__(self):
        self.frame = None

    def point(self, coords, with_fci=False):
        mf = mean_field(coords, "6-31g")
        mol = mf.mol
        mc = mcscf.CASSCF(mf, 3, 2)
        mc.fcisolver = fci.direct_spin0.FCI(mol)
        mc.state_average_([1 / 3] * 3)
        mc.conv_tol, mc.conv_tol_grad, mc.max_cycle_macro = 1e-12, 1e-8, 100
        mc.ah_conv_tol, mc.ah_lindep = 1e-16, 1e-18
        mc.fcisolver.conv_tol = 1e-14
        mc.kernel()
        if not mc.converged or mc.ncore != 0 or tuple(mc.nelecas) != (1, 1):
            raise ArithmeticError("The reference singlet SA3-CASSCF(2,3) point failed.")
        orbitals = mc.mo_coeff[:, :3]
        ci = np.asarray(mc.ci)
        signs = np.ones(3)
        min_overlap = 1.0
        if self.frame is not None:
            old_mol, old_orbitals, old_ci = self.frame
            s = old_orbitals.T @ gto.intor_cross("int1e_ovlp", old_mol, mol) @ orbitals
            # Each determinant has one alpha and one beta electron, no core.
            links = np.einsum("iab,ac,bd,jcd->ij", old_ci, s, s, ci)
            if not np.array_equal(np.argmax(abs(links), axis=1), np.arange(3)):
                raise ArithmeticError("Ambiguous electronic root identity.")
            signs = np.sign(np.diag(links))
            min_overlap = np.min(abs(np.diag(links)[1:]))
        self.frame = mol, orbitals, ci * signs[:, None, None]
        gradients = mc.nuc_grad_method()
        grad = np.stack([gradients.kernel(state=i) for i in (1, 2)])
        coupling = NonAdiabaticCouplings(mc, state=(2, 1), use_etfs=True).kernel()
        return (np.asarray(mc.e_states)[1:], grad, coupling * signs[1] * signs[2],
                min_overlap, fci_energies(mf) if with_fci else None)


def compare_electronic_points(data):
    scanner = ReferenceScanner()
    rows = []
    for step, coords in enumerate(data["x"]):
        energies, grad, d, overlap, full_ci = scanner.point(coords, with_fci=True)
        original = data["nac"][step, 0, 1]
        if step == 0:
            phase = np.sign(np.vdot(original, d).real)
        rows.append(dict(
            step=step, t_fs=data["time"][step] * AU_FS,
            max_energy_error_Eh=np.max(abs(energies - data["surfaces"][step])),
            max_gradient_error_Eh_bohr=np.max(abs(grad - data["gradients"][step])),
            max_ETF_NAC_error_per_bohr=np.max(abs(phase * d - original)),
            min_root_overlap=overlap,
            pyqed_gap_eV=np.diff(data["surfaces"][step]).item() * EH_EV,
            pyscf_gap_eV=np.diff(energies).item() * EH_EV,
            fci_631g_gap_eV=(full_ci[2] - full_ci[1]) * EH_EV,
        ))
    return rows


def propagate(x0, p0, mass, dt, steps, seed):
    """No PyQED dynamics, saved forces, archived hops or prescribed path."""
    scanner = ReferenceScanner()
    rng = np.random.default_rng(seed) if seed is not None else None
    x, p = x0.copy(), p0.copy()
    a = 1
    c = np.array([0, 1], dtype=complex)
    e, grad, d, _, _ = scanner.point(x)
    history = []
    for step in range(steps + 1):
        if step == 0:
            g, u, balance = 0.0, np.nan, 0.0
        else:
            half = p - 0.5 * dt * grad[a]
            v = half / mass
            x = x + dt * v
            new_e, new_grad, new_d, _, _ = scanner.point(x)
            p = half - 0.5 * dt * new_grad[a]
            tau = np.sum(v * (d + new_d)) / 2
            generator = -0.5j * np.diag(e + new_e) - np.array([[0, tau], [-tau, 0]])
            new_c = expm(dt * generator) @ c
            b = 1 - a
            # The exact integrated inter-state current for two states is
            # the change in the target population over this step.
            g = np.clip((abs(new_c[b])**2 - abs(c[b])**2) / abs(c[a])**2, 0, 1)
            u = rng.random() if rng is not None else np.nan
            balance = 0.0
            if u < g:
                gap = new_e[b] - new_e[a]
                k_before = np.vdot(p, p).real / (2 * mass)
                roots = np.roots([np.vdot(new_d, new_d).real / (2 * mass),
                                  np.vdot(p, new_d).real / mass, gap])
                real = roots[np.isreal(roots)].real
                if real.size:
                    p = p + real[np.argmin(abs(real))] * new_d
                    balance = np.vdot(p, p).real / (2 * mass) - k_before + gap
                    a = b
            c, e, grad, d = new_c, new_e, new_grad, new_d
        history.append((x.copy(), p.copy(), abs(c[0])**2, a, g, u, balance))
    return history


def compare_paths(data, reference):
    rows = []
    pop = abs(data["c"])**2
    for step, (x, p, ref_pop, active, g, u, balance) in enumerate(reference):
        old = data["active"][max(step - 1, 0)]
        py_g = 0.0 if step == 0 else np.clip(
            (pop[step, 1-old] - pop[step-1, 1-old]) / pop[step-1, old], 0, 1)
        rows.append(dict(
            step=step, t_fs=data["time"][step] * AU_FS,
            pyqed_active_root=int(data["active"][step])+1, ref_active_root=active+1,
            pyqed_pop_S1=pop[step, 0], ref_pop_S1=ref_pop,
            pyqed_hop_probability=py_g, ref_hop_probability=g, uniform=u,
            max_coord_error_bohr=np.max(abs(x - data["x"][step])),
            max_momentum_error_au=np.max(abs(p - data["p"][step])),
            ref_hop_energy_balance_Eh=balance,
        ))
    return rows


def first_hop_convergence(data, reference, hop_step):
    """Probability of leaving S2 by the first recorded hop time at fixed R0,P0."""
    rows = []
    for factor in (1, 2, 4):
        dt = data["dt"].item() / factor
        steps = hop_step * factor
        # Before the first hop every member follows the same upper-surface path.
        # At the endpoint its hop decision does not change that step's probability.
        path = reference[:steps+1] if factor == 1 else propagate(
            data["x"][0], data["p"][0], data["mass"].item(), dt, steps, seed=None)
        survival = np.prod([1 - point[4] for point in path[1:]])
        rows.append(dict(dt_au=dt, steps=steps, end_fs=dt * steps * AU_FS,
                         prob_first_hop_by_endpoint=1 - survival))
    return rows


def plot(electronic, paths, basis, output, style):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.style.use(style)
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(7, 170 / 25.4), sharex=True,
                                     constrained_layout=False)
    fig.subplots_adjust(left=0.16, right=0.97, bottom=0.11, top=0.93, hspace=0.30)
    time = [r["t_fs"] for r in paths]
    top.plot(time, [r["pyqed_pop_S1"] for r in paths], color="#0072B2", label="PyQED FSSH")
    top.plot(time, [r["ref_pop_S1"] for r in paths], ls="none", marker="o", ms=6,
             markevery=2, mec="#181818", mfc="none", label="Independent propagation")
    for i in range(1, len(paths)):
        if paths[i]["ref_active_root"] != paths[i-1]["ref_active_root"]:
            top.axvline(time[i], ymax=0.68, color="0.45", ls=":", lw=1.2)
            top.annotate("Hop", (time[i], 0.39), xytext=(5, 0), textcoords="offset points")
    top.set_ylabel(r"$|c_{S_1}|^2$", labelpad=10)
    top.set(ylim=(-0.025, 1.06), title="a   Single-trajectory electronic population")
    top.legend(loc="upper left")
    bottom.plot(time, [r["pyqed_gap_eV"] for r in electronic], color="#0072B2",
                label="SA-CASSCF(2,3)/6-31G")
    bottom.plot(time, [r["fci_631g_gap_eV"] for r in electronic], color="#00856A", ls="--",
                label="FCI/6-31G")
    actual = [r for r in basis if r["step"] >= 0]
    bottom.plot([r["t_fs"] for r in actual], [r["gap_S2_S1_eV"] for r in actual],
                "D", ls="none", ms=6, mec="#181818", mfc="none", label="FCI/aug-cc-pVTZ")
    bottom.set(xlabel="Time (fs)", xlim=(-0.008, 0.40), xticks=[0, 0.1, 0.2, 0.3, 0.4],
               title="b   State splitting on the saved geometries")
    bottom.set_ylabel(r"$E_{S_2}-E_{S_1}$ (eV)", labelpad=10)
    max_gap = max(max(r["fci_631g_gap_eV"], r["pyqed_gap_eV"]) for r in electronic)
    bottom.set_ylim(0, max(1.7, 1.6 * max(max_gap, max(r["gap_S2_S1_eV"] for r in actual))))
    bottom.legend(loc="upper left")
    for ax in (top, bottom):
        ax.tick_params(which="both", direction="in", top=False, right=False)
    for ext in ("png", "svg"):
        fig.savefig(output / ("h3plus_trajectory_validation." + ext), dpi=600)
    fig.savefig(output / "h3plus_trajectory_validation_preview.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Saved PyQED molecular trajectory (.npz).")
    parser.add_argument("--output", type=Path, help="Defaults to independent_validation beside the trajectory.")
    parser.add_argument("--style", type=Path, required=True)
    parser.add_argument("--fci-workers", type=int, default=2)
    args = parser.parse_args()
    if args.output is None:
        args.output = args.source.parent / "independent_validation"
    args.output.mkdir(parents=True, exist_ok=True)
    with np.load(args.source) as archive:
        data = dict(archive)
    assert data["nac_gauge"].item() == "etfs"
    np.testing.assert_array_equal(data["root_ids"], [1, 2])
    gaps = np.diff(data["surfaces"], axis=1).ravel()
    archived_hops = np.flatnonzero(np.diff(data["active"])) + 1
    picks = sorted({0, int(np.argmin(gaps)), len(gaps)-1, *archived_hops.tolist()})
    side = 0.875 / (physical_constants["Bohr radius"][0] * 1e10)
    equilateral = side * np.array([[-0.5, 0, 0], [0.5, 0, 0], [0, 0, np.sqrt(3)/2]])
    with ProcessPoolExecutor(max_workers=args.fci_workers) as workers:
        jobs = {i: workers.submit(high_basis_energies, data["x"][i]) for i in picks}
        jobs[-1] = workers.submit(high_basis_energies, equilateral)
        electronic = compare_electronic_points(data)
        write_rows(args.output / "electronic_points.csv", electronic)
        print("Compared every archived geometry with PySCF and same-basis FCI.", flush=True)
        reference = propagate(data["x"][0], data["p"][0], data["mass"].item(),
                              data["dt"].item(), len(gaps)-1, data["seed"].item())
        paths = compare_paths(data, reference)
        write_rows(args.output / "independent_trajectory.csv", paths)
        print("Completed the independently propagated reference trajectory.", flush=True)
        np.testing.assert_array_equal([r["ref_active_root"] for r in paths], data["active"] + 1)
        if len(archived_hops):
            convergence = first_hop_convergence(data, reference, int(archived_hops[0]))
            write_rows(args.output / "first_hop_convergence.csv", convergence)
        basis = []
        for i, future in jobs.items():
            e = future.result()
            basis.append(dict(step=i, geometry="equilateral_0.875_A" if i<0 else "trajectory",
                              t_fs=np.nan if i<0 else data["time"][i]*AU_FS,
                              E_S0_Eh=e[0], E_S1_Eh=e[1], E_S2_Eh=e[2],
                              gap_S2_S1_eV=(e[2]-e[1])*EH_EV,
                              excitation_S1_eV=(e[1]-e[0])*EH_EV))
    write_rows(args.output / "aug_cc_pvtz_fci.csv", basis)
    plot(electronic, paths, basis, args.output, args.style)


if __name__ == "__main__":
    main()
