"""Plot the stored PyQED FSSH benchmarks using the supplied publication style."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MultipleLocator

from pyqed.namd.fssh import FSSH
from pyqed.namd.mf import Ehrenfest
from tully_scattering_reference import PAPER_POINTS


BLUE, GREEN, ORANGE = "#0072B2", "#00856A", "#D55E00"
BLACK, GREY = "#181818", "#626D78"
MOMENTUM = "Incident momentum (a.u.)"
LOG_ENERGY = r"$\ln(E_{\mathrm{kin}}/E_{\mathrm{h}})$"


def read_csv(path):
    return np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")


def write_csv(path, records):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def wilson(count, total):
    z = 1.95996398454
    p = np.asarray(count) / total
    denominator = 1 + z**2 / total
    center = (p + z**2 / (2 * total)) / denominator
    half = z * np.sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / denominator
    return center - half, center + half


def panel(height=110):
    fig, ax = plt.subplots(figsize=(7, height / 25.4), constrained_layout=False)
    fig.subplots_adjust(left=0.14, right=0.97, bottom=0.17, top=0.89)
    return fig, ax


def box(ax):
    ax.tick_params(which="both", direction="in", top=False, right=False)
    for spine in ax.spines.values():
        spine.set_visible(True)


def probability_axis(ax):
    ax.set_ylim(-0.025, 1.025)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_yticklabels(["0", "0.25", "0.5", "0.75", "1"])


def select(rows, model, sampling="fixed"):
    mask = rows["model"] == model
    if "sampling" in rows.dtype.names:
        mask &= rows["sampling"] == sampling
    return np.sort(rows[mask], order="k")


def abscissa(rows, model):
    return np.log(rows["k"] ** 2 / 4000) if model == "dual" else rows["k"]


def draw_ensemble(ax, x, rows, channel, color, label, marker="o"):
    low, high = wilson(rows[channel], rows["n"])
    ax.fill_between(x, low, high, color=color, alpha=0.18, linewidth=0)
    ax.plot(x, rows[channel] / rows["n"], color=color, marker=marker, label=label)


def paper_points(ax, model, channel, panel_id):
    x, y = np.array(PAPER_POINTS[model, channel]).T
    ax.plot(x, y, ls="none", marker="D", ms=7.5, mfc="none", mec=BLACK, mew=1.3,
            zorder=5, label=f"Tully FSSH (Fig. {panel_id})")


def tully_transmission(data, quantum, model, title, panel_id):
    fig, ax = panel()
    runs, exact = select(data, model), select(quantum, model)
    draw_ensemble(ax, abscissa(runs, model), runs, "T1", BLUE, "PyQED FSSH")
    ax.plot(abscissa(exact, model), exact["T1"], color=GREY, marker="s", mfc="white", ms=3.6,
            markevery=2, label="Quantum (local)")
    paper_points(ax, model, "T1", panel_id)
    probability_axis(ax)
    if model == "dual":
        ax.set(xlabel=LOG_ENERGY, xlim=(-4, 1), xticks=np.arange(-4, 2))
    else:
        ax.set(xlabel=MOMENTUM, xlim=(0, 33), xticks=[0, 8, 16, 24, 32])
    ax.set_ylabel("Upper-state transmission", labelpad=10)
    ax.set_title(title, loc="left")
    ax.legend(loc="upper left")
    return fig


def tully_extended(data, finite, quantum):
    fig, (upper, lower) = plt.subplots(2, 1, sharex=True, figsize=(7, 179 / 25.4), constrained_layout=False)
    fig.subplots_adjust(left=0.14, right=0.97, top=0.93, bottom=0.10, hspace=0.30)
    rows = select(data, "extended")
    alt = select(finite, "extended")
    avg = select(data, "extended", "gaussian")
    exact = select(quantum, "extended")
    draw_ensemble(upper, rows["k"], rows, "T0", BLUE, r"PyQED, $x_0=-18$ bohr", marker=None)
    draw_ensemble(upper, alt["k"], alt, "T0", ORANGE, r"PyQED, $x_0=-8$ bohr", marker=None)
    paper_points(upper, "extended", "T0", "6a")
    upper.set_title("a   Tully III   Extended coupling with reflection", loc="left")
    upper.set_ylabel("Lower-state transmission", labelpad=10)
    probability_axis(upper)
    upper.legend(loc="lower left")
    draw_ensemble(lower, rows["k"], rows, "R0", BLUE, "FSSH, fixed momentum", marker=None)
    draw_ensemble(lower, avg["k"], avg, "R0", ORANGE, "FSSH, Gaussian momenta")
    lower.plot(exact["k"], exact["R0"], color=GREY, marker="s", mfc="white", ms=3.6,
               markevery=2, label="Quantum (local)")
    lower.set(xlabel=MOMENTUM, xlim=(3.5, 33), xticks=[4, 8, 12, 16, 20, 24, 28, 32])
    lower.set_ylim(-0.012, 0.69)
    lower.yaxis.set_major_locator(MultipleLocator(0.2))
    lower.set_ylabel("Lower-state reflection", labelpad=10)
    lower.set_title(r"b   Reflected channel at $x_0=-18$ bohr", loc="left")
    lower.legend(loc="upper left")
    return fig


def tully_comparisons(data, finite):
    records = []
    for model, channel, figure, start, dataset in (
        ("simple", "T1", "4c", -10, data), ("dual", "T1", "5c", -14, data),
        ("extended", "T0", "6a", -18, data), ("extended", "T0", "6a", -8, finite),
    ):
        rows = select(dataset, model)
        x = abscissa(rows, model)
        for target, published in PAPER_POINTS[model, channel]:
            match = np.flatnonzero(np.isclose(x, target, rtol=0, atol=1e-10))
            n = low = high = count = ""
            if match.size:
                row = rows[match[0]]
                n, count = int(row["n"]), int(row[channel])
                value = count / n
                low, high = wilson(count, n)
                comparison = "sampled"
            else:
                if not x[0] <= target <= x[-1]:
                    raise ValueError(f"Reference point outside the scan: {model} {target}")
                value = np.interp(target, x, rows[channel] / rows["n"])
                comparison = "linearly interpolated"
            records.append(dict(model=model, paper_figure=figure, channel=channel, initial_x_bohr=start,
                                axis="ln(Ekin/Eh)" if model == "dual" else "k_au", coordinate=target,
                                paper_fssh_approx=published, pyqed_fssh=value, difference=value-published,
                                comparison=comparison, count=count, n=n, wilson_low=low, wilson_high=high))
    return records


def subotnik(data):
    fig = plt.figure(figsize=(7, 177 / 25.4), constrained_layout=False)
    fig.suptitle("Subotnik 2D   Wave-packet separation", x=0.12, y=0.98, ha="left", fontsize=16)
    left = fig.add_axes((0.12, 0.57, 0.395, 0.33))
    right = fig.add_axes((0.565, 0.57, 0.395, 0.33), sharex=left, sharey=left)
    for ax, key, title in ((left, "fssh", "a   FSSH"), (right, "edc", "b   FSSH + EDC")):
        for state, color, label in ((0, BLACK, "Lower"), (1, BLUE, "Upper")):
            xy = data[key + "_x"][data[key + "_active"] == state]
            ax.scatter(*xy.T, s=6, alpha=0.62, color=color, edgecolors="none", label=label)
        ax.set(xlabel="$x$ (bohr)", xlim=(-12, 23), ylim=(-6, 21),
               xticks=[-10, 0, 10, 20], yticks=[0, 10, 20], aspect="equal")
        ax.set_title(title, loc="left")
    left.set_ylabel("$y$ (bohr)")
    right.tick_params(labelleft=False)
    left.legend(loc="lower left", handlelength=0.65, markerscale=2.8, labelspacing=0.05,
                borderaxespad=0.15)

    # Table 1 gives signed errors relative to its exact column for this packet.
    quantum = 0.5581
    records = []
    methods = [("Quantum (paper)", None, quantum), ("FSSH (paper)", None, round(quantum + 0.1336, 4)),
               ("FSSH (PyQED)", "fssh", None), ("A-FSSH (paper)", None, round(quantum + 0.0581, 4)),
               ("FSSH + EDC (PyQED)", "edc", None)]
    ax = fig.add_axes((0.37, 0.105, 0.585, 0.335))
    ax.set_title("c   Final branching", loc="left")
    for y, (label, key, published) in enumerate(methods):
        n = count = low = high = ""
        if key is None:
            value = published
            ax.plot(value, y, ls="none", marker="D", ms=7, mfc="white", mec=BLACK, mew=1.4)
            end = value
        else:
            states = data[key + "_active"]
            count, n = np.count_nonzero(states == 0), len(states)
            value = count / n
            low, high = wilson(count, n)
            ax.errorbar(value, y, xerr=[[value-low], [high-value]], color=BLUE if key=="fssh" else GREEN,
                        fmt="o", ms=7, elinewidth=1.6, capsize=4)
            end = high
        ax.annotate(f"{value:.4f}", (end, y), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=14)
        records.append(dict(method=label, lower_fraction=value, difference_from_paper_quantum=round(value-quantum, 4),
                            count=count, n=n, wilson_low=low, wilson_high=high))
    ax.set(yticks=range(len(methods)), yticklabels=[m[0] for m in methods],
           ylim=(len(methods)-0.45, -0.55), xlim=(0.50, 0.795),
           xticks=[0.50, 0.55, 0.60, 0.65, 0.70, 0.75], xlabel="Lower-surface fraction")
    return fig, records


def h3_trajectory(rows):
    fig, (energy, population) = plt.subplots(2, 1, sharex=True, figsize=(7, 165 / 25.4), constrained_layout=False)
    fig.subplots_adjust(left=0.16, right=0.97, bottom=0.11, top=0.90, hspace=0.30)
    t = rows["t_fs"]
    transitions = np.flatnonzero(np.diff(rows["active_root"])) + 1
    surfaces = np.column_stack((rows["E_S1_Eh"], rows["E_S2_Eh"]))
    for i, color in enumerate((BLUE, GREEN), start=1):
        energy.plot(t, surfaces[:, i-1], color=color, label=f"$S_{i}$")
        population.plot(t, rows[f"pop_S{i}"], color=color, label=f"$S_{i}$")
    energy.plot(t, surfaces[np.arange(len(t)), rows["active_root"] - 1], ls="none", marker="o",
                ms=4.5, mfc="none", mec=BLACK, mew=0.95, label="Active surface")
    for ax in (energy, population):
        for step in transitions:
            ax.axvline(t[step], color=GREY, lw=1.15, ls=":", zorder=0)
    for step in transitions:
        energy.annotate(f"Hop at {t[step]:.4f} fs", (t[step], 0.09), xycoords=("data", "axes fraction"),
                        xytext=(5, 0), textcoords="offset points", color=GREY, fontsize=14)
    energy.set_title(r"a   $\mathrm{H}_3^+$   Adiabatic energies and active surface", loc="left", pad=12)
    energy.set_ylabel(r"Energy ($E_{\mathrm{h}}$)", labelpad=10)
    energy.set(ylim=(-0.646, -0.595), yticks=[-0.64, -0.63, -0.62, -0.61, -0.60])
    energy.legend(loc="upper center", ncol=3, handlelength=1.45)
    population.set_title("b   Electronic populations on the same trajectory", loc="left")
    population.set(xlabel="Time (fs)", xlim=(0, 0.40), xticks=[0, 0.1, 0.2, 0.3, 0.4])
    population.set_ylabel("Population", labelpad=10)
    probability_axis(population)
    population.legend(loc="center right", handlelength=1.6)
    return fig


def pyscf_reference(coords):
    import pyscf
    from pyscf import fci, gto, mcscf, scf
    from pyscf.nac.sacasscf import NonAdiabaticCouplings

    mol = gto.M(atom=[("H", atom) for atom in coords], unit="bohr", basis="6-31g",
                charge=1, spin=0, verbose=0)
    mc = mcscf.CASSCF(scf.RHF(mol).run(conv_tol=1e-13), 3, 2)
    mc.fcisolver = fci.direct_spin0.FCI(mol)
    mc.state_average_([1 / 3] * 3)
    mc.conv_tol, mc.conv_tol_grad, mc.max_cycle_macro = 1e-12, 1e-8, 100
    mc.kernel()
    if not mc.converged:
        raise RuntimeError("PySCF reference calculation did not converge.")
    gradients = mc.nuc_grad_method()
    g = np.stack([gradients.kernel(state=i).ravel() for i in (1, 2)])
    # PySCF state=(ket, bra) yields <S1 | d/dR S2>.
    nac = np.stack([NonAdiabaticCouplings(mc, state=(2, 1), use_etfs=etf).kernel().ravel()
                    for etf in (False, True)])
    return pyscf.__version__, g, nac


def h3_couplings(source, comparison_path, refresh):
    with np.load(source / "h3plus_fssh_trajectory.npz") as etf, \
         np.load(source / "full" / "h3plus_fssh_trajectory.npz") as full:
        coords = etf["x"][0]
        np.testing.assert_array_equal(coords, full["x"][0])
        np.testing.assert_array_equal(etf["root_ids"], [1, 2])
        gradients = etf["gradients"][0].reshape(2, -1)
        d = np.stack([data["nac"][0, 0, 1].ravel() for data in (full, etf)])
    if refresh or not comparison_path.exists():
        version, g_ref, d_ref = pyscf_reference(coords)
    else:
        cached = read_csv(comparison_path)
        np.testing.assert_allclose(cached["R_bohr"], coords.ravel(), rtol=0, atol=1e-14)
        version = cached["pyscf_version"][0]
        g_ref = np.stack([cached["pyscf_grad_S1"], cached["pyscf_grad_S2"]])
        d_ref = np.stack([cached["pyscf_full"], cached["pyscf_etf"]])
    # Fix the single arbitrary relative phase once for both NAC definitions.
    d_ref *= np.sign(np.dot(d[0], d_ref[0]))
    np.testing.assert_allclose(d, d_ref, rtol=0, atol=1e-5)
    np.testing.assert_allclose(gradients, g_ref, rtol=0, atol=1e-6)
    records = []
    for i, position in enumerate(coords.ravel()):
        records.append(dict(atom=i//3+1, axis="xyz"[i%3], R_bohr=position, pyscf_version=version,
                            pyqed_grad_S1=gradients[0, i], pyscf_grad_S1=g_ref[0, i],
                            pyqed_grad_S2=gradients[1, i], pyscf_grad_S2=g_ref[1, i],
                            pyqed_full=d[0, i], pyscf_full=d_ref[0, i],
                            pyqed_etf=d[1, i], pyscf_etf=d_ref[1, i]))
    write_csv(comparison_path, records)
    fig, (values, errors) = plt.subplots(2, 1, sharex=True, figsize=(7, 165 / 25.4),
                                         constrained_layout=False)
    fig.subplots_adjust(left=0.16, right=0.97, bottom=0.12, top=0.90, hspace=0.29)
    x = np.arange(len(records))
    for g, color, offset, marker, label in ((0, BLUE, -0.13, "o", "PyQED full"),
                                           (1, GREEN, 0.13, "s", "PyQED ETF")):
        values.plot(x + offset, d[g], ls="none", color=color, marker=marker, ms=5.5, label=label)
        values.plot(x + offset, d_ref[g], ls="none", marker="D", ms=10, mfc="none",
                    mec=BLACK, mew=0.9, label="PySCF" if g == 1 else None)
        errors.plot(x + offset, np.abs(d[g] - d_ref[g]) * 1e6, ls="none", color=color,
                    marker=marker, ms=6, label=("Full", "ETF")[g])
    values.legend(loc="upper center", ncol=3, handlelength=0.8)
    values.set_title(r"a   $\mathrm{H}_3^+$   $S_1$–$S_2$ couplings at the initial geometry", loc="left", pad=12)
    values.axhline(0, color="0.76", lw=0.7, zorder=0)
    values.set(ylim=(-5.2, 6.9), yticks=[-4, -2, 0, 2, 4, 6])
    values.set_ylabel(r"NAC ($a_0^{-1}$)", labelpad=10)
    errors.set_title("b   Absolute component differences", loc="left")
    errors.set_ylabel(r"$|\Delta d_{12}|$ ($10^{-6}\,a_0^{-1}$)", labelpad=10)
    errors.set(xlabel="Proton and Cartesian component", xticks=x, xlim=(-0.55, 8.55),
               ylim=(-0.12, 4.0), yticks=[0, 1, 2, 3, 4])
    errors.set_xticklabels([str(r["atom"]) + r["axis"] for r in records])
    errors.legend(loc="upper left", ncol=2, handlelength=0.8)
    return fig


def h3_vertical_energies():
    from scipy.constants import physical_constants
    from h3plus_sacasscf_fssh import electronic_point

    # Toldo et al., Chem. Sci. 17, 5029 (2026), Fig. 3B and accompanying text.
    side_angstrom, paper_ev = 0.875, 19.28
    side_bohr = side_angstrom / (physical_constants["Bohr radius"][0] * 1e10)
    coords = side_bohr * np.array([[-0.5, 0, 0], [0.5, 0, 0], [0, 0, np.sqrt(3) / 2]])
    mc = electronic_point(coords)
    if not mc.converged:
        raise RuntimeError("Equilateral SA-CASSCF calculation did not converge.")
    energies = np.asarray(mc.casci.e_tot)
    vertical = (energies - energies[0]) * physical_constants["Hartree energy in eV"][0]
    records = []
    for i, (total, gap) in enumerate(zip(energies, vertical)):
        published = paper_ev if i else 0.0
        records.append(dict(root=i, bond_angstrom=side_angstrom, pyqed_total_Eh=total,
                            pyqed_vertical_eV=gap, paper_vertical_eV=published,
                            difference_eV=gap-published))
    np.testing.assert_allclose(vertical[1], vertical[2], rtol=0, atol=1e-5)
    fig, ax = panel()
    fig.subplots_adjust(left=0.15, right=0.97, bottom=0.22, top=0.83)
    for x, gap, color in ((0, vertical[1:3].mean(), BLUE), (1, paper_ev, BLACK)):
        ax.plot([x-0.21, x+0.21], [gap, gap], color=color)
        ax.annotate(f"{gap:.2f} eV", (x, gap), xytext=(0, 6), textcoords="offset points",
                    ha="center", color=color)
    ax.annotate("", (0.5, vertical[1:3].mean()), (0.5, paper_ev),
                arrowprops=dict(arrowstyle="<->", color=GREY, lw=1.2))
    ax.text(0.55, (vertical[1:3].mean() + paper_ev) / 2,
            f"+{vertical[1:3].mean()-paper_ev:.2f} eV", color=GREY, va="center")
    ax.set_title(r"Equilateral $\mathrm{H}_3^+$   H–H distance 0.875 Å", loc="left", pad=12)
    ax.set(xlim=(-0.5, 1.5), xticks=[0, 1], ylim=(18.85, 20.02),
           yticks=[19, 19.25, 19.50, 19.75, 20])
    ax.set_xticklabels(["PyQED\nSA-CASSCF(2,3)/6-31G", "Toldo et al.\nEOM-CCSD/aug-cc-pVTZ"])
    ax.set_ylabel("Vertical excitation energy (eV)", labelpad=10)
    return fig, records


def force_example():
    records = []
    for ndim in (1, 2, 4, 9):
        slope = np.arange(1, ndim + 1) / 10
        mass = np.ones(ndim)
        q0 = np.zeros(ndim)
        c0 = np.array([1, 1], dtype=complex) / np.sqrt(2)

        def model(q):
            shift = slope @ q
            return np.array([-1-shift, 1+shift]), np.stack((-slope, slope)), np.zeros((2, 2, ndim))

        mf = Ehrenfest(ndim=ndim, ntraj=1, nstates=2, mass=mass, nac_driver=model)
        average = mf.mean_field_force(q0, c0)
        forces = []
        for state in (0, 1):
            sim = FSSH(model, mass).run(q0, q0, dt=0.1, nt=1, state=state, c0=c0, seed=4)
            forces.append(sim.p[0] / 0.1)
        np.testing.assert_allclose(forces, [slope, -slope])
        np.testing.assert_allclose(average, 0, atol=1e-14)
        for i in range(ndim):
            records.append(dict(dimensions=ndim, coordinate=i+1, fssh_lower=forces[0][i],
                                fssh_upper=forces[1][i], ehrenfest=average[i]))
    fig, ax = panel()
    q = np.arange(1, ndim + 1)
    for f, label, color, marker in ((forces[0], "FSSH, lower active", BLACK, "o"),
                                    (forces[1], "FSSH, upper active", BLUE, "s"),
                                    (average, "Ehrenfest", GREEN, "^")):
        ax.plot(q, f, label=label, color=color, marker=marker, ms=5)
    ax.set(xlabel="Nuclear-coordinate index", xlim=(0.75, 9.25), xticks=q, ylim=(-1.05, 1.05),
           yticks=[-1, -0.5, 0, 0.5, 1])
    ax.set_ylabel("Nuclear force (a.u.)", labelpad=10)
    ax.set_title("Uncoupled two-state force check", loc="left")
    ax.legend(loc="upper left", handlelength=1.6)
    return fig, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--style", required=True, type=Path, help="Path to publication.mplstyle")
    parser.add_argument("--results", type=Path, required=True, help="Parent directory of the benchmark runs.")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--refresh-pyscf", action="store_true",
                        help="Recompute the independent H3+ reference, even if its CSV exists.")
    args = parser.parse_args()
    plt.style.use(args.style)
    out = args.output or args.results / "fssh_summary"
    figures, previews = out / "figures", out / "preview"
    for folder in (figures, previews):
        folder.mkdir(parents=True, exist_ok=True)
    source = args.results / "tully_fssh"
    data, finite, quantum = [read_csv(source / name) for name in
                             ("scattering.csv", "extended_xminus8.csv", "quantum.csv")]
    for counts in (data, finite):
        np.testing.assert_array_equal(sum(counts[ch] for ch in ("T0", "T1", "R0", "R1")), counts["n"])
    np.testing.assert_allclose(sum(quantum[ch] for ch in ("T0", "T1", "R0", "R1")), 1, rtol=0, atol=1e-10)
    molecule = args.results / "h3plus_sacasscf_fssh"
    h3 = read_csv(molecule / "h3plus_fssh_trajectory.csv")
    np.testing.assert_allclose(h3["pop_S1"] + h3["pop_S2"], 1, rtol=0, atol=1e-12)
    with np.load(source / "subotnik_2d.npz") as twod:
        subfig, subrows = subotnik(twod)
    nacfig = h3_couplings(molecule, out / "h3plus_electronic_comparison.csv", args.refresh_pyscf)
    verticalfig, verticalrows = h3_vertical_energies()
    forcefig, forcerows = force_example()
    write_csv(out / "tully_literature_points.csv", tully_comparisons(data, finite))
    write_csv(out / "subotnik_branching.csv", subrows)
    write_csv(out / "h3plus_vertical_energies.csv", verticalrows)
    write_csv(out / "force_components.csv", forcerows)
    pages = [("tully_i", tully_transmission(data, quantum, "simple", "Tully I   Simple avoided crossing", "4c")),
             ("tully_ii", tully_transmission(data, quantum, "dual", "Tully II   Dual avoided crossing", "5c")),
             ("tully_iii", tully_extended(data, finite, quantum)), ("subotnik_2d", subfig),
             ("h3plus_trajectory", h3_trajectory(h3)), ("h3plus_couplings", nacfig),
             ("h3plus_vertical_energies", verticalfig), ("fssh_ehrenfest_forces", forcefig)]
    with PdfPages(out / "fssh_benchmarks.pdf", metadata={"Title": "PyQED FSSH benchmark comparisons"}) as pdf:
        for name, fig in pages:
            for ax in fig.axes:
                box(ax)
            fig.savefig(figures / f"{name}.png", dpi=600)
            fig.savefig(figures / f"{name}.svg")
            fig.savefig(previews / f"{name}.png", dpi=200)
            pdf.savefig(fig)
            plt.close(fig)


if __name__ == "__main__":
    main()
