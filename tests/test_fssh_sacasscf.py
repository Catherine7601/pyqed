"""Molecular FSSH regressions. Run as a script to save the nine-coordinate derivative check."""

import csv
from copy import copy
from pathlib import Path

import numpy as np
import pytest

from examples.namd.h3plus_sacasscf_fssh import (
    electronic_point,
    initial_conditions,
    trajectory,
)
from pyqed.namd import FSSH
from pyqed.qchem.mcscf.casci import overlap
from pyqed.qchem.mcscf.zvector import MCSCFZVector
from pyqed.qchem.nac.sacasscf import (
    ResponseBackend, SACASSCFScanner, mo_derivs, nac_from_displaced_overlaps, relaxed_nac,
)
from pyqed.units import proton_mass

pytestmark = pytest.mark.qchem


@pytest.fixture(scope="module")
def center():
    return electronic_point(initial_conditions()[0])


def derivative_check(reference, coordinates, step=3e-4):
    x, _ = initial_conditions()
    scan = SACASSCFScanner(lambda r: reference, state_ids=(1, 2), nac_gauge="full")
    energy, grad, nac = scan(x)
    np.testing.assert_allclose(energy, reference.casci.e_tot[1:3])
    np.testing.assert_allclose(grad.sum(axis=1), 0, atol=1e-9)
    np.testing.assert_allclose(nac + nac.swapaxes(0, 1), 0, atol=1e-12)
    rows = []
    for atom, axis in coordinates:
        shift = np.zeros_like(x)
        shift[atom, axis] = step
        plus, minus = electronic_point(x + shift), electronic_point(x - shift)
        g_fd = (plus.casci.e_tot - minus.casci.e_tot) / (2 * step)
        d_fd = nac_from_displaced_overlaps(
            overlap(reference.casci, plus.casci),
            overlap(reference.casci, minus.casci),
            step,
        )
        rows.append(
            dict(
                atom=atom + 1,
                axis="xyz"[axis],
                step_bohr=step,
                grad_S1=grad[0, atom, axis],
                grad_S1_fd=g_fd[1],
                grad_S2=grad[1, atom, axis],
                grad_S2_fd=g_fd[2],
                d12=nac[0, 1, atom, axis].real,
                d12_fd=d_fd[1, 2].real,
            )
        )
    return rows


def test_h3plus_total_gradients_and_signed_nac(center):
    np.testing.assert_allclose(center.spin_square(), 0, atol=1e-10)
    for row in derivative_check(center, np.ndindex(3, 3)):
        for field in ("grad_S1", "grad_S2"):
            np.testing.assert_allclose(
                row[field], row[field + "_fd"], atol=6e-5, rtol=0
            )
        np.testing.assert_allclose(row["d12"], row["d12_fd"], atol=5e-4, rtol=0)


def test_response_blocks_and_transient_integral_views(center):
    backend = ResponseBackend.from_driver(center, center.casci, nroots=3)
    z = MCSCFZVector.from_second_order_driver(center, center.casci, nroots=3)
    n = z.orbital_size
    assert np.linalg.norm(z.matrix[n:, :n]) > 0.01
    np.testing.assert_allclose(z.matrix[:n, n:], 2 * z.matrix[n:, :n].T, atol=1e-12)
    h1, eri = mo_derivs(center.mf, center.mo_coeff, moving_basis="symmetric")
    # Held views make a reference independent of Python recycling temporary objects.
    expected = np.array([
        backend.stationarity_derivative(h, v, z) for h, v in zip(tuple(h1), tuple(eri))
    ])
    actual = [backend.stationarity_derivative(h1[k], eri[k], z) for k in range(len(h1))]
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)

    opts = dict(
        h1_mo=h1, eri_mo=eri, state_pairs=[(1, 2)], include_csf=True, moving_basis="symmetric"
    )
    ao = relaxed_nac(backend, z, response_contraction="ao", **opts)
    mo = relaxed_nac(backend, z, response_contraction="mo", **opts)
    np.testing.assert_allclose(ao.orbital_correction[1, 2], mo.orbital_correction[1, 2], atol=1e-6, rtol=0)
    np.testing.assert_allclose(ao.ci_correction[1, 2], mo.ci_correction[1, 2], atol=1e-6, rtol=0)
    np.testing.assert_allclose(ao.nac[1, 2], mo.nac[1, 2], atol=1e-6, rtol=0)


def test_scanner_etfs_removes_rigid_motion_coupling_for_h3plus(center):
    x, _ = initial_conditions()
    default = SACASSCFScanner(lambda r: center, state_ids=(1, 2))
    full = SACASSCFScanner(lambda r: center, state_ids=(1, 2), nac_gauge="full")
    assert full.as_scanner().nac_gauge == "full"
    e_etf, g_etf, d_etf = default(x)
    e_full, g_full, d_full = full(x)
    np.testing.assert_allclose(e_etf, e_full)
    np.testing.assert_allclose(g_etf, g_full)
    np.testing.assert_allclose(d_etf[0, 1].sum(axis=0), 0, atol=1e-10)
    np.testing.assert_allclose(np.cross(x, d_etf[0, 1]).sum(axis=0), 0, atol=1e-10)
    assert np.linalg.norm(d_full[0, 1].sum(axis=0)) > 1e-3
    assert np.linalg.norm(np.cross(x, d_full[0, 1]).sum(axis=0)) > 0.1


def test_h3plus_singlet_gradients_and_both_couplings_against_pyscf(center):
    pytest.importorskip("pyscf")
    from pyscf import fci, gto, mcscf, scf
    from pyscf.nac.sacasscf import NonAdiabaticCouplings

    x, _ = initial_conditions()
    mol = gto.M(
        atom=[("H", r.tolist()) for r in x], basis="6-31g", unit="bohr",
        charge=1, spin=0, verbose=0,
    )
    ref = mcscf.CASSCF(scf.RHF(mol).run(conv_tol=1e-13), 3, 2)
    ref.fcisolver = fci.direct_spin0.FCI(mol)
    ref.state_average_([1 / 3] * 3)
    ref.conv_tol, ref.conv_tol_grad, ref.max_cycle_macro = 1e-12, 1e-8, 100
    ref.kernel()
    assert ref.converged
    np.testing.assert_allclose(center.casci.e_tot, ref.e_states, atol=1e-7, rtol=0)
    grad_driver = ref.nuc_grad_method()
    grad_ref = [grad_driver.kernel(state=i) for i in (1, 2)]
    sign = None
    for gauge in ("full", "etfs"):
        scan = SACASSCFScanner(lambda r: center, state_ids=(1, 2), nac_gauge=gauge)
        _, grad, d = scan(x)
        np.testing.assert_allclose(grad, grad_ref, atol=1e-6, rtol=0)
        # PySCF orders the pair as (ket, bra), so this is <S1 | d/dR S2>.
        d_ref = NonAdiabaticCouplings(ref, state=(2, 1), use_etfs=gauge == "etfs").kernel()
        if sign is None:
            # Two independent calculations have one arbitrary relative phase for this pair.
            sign = np.sign(np.sum(d[0, 1] * d_ref))
        np.testing.assert_allclose(d[0, 1], sign * d_ref, atol=1e-5, rtol=0)


def test_h3plus_ci_signs_are_continuous_across_points(center):
    flipped = copy(center)
    flipped.casci = copy(center.casci)
    flipped.casci.ci = [c.copy() for c in center.casci.ci]
    flipped.casci.ci[1] *= -1
    points = iter((center, flipped))
    scan = SACASSCFScanner(lambda r: next(points), state_ids=(1, 2))
    coords = initial_conditions()[0]
    first = scan(coords)
    second = scan(coords)
    np.testing.assert_array_equal(scan.phases, [-1, 1])
    np.testing.assert_allclose(scan.diagonal_overlaps, 1, atol=1e-10)
    for a, b in zip(first, second):
        np.testing.assert_allclose(a, b, atol=1e-10)
    assert scan.as_scanner().frame is None


def test_selected_state_must_be_resolved_from_omitted_roots(center):
    degenerate = copy(center)
    degenerate.casci = copy(center.casci)
    degenerate.casci.e_tot = center.casci.e_tot.copy()
    degenerate.casci.e_tot[1] = degenerate.casci.e_tot[0]
    scan = SACASSCFScanner(lambda r: degenerate, state_ids=(1, 2))
    with pytest.raises(ValueError, match="resolved"):
        scan(initial_conditions()[0])


def test_fssh_accepts_the_molecular_scanner_directly(center):
    provider = SACASSCFScanner(lambda r: center, state_ids=(1, 2))
    x, p = initial_conditions()
    sim = FSSH(provider, proton_mass).run(x, p, state=1, nt=0, dt=0.5)
    expected = center.casci.e_tot[2] + np.sum(p**2) / (2 * proton_mass)
    np.testing.assert_allclose(sim.energy, [expected], atol=1e-12, rtol=0)
    assert provider.frame is None  # FSSH obtained its own trajectory-local scanner.


def test_h3plus_on_the_fly_hop_conserves_energy_and_momenta():
    data = trajectory(steps=9)
    active = data["active"]
    events = np.flatnonzero(np.diff(active)) + 1
    assert len(events) == data["accepted"] > 0
    assert data["limited"] == 0
    for i in events:
        old, new = active[i - 1], active[i]
        pre, post = data["p_pre"][i], data["p"][i]
        delta_k = np.sum(post**2 - pre**2) / (2 * data["mass"])
        delta_v = data["surfaces"][i, new] - data["surfaces"][i, old]
        np.testing.assert_allclose(delta_k + delta_v, 0, atol=1e-12)
        d = data["nac"][i, old, new].ravel()
        impulse = post - pre
        dp = impulse.ravel()
        np.testing.assert_allclose(dp, d * (d @ dp) / (d @ d), atol=1e-10)
        np.testing.assert_allclose(impulse.sum(axis=0), 0, atol=1e-10)
        np.testing.assert_allclose(np.cross(data["x"][i], impulse).sum(axis=0), 0, atol=1e-10)
    np.testing.assert_allclose(
        np.sum(abs(data["c"]) ** 2, axis=1), 1, atol=2e-14, rtol=0
    )
    assert np.max(abs(data["energy"] - data["energy"][0])) < 1e-4


if __name__ == "__main__":
    import argparse

    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", type=float, default=3e-4, help="Half-displacement in bohr.")
    parser.add_argument("--output", type=Path, required=True, help="Output CSV for the derivative comparison.")
    args = parser.parse_args()
    if not np.isfinite(args.step) or args.step <= 0:
        parser.error("--step must be positive and finite")
    reference = electronic_point(initial_conditions()[0])
    rows = derivative_check(reference, np.ndindex(3, 3), step=args.step)
    path = args.output
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for name in ("grad_S1", "grad_S2", "d12"):
        print(
            f"{name} max absolute finite-difference error: "
            f"{max(abs(row[name] - row[name + '_fd']) for row in rows):.7g}"
        )
    labels = [f"H{row['atom']}{row['axis']}" for row in rows]
    d = np.array([row["d12"] for row in rows])
    fd = np.array([row["d12_fd"] for row in rows])
    fig, (ax, bx) = plt.subplots(2, 1, sharex=True, figsize=(7, 5), constrained_layout=True)
    ax.plot(labels, fd, "o", mfc="none", ms=8, color="#b05428", label="Overlap finite difference")
    ax.plot(labels, d, "+", ms=7, color="#266b86", label="Analytic full NAC")
    ax.set(title="H$_3^+$   S$_1$/S$_2$ derivative coupling", ylabel=r"$d_{12}$ (bohr$^{-1}$)")
    ax.legend()
    bx.axhspan(-5, 5, color="#eaf1f3", label="Regression tolerance at h = 0.0003 bohr")
    bx.axhline(0, color="0.5", lw=0.7)
    bx.bar(labels, (d - fd) * 1e4, color="#266b86")
    ylim = max(5.5, 1.1 * max(abs(d - fd)) * 1e4)
    bx.set(ylabel=r"Residual ($10^{-4}$ bohr$^{-1}$)", xlabel="Cartesian component", ylim=(-ylim, ylim))
    bx.legend()
    fig.savefig(path.with_suffix(".png"), dpi=165)
    plt.close(fig)
