import numpy as np
import pytest
from scipy.linalg import expm

from pyqed.models.tully import ScatteringModel
from pyqed.namd import FSSH
from pyqed.namd.fssh import _electronic_propagators, _electronic_step, _rescale


@pytest.mark.parametrize("name", ["simple", "dual", "extended", "subotnik2d"])
def test_model_gradients_and_nac_against_eigenvectors(name):
    model = ScatteringModel(name)
    r = np.array([-0.7, 0.4])[: model.ndim]
    energy, grad, nac = model(r)
    v = model.diabatic(r[None])[0]
    theta = np.arctan2(2 * v[0, 1], v[0, 0] - v[1, 1]) / 2
    ref = np.array([[-np.sin(theta), np.cos(theta)], [np.cos(theta), np.sin(theta)]])
    np.testing.assert_allclose(ref.T @ v @ ref, np.diag(energy), atol=1e-14)
    for i in range(model.ndim):
        h = 2e-6
        delta = np.eye(model.ndim)[i] * h
        e, u = np.linalg.eigh(model.diabatic([r - delta, r + delta]))
        for cols in u:
            cols *= np.sign(np.diag(ref.T @ cols))
        np.testing.assert_allclose((e[1] - e[0]) / (2 * h), grad[:, i], atol=2e-9)
        np.testing.assert_allclose(ref.T @ (u[1] - u[0]) / (2 * h), nac[:, :, i], atol=3e-8)


@pytest.mark.parametrize("s", [1, 2, 3])
def test_unitary_electronic_step(s):
    rng = np.random.default_rng(32)
    c = rng.normal(size=s) + 1j * rng.normal(size=s)
    c /= np.linalg.norm(c)
    energy = rng.normal(size=s)
    tau = rng.normal(size=(s, s))
    tau -= tau.T.copy()
    mid, end, factor = _electronic_step(c[None], energy[None], tau[None], 0.32)
    h = np.diag(energy) - 1j * tau
    np.testing.assert_allclose(mid[0], expm(-0.16j * h) @ c, atol=1e-14)
    np.testing.assert_allclose(end[0], expm(-0.32j * h) @ c, atol=1e-14)
    if s == 2:
        gain = 0.32 * factor[0] * 2 * np.real(mid[0, 0].conj() * mid[0, 1]) * tau[0, 1]
        np.testing.assert_allclose(gain, abs(end[0, 1]) ** 2 - abs(c[1]) ** 2, atol=1e-14)


def test_two_state_direct_action_and_moment_rotations_at_zero_and_oscillatory_gaps():
    dt = 0.73
    energy = np.array([[0., 0.], [-75.2, -75.2], [-0.1, 0.1], [3.1, 5.7], [51., -43.]])
    coupling = np.array([0., 1e-14, 0.04, np.pi / dt, -34.])
    tau = np.zeros((len(energy), 2, 2))
    tau[:, 0, 1], tau[:, 1, 0] = coupling, -coupling
    c = np.tile(np.array([0.6, 0.8j]), (len(energy), 1))
    omega = np.hypot((energy[:, 0] - energy[:, 1]) / 2, coupling)
    half, full, factor = _electronic_propagators(energy, tau, dt)
    mid, end, direct_factor = _electronic_step(c, energy, tau, dt)
    reference = [np.diag(e) - 1j * t for e, t in zip(energy, tau)]
    for op, state, time in ((half, mid, dt / 2), (full, end, dt)):
        exact = np.array([expm(-1j * time * h) for h in reference])
        np.testing.assert_allclose(op, exact, atol=1e-13)
        np.testing.assert_allclose(state, (exact @ c[:, :, None])[:, :, 0], atol=1e-13)
    np.testing.assert_allclose(factor, np.sinc(dt * omega / np.pi), atol=2e-15)
    np.testing.assert_array_equal(factor, direct_factor)


def test_batched_spectrum_matches_each_distinct_hamiltonian(monkeypatch):
    # Identical energies can have opposite NAC signs, and adjacent floating
    # point energies belong to distinct matrices. The packets have different c.
    n, dt = 256, 0.72
    patterns = np.tile([0, 1, 2, 3], n // 4)
    energy = np.tile([0.05, 0.3, 0.7], (4, 1))
    energy[2, 1] = np.nextafter(energy[2, 1], np.inf)
    energy[3] = 0.5
    tau = np.zeros((4, 3, 3))
    tau[:3, 0, 2] = [0.12, -0.12, 0.12]
    tau[:3, 2, 0] = -tau[:3, 0, 2]
    h = np.array([np.diag(e) - 1j * t for e, t in zip(energy, tau)])
    half = np.array([expm(-0.5j * dt * matrix) for matrix in h])[patterns]
    full = np.array([expm(-1j * dt * matrix) for matrix in h])[patterns]
    rng = np.random.default_rng(79)
    c = rng.normal(size=(n, 3)) + 1j * rng.normal(size=(n, 3))
    c /= np.linalg.norm(c, axis=1, keepdims=True)
    sizes = []
    diagonalize = np.linalg.eigh

    def count_matrices(matrices):
        sizes.append(len(matrices))
        return diagonalize(matrices)

    monkeypatch.setattr(np.linalg, "eigh", count_matrices)
    computed = _electronic_propagators(energy[patterns], tau[patterns], dt)
    np.testing.assert_allclose(computed[0], half, atol=3e-15)
    np.testing.assert_allclose(computed[1], full, atol=3e-15)
    mid, end, _ = _electronic_step(c, energy[patterns], tau[patterns], dt)
    np.testing.assert_allclose(mid, (half @ c[:, :, None])[:, :, 0], atol=3e-15)
    np.testing.assert_allclose(end, (full @ c[:, :, None])[:, :, 0], atol=3e-15)
    assert sizes == [4, 4]


@pytest.mark.parametrize(("dt", "expected_diagonalizations"), [(0.4, 1), (15., 2)])
def test_three_state_exponential_for_distinct_packets_and_large_step_fallback(
    dt, expected_diagonalizations, monkeypatch
):
    rng = np.random.default_rng(2303)
    n = 384
    energy = rng.uniform(-0.08, 0.08, (n, 3)) - 75.
    tau = rng.uniform(-0.1, 0.1, (n, 3, 3))
    tau = tau - tau.swapaxes(1, 2)
    # Triple and double degeneracies, including a split of one energy ULP.
    energy[0], energy[1], energy[2] = -75., [-75.08, -75., -75.], [-75.08, -75., np.nextafter(-75., 0.)]
    tau[:3] = 0.
    c = rng.normal(size=(n, 3)) + 1j*rng.normal(size=(n, 3))
    c /= np.linalg.norm(c, axis=1, keepdims=True)
    diagonalize = np.linalg.eigh
    calls = []

    def observed(h):
        calls.append(len(h))
        return diagonalize(h)

    monkeypatch.setattr(np.linalg, "eigh", observed)
    half, full, _ = _electronic_propagators(energy, tau, dt)
    mid, end, _ = _electronic_step(c, energy, tau, dt)
    assert len(calls) == expected_diagonalizations
    indices = [0, 1, 2, 13, 93, 191, 260, 383]
    for op, state, step in ((half, mid, dt / 2), (full, end, dt)):
        np.testing.assert_allclose(op @ op.conj().swapaxes(1, 2),
                                   np.broadcast_to(np.eye(3), op.shape), atol=4e-15)
        # Factor out the known energy zero before the independent exponential.
        for i in indices:
            h = np.diag(energy[i] + 75.) - 1j * tau[i]
            ref = np.exp(75j * step) * expm(-1j * step * h)
            # The A-FSSH eigensolver acts on the unshifted Hamiltonian. Its
            # absolute phase accuracy scales with the full electronic energy.
            spectral_tol = 5 * np.finfo(float).eps * (1 + step * (75 + np.linalg.norm(h, np.inf)))
            np.testing.assert_allclose(op[i], ref, rtol=0, atol=spectral_tol)
            amplitude_tol = spectral_tol if dt > 1 else 1e-14
            np.testing.assert_allclose(state[i], ref @ c[i], rtol=0, atol=amplitude_tol)


def test_nac_parallel_rescale_and_frustration_with_unequal_masses():
    mass = np.array([2.0, 5.0])
    p = np.array([[3.0, -1.0], [0.0, 9.0], [-3.0, 1.0]])
    d = np.array([[1.0, 2.0], [1.0, 0.0], [1.0, 2.0]])
    gap = np.array([0.2, 0.1, -0.2])
    ok, new = _rescale(p, mass, d, gap)
    np.testing.assert_array_equal(ok, [True, False, True])
    np.testing.assert_array_equal(new[1], p[1])
    np.testing.assert_allclose(np.sum((p[ok] ** 2 - new[ok] ** 2) / (2 * mass), axis=1), gap[ok])
    np.testing.assert_allclose((new[ok, 1] - p[ok, 1]), 2 * (new[ok, 0] - p[ok, 0]))
    np.testing.assert_allclose(_rescale(p, mass, -d, gap)[1], new)


def test_scanner_geometry_state_force_mass_and_independent_batch():
    class Driver:
        def __init__(self):
            self.visits = []

        def as_scanner(self):
            def scan(r):
                assert r.shape == (2, 3)
                self.visits.append(r.copy())
                return (
                    np.array([0.0, 2 * r.sum(), 5.0]),
                    np.broadcast_to(np.array([0.0, 2.0, 0.0])[:, None, None], (3, 2, 3)),
                    np.zeros((3, 3, 2, 3)),
                )

            return scan

    d0, d1 = Driver(), Driver()
    x = np.zeros((2, 2, 3))
    sim = FSSH([d0, d1], [2.0, 4.0]).run_batch(
        x,
        x,
        dt=0.1,
        nt=4,
        state=[0, 1],
        nout=3,
        stop=lambda x, p, a: (a == 0) | (x[:, 0, 0] < -0.07),
    )
    assert len(d0.visits) == 2 and len(d1.visits) == 5
    np.testing.assert_allclose(sim.time, [0.1, 0.4])
    np.testing.assert_allclose(sim.p[1], -0.8)
    np.testing.assert_allclose(sim.x[1], np.broadcast_to([[-0.08], [-0.04]], (2, 3)))
    np.testing.assert_allclose(sim.energy, 0, atol=1e-12)
    assert sim.finished.all() and len(sim.history) == 3 and not np.any(sim.accepted)


def test_no_coupling_and_decoherence_rate():
    def driver(r):
        return [0.0, 0.5], np.zeros((2, 1)), np.zeros((2, 2, 1))

    c0 = np.array([1.0, 1j]) / np.sqrt(2)

    def run(correction):
        return FSSH(driver, 2.0, decoherence=correction).run([0.0], [2.0], c0=c0, dt=0.05, nt=20)

    bare, edc = run(None), run("edc")
    np.testing.assert_allclose(abs(bare.c[0]), abs(c0))
    np.testing.assert_allclose(abs(edc.c[0, 1]), abs(c0[1]) * np.exp(-0.5 / (1 + 0.1)))
    np.testing.assert_allclose(np.vdot(edc.c[0], edc.c[0]), 1)
    assert bare.finished[0] and edc.finished[0] and not np.any(edc.active)


def test_single_and_vectorized_trajectory_use_same_hops():
    model = ScatteringModel("simple")
    opts = {"dt": 0.5, "nt": 900, "seed": 17, "c0": [0.8, 0.6], "nout": 200}
    single = FSSH(model, model.mass).run([-0.4], [20.0], **opts)
    batch = FSSH(model, model.mass).run_batch([[-0.4]], [[20.0]], **opts)
    for name in ("x", "p", "active", "c", "accepted", "frustrated", "max_energy_error"):
        np.testing.assert_allclose(getattr(single, name), getattr(batch, name))


def test_public_multistate_hop_and_frustration():
    # Two targets compete for probability from state zero. Mass is anisotropic.
    tau = np.array([[0.0, 0.8, 0.35], [-0.8, 0.0, 0.0], [-0.35, 0.0, 0.0]])
    nac = np.zeros((3, 3, 2))
    nac[:, :, 0] = tau
    energy = np.array([0.0, 0.1, 1.0])

    def driver(x):
        return energy, np.zeros((3, 2)), nac

    n, dt = 4000, 0.05
    x = np.zeros((n, 2))
    p = np.tile([1.0, 4.0], (n, 1))
    c0 = np.ones(3) / np.sqrt(3)
    sim = FSSH(driver, [1.0, 2.0]).run_batch(
        x, p, dt=dt, nt=1, c0=c0, seed=21
    )
    mid = expm((-1j * np.diag(energy) - tau) * dt / 2) @ c0
    targets = 2 * dt * np.real(mid[0].conj() * mid[1:]) * tau[0, 1:] / abs(c0[0]) ** 2
    prob = np.r_[targets, 1 - sum(targets)]
    stayed_without_attempt = np.count_nonzero((sim.accepted + sim.frustrated) == 0)
    counts = np.array([sim.accepted.sum(), sim.frustrated.sum(), stayed_without_attempt])
    assert np.all(abs(counts / n - prob) < 4 * np.sqrt(prob * (1 - prob) / n))
    assert not np.any(sim.active == 2)
    np.testing.assert_allclose(sim.p[:, 1], 4.0)
    np.testing.assert_allclose(sim.energy, sim.initial_energy)


def test_small_diagonal_nac_cannot_propose_a_self_hop(monkeypatch):
    class ZeroDraw:
        def random(self, n):
            return np.zeros(n)

    monkeypatch.setattr(np.random, "default_rng", lambda seed: ZeroDraw())
    sim = FSSH(lambda x: ([0.0], [[0.0]], [[[2e-9]]]), 1.0).run(
        [0.0], [1.0], dt=0.1, nt=1
    )
    assert sim.accepted[0] == sim.frustrated[0] == 0


def test_tully_model_i_upper_transmission_at_k32():
    from examples.namd.tully_fssh_scattering import scatter

    n = 512
    result = scatter(("simple", 32.0, "fixed", n, 93, 1.0))
    # Tully (1990), Fig. 4c, read to approximately 0.01 in probability.
    ref = 0.77
    assert abs(result["T1"] / n - ref) < 3 * np.sqrt(ref * (1 - ref) / n) + 0.01
    assert sum(result[k] for k in ("T0", "R0", "T1", "R1")) == n
