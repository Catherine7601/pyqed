"""Shenvi parallel-momentum phase, JCP 135, 024101 and JPCA 115, 12083."""

import numpy as np
import pytest
from scipy.linalg import expm

from pyqed.namd import FSSH
from pyqed.namd.fssh import _AugmentedMoments


def test_parallel_momenta_in_a_batch_with_open_closed_and_stationary_channels():
    mass = np.array([2.0, 8.0])
    p = np.array([[2, 0], [2, 4], [0, 0], [0, 4]], dtype=float)
    active = [0, 1, 2, 1]
    energies = np.array([0., 1., 4., 6.])
    c0 = np.array([1, 1j, -1, -1j]) / 2
    dt, steps = 0.23, 7
    expected = []
    for momentum, a in zip(p, active):
        kinetic = np.sum(momentum**2 / (2 * mass))
        phases = []
        for e in energies:
            available = kinetic + energies[a] - e
            pj = momentum * np.sqrt(available / kinetic) if min(kinetic, available) > 0 else 0 * momentum
            phases.append(np.sum(momentum * pj / mass))
        expected.append(c0 * np.exp(1j * np.array(phases) * dt * steps))

    for offset in (0., -75.):
        def flat(x, offset=offset):
            return energies + offset, np.zeros((4, 2)), np.zeros((4, 4, 2))

        sim = FSSH(flat, mass, electronic_phase="shenvi").run_batch(
            np.zeros_like(p), p, state=active, c0=c0, dt=dt, nt=steps, seed=37
        )
        np.testing.assert_allclose(sim.c, expected, atol=2e-14)
        np.testing.assert_array_equal(sim.active, active)
        np.testing.assert_array_equal(sim.accepted, 0)
        np.testing.assert_allclose(sim.x, dt * steps * p / mass)


@pytest.mark.parametrize(("gap", "allowed_hop"), [(0.6, True), (1.4, False), (2., False)])
def test_corrected_pair_current_and_physical_hop_energy(gap, allowed_hop):
    mass, p0, d = np.array([2., 4.]), np.array([2., 2.]), np.array([0.9, 0.3])
    velocity = p0 / mass
    kinetic = p0 @ velocity / 2
    dt, count, seed = 0.8, 256, 824
    nac = np.zeros((2, 2, 2))
    nac[0, 1], nac[1, 0] = d, -d

    def model(x):
        return [0., gap], np.zeros((2, 2)), nac

    # From a pure active state the integrated outward pair current equals the
    # population gained by state 1 over this step. The third case is closed;
    # the middle case is open for the phase but lacks NAC-parallel hop energy.
    pj = p0 * np.sqrt(max(kinetic - gap, 0) / kinetic)
    h = np.diag([-velocity @ p0, -velocity @ pj]) - 1j * (nac @ velocity)
    exact_c = expm(-1j * dt * h)[:, 0]
    proposed = np.random.default_rng(seed).random(count) < abs(exact_c[1])**2
    assert 30 < proposed.sum() < count - 30
    sim = FSSH(model, mass, electronic_phase="shenvi").run_batch(
        np.zeros((count, 2)), np.tile(p0, (count, 1)), state=0, dt=dt, nt=1, seed=seed
    )
    np.testing.assert_allclose(sim.c, np.broadcast_to(exact_c, sim.c.shape), atol=2e-14)
    np.testing.assert_array_equal(sim.accepted, proposed & allowed_hop)
    np.testing.assert_array_equal(sim.frustrated, proposed & (not allowed_hop))
    np.testing.assert_array_equal(sim.active, sim.accepted)
    np.testing.assert_allclose((sim.p - p0) @ [-d[1], d[0]], 0, atol=1e-15)
    np.testing.assert_allclose((sim.p**2 / (2 * mass)).sum(axis=1) + gap * sim.active, kinetic)
    np.testing.assert_allclose(sim.p[sim.accepted == 0], np.tile(p0, (sum(sim.accepted == 0), 1)))


@pytest.mark.parametrize("states", [2, 3])
def test_augmented_source_uses_corrected_amplitudes_and_physical_moment_generator(monkeypatch, states):
    mass, p0 = np.array([1.5, 3.]), np.array([1.2, -0.75])
    e0 = np.array([0.1, 0.85, 1.75])[:states]
    g = np.array([[-0.4, 0.1], [0.2, -0.6], [0.35, 0.45]])[:states]
    coupling = np.zeros((3, 3, 2))
    coupling[0, 1], coupling[0, 2], coupling[1, 2] = [0.42, -0.16], [0.19, 0.21], [-0.32, 0.3]
    d = (coupling - coupling.swapaxes(0, 1))[:states, :states]
    a, dt = 1, 0.22
    c0 = np.array([0.49, 0.8j, -0.3j])[:states]
    c0 /= np.linalg.norm(c0)

    def linear(x):
        return e0 + g @ x, g, d

    recorded = {}
    advance = _AugmentedMoments.advance

    def record_advance(self, *args):
        advance(self, *args)
        recorded["p"] = self.momentum[0].copy()
        recorded["r"] = self.position[0].copy()

    monkeypatch.setattr(_AugmentedMoments, "advance", record_advance)
    sim = FSSH(linear, mass, decoherence="afssh", electronic_phase="shenvi").run(
        [0, 0], p0, c0=c0, state=a, dt=dt, nt=1, seed=0
    )
    p = p0 - dt / 2 * g[a]
    v = p / mass
    e = e0 + g @ (dt / 2 * v)
    kinetic = v @ p / 2
    pj = np.sqrt(np.maximum(kinetic + e[a] - e, 0) / kinetic)[:, None] * p
    h_phase = np.diag(-(pj @ v)) - 1j * (d @ v)
    mid = expm(-0.5j * dt * h_phase) @ c0
    rho = np.outer(mid, mid.conj())
    physical_u = expm(-0.5j * dt * (np.diag(e) - 1j * (d @ v)))
    for axis in range(2):
        force = (e[:, None] - e) * d[:, :, axis] - np.diag(g[:, axis])
        df = force - force[a, a] * np.eye(states)
        dp = dt * physical_u @ ((df @ rho + rho @ df) / 2) @ physical_u.conj().T
        np.testing.assert_allclose(recorded["p"][axis], dp, atol=1e-14)
        np.testing.assert_allclose(recorded["r"][axis], dt / (2 * mass[axis]) * dp, atol=1e-14)
    np.testing.assert_allclose(sim.c[0], expm(-1j * dt * h_phase) @ c0, atol=2e-14)
    assert sim.accepted[0] == sim.collapsed[0] == 0


def test_energy_decoherence_with_shenvi_uses_physical_gap():
    def flat(x):
        return [0., 0.75], np.zeros((2, 1)), np.zeros((2, 2, 1))

    c0 = np.array([0.6j, 0.8])
    dt, kinetic, parameter = 0.4, 1., 0.1
    sim = FSSH(flat, 2, decoherence="edc", electronic_phase="shenvi", edc_parameter=parameter).run(
        [0], [2], c0=c0, state=0, dt=dt, nt=1, seed=15
    )
    inactive = c0[1] * np.exp(1j * dt) * np.exp(-dt * 0.75 * kinetic / (kinetic + parameter))
    active = 1j * np.exp(2j * dt) * np.sqrt(1 - abs(inactive)**2)
    np.testing.assert_allclose(sim.c[0], [active, inactive], atol=1e-14)


@pytest.mark.parametrize("decoherence", [None, "edc", "afssh"])
def test_standard_phase_remains_the_default(decoherence):
    energies = np.array([-0.2, 0.1, 0.6])
    c0 = np.array([0.5j, np.sqrt(0.5), -0.5])
    state, dt, steps = 1, 0.4, 4

    def flat(x):
        return energies, np.zeros((3, 1)), np.zeros((3, 3, 1))

    expected = np.exp(-1j * (energies - energies[state]) * dt * steps)
    for options in ({}, {"electronic_phase": "standard"}):
        sim = FSSH(flat, 2.0, decoherence=decoherence, **options).run(
            [0.0], [2.0], state=state, c0=c0, dt=dt, nt=steps, seed=2011,
        )
        # Reference to the active state removes global phase. EDC can change magnitudes.
        c = sim.c[0]
        relative = (c / c[state]) / (c0 / c0[state])
        np.testing.assert_allclose(relative / np.abs(relative), expected, atol=2e-14, rtol=0)


def test_unknown_electronic_phase_is_rejected():
    with pytest.raises(ValueError, match="electronic_phase"):
        FSSH(None, 1., electronic_phase="unknown")
