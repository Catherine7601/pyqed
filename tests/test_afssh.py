"""Two- and three-state augmented FSSH, Subotnik, doi:10.1021/jp206557h."""

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.linalg import expm

from pyqed.models.tully import ScatteringModel
from pyqed.namd import FSSH
from pyqed.namd.fssh import _AugmentedMoments, _electronic_propagators, _force_matrix


def test_native_model_x_reuses_only_identical_coordinates_and_retains_the_nac_gauge(monkeypatch):
    model = ScatteringModel("subotnikx")
    points = np.array([-7., np.nextafter(-7., 0.), -0., 0., 1.2, 7., 11.])
    expected = model.evaluate_batch(points[:, None])
    order = np.random.default_rng(413).permutation(np.tile(np.arange(len(points)), 64))
    diagonalize = np.linalg.eigh
    sizes = []

    def observed(matrices):
        sizes.append(len(matrices))
        return diagonalize(matrices)

    monkeypatch.setattr(np.linalg, "eigh", observed)
    result = model.evaluate_batch(points[order, None])
    for current, reference in zip(result, expected):
        np.testing.assert_array_equal(current, reference[order])
    spread = np.linspace(-8., 8., 256)
    model.evaluate_batch(spread[:, None])
    assert sizes == [len(points), len(spread)]


def test_augmented_three_state_packet_decisions_use_spectral_propagation(monkeypatch):
    model = ScatteringModel("subotnikx")
    x = np.linspace(-7.3, -7.1, 300)[:, None]
    p = np.full_like(x, 18.)

    def unexpected_polynomial(*args):
        pytest.fail("A-FSSH packet occupancy must use the spectral convention.")

    monkeypatch.setattr("pyqed.namd.fssh._short_three_state_half_step", unexpected_polynomial)
    for phase in ("standard", "shenvi"):
        sim = FSSH(model, model.mass, decoherence="afssh", electronic_phase=phase).run_batch(
            x, p, state=1, dt=0.3, nt=3, seed=127
        )
        np.testing.assert_allclose(np.sum(abs(sim.c)**2, axis=1), 1, rtol=0, atol=1e-14)


@pytest.mark.parametrize(("nstates", "ndim"), [(2, 9), (3, 30)])
def test_many_cartesian_moments_match_dense_rotation_for_reordered_live_packets(nstates, ndim):
    rng = np.random.default_rng(701)
    mass = np.linspace(1.2, 3.0, ndim)
    moments = _AugmentedMoments(8, mass, nstates)
    for arr in (moments.position, moments.momentum):
        matrix = rng.normal(size=arr.shape) + 1j * rng.normal(size=arr.shape)
        arr[:] = (matrix + matrix.conj().swapaxes(-2, -1)) / 2
    initial_x, initial_p = moments.position.copy(), moments.momentum.copy()
    ids = np.array([5, 1, 7])
    active = np.arange(len(ids)) % nstates
    dt = 0.4
    c = rng.normal(size=(len(ids), nstates)) + 1j * rng.normal(size=(len(ids), nstates))
    c /= np.linalg.norm(c, axis=1, keepdims=True)
    h = rng.normal(size=(len(ids), nstates, nstates)) + 1j * rng.normal(size=(len(ids), nstates, nstates))
    h = (h + h.conj().swapaxes(-2, -1)) / 2
    half = np.array([expm(-0.5j * dt * hh) for hh in h])
    full = np.array([expm(-1j * dt * hh) for hh in h])
    force = rng.normal(size=(len(ids), ndim, nstates, nstates))
    force = (force + force.swapaxes(-2, -1)) / 2
    moments.advance(ids, active, c, force, half, full, dt)
    # The full-cohort update writes the momentum sum into its existing buffer.
    # The same packets scattered into a larger ensemble must give identical bits.
    cohort = _AugmentedMoments(len(ids), mass, nstates)
    cohort.position[:], cohort.momentum[:] = initial_x[ids], initial_p[ids]
    cohort.advance(slice(None), active, c, force, half, full, dt)
    np.testing.assert_array_equal(cohort.position, moments.position[ids])
    np.testing.assert_array_equal(cohort.momentum, moments.momentum[ids])
    for n, global_id in enumerate(ids):
        rho = np.outer(c[n], c[n].conj())
        for k in range(ndim):
            df = force[n, k] - force[n, k, active[n], active[n]] * np.eye(nstates)
            kick = dt * half[n] @ ((df @ rho + rho @ df) / 2) @ half[n].conj().T
            p = full[n] @ initial_p[global_id, k] @ full[n].conj().T
            x = full[n] @ initial_x[global_id, k] @ full[n].conj().T
            np.testing.assert_allclose(moments.momentum[global_id, k], p + kick, atol=4e-15)
            np.testing.assert_allclose(moments.position[global_id, k], x + dt/mass[k] * (p + kick/2), atol=4e-15)
    untouched = np.setdiff1d(np.arange(8), ids)
    np.testing.assert_array_equal(moments.position[untouched], initial_x[untouched])
    np.testing.assert_array_equal(moments.momentum[untouched], initial_p[untouched])


def test_parallel_surfaces_preserve_coherence_while_edc_damps():
    def parallel(x):
        return [0.0, 0.5], np.zeros((2, 2)), np.zeros((2, 2, 2))

    c0 = np.array([1.0, 1j]) / np.sqrt(2)
    opts = {"dt": 0.1, "nt": 25, "state": 0, "c0": c0, "seed": 5}
    sim = FSSH(parallel, [2, 3], decoherence="afssh").run([0, 0], [2, 1], **opts)
    np.testing.assert_allclose(sim.c[0], c0 * np.exp(-1j * np.array([0, 0.5]) * 2.5))
    assert sim.collapsed[0] == sim.accepted[0] == 0
    edc = FSSH(parallel, [2, 3], decoherence="edc").run([0, 0], [2, 1], **opts)
    assert abs(edc.c[0, 1]) < abs(sim.c[0, 1])


def test_collapse_probability_for_separating_linear_surfaces():
    mass = np.array([1.0, 3.0])
    slope = np.array([1.0, -0.6])

    class Linear:
        def evaluate_batch(self, x):
            e = np.column_stack((np.zeros(len(x)), 1 - x @ slope))
            g = np.broadcast_to([np.zeros(2), -slope], (len(x), 2, 2))
            return e, g, np.zeros((len(x), 2, 2, 2))

    n, dt, nt = 1200, 0.05, 45
    zero = np.zeros((n, 2))
    sim = FSSH(Linear(), mass, decoherence="afssh").run_batch(
        zero, zero, c0=[1 / np.sqrt(2), 1j / np.sqrt(2)], dt=dt, nt=nt, seed=11
    )
    # Prior to the first collapse, delta R_11 = rho_11 * slope * t**2 / (2M).
    time = dt * np.arange(1, nt + 1)
    rate = 0.5 * np.sum(slope**2 / mass) * time**2 / 4
    expected = 1 - np.prod(1 - dt * rate)
    event = sim.collapsed == 1
    assert abs(event.mean() - expected) < 4 * np.sqrt(expected * (1 - expected) / n)
    assert np.all(sim.collapsed <= 1) and not sim.accepted.any()
    np.testing.assert_array_equal(sim.c[event, 1], 0)
    np.testing.assert_allclose(abs(sim.c[~event, 1])**2, 0.5)
    np.testing.assert_allclose(np.sum(abs(sim.c)**2, axis=1), 1, atol=1e-13)


@pytest.mark.parametrize("states", [2, 3])
def test_first_moments_converge_to_independent_coupled_ode(states):
    energy = np.array([[0.15, 0.8, 1.2]])[:, :states]
    g = np.array([[[-0.5, 0.2], [0.2, -0.8], [-0.4, 0.55]]])[:, :states]
    d = np.zeros((1, states, states, 2))
    d[0, 0, 1], d[0, 1, 0] = [0.4, -0.1], [-0.4, 0.1]
    if states == 3:
        d[0, 0, 2], d[0, 2, 0] = [-0.3, 0.4], [0.3, -0.4]
        d[0, 1, 2], d[0, 2, 1] = [0.25, 0.4], [-0.25, -0.4]
    tau = d @ np.array([0.7, 1.0])
    h = np.diag(energy[0]) - 1j * tau[0]
    force = _force_matrix(energy, g, d)
    np.testing.assert_allclose(force[0, :, 0, 1], [-0.26, 0.065])
    df = force[0] + g[0, 0, :, None, None] * np.eye(states)
    mass = np.array([1.5, 2.5])
    c0 = np.array([0.6, 0.8j, -0.3j])[:states]
    c0 /= np.linalg.norm(c0)

    def rhs(t, flat):
        x, p = flat.reshape(2, 2, states, states)
        c = expm(-1j * h * t) @ c0
        rho = np.outer(c, c.conj())
        return np.stack((
            -1j * (h @ x - x @ h) + p / mass[:, None, None],
            -1j * (h @ p - p @ h) + (df @ rho + rho @ df) / 2,
        )).ravel()

    ref = solve_ivp(rhs, (0, 1), np.zeros(4 * states**2, complex), rtol=1e-11, atol=1e-13).y[:, -1]
    errors = []
    for steps in (8, 16):
        mom = _AugmentedMoments(1, mass, states)
        u, v, _ = _electronic_propagators(energy, tau, 1 / steps)
        c = c0.copy()
        for _ in range(steps):
            mom.advance([0], [0], (u[0] @ c)[None], force, u, v, 1 / steps)
            c = v[0] @ c
        result = np.stack((mom.position[0], mom.momentum[0]))
        np.testing.assert_allclose(result, result.conj().swapaxes(-1, -2), atol=1e-14)
        errors.append(np.linalg.norm(result.ravel() - ref))
    assert errors[1] < 3e-4 and errors[1] < 0.26 * errors[0]


def test_three_state_partial_and_simultaneous_projection():
    mom = _AugmentedMoments(2, np.ones(2), 3)
    c = np.array([[0.5j, 1 / np.sqrt(2), -0.5], [0.5j, 1 / np.sqrt(2), -0.5]])
    original = np.array([[2, 0.2j, 0.5], [-0.2j, 3, 0.4j], [0.5, -0.4j, 7]])
    mom.position[:] = original
    mom.momentum[:] = -2 * original
    removed = np.array([[False, False, True], [True, False, True]])
    out = mom.collapse([0, 1], [1, 1], c.copy(), removed)
    np.testing.assert_allclose(out[0], [1j / np.sqrt(3), np.sqrt(2 / 3), 0])
    np.testing.assert_allclose(out[1], [0, 1, 0])
    # Eq. 43 scale for surviving state 0 is 1/2. Its coherence with state 1 survives.
    expect = np.array([[0.5, 0.2j, 0], [-0.2j, 0, 0], [0, 0, 0]])
    for block, factor in ((mom.position, 1), (mom.momentum, -2)):
        np.testing.assert_allclose(block[0, 0], factor * expect)
        np.testing.assert_allclose(block[0, 1], factor * expect)
        np.testing.assert_array_equal(block[1], 0)
    # Eq. 43 caps the shift at one on a more populated spectator.
    mom.position[0, 0] = original
    mom.collapse([0], [0], c[:1].copy(), removed[:1])
    np.testing.assert_allclose(mom.position[0, 0, 1, 1], 1)


def test_three_state_independent_collapse_probabilities():
    expected = np.array([0.3, 0.6])
    forces = np.r_[0, np.sqrt(16 * expected)]

    class Linear:
        def evaluate_batch(self, x):
            e = [0, 2, 4] - x * forces
            gradients = np.broadcast_to(-forces[None, :, None], (len(x), 3, 1))
            return e, gradients, np.zeros((len(x), 3, 3, 1))

    # For one step with dt=M=1, Gamma_n = rho_nn * F_n**2 / 4. Sampling
    # the two inactive states independently permits either, both, or neither.
    n = 8192
    x = np.zeros((n, 1))
    sim = FSSH(Linear(), 1, decoherence="afssh").run_batch(
        x, x, c0=[1 / np.sqrt(2), 0.5, 0.5j], state=0, dt=1, nt=1, seed=45
    )
    removed = sim.c[:, 1:] == 0
    labels = removed[:, 0].astype(int) + 2 * removed[:, 1]
    p, q = expected
    joint = np.array([(1 - p) * (1 - q), p * (1 - q), (1 - p) * q, p * q])
    fractions = np.bincount(labels, minlength=4) / n
    assert np.all(abs(fractions - joint) < 4 * np.sqrt(joint * (1 - joint) / n))
    np.testing.assert_array_equal(removed.sum(axis=1), sim.collapsed)
    np.testing.assert_allclose(np.sum(abs(sim.c)**2, axis=1), 1)
    assert not sim.accepted.any()


def test_unoccupied_third_state_stays_empty_during_partial_collapse():
    mom = _AugmentedMoments(1, np.ones(2), 3)
    mom.position[0, :, 0, 0] = [2.0, -1.0]
    mom.momentum[0, :, 0, 0] = [-0.4, 0.8]
    c = np.array([[0.6j, 0.8, 0]])
    projected = mom.collapse([0], [0], c, np.array([[False, True, False]]))
    np.testing.assert_array_equal(projected, [[1j, 0, 0]])
    np.testing.assert_array_equal(mom.position, 0)
    np.testing.assert_array_equal(mom.momentum, 0)


@pytest.mark.parametrize("energies", [[0.1, 0.2], [0.1, 0.2, 1.0]])
def test_quantum_reference_middle_incidence_in_uncoupled_constant_leads(energies):
    from examples.namd.tully_scattering_reference import quantum_channels

    class Leads:
        mass = (2000.0,)

        def diabatic(self, x):
            return np.broadcast_to(np.diag(energies), (len(x), len(energies), len(energies)))

    flux = quantum_channels(Leads(), 8, incoming=1)
    expected = np.zeros_like(flux)
    expected[2] = 1
    np.testing.assert_allclose(flux, expected, atol=5e-12)


def test_three_state_virtual_energy_and_forbidden_spectator():
    mass = np.array([2.0, 4.0])
    mom = _AugmentedMoments(1, mass, 3)
    mom.position[0, :, 0, 0] = [0.3, -0.1]
    mom.position[0, :, 1, 1] = [0.1, 0.1]
    mom.momentum[0, :, 0, 0] = [0.05, 0.04]
    p = np.array([[2.4, 0.3]])
    c = np.array([[0.6, 0.6j, np.sqrt(0.28)]])
    e = np.array([[0.8, 0.1, 5]])
    g = np.array([[[-0.15, 0.05], [0.1, 0.2], [0, 0]]])
    remove = mom.recenter([0], [1], c, e, g, p, np.array([[1, 0]]))
    np.testing.assert_array_equal(remove, [[False, False, True]])
    pop = abs(c[0, 0])**2
    dp = mom.momentum[0, :, 0, 0].real
    virtual = np.sum((p[0] + dp / pop)**2 / (2 * mass))
    virtual += e[0, 0] + g[0, 0] @ mom.position[0, :, 0, 0].real / pop
    np.testing.assert_allclose(virtual, e[0, 1] + np.sum(p**2 / (2 * mass)))
    out = mom.collapse([0], [1], c, remove)
    np.testing.assert_allclose(out, [[1 / np.sqrt(2), 1j / np.sqrt(2), 0]])


def test_model_x_surfaces_and_signed_derivative_couplings():
    model = ScatteringModel("subotnikx")
    x = np.array([-7.05, -7, -6.95, -0.1, 0, 0.1, 6.95, 7, 7.05])[:, None]
    h = 1e-5
    matrix = model.diabatic(x)
    np.testing.assert_allclose(matrix[[1, 4, 7], [0, 0, 1], [2, 1, 2]], 0.005)
    e, g, d = model.evaluate_batch(x)
    np.testing.assert_allclose(e, np.linalg.eigvalsh(matrix), atol=1e-14)
    u = np.linalg.eigh(matrix)[1]
    em, um = np.linalg.eigh(model.diabatic(x - h))
    ep, up = np.linalg.eigh(model.diabatic(x + h))
    um *= np.sign(np.sum(u * um, axis=1))[:, None]
    up *= np.sign(np.sum(u * up, axis=1))[:, None]
    numeric = u.swapaxes(1, 2) @ ((up - um) / (2 * h))
    np.testing.assert_allclose(g[:, :, 0], (ep - em) / (2 * h), atol=1e-9)
    np.testing.assert_allclose(abs(d[..., 0]), abs(numeric), atol=1e-7)
    np.testing.assert_allclose(d + d.swapaxes(1, 2), 0, atol=1e-13)
    # Verify a smooth signed NAC across each crossing and across grid anchors.
    for crossing in (-7, 0, 7):
        points = (crossing + np.linspace(-0.15, 0.15, 151))[:, None]
        links = model.evaluate_batch(points)[2]
        assert abs(np.diff(links, axis=0)).max() < 0.08
    signs = np.array([-1, 1, -1])

    def rephased(point):
        energy, gradient, nac = model(point)
        return energy, gradient, nac * (signs[:, None] * signs)[..., None]

    opts = {"dt": 0.5, "nt": 180, "state": 1, "seed": 2, "c0": np.array([0.4, 0.8, np.sqrt(0.2)])}
    a = FSSH(model, model.mass, decoherence="afssh").run([-7.3], [15], **opts)
    opts["c0"] *= signs
    b = FSSH(rephased, model.mass, decoherence="afssh").run([-7.3], [15], **opts)
    np.testing.assert_allclose(a.c, b.c * signs, atol=2e-13)
    np.testing.assert_allclose(a.p, b.p, atol=1e-13)
    np.testing.assert_array_equal(a.collapsed, b.collapsed)


def test_model_x_lower_reflection_at_k7(record_testsuite_property):
    model = ScatteringModel("subotnikx")
    n = 512
    x0 = np.full((n, 1), -12.0)
    p0 = np.full_like(x0, 7.0)
    sim = FSSH(model, model.mass, decoherence="afssh").run_batch(
        x0, p0, state=1, seed=9011, dt=0.3, nt=100_000,
        stop=lambda x, p, state: (abs(x[:, 0]) >= 12) & (x[:, 0] * p[:, 0] > 0),
    )
    assert sim.finished.all()
    reflected = np.count_nonzero((sim.active == 0) & (sim.x[:, 0] <= -12))
    record_testsuite_property("model_x_k7_lower_reflection", f"{reflected}/{n}")
    # Subotnik (2011), Fig. 2, red curve: 2000 trajectories and ~0.01 reading uncertainty.
    reference = 0.1824
    sampling_error = np.sqrt(reference * (1 - reference) * (1 / n + 1 / 2000))
    assert reflected / n == pytest.approx(reference, abs=3 * sampling_error + 0.01)


def test_hop_recenters_spectators_on_both_branches_of_eq45():
    moments = _AugmentedMoments(1, np.ones(2), 3)
    moments.position[0, :, 0, 0] = [1.0, 0.0]
    moments.position[0, :, 1, 1] = [0.1, 0.4]
    moments.position[0, :, 2, 2] = [0.75, -0.2]
    amplitudes = np.array([[np.sqrt(0.5), 0.5j, 0.5]])
    forbidden = moments.recenter(
        [0], [0], amplitudes, np.array([[0.3, 0.2, 0.1]]),
        np.zeros((1, 3, 2)), np.array([[2.0, 0.0]]), np.array([[1.0, 0.0]]),
    )
    assert not forbidden.any()
    # Both spectators have population 0.25. Their projections are 0.10 and 0.75.
    diagonal = moments.position[0].diagonal(axis1=1, axis2=2).T
    np.testing.assert_allclose(diagonal, [[0, 0], [-0.15, 0.4], [0, -0.2]], atol=1e-15)


def test_coordinatewise_collapse_gates_and_state_phase():
    moments = _AugmentedMoments(1, np.ones(3))
    moments.position[0, :, 1, 1] = [2, 1, 3]
    moments.momentum[0, :, 1, 1] = [1, -1, 1]
    force = np.zeros((1, 3, 2, 2))
    force[0, :, 1, 1] = [3, 8, 1]
    force[0, :, 1, 0] = force[0, :, 0, 1] = [-1, 0, 2]
    np.testing.assert_allclose(moments.collapse_rate([0], [0], force), [[0, 2]])
    force[:, :, 0, 1] *= -1
    force[:, :, 1, 0] *= -1
    np.testing.assert_allclose(moments.collapse_rate([0], [1], force), [[2, 0]])
    after = moments.collapse([0], [1], np.array([[0.6, 0.8j]]), np.array([[True, False]]))
    np.testing.assert_allclose(after, [[0, 1j]])
    assert not moments.position.any() and not moments.momentum.any()


def test_accepted_hop_recenters_and_conserves_virtual_packet_energy():
    mass = np.array([2.0, 4.0])
    m = _AugmentedMoments(2, mass)
    m.position[:, :, 0, 0] = [0.3, -0.1]
    m.position[:, :, 1, 1] = [0.1, 0.1]
    m.momentum[:, :, 0, 0] = [0.05, 0.04]
    m.position[:, :, 0, 1] = 0.04j
    energy = np.array([[0.8, 0.1], [6.0, 0.1]])
    grad = np.tile([[[-0.15, 0.05], [0.1, 0.2]]], (2, 1, 1))
    c = np.tile([0.6, 0.8j], (2, 1))
    p = np.tile([2.4, 0.3], (2, 1))
    forbidden = m.recenter([0, 1], np.ones(2, int), c, energy, grad, p, np.tile([1, 0], (2, 1)))
    np.testing.assert_array_equal(forbidden, [[False, False], [True, False]])
    np.testing.assert_allclose(m.position[:, :, 1, 1], 0)
    np.testing.assert_allclose(m.momentum[:, :, 1, 1], 0)
    np.testing.assert_allclose(m.position[0, :, 0, 0], [0.2, -0.2])
    np.testing.assert_allclose(m.position[:, :, 0, 1], 0.04j)
    dp = m.momentum[0, :, 0, 0].real
    pop = 0.36
    virtual = np.sum((p[0] + dp / pop)**2 / (2 * mass))
    virtual += energy[0, 0] + grad[0, 0] @ m.position[0, :, 0, 0].real / pop
    np.testing.assert_allclose(virtual, energy[0, 1] + np.sum(p[0]**2 / (2 * mass)))
    np.testing.assert_allclose(dp[1], 0.04)


def test_supported_state_count_and_stopped_batch_histories():
    for nstates in (1, 4):
        def uncoupled(x, n=nstates):
            return np.arange(n), np.zeros((n, 1)), np.zeros((n, n, 1))

        with pytest.raises(ValueError, match="two or three"):
            FSSH(uncoupled, 1.0, decoherence="afssh").run([0], [1], dt=1, nt=0)
    model = ScatteringModel("simple")
    x = [[-0.4], [-0.3]]
    sim = FSSH(model, model.mass, decoherence="afssh").run_batch(
        x, [[20], [20]], c0=[0.8, 0.6], dt=0.5, nt=40, seed=9, nout=1,
        stop=lambda x, p, a: x[:, 0] > -0.23,
    )
    assert sim.finished.all() and sim.time[0] > sim.time[1]
    np.testing.assert_allclose(sim.history[-1]["collapsed"], sim.collapsed)
    np.testing.assert_allclose(np.sum(abs(sim.c)**2, axis=1), 1)


def test_phase_covariance_with_hopping_and_collapse():
    model = ScatteringModel("subotnik2d")

    class Rephased:
        def evaluate_batch(self, positions):
            energy, gradient, nac = model.evaluate_batch(positions)
            return energy, gradient, -nac

    # Subotnik's two-dimensional scattering surface separates the packets
    # after the crossing, so both the hop and collapse maps are exercised.
    x = np.tile([-1.0, 0.0], (32, 1))
    p = np.tile([10.0, 0.0], (32, 1))
    opts = {"dt": 0.7, "nt": 1000, "state": 1, "seed": 21}
    a = FSSH(model, model.mass, decoherence="afssh").run_batch(x, p, c0=[0.8, 0.6], **opts)
    b = FSSH(Rephased(), model.mass, decoherence="afssh").run_batch(x, p, c0=[0.8, -0.6], **opts)
    assert a.accepted.sum() > 0 and a.collapsed.sum() > 0
    for key in ("active", "accepted", "frustrated", "collapsed"):
        np.testing.assert_array_equal(getattr(a, key), getattr(b, key))
    np.testing.assert_allclose(a.x, b.x)
    np.testing.assert_allclose(a.p, b.p)
    np.testing.assert_allclose(a.c, b.c * [1, -1], atol=1e-13)
