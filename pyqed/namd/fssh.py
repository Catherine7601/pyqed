"""Adiabatic fewest-switches surface hopping in atomic units."""

from math import factorial

import numpy as np

_EXP_COEFFICIENTS = tuple((-1j)**j / factorial(j) for j in range(13))


def _shenvi_phase_energies(energy, active, kinetic):
    """Diagonal -v_active.P_j for parallel, energy-matched state momenta (a.u.)."""
    rows = np.arange(len(active))
    state_kinetic = kinetic[:, None] + (energy[rows, active, None] - energy)
    # Shenvi et al. set the momentum on a classically inaccessible surface to zero.
    return -2 * np.sqrt(kinetic)[:, None] * np.sqrt(np.maximum(state_kinetic, 0))


def _two_state_half_step(energy, tau, dt):
    """U(dt/2) = phase * [[a,-b],[b,a*]], and the integrated current factor."""
    trace = (energy[:, 0] + energy[:, 1]) / 2
    z = (energy[:, 0] - energy[:, 1]) / 2
    t = tau[:, 0, 1]
    angle = (dt / 2) * np.hypot(z, t)
    cosine = np.cos(angle)
    sinc = np.sinc(angle / np.pi)
    scale = (dt / 2) * sinc
    return cosine - 1j * z * scale, t * scale, np.exp(-0.5j * dt * trace), sinc * cosine


def _two_state_propagators(energy, tau, dt):
    """Half- and full-step unitaries for the real adiabatic two-state problem."""
    a, b, phase, factor = _two_state_half_step(energy, tau, dt)

    def unitary(a, b, phase):
        u = np.empty((len(a), 2, 2), dtype=complex)
        u[:, 0, 0], u[:, 1, 1] = phase * a, phase * a.conj()
        u[:, 1, 0] = phase * b
        u[:, 0, 1] = -u[:, 1, 0]
        return u

    # For the determinant-one part S, Cayley-Hamilton gives S² = 2 Re(a) S - I.
    double = 2 * a.real
    return unitary(a, b, phase), unitary(double * a - 1, double * b, phase**2), factor


def _midpoint_hamiltonians(energy, tau):
    h = -1j * tau
    diag = np.arange(energy.shape[1])
    h[:, diag, diag] = energy
    inverse = None
    if len(h) >= 128:
        # Fixed-incident ensembles can share a Hamiltonian even after their
        # amplitudes have diverged. Compare all matrix bytes (including NACs).
        # Probe up to 32 members before sorting a potentially diverse batch.
        stride = (len(h) + 31) // 32
        sample = energy[::stride, 0]
        if np.unique(sample).size < sample.size:
            h = np.ascontiguousarray(h)
            keys = h.reshape(len(h), -1).view(np.dtype((np.void, h[0].nbytes))).reshape(-1)
            if np.unique(keys[::stride]).size < sample.size:
                _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
                h = h[first]
    return h, inverse


def _short_three_state_half_step(h, dt):
    """A roundoff-accurate midpoint half exponential for small three-state generators."""
    if h.shape[1] != 3 or len(h) < 256:
        return None
    step = dt / 2
    energy = h.diagonal(axis1=1, axis2=2).real
    shifts = (energy - energy[:, :1]) * step
    common = shifts.mean(axis=1)
    diag = shifts - common[:, None]
    x = h * step
    states = np.arange(3)
    x[:, states, states] = diag
    # This bound on ||X||_inf bounds the Taylor remainder by
    # exp(0.2) * 0.2**13 / 13! < 1.7e-19, including at repeated eigenvalues.
    if not np.all(np.abs(x).sum(axis=2) <= 0.2):
        return None

    # Cayley-Hamilton for the traceless Hermitian X gives X³ = p X + q I.
    # With purely imaginary off-diagonals the triple off-diagonal product
    # has zero real part in the determinant q.
    t01, t02, t12 = x[:, 0, 1].imag**2, x[:, 0, 2].imag**2, x[:, 1, 2].imag**2
    d0, d1, d2 = diag.T
    p = 0.5 * (diag**2).sum(axis=1) + t01 + t02 + t12
    q = d0*d1*d2 - d0*t12 - d1*t02 - d2*t01
    c0, c1, c2 = _EXP_COEFFICIENTS[-1], 0., 0.
    for coefficient in reversed(_EXP_COEFFICIENTS[:-1]):
        c0, c1, c2 = coefficient + q*c2, c0 + p*c2, c1
    half = c1[:, None, None] * x + c2[:, None, None] * (x @ x)
    half[:, states, states] += c0[:, None]
    phase = np.exp(-1j * step * energy[:, 0]) * np.exp(-1j * common)
    return phase[:, None, None] * half


def _midpoint_spectrum(h, dt):
    values, vectors = np.linalg.eigh(h)
    return vectors, np.exp(-0.5j * dt * values)


def _electronic_propagators(energy, tau, dt):
    if energy.shape[1] == 2:
        return _two_state_propagators(energy, tau, dt)
    h, inverse = _midpoint_hamiltonians(energy, tau)
    # A-FSSH tests the occupancy of each packet during removal. Use the same
    # spectral convention for its moment and amplitude propagation, including
    # roundoff-scale populations after a packet has previously been projected.
    vectors, phase = _midpoint_spectrum(h, dt)
    adjoint = vectors.conj().swapaxes(1, 2)
    half = (vectors * phase[:, None]) @ adjoint
    full = (vectors * phase[:, None]**2) @ adjoint
    if inverse is not None:
        half, full = half[inverse], full[inverse]
    return half, full, np.ones(len(energy))


def _electronic_step(c, energy, tau, dt, propagators=None, *, augmented=False):
    """Midpoint and final amplitudes for a frozen midpoint Hamiltonian."""
    if propagators is not None:
        half, full, factor = propagators
        return np.einsum("bij,bj->bi", half, c), np.einsum("bij,bj->bi", full, c), factor

    if c.shape[1] == 2:
        a, b, phase, factor = _two_state_half_step(energy, tau, dt)

        def advance(amplitudes):
            left, right = amplitudes.T
            return np.column_stack((phase * (a * left - b * right),
                                    phase * (b * left + a.conj() * right)))

        mid = advance(c)
        return mid, advance(mid), factor

    h, inverse = _midpoint_hamiltonians(energy, tau)
    half = None if augmented else _short_three_state_half_step(h, dt)
    if half is not None:
        if inverse is not None:
            half = half[inverse]
        mid = np.einsum("bij,bj->bi", half, c)
        return mid, np.einsum("bij,bj->bi", half, mid), np.ones(len(c))
    vectors, phase = _midpoint_spectrum(h, dt)
    if inverse is not None:
        vectors, phase = vectors[inverse], phase[inverse]
    components = np.einsum("bji,bj->bi", vectors.conj(), c)
    mid = np.einsum("bij,bj->bi", vectors, phase * components)
    end = np.einsum("bij,bj->bi", vectors, phase**2 * components)
    return mid, end, np.ones(len(c))


def _rescale(p, mass, direction, gap):
    """Minimum-change NAC-parallel momentum root for each proposed hop."""
    length = np.sqrt(np.sum(direction**2 / mass, axis=1))
    unit = direction / np.where(length > 0, length, 1)[:, None]
    along = np.sum(p * unit / mass, axis=1)
    discriminant = along**2 - 2 * gap
    accept = (length > 0) & (discriminant >= 0)
    # For a vanishing projection the roots are tied. Fix the arbitrary NAC sign.
    pivot = unit[np.arange(len(unit)), np.argmax(abs(unit), axis=1)]
    sign = np.where(along == 0, pivot, along)
    root = np.copysign(np.sqrt(np.maximum(discriminant, 0)), sign)
    return accept, p + np.where(accept, root - along, 0)[:, None] * unit


def _energy_decoherence(c, energy, active, kinetic, dt, parameter):
    rows = np.arange(len(c))
    gap = abs(energy - energy[rows, active, None])
    scale = np.divide(
        kinetic, kinetic + parameter, out=np.ones_like(kinetic), where=(kinetic + parameter) > 0
    )
    ca = c[rows, active].copy()
    c *= np.exp(-dt * gap * scale[:, None])
    c[rows, active] = 0
    phase = np.divide(ca, abs(ca), out=np.ones_like(ca), where=abs(ca) > 0)
    c[rows, active] = phase * np.sqrt(np.maximum(0, 1 - np.sum(abs(c) ** 2, axis=1)))


def _force_matrix(energy, grad, nac):
    """Adiabatic force operator per Cartesian coordinate, F_ij = (E_i-E_j) d_ij."""
    force = (energy[:, :, None] - energy[:, None, :])[..., None] * nac
    states = np.arange(energy.shape[1])
    force[:, states, states] = -grad
    return force.transpose(0, 3, 1, 2)


class _AugmentedMoments:
    """Population-weighted first moments in Subotnik, JPCA 115, 12083 (2011)."""

    def __init__(self, count, mass, nstates=2):
        self.mass = mass
        self.states = np.arange(nstates)
        self.position = np.zeros((count, len(mass), nstates, nstates), dtype=complex)
        self.momentum = np.zeros_like(self.position)

    def _transport_pair(self, ids, full):
        """Apply the same electronic rotation to both moments of every coordinate."""
        position, momentum = self.position[ids], self.momentum[ids]
        count, ndim, nstates, _ = position.shape
        size = nstates**2
        if ndim < size:
            unitary = full[:, None]
            adjoint = unitary.conj().swapaxes(-1, -2)
            return unitary @ position @ adjoint, unitary @ momentum @ adjoint

        # M'ij = sum_kl Mkl Uik U*jl. Amortize the S² x S² rotation when
        # many Cartesian components share U; each component is one matrix row.
        rotation = np.einsum("bik,bjl->bklij", full, full.conj()).reshape(count, size, size)

        def rotate(moment):
            return (moment.reshape(count, ndim, size) @ rotation).reshape(moment.shape)

        return rotate(position), rotate(momentum)

    def advance(self, ids, active, c_mid, force_mid, half, full, dt):
        # Eqs. 4–5 in the interaction picture. Midpoint quadrature for the
        # anticommutator source also feeds position through its time integral.
        r = np.arange(len(active))
        active_force = force_mid[r, :, active, active]
        # With rho = |c><c| and Hermitian F, the transported anticommutator
        # is |U deltaF c><U c| plus its adjoint, for every coordinate.
        force_c = np.einsum("bdij,bj->bdi", force_mid, c_mid)
        force_c -= active_force[:, :, None] * c_mid[:, None, :]
        rotated_force_c = np.einsum("bij,bdj->bdi", half, force_c)
        rotated_c = np.einsum("bij,bj->bi", half, c_mid)
        kick = rotated_force_c[..., None] * rotated_c.conj()[:, None, None, :]
        kick += kick.conj().swapaxes(-1, -2)
        kick *= dt / 2
        position, transported = self._transport_pair(ids, full)
        # A basic slice is writable in place. An index array gathers a copy,
        # so scatter the sum back to the selected packets in that case.
        if isinstance(ids, slice):
            np.add(transported, kick, out=self.momentum[ids])
        else:
            self.momentum[ids] = transported + kick
        kick *= 0.5
        transported += kick
        transported *= dt / self.mass[:, None, None]
        position += transported
        self.position[ids] = position

    def recenter(self, ids, active, c, energy, grad, p, direction):
        """Eqs. 44–48 after an accepted hop. Return forbidden virtual packets."""
        ids, active = np.asarray(ids), np.asarray(active)
        r, other = np.nonzero(active[:, None] != self.states)
        trajectories = ids[r]
        pop = abs(c[r, other, None]) ** 2
        x_active = self.position[ids, :, active, active].real[r]
        x_other = self.position[trajectories, :, other, other].real
        norm2 = np.sum(x_active**2, axis=1, keepdims=True)
        projection = np.divide(
            np.sum(x_other * x_active, axis=1, keepdims=True), norm2,
            out=np.zeros_like(norm2), where=norm2 > 0,
        )
        x_other = x_other - np.maximum(pop, projection) * x_active
        self.position[ids, :, active, active] = 0
        self.position[trajectories, :, other, other] = x_other
        self.momentum[ids, :, active, active] = 0
        dp = self.momentum[trajectories, :, other, other].real
        weighted_p = pop * p[r]
        # Multiply the virtual energy balance by pop**2 before solving, so
        # even an almost empty packet never requires division by its population.
        deficit = pop[:, 0]**2 * (energy[r, other] - energy[r, active[r]]) + np.sum(
            (weighted_p + dp / 2) * dp / self.mass + pop * grad[r, other] * x_other, axis=1
        )
        ok, adjusted = _rescale(weighted_p + dp, self.mass, direction[r], deficit)
        self.momentum[trajectories, :, other, other] = adjusted - weighted_p
        forbidden = np.zeros(c.shape, dtype=bool)
        forbidden[r, other] = ~ok & (pop[:, 0] > 0)
        return forbidden

    def collapse_rate(self, ids, active, force):
        """Eq. 24 rates per trajectory and state. The active-state rate is zero."""
        r = np.arange(len(active))
        x = self.position.diagonal(axis1=2, axis2=3).real[ids]
        p = self.momentum.diagonal(axis1=2, axis2=3).real[ids]
        f = force.diagonal(axis1=2, axis2=3)
        dx = x - x[r, :, active][:, :, None]
        dp = p - p[r, :, active][:, :, None]
        df = f - f[r, :, active][:, :, None]
        rate = 0.5 * (df * dx - abs(force[r, :, active, :] * dx))
        return np.sum(np.where(dx * dp > 0, np.maximum(rate, 0), 0), axis=1)

    def collapse(self, ids, active, c, removed):
        """Project out all selected packets and recenter the survivors, Eqs. 32, 39–43."""
        r = np.arange(len(ids))
        c[removed] = 0
        norm = np.hypot.reduce(abs(c), axis=1)
        c /= np.where(norm > 0, norm, 1)[:, None]
        c[r[norm == 0], np.asarray(active)[norm == 0]] = 1
        population = abs(c)**2
        active_pop = population[r, active, None]
        scale = np.divide(np.minimum(population, active_pop), active_pop,
                          out=(population > 0).astype(float), where=active_pop > 0)
        keep = ~(removed[:, :, None] | removed[:, None, :])
        for moment in (self.position, self.momentum):
            block = moment[ids]
            reference = block[r, :, active, active].copy()
            block[:, :, self.states, self.states] -= reference[:, :, None] * scale[:, None]
            block[r, :, active, active] = 0
            moment[ids] = block * keep[:, None]
        return c


class FSSH:
    """Tully's fewest-switches dynamics on real adiabatic surfaces.

    J. C. Tully, J. Chem. Phys. 93, 1061 (1990), doi:10.1063/1.459170.
    The nuclear integrator is velocity Verlet. Electronic amplitudes propagate
    with a unitary midpoint exponential. Positive pair currents drive a single
    categorical draw per step. Momentum changes along the spatial derivative
    coupling and a frustrated hop leaves momentum unchanged. Optional
    energy-based decoherence follows Granucci and Persico, J. Chem. Phys. 126,
    134114 (2007), doi:10.1063/1.2715585. For two or three real states,
    decoherence="afssh" implements augmented FSSH with
    NAC-parallel rescaling, Subotnik, J. Phys. Chem. A 115, 12083 (2011),
    doi:10.1021/jp206557h, Eqs. 4–5, 23–24 and Appendix A. The default
    electronic_phase="standard" uses the adiabatic energies. Select "shenvi"
    to propagate amplitudes with parallel, energy-matched nuclear momenta
    (Eqs. 15–17; Shenvi et al., doi:10.1063/1.3603447). Forces, hop energy
    balance and the A-FSSH moment commutators use the physical surfaces.
    In A-FSSH, collapsed counts inactive packets removed per trajectory by
    stochastic projection or a forbidden virtual momentum. Each removed state
    counts once, even when its population is at roundoff scale.

    nac_driver(R) returns (energies, energy gradients, derivative couplings).
    It must provide consistently labelled, phase-continuous real adiabatic
    states. Molecular (natom, 3) or flat coordinates are supported. Mass is a
    scalar, one value per Cartesian coordinate, or one value per atom. A
    PyQED as_scanner() provider is supported. run_batch() accepts a stateless
    callable, one independent driver per trajectory, or a vectorized model with
    evaluate_batch(R). Supply independent drivers for trajectory-local state
    tracking or electronic-structure restart buffers.
    """

    def __init__(self, nac_driver, mass, *, decoherence=None, edc_parameter=0.1,
                 electronic_phase="standard"):
        if decoherence not in (None, "edc", "afssh"):
            raise ValueError("decoherence must be None, 'edc', or 'afssh'.")
        if electronic_phase not in ("standard", "shenvi"):
            raise ValueError("electronic_phase must be 'standard' or 'shenvi'.")
        if not np.isfinite(edc_parameter) or edc_parameter < 0:
            raise ValueError("edc_parameter must be finite and nonnegative (hartree).")
        self.nac_driver = nac_driver
        self.mass = np.atleast_1d(np.asarray(mass, dtype=float))
        if not np.all(np.isfinite(self.mass)) or np.any(self.mass <= 0):
            raise ValueError("All masses must be positive and finite.")
        self.decoherence = decoherence
        self.edc_parameter = edc_parameter
        self.electronic_phase = electronic_phase

    def run(self, x0, p0, **options):
        """Propagate x0, p0 for nt steps of size dt (both required keywords).

        state is the initial active index, c0 the optional normalized complex
        amplitudes. seed controls the hop draws. nout records snapshots every
        nout steps (0 keeps the final results). A stop(x,p,state) callable can
        return a mask for the live trajectories after each step. Results on
        the solver retain a leading trajectory axis even for one trajectory.
        """
        return self._run(np.atleast_1d(x0)[None], np.atleast_1d(p0)[None], False, **options)

    def run_batch(self, x0, p0, **options):
        """Use run() options and a leading trajectory axis on x0 and p0.

        Live trajectories share the hop random stream. A-FSSH draws from a
        separate collapse stream. Reordering or splitting a seeded batch can
        change individual histories. Use a distinct seed for each independent batch.
        """
        return self._run(x0, p0, True, **options)

    def _run(self, x0, p0, batched, *, dt, nt, state=0, c0=None, seed=None, stop=None, nout=0):
        if not np.isfinite(dt) or dt <= 0 or not isinstance(nt, (int, np.integer)) or nt < 0:
            raise ValueError("dt must be positive and nt a nonnegative integer.")
        if not isinstance(nout, (int, np.integer)) or nout < 0:
            raise ValueError("nout must be a nonnegative integer.")
        x0, p0 = np.asarray(x0, dtype=float), np.asarray(p0, dtype=float)
        if x0.shape != p0.shape or x0.ndim < 2 or not x0.size:
            raise ValueError("Positions and momenta need matching nonempty coordinate shapes.")
        if not np.isfinite(x0).all() or not np.isfinite(p0).all():
            raise ValueError("Initial coordinates and momenta must be finite.")
        count, geom = len(x0), x0.shape[1:]
        x, p = x0.reshape(count, -1).copy(), p0.reshape(count, -1).copy()
        ndim = x.shape[1]
        mass = self.mass
        if len(geom) == 2 and geom[-1] == 3 and mass.shape == (geom[0],):
            mass = mass[:, None]
        if mass.size == ndim:
            mass = mass.reshape(geom)
        mass = np.broadcast_to(mass, geom).reshape(-1)
        driver = self.nac_driver
        if batched and hasattr(driver, "evaluate_batch"):

            def evaluate(points, ids):
                return driver.evaluate_batch(points)
        else:
            drivers = driver if isinstance(driver, (list, tuple)) else [driver] * count
            if len(drivers) != count:
                raise ValueError("Supply one independent driver per trajectory.")
            scanners = [d.as_scanner() if hasattr(d, "as_scanner") else d for d in drivers]
            if not all(callable(s) for s in scanners):
                raise TypeError("nac_driver must be callable or provide as_scanner().")

            def evaluate(points, ids):
                data = [scanners[i](r) for i, r in zip(ids, points)]
                return tuple(np.stack(column) for column in zip(*data))

        def point(coords, ids):
            n = len(coords)
            values = evaluate(coords.reshape((n,) + geom), ids)
            if len(values) != 3:
                raise ValueError("nac_driver must return energies, gradients and spatial NACs.")
            e, g, d = (np.real_if_close(np.asarray(a)) for a in values)
            if any(np.iscomplexobj(a) or not np.isfinite(a).all() for a in (e, g, d)):
                raise ValueError("FSSH requires finite real adiabatic electronic data.")
            if e.ndim != 2 or e.shape[0] != n or e.shape[1] < 1:
                raise ValueError("Invalid adiabatic energy shape.")
            s = e.shape[1]
            if (
                g.shape[:2] != (n, s)
                or d.shape[:3] != (n, s, s)
                or g.shape[2:] not in (geom, (ndim,))
                or d.shape[3:] not in (geom, (ndim,))
            ):
                raise ValueError("Invalid gradient or NAC state/coordinate axes.")
            d = d.reshape(n, s, s, ndim)
            if np.max(np.abs(d + d.swapaxes(1, 2))) > 1e-8:
                raise ValueError("Derivative couplings must be antisymmetric in the state indices.")
            # An exactly zero diagonal rules out roundoff-driven hops to the active state.
            d = 0.5 * (d - d.swapaxes(1, 2))
            return e, g.reshape(n, s, ndim), d

        rows = np.arange(count)
        e, grad, nac = point(x, rows)
        nstates = e.shape[1]
        augmented = self.decoherence == "afssh"
        if augmented and nstates not in (2, 3):
            raise ValueError("A-FSSH requires two or three real adiabatic states.")
        state = np.asarray(state)
        if not np.issubdtype(state.dtype, np.integer) or np.any((state < 0) | (state >= nstates)):
            raise ValueError("state must contain valid integer adiabatic state indices.")
        a = np.broadcast_to(state, (count,)).astype(np.intp, copy=True)
        c = np.zeros((count, nstates), dtype=complex)
        if c0 is None:
            c[rows, a] = 1
        else:
            c[:] = c0
            if not np.allclose(np.sum(abs(c) ** 2, axis=1), 1, rtol=0, atol=1e-10) or np.any(
                abs(c[rows, a]) == 0
            ):
                raise ValueError(
                    "Initial amplitudes must be normalized with nonzero active population."
                )
        rng = np.random.default_rng(seed)
        if augmented:
            collapse_rng = rng.spawn(1)[0]
            moments = _AugmentedMoments(count, mass, nstates)
            other_offsets = np.arange(1, nstates)
            force = _force_matrix(e, grad, nac)
        self.x, self.p = x.reshape(x0.shape), p.reshape(p0.shape)
        self.active, self.c = a, c
        self.time = np.zeros(count)
        self.finished = np.zeros(count, dtype=bool)
        self.accepted = np.zeros(count, dtype=int)
        self.frustrated = np.zeros(count, dtype=int)
        self.collapsed = np.zeros(count, dtype=int)
        self.limited = np.zeros(count, dtype=int)
        self.energy = np.sum(0.5 * p**2 / mass, axis=1) + e[rows, a]
        self.initial_energy = self.energy.copy()
        self.max_energy_error = np.zeros(count)
        self.history = []

        def record():
            self.history.append(
                {
                    "time": self.time.copy(),
                    "x": self.x.copy(),
                    "p": self.p.copy(),
                    "active": a.copy(),
                    "c": c.copy(),
                    "energy": self.energy.copy(),
                    "collapsed": self.collapsed.copy(),
                }
            )

        if nout:
            record()
        live = rows
        for step in range(1, nt + 1):
            r = rows[:len(live)]
            # Basic indexing keeps the full cohort in place until the first exit.
            selection = slice(None) if len(live) == count else live
            old = a[live]
            p_half = p[selection] - 0.5 * dt * grad[r, old]
            velocity = p_half / mass
            x1 = x[selection] + dt * velocity
            e1, g1, d1 = point(x1, live)
            if e1.shape[1] != nstates:
                raise ValueError("The number of electronic states changed during propagation.")
            p1 = p_half - 0.5 * dt * g1[r, old]
            tau = np.einsum("bijd,bd->bij", 0.5 * (nac + d1), velocity)
            e_mid = 0.5 * (e + e1)
            rotations = _electronic_propagators(e_mid, tau, dt) if augmented else None
            phase_energy, amplitude_rotations = e_mid, rotations
            if self.electronic_phase == "shenvi":
                kinetic_mid = 0.5 * np.sum(p_half * velocity, axis=1)
                phase_energy = _shenvi_phase_energies(e_mid, old, kinetic_mid)
                amplitude_rotations = None
            mid, end, current_factor = _electronic_step(
                c[selection], phase_energy, tau, dt, amplitude_rotations, augmented=augmented
            )
            if augmented:
                force1 = _force_matrix(e1, g1, d1)
                moments.advance(selection, old, mid, (force + force1) / 2, *rotations[:2], dt)
                force = force1
            population = abs(c[live, old]) ** 2
            if np.any(population == 0):
                raise ArithmeticError("Zero active-state population; reduce the time step.")
            scale = dt * current_factor / population
            if nstates == 2:
                # The active diagonal is zero, so there is only one candidate.
                choice = 1 - old
                flux = 2 * np.real(mid[r, old].conj() * mid[r, choice]) * tau[r, old, choice]
                total = np.maximum(0, flux * scale)
                proposed = np.flatnonzero(rng.random(len(live)) < np.minimum(1, total))
            else:
                flux = 2 * np.real(mid[r, old, None].conj() * mid) * tau[r, old, :]
                probs = np.maximum(0, flux * scale[:, None])
                total = np.sum(probs, axis=1)
                probs /= np.maximum(1, total)[:, None]
                choice = (rng.random(len(live))[:, None] >= np.cumsum(probs, axis=1)).sum(axis=1)
                proposed = np.flatnonzero(choice < nstates)
            self.limited[selection] += total > 1 + 1e-12
            if len(proposed):
                i, j = old[proposed], choice[proposed]
                gap = e1[proposed, j] - e1[proposed, i]
                ok, p_new = _rescale(p1[proposed], mass, d1[proposed, i, j], gap)
                p1[proposed] = p_new
                landed = live[proposed[ok]]
                a[landed] = j[ok]
                self.accepted[landed] += 1
                self.frustrated[live[proposed[~ok]]] += 1
                if augmented and len(landed):
                    k = proposed[ok]
                    forced = moments.recenter(
                        landed, j[ok], end[k], e1[k], g1[k], p1[k], d1[k, i[ok], j[ok]]
                    )
                    take = np.any(forced, axis=1)
                    if np.any(take):
                        idx = k[take]
                        end[idx] = moments.collapse(live[idx], a[live[idx]], end[idx], forced[take])
                        self.collapsed[live[idx]] += forced[take].sum(axis=1)
            kinetic = np.sum(0.5 * p1**2 / mass, axis=1)
            if self.decoherence == "edc":
                _energy_decoherence(end, e1, a[selection], kinetic, dt, self.edc_parameter)
            elif augmented:
                active = a[selection]
                inactive = (active[:, None] + other_offsets) % nstates
                rate = moments.collapse_rate(selection, active, force)
                draw = collapse_rng.random(inactive.shape)
                removed = np.zeros(end.shape, dtype=bool)
                removed[r[:, None], inactive] = draw < dt * rate[r[:, None], inactive]
                removed &= end != 0
                take = np.any(removed, axis=1)
                if np.any(take):
                    ids = live[take]
                    end[take] = moments.collapse(ids, a[ids], end[take], removed[take])
                    self.collapsed[ids] += removed[take].sum(axis=1)
            x[selection], p[selection], c[selection] = x1, p1, end
            self.time[selection] = step * dt
            self.energy[selection] = kinetic + e1[r, a[selection]]
            err = abs(self.energy[selection] - self.initial_energy[selection])
            self.max_energy_error[selection] = np.maximum(self.max_energy_error[selection], err)
            e, grad, nac = e1, g1, d1
            if stop is not None:
                done = np.asarray(stop(self.x[live], self.p[live], a[live]), dtype=bool)
                if done.shape != (len(live),):
                    raise ValueError("stop must return one boolean per live trajectory.")
                if np.any(done):
                    self.finished[live[done]] = True
                    live = live[~done]
                    e, grad, nac = e[~done], grad[~done], nac[~done]
                    if augmented:
                        force = force[~done]
            if nout and (step % nout == 0 or step == nt or not len(live)):
                record()
            if not len(live):
                break
        if stop is None:
            self.finished[:] = True
        return self
