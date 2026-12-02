"""Analytic real nonadiabatic scattering models in atomic units."""

import numpy as np


class ScatteringModel:
    """Tully I–III (JCP 93, 1061, doi:10.1063/1.459170) and Subotnik's
    three-state Model X and two-state 2D model (JPCA 115, 12083,
    Eqs. 33 and 35, doi:10.1021/jp206557h).

    Two-state models use a smooth half-angle gauge. Model X uses analytic
    diabatic derivatives and energy-ordered, continuously oriented eigenvectors.
    Fixed-incidence batches can share an evaluation for bit-identical coordinates.
    Both scalar and batched evaluations follow the PyQED state-first interface.
    """

    def __init__(self, model):
        if model not in ("simple", "dual", "extended", "subotnik2d", "subotnikx"):
            raise ValueError("Unknown scattering model.")
        self.model = model
        self.ndim = 2 if model == "subotnik2d" else 1
        self.mass = np.full(self.ndim, 2000.0)
        if model == "subotnikx":
            # Neighbouring reference eigenvectors fix only signs. Energies and
            # derivatives are evaluated at the requested coordinate itself.
            self._gauge_grid = np.linspace(-16, 16, 641)
            _, vectors = np.linalg.eigh(self._model_x(self._gauge_grid)[0])
            links = np.sum(vectors[:-1] * vectors[1:], axis=1)
            vectors[1:] *= np.cumprod(np.sign(links), axis=0)[:, None, :]
            self._gauge_vectors = vectors

    @staticmethod
    def _model_x(x):
        """Diabatic matrix and its spatial derivative, Subotnik Eq. 33."""
        v = np.zeros((len(x), 3, 3))
        dv = np.zeros_like(v)
        tanh = np.tanh(1.6 * (x[:, None] + [0, 7, -7]))
        for matrix, (center, left, right) in ((v, tanh.T), (dv, (1.6 * (1 - tanh**2)).T)):
            matrix[:, 0, 0] = 0.03 * (center + left)
            matrix[:, 1, 1] = -0.03 * (center + right)
            matrix[:, 2, 2] = -0.03 * (left - right)
        for i, j, shift in ((0, 1, 0), (0, 2, 7), (1, 2, -7)):
            offset = x + shift
            coupling = 0.005 * np.exp(-offset**2)
            v[:, i, j] = v[:, j, i] = coupling
            dv[:, i, j] = dv[:, j, i] = -2 * offset * coupling
        return v, dv

    def _elements(self, coords):
        x = coords[:, 0]
        zero = np.zeros_like(x)
        if self.model == "simple":
            u = -0.01 * np.sign(x) * np.expm1(-1.6 * abs(x))
            v = -u
            w = 0.005 * np.exp(-x * x)
            du = 0.016 * np.exp(-1.6 * abs(x))
            dv, dw = -du, -2 * x * w
        elif self.model == "dual":
            decay = 0.1 * np.exp(-0.28 * x * x)
            u, v = zero, 0.05 - decay
            w = 0.015 * np.exp(-0.06 * x * x)
            du, dv, dw = zero, 0.56 * x * decay, -0.12 * x * w
        elif self.model == "extended":
            u = np.full_like(x, 0.0006)
            v = -u
            tail = 0.1 * np.exp(-0.9 * abs(x))
            w = np.where(x < 0, tail, 0.2 - tail)
            du, dv, dw = zero, zero, 0.9 * tail
        else:
            y = coords[:, 1]
            tx = np.tanh(0.6 * x)
            tz = np.tanh(0.6 * (x - 1) - 2 * np.sin(0.3 * y))
            u, v = -0.05 * tx, 0.2 * tz + 0.15
            w = 0.015 * np.exp(-0.3 * x * x)
            du = np.column_stack((-0.03 * (1 - tx**2), zero))
            dv = (0.2 * (1 - tz**2))[:, None] * np.column_stack(
                (zero + 0.6, -0.6 * np.cos(0.3 * y))
            )
            dw = np.column_stack((-0.6 * x * w, zero))
            return u, v, w, du, dv, dw
        return u, v, w, du[:, None], dv[:, None], dw[:, None]

    def diabatic(self, coords):
        """Diabatic potential matrices with shape (batch, states, states)."""
        coords = np.asarray(coords, dtype=float)
        if self.model == "subotnikx":
            return self._model_x(coords[:, 0])[0]
        u, v, w, _, _, _ = self._elements(coords)
        return np.stack((u, w, w, v), axis=1).reshape(-1, 2, 2)

    def evaluate_batch(self, coords):
        coords = np.asarray(coords, dtype=float)
        if coords.ndim != 2 or coords.shape[1] != self.ndim:
            raise ValueError("Expected a batch of nuclear coordinate vectors.")
        if self.model == "subotnikx":
            x = coords[:, 0]
            inverse = None
            if len(x) >= 128:
                # Before the ensemble branches, exact coordinates often repeat.
                # The analytic potential and its gauge anchor depend only on x.
                # A cheap probe skips the sort on dispersed incoming packets.
                bits = x.view(np.uint64)
                sample = bits[::(len(x) + 31) // 32]
                if np.unique(sample).size < sample.size:
                    unique, inverse = np.unique(bits, return_inverse=True)
                    x = unique.view(x.dtype)
            h, dh = self._model_x(x)
            energies, vectors = np.linalg.eigh(h)
            # searchsorted also anchors the tails in their asymptotic gauges.
            idx = np.searchsorted(self._gauge_grid, x).clip(max=len(self._gauge_grid) - 1)
            signs = np.sign(np.sum(vectors * self._gauge_vectors[idx], axis=1))
            vectors *= signs[:, None, :]
            derivative = vectors.swapaxes(1, 2) @ dh @ vectors
            gap = energies[:, None, :] - energies[:, :, None]
            nac = np.divide(derivative, gap, out=np.zeros_like(derivative), where=gap != 0)
            grad = derivative.diagonal(axis1=1, axis2=2)
            if inverse is not None:
                energies, grad, nac = energies[inverse], grad[inverse], nac[inverse]
            return energies, grad[..., None], nac[..., None]
        u, v, w, du, dv, dw = self._elements(coords)
        mean, z = (u + v) / 2, (u - v) / 2
        dmean, dz = (du + dv) / 2, (du - dv) / 2
        radius = np.hypot(z, w)
        dr = (z[:, None] * dz + w[:, None] * dw) / radius[:, None]
        d01 = (z[:, None] * dw - w[:, None] * dz) / (2 * radius**2)[:, None]
        energies = np.column_stack((mean - radius, mean + radius))
        gradients = np.stack((dmean - dr, dmean + dr), axis=1)
        nac = np.zeros((len(coords), 2, 2, self.ndim))
        nac[:, 0, 1], nac[:, 1, 0] = d01, -d01
        return energies, gradients, nac

    def __call__(self, coords):
        return tuple(a[0] for a in self.evaluate_batch(np.asarray(coords)[None]))
