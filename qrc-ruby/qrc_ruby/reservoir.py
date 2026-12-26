"""Exact state-vector emulator of a single-step Rydberg-chain quantum reservoir.

Each input window of L values in [0, 1] sets the local detuning of one atom.
All atoms start in the ground state, evolve under the Rydberg Hamiltonian

    H = (Omega/2) sum_i X_i - sum_i Delta_i n_i + sum_{i<j} C6 / r_ij^6 n_i n_j

and are measured in the computational basis at several evolution times.
Features are single-atom and near-neighbour pair excitation probabilities.
"""
import numpy as np


class RydbergChainReservoir:
    def __init__(self, n_atoms=8, spacing_um=6.0, omega_mhz=1.0, detuning_mhz=1.0,
                 times_us=(0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0), c6=865723.0):
        self.L = n_atoms
        self.dim = 2 ** n_atoms
        self.omega = 2 * np.pi * omega_mhz          # rad/us
        self.dmax = 2 * np.pi * detuning_mhz        # rad/us
        self.times = np.asarray(times_us, float)    # us
        L, dim = self.L, self.dim
        self.bits = ((np.arange(dim)[:, None] >> np.arange(L)[None, :]) & 1).astype(float)
        pos = np.arange(L) * spacing_um
        self.vint = np.zeros(dim)
        for i in range(L):
            for j in range(i + 1, L):
                self.vint += c6 / abs(pos[i] - pos[j]) ** 6 * self.bits[:, i] * self.bits[:, j]
        self.hx = np.zeros((dim, dim))
        for i in range(L):
            self.hx[np.arange(dim), np.arange(dim) ^ (1 << i)] += self.omega / 2
        self.pairs = [(i, i + 1) for i in range(L - 1)] + [(i, i + 2) for i in range(L - 2)]
        pair_obs = np.stack([self.bits[:, i] * self.bits[:, j] for i, j in self.pairs], 1)
        self.obs = np.concatenate([self.bits, pair_obs], 1)   # dim x (L + n_pairs)

    @property
    def n_features(self):
        return self.obs.shape[1] * len(self.times)

    def probabilities(self, x_window):
        """Basis-state probabilities (dim x n_times) for one input window in [0, 1]."""
        x = np.clip(np.asarray(x_window, float), 0, 1)
        detuning = self.dmax * (2 * x - 1)
        energies, vecs = np.linalg.eigh(self.hx + np.diag(self.vint - self.bits @ detuning))
        amps = (vecs * vecs[0, :][None, :]) @ np.exp(-1j * np.outer(energies, self.times))
        return np.abs(amps) ** 2

    def features(self, probs, shots=None, rng=None):
        """Features from probabilities (n_inputs x dim x n_times).

        shots=None gives exact expectation values; an integer draws that many
        bitstrings per input and evolution time, as on hardware.
        """
        p = np.asarray(probs, float)
        if shots is not None:
            rng = np.random.default_rng() if rng is None else rng
            sampled = np.empty_like(p)
            for k in range(p.shape[2]):
                pk = p[:, :, k] / p[:, :, k].sum(1, keepdims=True)
                sampled[:, :, k] = rng.multinomial(shots, pk) / shots
            p = sampled
        return np.einsum("ndt,do->not", p, self.obs).reshape(len(p), -1)

    def transform(self, windows, shots=None, rng=None):
        probs = np.stack([self.probabilities(w) for w in windows])
        return self.features(probs, shots, rng)


class GlobalEncodingReservoir(RydbergChainReservoir):
    """Same chain, but no local addressing: the input window is written in time.

    Each of the L values sets a global detuning dmax * (2x - 1) for one segment of
    length `segment_us`, oldest value first. After the last segment the chain evolves
    freely (zero detuning) and is measured at `times_us` after the encoding ends.
    Uneven spacing (`positions_um`) breaks the mirror symmetry of a regular chain.
    """

    def __init__(self, n_atoms=8, positions_um=None, segment_us=0.25, omega_mhz=1.0,
                 detuning_mhz=1.0, times_us=(0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5),
                 c6=865723.0, seed=7):
        super().__init__(n_atoms=n_atoms, spacing_um=6.0, omega_mhz=omega_mhz,
                         detuning_mhz=detuning_mhz, times_us=times_us, c6=c6)
        if positions_um is None:   # irregular chain, spacings drawn in [5.5, 7.5] um
            gaps = np.random.default_rng(seed).uniform(5.5, 7.5, n_atoms - 1)
            positions_um = np.concatenate([[0.0], np.cumsum(gaps)])
        self.positions = np.asarray(positions_um, float)
        self.vint = np.zeros(self.dim)
        for i in range(self.L):
            for j in range(i + 1, self.L):
                self.vint += c6 / abs(self.positions[i] - self.positions[j]) ** 6 * self.bits[:, i] * self.bits[:, j]
        self.segment = segment_us
        self.n_exc = self.bits.sum(1)
        self.free_E, self.free_V = np.linalg.eigh(self.hx + np.diag(self.vint))

    def probabilities(self, x_window):
        psi = np.zeros(self.dim, complex)
        psi[0] = 1
        h0 = self.hx + np.diag(self.vint)
        for xv in np.clip(np.asarray(x_window, float), 0, 1):
            E, V = np.linalg.eigh(h0 - np.diag(self.n_exc * self.dmax * (2 * xv - 1)))
            psi = V @ (np.exp(-1j * E * self.segment) * (V.conj().T @ psi))
        c = self.free_V.conj().T @ psi
        return np.abs(self.free_V @ (c[:, None] * np.exp(-1j * np.outer(self.free_E, self.times)))) ** 2
