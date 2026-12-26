"""Hardware-like noise for the Rydberg-chain reservoirs.

Shot-to-shot noise is quasi-static: within one shot the parameters are fixed, between
shots they are redrawn. For independent shots the outcome distribution is then the
average of the noiseless distributions over noise draws, so we estimate that average
over a fixed pool of `n_draws` draws (shared by all inputs) and sample shots from it.

Sources (values follow common neutral-atom settings, e.g. Pulser's noise model):
- amp_sigma: relative Gaussian error of the Rabi frequency, one value for all atoms
- doppler_sigma_mhz: per-atom detuning offset from thermal motion (50 uK: 0.0955 MHz)
- pos_sigma_um, pos_sigma_z_um: per-atom position error in the atom plane (x, y) and
  out of it (z). Pulser links them: sigma_z = pi / 0.85 um * sqrt(2) * w * sigma_xy for a
  trap waist w; w = 1 um and sigma_xy = 0.1 um give sigma_z = 0.52 um.
- p_false_pos / p_false_neg: readout errors (ground read as Rydberg / Rydberg read as ground)
- prep_error: each atom is missing with this probability. A missing atom is taken out of
  the dynamics (no drive, no detuning, no interactions), so it stays in the ground state
  and its neighbours lose its blockade, as in Pulser. Patterns with up to `max_missing`
  missing atoms are included with their exact probabilities; the rest of the weight goes
  to the full chain (with prep_error = 0.005 and 8 atoms, patterns with two or more
  missing atoms carry 0.07 % of the weight).
"""
from itertools import combinations
from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class NoiseModel:
    amp_sigma: float = 0.05
    doppler_sigma_mhz: float = 0.0955   # Pulser's value for 50 uK
    pos_sigma_um: float = 0.1
    pos_sigma_z_um: float = 0.52
    p_false_pos: float = 0.01
    p_false_neg: float = 0.05
    prep_error: float = 0.005

    def scaled(self, k):
        """All error rates multiplied by k (k=2: pessimistic scenario)."""
        return replace(self, **{f: getattr(self, f) * k for f in self.__dataclass_fields__})


def _flips(res):
    """Per-atom drive matrices: sum_i flips[i] * omega / 2 equals res.hx."""
    if not hasattr(res, "_flip_cache"):
        f = np.zeros((res.L, res.dim, res.dim))
        for i in range(res.L):
            f[i, np.arange(res.dim), np.arange(res.dim) ^ (1 << i)] = res.omega / 2
        res._flip_cache = f
    return res._flip_cache


def _draws(res, noise, n_draws, seed, max_missing=1):
    """List of (weight, hx, vdiag, present) for the noise draws and missing-atom patterns.

    vdiag holds interactions and Doppler offsets; present (0/1 per atom) masks the
    input detuning of missing atoms.
    """
    rng = np.random.default_rng(seed)
    pos0 = getattr(res, "positions", np.arange(res.L) * 6.0)
    c6 = 865723.0
    base = []
    for _ in range(n_draws):
        pos = np.zeros((res.L, 3))
        pos[:, 0] = pos0
        pos[:, :2] += rng.normal(0, noise.pos_sigma_um, (res.L, 2))
        pos[:, 2] += rng.normal(0, noise.pos_sigma_z_um, res.L)
        amp = 1 + rng.normal(0, noise.amp_sigma)
        dop = rng.normal(0, 2 * np.pi * noise.doppler_sigma_mhz, res.L)
        base.append((pos, amp, dop))
    eta, L = noise.prep_error, res.L
    patterns = [()]
    if eta > 0:
        patterns += [c for m in range(1, max_missing + 1) for c in combinations(range(L), m)]
    flips = _flips(res)
    out = []
    w_missing = sum(eta ** len(c) * (1 - eta) ** (L - len(c)) for c in patterns[1:])
    for k, c in enumerate(patterns):
        present = np.ones(L)
        present[list(c)] = 0
        if c:
            draw_ids, w = [k % n_draws], eta ** len(c) * (1 - eta) ** (L - len(c))
        else:
            draw_ids, w = range(n_draws), (1 - w_missing) / n_draws
        for d in draw_ids:
            pos, amp, dop = base[d]
            vint = np.zeros(res.dim)
            for i in range(L):
                for j in range(i + 1, L):
                    if present[i] and present[j]:
                        vint += c6 / np.linalg.norm(pos[i] - pos[j]) ** 6 * res.bits[:, i] * res.bits[:, j]
            hx = amp * np.tensordot(present, flips, axes=1)
            out.append((w, hx, vint - res.bits @ (dop * present), present))
    return out


def readout_channel(probs, noise, n_atoms):
    """Apply per-atom readout errors to probabilities (n x dim x t)."""
    p = np.asarray(probs, float)
    n, dim, t = p.shape
    eps, epsn = noise.p_false_pos, noise.p_false_neg
    m = np.array([[1 - eps, epsn], [eps, 1 - epsn]])     # m[read, true]
    q = p.reshape((n,) + (2,) * n_atoms + (t,))
    for axis in range(1, n_atoms + 1):                     # every atom, same channel
        q = np.moveaxis(np.tensordot(m, q, axes=([1], [axis])), 0, axis)
    return q.reshape(n, dim, t)


def noise_components_local(res, window, noise, n_draws=16, seed=0, max_missing=1):
    """Weights and outcome distributions (before readout errors) of every noise draw
    and missing-atom pattern, for one input window."""
    det = res.dmax * (2 * np.clip(window, 0, 1) - 1)
    weights, probs = [], []
    for wgt, hx, vdiag, present in _draws(res, noise, n_draws, seed, max_missing):
        E, V = np.linalg.eigh(hx + np.diag(vdiag - res.bits @ (det * present)))
        a = (V * V[0, :][None, :]) @ np.exp(-1j * np.outer(E, res.times))
        weights.append(wgt)
        probs.append(np.abs(a) ** 2)
    return np.array(weights), np.array(probs)


def noisy_probabilities_local(res, windows, noise, n_draws=16, seed=0, max_missing=1):
    """Average outcome distribution of a RydbergChainReservoir under `noise`."""
    draws = _draws(res, noise, n_draws, seed, max_missing)
    out = np.zeros((len(windows), res.dim, len(res.times)))
    for wgt, hx, vdiag, present in draws:
        for k, w in enumerate(windows):
            det = res.dmax * (2 * np.clip(w, 0, 1) - 1) * present
            E, V = np.linalg.eigh(hx + np.diag(vdiag - res.bits @ det))
            a = (V * V[0, :][None, :]) @ np.exp(-1j * np.outer(E, res.times))
            out[k] += wgt * np.abs(a) ** 2
    return readout_channel(out, noise, res.L)


def noisy_probabilities_global(res, windows, noise, n_draws=16, seed=0, levels=129, max_missing=1):
    """Same for a GlobalEncodingReservoir; inputs are quantized to `levels` values."""
    draws = _draws(res, noise, n_draws, seed, max_missing)
    xq = np.rint(np.clip(np.asarray(windows, float), 0, 1) * (levels - 1)).astype(int)
    n = len(xq)
    out = np.zeros((n, res.dim, len(res.times)))
    grid = np.linspace(0, 1, levels)
    for wgt, hx, vdiag, present in draws:
        h0 = hx + np.diag(vdiag)
        n_exc = res.bits @ present
        U = []
        for xv in grid:
            E, V = np.linalg.eigh(h0 - np.diag(n_exc * res.dmax * (2 * xv - 1)))
            U.append(((V * np.exp(-1j * E * res.segment)) @ V.conj().T).astype(np.complex64))
        psi = np.zeros((res.dim, n), np.complex64)
        psi[0] = 1
        for s in range(xq.shape[1]):
            for lev in np.unique(xq[:, s]):
                cols = np.where(xq[:, s] == lev)[0]
                psi[:, cols] = U[lev] @ psi[:, cols]
        fE, fV = np.linalg.eigh(h0)
        c = fV.conj().T @ psi                                  # dim x n
        for k, tt in enumerate(res.times):
            out[:, :, k] += wgt * (np.abs(fV @ (c * np.exp(-1j * fE * tt)[:, None])) ** 2).T
    return readout_channel(out, noise, res.L)
