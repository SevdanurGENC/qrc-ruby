"""Check qrc_ruby.noise against Pulser's own noise model, one noise source at a time.

For two random input windows (local encoding, 2 us evolution) we compare single-atom and
near-neighbour pair excitation probabilities from
  - our model: average over many noise draws, and
  - Pulser's QutipEmulator: `runs` noisy runs, each sampled `samples` times (Pulser's
    noisy results hold sampled bitstrings, not probabilities).
The Pulser estimate has a statistical error from both; we report each difference in units
of that error (z), the run-to-run part estimated from the spread of our own single draws.

Usage: python scripts/validate_noise.py --runs 150 --samples 200 --out results/noise_validation.json
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qrc_ruby import RydbergChainReservoir  # noqa: E402
from qrc_ruby.noise import NoiseModel, noise_components_local, readout_channel  # noqa: E402
from qrc_ruby.pulser_backend import chain_register, make_device, reservoir_sequence, rydberg_occupations  # noqa: E402

warnings.filterwarnings("ignore")
L, T_NS = 8, 2000
ZERO = dict(amp_sigma=0, doppler_sigma_mhz=0, pos_sigma_um=0, pos_sigma_z_um=0,
            p_false_pos=0, p_false_neg=0, prep_error=0)
# (name, our NoiseModel fields, Pulser NoiseModel fields)
CASES = [
    ("laser amplitude 5 %", dict(amp_sigma=0.05), dict(amp_sigma=0.05)),
    ("Doppler, 50 uK", dict(doppler_sigma_mhz=0.0955), dict(temperature=50.0)),
    ("atom positions (0.1 / 0.52 um)", dict(pos_sigma_um=0.1, pos_sigma_z_um=0.52),
     dict(temperature=50.0, trap_waist=1.0, trap_depth=1250.0, disable_doppler=True)),
    ("missing atoms 5 %", dict(prep_error=0.05), dict(state_prep_error=0.05)),
]


def observables(p, occ):
    """Single-atom and near-neighbour pair excitations from basis probabilities."""
    singles = occ.T @ p
    pairs = [(occ[:, i] * occ[:, j]) @ p for i, j in
             [(i, i + 1) for i in range(L - 1)] + [(i, i + 2) for i in range(L - 2)]]
    return np.concatenate([singles, pairs])


def main(runs, samples, n_draws, out, only=None):
    from pulser.noise_model import NoiseModel as PulserNoise
    from pulser_simulation import QutipEmulator

    rsv = RydbergChainReservoir(n_atoms=L, times_us=(T_NS / 1000,))
    occ_ours, occ_pulser = rsv.bits, rydberg_occupations(L)
    reg, dev = chain_register(L), make_device()
    windows = np.random.default_rng(0).random((2, L))
    report = []
    for name, ours_kw, pulser_kw in CASES:
        if only and not any(o in name for o in only):
            continue
        noise = NoiseModel(**{**ZERO, **ours_kw})
        for k, x in enumerate(windows):
            # Mixture of noise draws and missing-atom patterns: mean and spread per run
            wts, comps = noise_components_local(rsv, x, noise, n_draws, seed=1, max_missing=3)
            obs = np.array([observables(c[:, 0], occ_ours) for c in comps])
            mean = wts @ obs / wts.sum()
            var = wts @ (obs - mean) ** 2 / wts.sum()
            se = np.sqrt(var / runs + np.clip(mean * (1 - mean), 1e-6, None) / (runs * samples))
            pn = PulserNoise(runs=runs, samples_per_run=samples, **pulser_kw)
            rho = QutipEmulator.from_sequence(reservoir_sequence(x, T_NS, reg, dev), noise_model=pn).run().get_final_state()
            pul = observables(np.real(rho.diag()), occ_pulser)
            noiseless = observables(rsv.probabilities(x)[:, 0], occ_ours)
            z = (mean - pul) / np.maximum(se, 1e-4)
            row = {"case": name, "input": k, "max_abs_diff": float(np.abs(mean - pul).max()),
                   "max_abs_z": float(np.abs(z).max()), "mean_abs_noise_effect": float(np.abs(mean - noiseless).mean()),
                   "mean_abs_diff": float(np.abs(mean - pul).mean())}
            report.append(row)
            print(row, flush=True)
    # Readout errors: our closed-form channel against Pulser's sampled bitstrings
    x = windows[0]
    p0 = rsv.probabilities(x)
    ours = observables(readout_channel(p0[None], NoiseModel(**{**ZERO, "p_false_pos": 0.01, "p_false_neg": 0.05}), L)[0, :, 0], occ_ours)
    n_tot = 200_000
    pn = PulserNoise(runs=1, samples_per_run=n_tot, p_false_pos=0.01, p_false_neg=0.05)
    # Readout errors alone give coherent results: the errors enter only when sampling
    counts = QutipEmulator.from_sequence(reservoir_sequence(x, T_NS, reg, dev), noise_model=pn).run().sample_final_state(n_tot)
    pb = np.zeros(2 ** L)
    for b, c in counts.items():
        pb[int(b, 2)] += c / n_tot
    pul = observables(pb, 1 - occ_pulser)   # sampled bitstrings: '1' = Rydberg
    se = np.sqrt(np.clip(pul * (1 - pul), 1e-6, None) / n_tot)
    row = {"case": "readout errors (1 % / 5 %)", "input": 0, "max_abs_diff": float(np.abs(ours - pul).max()),
           "max_abs_z": float(np.abs((ours - pul) / se).max()),
           "mean_abs_noise_effect": float(np.abs(ours - observables(p0[:, 0], occ_ours)).mean()),
           "mean_abs_diff": float(np.abs(ours - pul).mean())}
    report.append(row)
    print(row, flush=True)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps({"runs": runs, "samples": samples, "draws": n_draws, "rows": report}, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=150)
    ap.add_argument("--samples", type=int, default=200)
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--only", nargs="*", help="run only cases whose name contains one of these words")
    ap.add_argument("--out", default="results/noise_validation.json")
    a = ap.parse_args()
    main(a.runs, a.samples, a.draws, a.out, a.only)
