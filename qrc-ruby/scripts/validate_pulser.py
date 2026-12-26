"""Check that the Pulser sequences reproduce our exact emulator, for both encodings.

Usage: python scripts/validate_pulser.py
Prints the largest difference in atom and pair excitation probabilities.
"""
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qrc_ruby import GlobalEncodingReservoir, RydbergChainReservoir  # noqa: E402
from qrc_ruby.pulser_backend import (chain_register, emulate_probabilities,  # noqa: E402
                                     global_encoding_sequence, irregular_chain_register,
                                     make_device, reservoir_sequence, rydberg_occupations)

warnings.filterwarnings("ignore")
L = 8
occ = rydberg_occupations(L)


def worst_diff(p, ours, P_k):
    d = [np.abs(occ.T @ p - ours.bits.T @ P_k).max()]
    d += [abs((occ[:, i] * occ[:, j]) @ p - (ours.bits[:, i] * ours.bits[:, j]) @ P_k) for i, j in ours.pairs]
    return max(d)


# 1) Local encoding on a mock device with a detuning map
times = (1.0, 2.0, 3.0)
ours = RydbergChainReservoir(n_atoms=L, times_us=times)
reg, dev = chain_register(L), make_device()
rng, worst = np.random.default_rng(0), 0.0
for _ in range(3):
    x = rng.random(L)
    P = ours.probabilities(x)
    for k, t in enumerate(times):
        worst = max(worst, worst_diff(emulate_probabilities(reservoir_sequence(x, int(t * 1000), reg, dev)), ours, P[:, k]))
print(f"local encoding (mock device with DMM): largest difference {worst:.2e}")

# 2) Global encoding on Pulser's AnalogDevice (no local addressing)
reg, pos = irregular_chain_register(L, seed=11)
readout = (0.0, 0.5, 1.0, 2.0)
ours = GlobalEncodingReservoir(n_atoms=L, positions_um=pos, segment_us=0.252, times_us=readout)
rng, worst = np.random.default_rng(1), 0.0
for _ in range(3):
    x = rng.random(L)
    P = ours.probabilities(x)
    for k, t in enumerate(readout):
        worst = max(worst, worst_diff(emulate_probabilities(global_encoding_sequence(x, int(t * 1000), reg)), ours, P[:, k]))
print(f"global encoding (AnalogDevice): largest difference {worst:.2e}")
