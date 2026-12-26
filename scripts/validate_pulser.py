"""Check that the Pulser sequences reproduce our exact emulator.

Usage: python scripts/validate_pulser.py
Prints the largest difference in atom and pair excitation probabilities.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qrc_ruby import RydbergChainReservoir  # noqa: E402
from qrc_ruby.pulser_backend import (chain_register, emulate_probabilities,  # noqa: E402
                                     make_device, reservoir_sequence, rydberg_occupations)

L, TIMES_US = 8, (1.0, 2.0, 3.0)
ours = RydbergChainReservoir(n_atoms=L, times_us=TIMES_US)
reg, dev, occ = chain_register(L), make_device(), rydberg_occupations(L)
rng = np.random.default_rng(0)
worst = 0.0
for trial in range(3):
    x = rng.random(L)
    P = ours.probabilities(x)
    for k, t in enumerate(TIMES_US):
        p = emulate_probabilities(reservoir_sequence(x, int(t * 1000), reg, dev))
        diffs = [np.abs(occ.T @ p - ours.bits.T @ P[:, k]).max()]
        diffs += [abs((occ[:, i] * occ[:, j]) @ p - (ours.bits[:, i] * ours.bits[:, j]) @ P[:, k])
                  for i, j in ours.pairs]
        worst = max(worst, max(diffs))
        print(f"input {trial}, t = {t} us: max difference {max(diffs):.2e}")
print(f"largest difference: {worst:.2e}")
