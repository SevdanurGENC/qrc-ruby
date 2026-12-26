"""Our emulator against Pulser (skipped when Pulser is not installed)."""
import warnings

import numpy as np
import pytest

pytest.importorskip("pulser")
pytest.importorskip("pulser_simulation")

from qrc_ruby import GlobalEncodingReservoir, RydbergChainReservoir  # noqa: E402
from qrc_ruby.pulser_backend import (chain_register, emulate_probabilities, global_encoding_sequence,  # noqa: E402
                                     irregular_chain_register, make_device, reservoir_sequence,
                                     rydberg_occupations)

pytestmark = pytest.mark.pulser
warnings.filterwarnings("ignore")
X = np.random.default_rng(1).random(8)
OCC = rydberg_occupations(8)


def test_local_encoding_matches_pulser():
    rsv = RydbergChainReservoir(times_us=(2.0,))
    p = emulate_probabilities(reservoir_sequence(X, 2000, chain_register(8), make_device()))
    assert np.abs(OCC.T @ p - rsv.bits.T @ rsv.probabilities(X)[:, 0]).max() < 5e-3


def test_global_encoding_matches_pulser():
    reg, pos = irregular_chain_register(8, seed=11)
    rsv = GlobalEncodingReservoir(positions_um=pos, segment_us=0.252, times_us=(1.0,))
    p = emulate_probabilities(global_encoding_sequence(X, 1000, reg))
    assert np.abs(OCC.T @ p - rsv.bits.T @ rsv.probabilities(X)[:, 0]).max() < 5e-3
