import numpy as np
import pytest

from qrc_ruby import GlobalEncodingReservoir, RydbergChainReservoir
from qrc_ruby.noise import NoiseModel, noise_components_local, noisy_probabilities_global, noisy_probabilities_local, readout_channel

ZERO = NoiseModel(0, 0, 0, 0, 0, 0, 0)


@pytest.fixture(scope="module")
def windows():
    return np.random.default_rng(3).random((4, 8))


def test_zero_noise_matches_exact_local(windows):
    rsv = RydbergChainReservoir()
    exact = np.stack([rsv.probabilities(w) for w in windows])
    assert np.abs(noisy_probabilities_local(rsv, windows, ZERO, 1) - exact).max() < 1e-12


def test_zero_noise_matches_exact_global(windows):
    rsv = GlobalEncodingReservoir(seed=11)
    exact = np.stack([rsv.probabilities(np.rint(w * 128) / 128) for w in windows])
    assert np.abs(noisy_probabilities_global(rsv, windows, ZERO, 1) - exact).max() < 1e-6


def test_noisy_distributions_are_normalised(windows):
    P = noisy_probabilities_local(RydbergChainReservoir(), windows, NoiseModel(), 3)
    assert np.allclose(P.sum(1), 1, atol=1e-10)


def test_component_weights_sum_to_one(windows):
    w, comps = noise_components_local(RydbergChainReservoir(times_us=(1.0,)), windows[0],
                                      NoiseModel(prep_error=0.05), 4, max_missing=2)
    assert len(comps) == 4 + 8 + 28
    assert abs(w.sum() - 1) < 1e-12


def test_missing_atom_stays_in_ground_state(windows):
    # With every atom missing, nothing is ever excited.
    w, comps = noise_components_local(RydbergChainReservoir(times_us=(1.0,)), windows[0],
                                      NoiseModel(0, 0, 0, 0, 0, 0, 0.5), 1, max_missing=8)
    full_loss = comps[-1][:, 0]
    assert abs(full_loss[0] - 1) < 1e-12


def test_readout_channel_on_single_atom_flip():
    # All atoms in the ground state: each reads 1 with probability p_false_pos.
    p = np.zeros((1, 256, 1)); p[0, 0, 0] = 1
    noise = NoiseModel(0, 0, 0, 0, 0.1, 0.0, 0.0)
    q = readout_channel(p, noise, 8)[0, :, 0]
    ones = ((np.arange(256)[:, None] >> np.arange(8)) & 1).sum(1)
    assert abs(q @ ones - 0.8) < 1e-12               # 8 atoms x 0.1


def test_scaled_doubles_every_rate():
    n = NoiseModel().scaled(2)
    assert n.amp_sigma == 0.1 and n.p_false_neg == 0.1 and n.prep_error == 0.01
