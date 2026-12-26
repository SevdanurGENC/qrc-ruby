import numpy as np
import pytest

from qrc_ruby import GlobalEncodingReservoir, RydbergChainReservoir, fit_predict, lag_windows, nmse


@pytest.fixture(scope="module")
def windows():
    return np.random.default_rng(0).random((5, 8))


def test_probabilities_are_normalised(windows):
    for rsv in (RydbergChainReservoir(), GlobalEncodingReservoir(seed=11)):
        P = rsv.probabilities(windows[0])
        assert P.shape == (256, 8)
        assert np.allclose(P.sum(0), 1, atol=1e-10)
        assert (P >= -1e-12).all()


def test_feature_count_and_range(windows):
    rsv = RydbergChainReservoir()
    F = rsv.transform(windows)
    assert F.shape == (5, rsv.n_features) == (5, 168)
    assert (F >= -1e-12).all() and (F <= 1 + 1e-12).all()


def test_shots_converge_to_exact(windows):
    rsv = RydbergChainReservoir()
    P = np.stack([rsv.probabilities(w) for w in windows])
    exact = rsv.features(P)
    err = [np.abs(rsv.features(P, s, np.random.default_rng(1)) - exact).mean() for s in (100, 10_000)]
    assert err[1] < err[0] / 5          # error shrinks roughly as 1 / sqrt(shots)


def test_blockade_suppresses_neighbour_pairs():
    # On resonance (x = 0.5, zero detuning), atoms 6 um apart are inside the 7.2 um
    # blockade radius: nearest neighbours are rarely excited together, while
    # next-nearest pairs (12 um) are not blocked. (At large detuning the blockade can
    # be partly lifted, so the test uses resonance.)
    rsv = RydbergChainReservoir(times_us=(1.0,))
    P = rsv.probabilities(np.full(8, 0.5))[:, 0]
    nn = np.mean([(rsv.bits[:, i] * rsv.bits[:, i + 1]) @ P for i in range(7)])
    nnn = np.mean([(rsv.bits[:, i] * rsv.bits[:, i + 2]) @ P for i in range(6)])
    assert nn < 0.2 * nnn


def test_lag_windows_order():
    X = lag_windows(np.arange(10.0), 3)
    assert X[5].tolist() == [3.0, 4.0, 5.0]       # most recent value last


def test_ridge_recovers_linear_target():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(400, 5))
    y = X @ np.arange(1, 6) + 0.5
    pred, _ = fit_predict(X[:300], y[:300], X[300:])
    assert nmse(y[300:], pred) < 1e-4
