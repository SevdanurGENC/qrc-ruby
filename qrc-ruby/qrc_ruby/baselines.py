"""Readout, metrics and classical baselines."""
import numpy as np

RIDGE_GRID = (1e-6, 1e-4, 1e-2, 1, 10, 100, 1000)


def nmse(y, y_hat):
    """Mean squared error divided by the variance of the target."""
    y, y_hat = np.asarray(y), np.asarray(y_hat)
    return float(np.mean((y - y_hat) ** 2) / np.var(y))


def lag_windows(series, width):
    """Row t holds series[t-width+1 .. t] (most recent last); early rows padded with 0."""
    s = np.asarray(series, float)
    X = np.zeros((len(s), width))
    for k in range(width):
        X[k:, width - 1 - k] = s[: len(s) - k] if k else s
    return X


class Ridge:
    """Ridge regression on standardised features with an intercept."""

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        self.mean_, self.scale_ = X.mean(0), X.std(0) + 1e-12
        Z = np.hstack([(X - self.mean_) / self.scale_, np.ones((len(X), 1))])
        self.coef_ = np.linalg.solve(Z.T @ Z + self.alpha * np.eye(Z.shape[1]), Z.T @ y)
        return self

    def predict(self, X):
        Z = np.hstack([(X - self.mean_) / self.scale_, np.ones((len(X), 1))])
        return Z @ self.coef_


def fit_predict(X_train, y_train, X_test, grid=RIDGE_GRID, val_frac=0.2):
    """Pick the ridge strength on the last part of the training data, refit, predict."""
    nv = max(1, int(len(y_train) * val_frac))
    best = min(grid, key=lambda a: nmse(
        y_train[-nv:], Ridge(a).fit(X_train[:-nv], y_train[:-nv]).predict(X_train[-nv:])))
    return Ridge(best).fit(X_train, y_train).predict(X_test), best


def esn_states(u, n_nodes, spectral_radius=0.95, input_scale=0.5, leak=1.0, seed=0, density=0.1):
    """States of a leaky echo state network driven by the series u."""
    rng = np.random.default_rng(seed)
    W = rng.uniform(-1, 1, (n_nodes, n_nodes))
    W[rng.random((n_nodes, n_nodes)) > density] = 0
    W *= spectral_radius / np.max(np.abs(np.linalg.eigvals(W)))
    W_in = rng.uniform(-1, 1, (n_nodes, 2)) * input_scale
    h, H = np.zeros(n_nodes), np.zeros((len(u), n_nodes))
    for t, ut in enumerate(u):
        h = (1 - leak) * h + leak * np.tanh(W @ h + W_in @ np.array([ut, 1.0]))
        H[t] = h
    return H
