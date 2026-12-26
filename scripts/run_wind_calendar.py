"""Wind 6 h ahead with a longer training period and calendar inputs.

Training: all hours of 2024-2025; test: the first 1,500 hours of 2026 (as before).
Readout inputs: the last 8 hourly values, plus hour-of-day and day-of-year (sine and
cosine), plus the reservoir features. Models: linear, quadratic (all pairwise products),
echo state network (168 nodes), and the local-encoding quantum reservoir without and
with realistic hardware noise.

Usage:
    python scripts/run_wind_calendar.py --wind data/epias_ruzgar_saatlik_2024_2026.csv \
        --out results/wind_calendar.json
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qrc_ruby import RydbergChainReservoir, esn_states, fit_predict, lag_windows, nmse  # noqa: E402
from qrc_ruby.data import load_wind  # noqa: E402
from qrc_ruby.noise import NoiseModel, noisy_probabilities_local  # noqa: E402

WINDOW, H = 8, 6


def _chunk(args):
    windows, noise, n_draws = args
    return noisy_probabilities_local(RydbergChainReservoir(n_atoms=WINDOW), windows, noise, n_draws)


def probs(windows, noise, n_draws, workers=2):
    with ProcessPoolExecutor(workers) as ex:
        return np.concatenate(list(ex.map(_chunk, [(c, noise, n_draws) for c in np.array_split(windows, workers)])))


def poly2(X):
    iu = np.triu_indices(X.shape[1])
    return np.hstack([X, (X[:, :, None] * X[:, None, :])[:, iu[0], iu[1]]])


def main(wind_path, out, n_draws=12, n_repeats=3):
    df = load_wind(wind_path)
    w = df["wind_mwh"].to_numpy(float)
    hrs, doy = df["date"].dt.hour.to_numpy(), df["date"].dt.dayofyear.to_numpy()
    cal = np.c_[np.sin(2 * np.pi * hrs / 24), np.cos(2 * np.pi * hrs / 24),
                np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)]
    i26 = int(np.argmax(df["date"].dt.year.to_numpy() == 2026))
    s0, s1, s2 = WINDOW, i26, i26 + 1500
    u = w / w[s0:s1].max()
    X = lag_windows(u, WINDOW)
    tr, te = np.arange(s0, s1 - H), np.arange(s1 - 1, s2 - H)
    ytr, yte = u[tr + H], u[te + H]
    idx = np.concatenate([tr, te])
    n = len(tr)
    base = np.hstack([X, cal])

    def score(F=None):
        Z = base[idx] if F is None else np.hstack([base[idx], F])
        return nmse(yte, fit_predict(Z[:n], ytr, Z[n:])[0])

    res = {"n_train": n, "n_test": len(te), "persistence": nmse(yte, u[te]),
           "linear (8 h only)": nmse(yte, fit_predict(X[tr], ytr, X[te])[0]),
           "linear": score(), "quadratic": nmse(yte, fit_predict(poly2(base)[tr], ytr, poly2(base)[te])[0])}
    print(res, flush=True)
    esn = []
    for sd in range(5):
        best = None
        for rho in (0.8, 0.95, 1.1):
            for sin in (0.1, 0.5, 1.0):
                Hs = esn_states(u[: s2 + 1], 168, rho, sin, 1.0, seed=sd)[idx]
                Z = np.hstack([base[idx], Hs])
                nv = n // 5
                v = nmse(ytr[-nv:], fit_predict(Z[: n - nv], ytr[:-nv], Z[n - nv:n])[0])
                if best is None or v < best[0]:
                    best = (v, Hs)
        esn.append(score(best[1]))
    res["ESN168"] = esn
    print("ESN168", np.mean(esn), flush=True)
    rsv = RydbergChainReservoir(n_atoms=WINDOW)
    for scen, noise in (("ideal", NoiseModel(0, 0, 0, 0, 0, 0, 0)), ("realistic", NoiseModel())):
        P = probs(X[idx], noise, 1 if scen == "ideal" else n_draws)
        r = {"exact": score(rsv.features(P))}
        for shots in (125, 1000):
            r[f"shots_{shots}"] = [score(rsv.features(P, shots, np.random.default_rng(k))) for k in range(n_repeats)]
        res[f"QRC/{scen}"] = r
        print(scen, {k: float(np.mean(v)) for k, v in r.items()}, flush=True)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--wind", default="data/epias_ruzgar_saatlik_2024_2026.csv")
    ap.add_argument("--out", default="results/wind_calendar.json")
    a = ap.parse_args()
    main(a.wind, a.out)
