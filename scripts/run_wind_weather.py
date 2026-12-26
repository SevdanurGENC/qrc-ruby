"""Wind 6 h ahead with archived weather forecasts as extra inputs.

Weather: Open-Meteo historical forecast API, hourly wind speed at 100 m at six points in
Turkey's main wind regions (Balikesir, Canakkale, Izmir, Manisa, Tekirdag, Mugla),
2024-01-01 to 2026-12-25, saved as one CSV (format=csv, several locations).
For forecast origin t we use the forecast speeds valid at t + 6 h. The archive stitches
the first hours of successive model runs, so a value valid at t + 6 h may come from a run
issued after t: the results are an optimistic bound for a real 6 h-ahead forecast.

Inputs to the readout: 8 hourly lags of generation, calendar (hour of day, day of year),
and the six forecast speeds. The reservoir window (8 atoms) holds the six forecast speeds
plus generation at t and t-1, each scaled to [0, 1] on the training period.
Models: linear, linear with cubed speeds, quadratic, random tanh features (168, a
classical model of the reservoir's size), gradient boosting, and the quantum reservoir
(local encoding) without and with shot and hardware noise.

Usage:
    python scripts/run_wind_weather.py --wind data/epias.csv --weather data/open-meteo.csv \
        --out results/wind_weather.json
"""
import argparse
import io
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qrc_ruby import RydbergChainReservoir, fit_predict, lag_windows, nmse  # noqa: E402
from qrc_ruby.data import load_wind  # noqa: E402
from qrc_ruby.noise import NoiseModel, noisy_probabilities_local  # noqa: E402

H, WINDOW = 6, 8
SITES = ["Balikesir", "Canakkale", "Izmir", "Manisa", "Tekirdag", "Mugla"]


def load_weather(path):
    """Open-Meteo multi-location CSV: a location table, a blank line, then the data."""
    text = Path(path).read_text(encoding="utf-8")
    _, data = text.split("\n\n", 1)
    df = pd.read_csv(io.StringIO(data))
    df.columns = ["loc", "time", "speed"]
    wide = df.pivot(index="time", columns="loc", values="speed")
    wide.columns = [SITES[i] for i in wide.columns]
    wide.index = pd.to_datetime(wide.index).tz_localize("Europe/Istanbul")
    return wide


def _chunk(args):
    windows, cfg, noise, n_draws = args
    rsv = RydbergChainReservoir(n_atoms=WINDOW, omega_mhz=cfg[0], detuning_mhz=cfg[1],
                                times_us=tuple(cfg[2] * np.arange(1, 9) / 8))
    if noise is None:
        return np.stack([rsv.probabilities(w) for w in windows])
    return noisy_probabilities_local(rsv, windows, noise, n_draws)


def probs(windows, cfg, noise=None, n_draws=12, workers=2):
    with ProcessPoolExecutor(workers) as ex:
        parts = ex.map(_chunk, [(c, cfg, noise, n_draws) for c in np.array_split(windows, workers)])
        return np.concatenate(list(parts))


def poly2(X):
    iu = np.triu_indices(X.shape[1])
    return np.hstack([X, (X[:, :, None] * X[:, None, :])[:, iu[0], iu[1]]])


def main(wind_path, weather_path, out, n_repeats=3):
    df = load_wind(wind_path).set_index("date")
    wx = load_weather(weather_path)
    df = df.join(wx, how="left")
    print("missing forecast hours:", int(df[SITES].isna().any(axis=1).sum()), flush=True)
    df[SITES] = df[SITES].interpolate(limit_direction="both")
    w = df["wind_mwh"].to_numpy(float)
    hrs, doy = df.index.hour.to_numpy(), df.index.dayofyear.to_numpy()
    cal = np.c_[np.sin(2 * np.pi * hrs / 24), np.cos(2 * np.pi * hrs / 24),
                np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)]
    i26 = int(np.argmax(df.index.year.to_numpy() == 2026))
    s0, s1, s2 = WINDOW, i26, i26 + 1500
    u = w / w[s0:s1].max()
    X = lag_windows(u, WINDOW)
    spd = df[SITES].to_numpy(float)
    spd_ahead = np.vstack([spd[H:], np.full((H, len(SITES)), np.nan)])   # speed valid at t + 6 h
    smax = np.nanmax(spd_ahead[s0:s1], axis=0)
    v = spd_ahead / smax
    tr, te = np.arange(s0, s1 - H), np.arange(s1 - 1, s2 - H)
    ytr, yte = u[tr + H], u[te + H]
    idx = np.concatenate([tr, te])
    n = len(tr)
    base = np.hstack([X, cal, v])

    def score(Z):
        return nmse(yte, fit_predict(Z[idx][:n], ytr, Z[idx][n:])[0])

    res = {"n_train": n, "n_test": len(te), "persistence": nmse(yte, u[te]),
           "linear, lags + calendar": score(np.hstack([X, cal])),
           "linear, + forecasts": score(base),
           "linear, + cubed forecasts": score(np.hstack([base, np.minimum(v, 1) ** 3])),
           "quadratic, + forecasts": score(poly2(base))}
    from sklearn.ensemble import HistGradientBoostingRegressor
    g = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, early_stopping=True,
                                      validation_fraction=0.2, random_state=0)
    res["boosting, + forecasts"] = nmse(yte, g.fit(base[tr], ytr).predict(base[te]))
    window = np.clip(np.hstack([v, u[:, None], np.r_[0, u[:-1]][:, None]]), 0, 1)
    rf = []
    for sd in range(5):
        rng = np.random.default_rng(sd)
        Wr, br = rng.normal(0, 1, (WINDOW, 168)) * 2, rng.uniform(-1, 1, 168)
        rf.append(score(np.hstack([base, np.tanh((window - 0.5) @ Wr + br)])))
    res["random features 168, + forecasts"] = rf
    # Classical control for shot noise: probability-like (sigmoid) random features, used
    # exactly and as 125-sample binomial estimates, like a 125-shot reservoir readout.
    for label, shots in (("random sigmoid 168, exact", None), ("random sigmoid 168, 125 samples", 125)):
        vals = []
        for sd in range(5):
            rng = np.random.default_rng(sd)
            Wr, br = rng.normal(0, 1, (WINDOW, 168)) * 2, rng.uniform(-1, 1, 168)
            p = 1 / (1 + np.exp(-((window[idx] - 0.5) @ Wr + br)))
            if shots:
                p = rng.binomial(shots, p) / shots
            Z = np.hstack([base[idx], p])
            vals.append(nmse(yte, fit_predict(Z[:n], ytr, Z[n:])[0]))
        res[label] = vals
    print({k: (round(float(np.mean(v_)), 4) if not isinstance(v_, int) else v_) for k, v_ in res.items()}, flush=True)
    cfg = (0.5, 0.5, 4.0)
    rsv = RydbergChainReservoir(n_atoms=WINDOW, omega_mhz=cfg[0], detuning_mhz=cfg[1],
                                times_us=tuple(cfg[2] * np.arange(1, 9) / 8))
    for scen, noise in (("ideal", None), ("realistic", NoiseModel())):
        P = probs(window[idx], cfg, noise)
        r = {"exact": score_feats(rsv.features(P), base, idx, n, ytr, yte)}
        for shots in (125, 1000):
            r[f"shots_{shots}"] = [score_feats(rsv.features(P, shots, np.random.default_rng(k)), base, idx, n, ytr, yte)
                                   for k in range(n_repeats)]
        res[f"QRC/{scen}"] = r
        print(scen, {k: round(float(np.mean(v_)), 4) for k, v_ in r.items()}, flush=True)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=2))


def score_feats(F, base, idx, n, ytr, yte):
    Z = np.hstack([base[idx], F])
    return nmse(yte, fit_predict(Z[:n], ytr, Z[n:])[0])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--wind", default="data/epias_ruzgar_saatlik_2024_2026.csv")
    ap.add_argument("--weather", default="data/open-meteo.csv")
    ap.add_argument("--out", default="results/wind_weather.json")
    a = ap.parse_args()
    main(a.wind, a.weather, a.out)
