"""Forecast error of the quantum reservoir under hardware-like noise.

For each task and encoding (local / global), the hybrid readout (raw inputs + reservoir
features) is trained and tested on features from three noise scenarios: shot noise only
("ideal"), a realistic NoiseModel(), and a pessimistic one (all rates doubled). Each is
scored without shot noise and with 125 and 1000 shots per input and evolution time.

Usage:
    python scripts/run_noise_study.py --santafe data/santafe_laser.txt \
        --wind data/epias_ruzgar_saatlik_2024_2026.csv --out results/noise_study.json
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qrc_ruby import GlobalEncodingReservoir, RydbergChainReservoir, fit_predict, lag_windows, nmse  # noqa: E402
from qrc_ruby.data import load_santa_fe, load_wind  # noqa: E402
from qrc_ruby.noise import NoiseModel, noisy_probabilities_global, noisy_probabilities_local  # noqa: E402

WINDOW = 8
SCENARIOS = {"ideal": NoiseModel(0, 0, 0, 0, 0, 0, 0), "realistic": NoiseModel(), "pessimistic": NoiseModel().scaled(2)}
SHOTS = (125, 1000)


def tasks(santafe_path, wind_path):
    x = load_santa_fe(santafe_path)
    df = load_wind(wind_path)
    w = df["wind_mwh"].to_numpy(float)
    i26 = int(np.argmax(df["date"].dt.year.to_numpy() == 2026))
    return {"santafe_a": (x, 1000, 1400, 1485, 1), "santafe_b": (x, 0, 3000, 4000, 1),
            "wind_6h": (w, i26 - 3000, i26, i26 + 1500, 6)}


def global_reservoir(task):
    """Settings chosen on validation data (see README, 'Global encoding')."""
    if task.startswith("santafe"):
        return GlobalEncodingReservoir(seed=11, segment_us=0.25, detuning_mhz=1.0)
    return GlobalEncodingReservoir(positions_um=np.arange(WINDOW) * 6.0, segment_us=0.5, detuning_mhz=2.0)


def _local_chunk(args):
    windows, noise, n_draws = args
    return noisy_probabilities_local(RydbergChainReservoir(n_atoms=WINDOW), windows, noise, n_draws)


def probabilities(task, encoding, windows, noise, n_draws, workers):
    if encoding == "global":
        return noisy_probabilities_global(global_reservoir(task), windows, noise, n_draws)
    chunks = np.array_split(windows, workers)
    with ProcessPoolExecutor(workers) as ex:
        return np.concatenate(list(ex.map(_local_chunk, [(c, noise, n_draws) for c in chunks])))


def run(santafe_path, wind_path, n_draws=12, n_repeats=3, workers=2):
    out = {}
    for name, (s, s0, s1, s2, h) in tasks(santafe_path, wind_path).items():
        u = s / s[s0:s1].max()
        X = lag_windows(u, WINDOW)
        tr = np.arange(max(s0, WINDOW), s1 - h)
        te = np.arange(s1 - 1, s2 - h)
        y_tr, y_te = u[tr + h], u[te + h]
        idx = np.concatenate([tr, te])
        n = len(tr)
        res = {"n_train": n, "n_test": len(te), "linear": nmse(y_te, fit_predict(X[tr], y_tr, X[te])[0])}
        for enc in ("local", "global"):
            rsv = RydbergChainReservoir(n_atoms=WINDOW) if enc == "local" else global_reservoir(name)
            for scen, noise in SCENARIOS.items():
                P = probabilities(name, enc, X[idx], noise, 1 if scen == "ideal" else n_draws, workers)

                def score(F):
                    Z = np.hstack([X[idx], F])
                    return nmse(y_te, fit_predict(Z[:n], y_tr, Z[n:])[0])

                r = {"exact": score(rsv.features(P))}
                for shots in SHOTS:
                    r[f"shots_{shots}"] = [score(rsv.features(P, shots, np.random.default_rng(k)))
                                           for k in range(n_repeats)]
                res[f"{enc}/{scen}"] = r
                print(name, enc, scen, {k: round(float(np.mean(v)), 4) for k, v in r.items()}, flush=True)
        out[name] = res
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--santafe", default="data/santafe_laser.txt")
    ap.add_argument("--wind", default="data/epias_ruzgar_saatlik_2024_2026.csv")
    ap.add_argument("--draws", type=int, default=12)
    ap.add_argument("--out", default="results/noise_study.json")
    a = ap.parse_args()
    result = run(a.santafe, a.wind, a.draws)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"draws": a.draws, "scenarios": {k: vars(v) for k, v in SCENARIOS.items()},
                                       "results": result}, indent=2))
