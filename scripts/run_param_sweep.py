"""Wider search over the local-encoding reservoir settings, chosen on validation data.

Grid: Rabi frequency (0.5, 1, 2 MHz) x detuning range (0.5, 1, 2, 3 MHz) x readout window
(8 evenly spaced times up to 2, 4 or 8 us). For each setting and each Santa Fe split, the
hybrid readout is fitted on the first 80 % of the training part and scored on the last
20 % with 125 shots (mean of 3 repeats). The setting with the best mean rank over both
splits is then scored on the test parts, against the default setting (1 MHz, 1 MHz, 4 us),
with and without realistic hardware noise. Test data play no part in the choice.

Usage:
    python scripts/run_param_sweep.py --santafe data/santafe_laser.txt --out results/param_sweep.json
"""
import argparse
import ast
import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qrc_ruby import RydbergChainReservoir, fit_predict, lag_windows, nmse  # noqa: E402
from qrc_ruby.data import load_santa_fe  # noqa: E402
from qrc_ruby.noise import NoiseModel, noisy_probabilities_local  # noqa: E402

WINDOW = 8
OMEGAS, DETUNINGS, T_MAX = (0.5, 1.0, 2.0), (0.5, 1.0, 2.0, 3.0), (2.0, 4.0, 8.0)
DEFAULT = (1.0, 1.0, 4.0)
SPLITS = {"santafe_a": (1000, 1400, 1485), "santafe_b": (0, 3000, 4000)}


def make_res(cfg):
    om, de, tm = cfg
    return RydbergChainReservoir(n_atoms=WINDOW, omega_mhz=om, detuning_mhz=de,
                                 times_us=tuple(tm * np.arange(1, 9) / 8))


def _probs(args):
    cfg, windows, noise, n_draws = args
    rsv = make_res(cfg)
    if noise is None:
        return np.stack([rsv.probabilities(w) for w in windows])
    return noisy_probabilities_local(rsv, windows, noise, n_draws)


def probs(cfg, windows, noise=None, n_draws=12, workers=2):
    with ProcessPoolExecutor(workers) as ex:
        parts = ex.map(_probs, [(cfg, c, noise, n_draws) for c in np.array_split(windows, workers)])
        return np.concatenate(list(parts))


def task(x, s0, s1, s2):
    u = x / x[s0:s1].max()
    X = lag_windows(u, WINDOW)
    tr, te = np.arange(max(s0, WINDOW), s1 - 1), np.arange(s1 - 1, s2 - 1)
    return u, X, tr, te


def main(santafe_path, out, n_repeats=3):
    x = load_santa_fe(santafe_path)
    data = {k: task(x, *v) for k, v in SPLITS.items()}
    grid = list(itertools.product(OMEGAS, DETUNINGS, T_MAX))
    val = {}
    for cfg in grid:
        rsv = make_res(cfg)
        row = {}
        for name, (u, X, tr, te) in data.items():
            nf = int(len(tr) * 0.8)
            P = probs(cfg, X[tr])
            y = u[tr + 1]
            scores = []
            for k in range(n_repeats):
                Z = np.hstack([X[tr], rsv.features(P, 125, np.random.default_rng(k))])
                scores.append(nmse(y[nf:], fit_predict(Z[:nf], y[:nf], Z[nf:])[0]))
            row[name] = float(np.mean(scores))
        val[str(cfg)] = row
        print(cfg, row, flush=True)
    names = list(SPLITS)
    ranks = {c: np.mean([sorted(v[n] for v in val.values()).index(val[c][n]) for n in names]) for c in val}
    best = ast.literal_eval(min(ranks, key=ranks.get))
    print("chosen", best, "default rank", ranks[str(DEFAULT)], "chosen rank", ranks[str(best)], flush=True)
    test = {}
    for label, cfg in (("default", DEFAULT), ("chosen", best)):
        rsv = make_res(cfg)
        for name, (u, X, tr, te) in data.items():
            idx = np.concatenate([tr, te])
            n = len(tr)
            for scen, noise in (("ideal", None), ("realistic", NoiseModel())):
                P = probs(cfg, X[idx], noise)
                r = {}
                for shots in (None, 125, 1000):
                    reps = 1 if shots is None else n_repeats
                    vals = []
                    for k in range(reps):
                        F = rsv.features(P, shots, np.random.default_rng(k))
                        Z = np.hstack([X[idx], F])
                        vals.append(nmse(u[te + 1], fit_predict(Z[:n], u[tr + 1], Z[n:])[0]))
                    r["exact" if shots is None else f"shots_{shots}"] = vals if reps > 1 else vals[0]
                test[f"{label}/{name}/{scen}"] = r
                print(label, cfg, name, scen, {k: round(float(np.mean(v)), 4) for k, v in r.items()}, flush=True)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps({"validation": val, "mean_rank": {k: float(v) for k, v in ranks.items()},
                                     "chosen": best, "default": DEFAULT, "test": test}, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--santafe", default="data/santafe_laser.txt")
    ap.add_argument("--out", default="results/param_sweep.json")
    a = ap.parse_args()
    main(a.santafe, a.out)
