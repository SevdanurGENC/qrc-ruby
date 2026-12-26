"""Reproduce the emulator benchmarks: linear vs linear+quantum reservoir vs linear+ESN.

Usage:
    python scripts/run_benchmarks.py --tasks santafe_a santafe_b wind_6h --shots 100 300 1000 3000
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qrc_ruby import RydbergChainReservoir, nmse, lag_windows, fit_predict, esn_states, Ridge  # noqa: E402
from qrc_ruby.baselines import RIDGE_GRID  # noqa: E402
from qrc_ruby.data import load_santa_fe, load_wind  # noqa: E402

WINDOW = 8


def make_task(name):
    """Return (series, train_start, train_end, test_end, horizon)."""
    if name.startswith("santafe"):
        x = load_santa_fe()
        return (x, 1000, 1400, 1485, 1) if name == "santafe_a" else (x, 0, 3000, 4000, 1)
    if name == "wind_6h":
        df = load_wind()
        w = df["wind_mwh"].to_numpy(float)
        i26 = int(np.argmax(df["date"].dt.year.to_numpy() == 2026))
        return w, i26 - 3000, i26, i26 + 1500, 6
    raise ValueError(name)


def tune_esn(u, X_lin, tr, y_tr, n_nodes):
    best = (np.inf, None)
    for rho in (0.8, 0.95, 1.1):
        for sin in (0.1, 0.5, 1.0):
            for leak in (0.3, 1.0):
                H = esn_states(u, n_nodes, rho, sin, leak, seed=0)
                F = np.hstack([X_lin[tr], H[tr]])
                nv = len(tr) // 5
                err = min(nmse(y_tr[-nv:], Ridge(a).fit(F[:-nv], y_tr[:-nv]).predict(F[-nv:]))
                          for a in RIDGE_GRID)
                if err < best[0]:
                    best = (err, (rho, sin, leak))
    return best[1]


def run(name, shots_list, n_repeats=3, n_seeds=5):
    s, s0, s1, s2, h = make_task(name)
    u = s / s[s0:s1].max()                      # scale by the training maximum only
    X = lag_windows(u, WINDOW)
    tr = np.arange(max(s0, WINDOW), s1 - h)     # forecast origins
    te = np.arange(s1 - 1, s2 - h)
    y_tr, y_te = u[tr + h], u[te + h]
    res = {"task": name, "n_train": len(tr), "n_test": len(te), "persistence": nmse(y_te, u[te])}
    res["linear"] = nmse(y_te, fit_predict(X[tr], y_tr, X[te])[0])

    qrc = RydbergChainReservoir(n_atoms=WINDOW)
    idx = np.concatenate([tr, te])
    probs = np.stack([qrc.probabilities(X[t]) for t in idx])
    n = len(tr)

    def score(F):
        return nmse(y_te, fit_predict(np.hstack([X[idx], F])[:n], y_tr, np.hstack([X[idx], F])[n:])[0])

    res["lin+QRC_exact"] = score(qrc.features(probs))
    for shots in shots_list:
        res[f"lin+QRC_{shots}"] = [score(qrc.features(probs, shots, np.random.default_rng(r)))
                                   for r in range(n_repeats)]
    for n_nodes in (24, qrc.n_features):
        params = tune_esn(u[: s2 + 1], X, tr, y_tr, n_nodes)
        res[f"lin+ESN{n_nodes}"] = [score(esn_states(u[: s2 + 1], n_nodes, *params, seed=sd)[idx])
                                    for sd in range(n_seeds)]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["santafe_a"])
    ap.add_argument("--shots", nargs="+", type=int, default=[100, 300, 1000, 3000])
    ap.add_argument("--out", default="results/benchmarks.json")
    args = ap.parse_args()
    results = [run(t, args.shots) for t in args.tasks]
    for r in results:
        print(f"\n{r['task']}: train {r['n_train']}, test {r['n_test']}")
        for k, v in r.items():
            if k in ("task", "n_train", "n_test"):
                continue
            print(f"  {k:18s} {np.mean(v):.4f}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
