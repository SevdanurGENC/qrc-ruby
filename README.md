# qrc-ruby

Quantum reservoir computing (QRC) on neutral-atom arrays for time-series forecasting, prepared for the EuroHPC JU Quantum Access Pilot on the **Ruby** neutral-atom simulator.

The reservoir is a chain of 8 Rydberg atoms. Each input window of 8 values sets the local detuning of one atom; the chain evolves for 0.5–4 µs and is measured. Single-atom and near-neighbour pair excitation probabilities are the features of a classical ridge-regression readout. The reservoir is re-initialised for every input (single-step QRC), so memory comes from the input window.

## Tasks

| Task | Data | Horizon |
| --- | --- | --- |
| Santa Fe laser | Far-infrared laser intensity, chaotic regime (series A, 10,093 points) | 1 step |
| Wind power | Hourly wind generation of Türkiye, EPİAŞ Transparency Platform, 2024–2026 | 6 h |

## Emulator results (exact state-vector simulation)

Test NMSE. Every model uses the same readout: ridge regression on the 8 raw inputs plus the reservoir features. Shot rows are means of 3 sampling repeats; ESN rows means of 5 seeds.

| Model | Santa Fe A (399 / 85) | Santa Fe B (2,991 / 1,000) | Wind 6 h (2,994 / 1,495) |
| --- | --- | --- | --- |
| Linear only | 0.098 | 0.20 | 0.222 |
| + Quantum reservoir, 100 shots | 0.063 | 0.074 | 0.241 |
| + Quantum reservoir, 1,000 shots | 0.032 | 0.035 | 0.239 |
| + Quantum reservoir, exact | 0.014 | 0.014 | 0.281 |
| + ESN, 24 nodes | 0.0068 | 0.013 | 0.224 |
| + ESN, 168 nodes | 0.0006 | 0.0036 | 0.239 |

The quantum reservoir clearly improves on a linear model for the laser series, and the gain persists at realistic shot counts. Classical echo state networks of matched size remain better, and on wind 6 h ahead no model beats the linear baseline. The aim of the hardware runs is a measured result, not a claim of quantum advantage.

## Install and run

```bash
pip install -r requirements.txt
python scripts/run_benchmarks.py --tasks santafe_a              # about 10 s
python scripts/run_benchmarks.py --tasks santafe_a santafe_b wind_6h
```

The Santa Fe series is downloaded automatically on first use. The wind data are not redistributed here: export **Gerçek Zamanlı Üretim** (real-time generation) with a free account at <https://seffaflik.epias.com.tr>, and save `data/epias_ruzgar_saatlik_2024_2026.csv` with columns `date,wind_mwh`.

## Layout

- `qrc_ruby/reservoir.py`: exact emulator of the Rydberg-chain reservoir, with shot sampling; `GlobalEncodingReservoir` writes the input window in time through a global detuning (no local addressing needed)
- `qrc_ruby/baselines.py`: ridge readout, NMSE, lag windows, echo state network
- `qrc_ruby/data.py`: data loaders
- `scripts/run_benchmarks.py`: reproduces the table above
- `qrc_ruby/pulser_backend.py`: the same reservoir as Pulser sequences (local detuning via a detuning map)
- `scripts/validate_pulser.py`: checks Pulser against our emulator (largest difference in atom and pair excitations about 2e-3)

## Global encoding (no local addressing)

If the device has no site-resolved detuning, the 8 input values are applied one after another as segments of a global detuning (0.25 µs each) on an irregularly spaced chain. In exact emulation with the same readout, this gave test NMSE 0.0010 on Santa Fe A and 0.0092 on Santa Fe B, against 0.0144 and 0.0141 for local encoding. These are noiseless results; the settings were chosen on Santa Fe A, and shot noise and the wind task are still to be tested.

## Planned

- Ported to [Pulser](https://github.com/pasqal-io/Pulser) on a mock device with local detuning; still to do: Ruby's device specification, and the global encoding in Pulser
- Parallel chains in one register; 8 evolution times × 125 shots per input (better than 2 times × 500 shots at the same budget in emulation)
- Hardware runs, shot sweep, comparison with the Aquila experiment (Kornjača et al. 2024, arXiv:2407.02553)

## Licence

MIT, see `LICENSE`.
