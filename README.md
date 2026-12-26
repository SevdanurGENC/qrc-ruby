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
pip install .[all]                       # or: pip install -r requirements.txt (exact versions used)
python scripts/download_data.py          # Santa Fe and Open-Meteo data; prints the EPIAS steps
pytest                                   # 15 tests, about 10 s (Pulser tests skip without Pulser)
python scripts/run_benchmarks.py --tasks santafe_a              # about 10 s
python scripts/run_benchmarks.py --tasks santafe_a santafe_b wind_6h
```

Data:

- **Santa Fe laser series**: downloaded automatically.
- **Open-Meteo forecasts**: downloaded by `scripts/download_data.py`. Open-Meteo limits requests per address per day; if it refuses, open the printed address in a browser and save the file as `data/open-meteo-wind100m.csv`.
- **EPIAS wind generation**: not redistributed. Export **Gerçek Zamanlı Üretim** (real-time generation) with a free account at <https://seffaflik.epias.com.tr>, and save `data/epias_ruzgar_saatlik_2024_2026.csv` with columns `date,wind_mwh`.

Results were produced with Python 3.13, NumPy 2.5.3, pandas 3.0.5, Pulser 1.10.3, QuTiP 5.4.0 and scikit-learn 1.9.1.

## Layout

- `qrc_ruby/reservoir.py`: exact emulator of the Rydberg-chain reservoir, with shot sampling; `GlobalEncodingReservoir` writes the input window in time through a global detuning (no local addressing needed)
- `qrc_ruby/baselines.py`: ridge readout, NMSE, lag windows, echo state network
- `qrc_ruby/data.py`: data loaders (Santa Fe, EPIAS wind, Open-Meteo forecasts)
- `scripts/download_data.py`: fetches the public data
- `tests/`: unit tests, including checks against Pulser; run on every push by GitHub Actions
- `scripts/run_benchmarks.py`: reproduces the table above
- `qrc_ruby/pulser_backend.py`: the same reservoir as Pulser sequences: local encoding via a detuning map, and global encoding on Pulser's `AnalogDevice` (`global_encoding_sequence`)
- `qrc_ruby/noise.py`, `scripts/validate_noise.py`, `scripts/run_noise_study.py`: hardware-like noise model, its check against Pulser, and the noise study
- `scripts/run_wind_calendar.py`, `scripts/run_wind_weather.py`, `scripts/run_param_sweep.py`: wind with calendar inputs; wind with weather forecasts; parameter search
- `scripts/validate_pulser.py`: checks Pulser against our emulator for both encodings (largest difference in atom and pair excitations: 2.4e-3 local, 1.2e-3 global)

## Global encoding (no local addressing)

If the device has no site-resolved detuning, the 8 input values are applied one after another as segments of a global detuning on an irregularly spaced chain, which then evolves freely and is read out at 8 times. Settings (geometry, segment length, detuning range; 12 candidates) were chosen on validation data for each task. Test NMSE with the hybrid readout:

| Task | Encoding | No shot noise | 100 shots | 300 shots | 1000 shots |
|---|---|---|---|---|---|
| Santa Fe A | local | 0.0144 | 0.063 | 0.048 | 0.032 |
| Santa Fe A | global | 0.0020 | 0.077 | 0.050 | 0.023 |
| Santa Fe B | local | 0.0141 | 0.074 | 0.051 | 0.035 |
| Santa Fe B | global | 0.0084 | 0.089 | 0.063 | 0.040 |
| Wind 6 h | local | 0.281 | 0.241 | 0.248 | 0.239 |
| Wind 6 h | global | 0.223 | 0.238 | 0.234 | 0.229 |

Global encoding is clearly better without shot noise, but with 100 to 1000 shots it is on a par with, or slightly worse than, local encoding. It is a workable fallback if Ruby has no local addressing. In Pulser the segments must be multiples of the 4 ns clock, so we use 252 ns.

## Hardware-like noise

`qrc_ruby/noise.py` adds shot-to-shot hardware noise to the emulator: Rabi amplitude error, per-atom Doppler detuning, 3D position error, missing atoms (taken out of the dynamics) and readout errors. `scripts/validate_noise.py` checks each source against Pulser's own noise model: for all single and pair observables the difference stays within 2.6 standard errors of Pulser's sampling error. `scripts/run_noise_study.py` reruns the tasks with it.

Realistic scenario (Pulser's defaults and common literature values, not Ruby's calibration): 5 % amplitude, 0.0955 MHz Doppler (50 µK), 0.1 µm in-plane and 0.52 µm out-of-plane position, 0.5 % missing atoms, 1 % false positive, 5 % false negative; pessimistic: all doubled. Test NMSE at 125 shots (3 repeats):

| Task | Encoding | Shots only | Realistic | Pessimistic | Linear |
|---|---|---|---|---|---|
| Santa Fe A | local | 0.063 | 0.060 | 0.091 | 0.098 |
| Santa Fe A | global | 0.066 | 0.093 | 0.129 | 0.098 |
| Santa Fe B | local | 0.068 | 0.081 | 0.101 | 0.201 |
| Santa Fe B | global | 0.085 | 0.132 | 0.151 | 0.201 |
| Wind 6 h | local | 0.239 | 0.236 | 0.238 | 0.222 |
| Wind 6 h | global | 0.237 | 0.239 | 0.239 | 0.222 |

Local encoding loses at most 20 % under realistic noise and stays well ahead of the linear model on the laser series; global encoding loses 42 to 55 % and needs more shots.

## Wind with calendar inputs

`scripts/run_wind_calendar.py`: trained on all of 2024-2025 with hour-of-day and day-of-year inputs. Test NMSE: linear 0.219, quadratic 0.206, ESN (168 nodes) 0.223, QRC exact 0.215, QRC 125 shots 0.225, QRC realistic noise 125 shots 0.223. No reservoir improves on the linear model here.

## Wind with weather forecasts

`scripts/run_wind_weather.py` adds archived forecasts of the 100 m wind speed at six points (Balikesir, Canakkale, Izmir, Manisa, Tekirdag, Mugla) from the [Open-Meteo](https://open-meteo.com) historical forecast API, valid 6 h ahead. Download them as one CSV with

`https://historical-forecast-api.open-meteo.com/v1/forecast?latitude=39.65,40.15,38.80,39.10,40.98,37.22&longitude=27.88,26.41,26.97,27.60,27.51,27.80&start_date=2024-01-01&end_date=2026-12-25&hourly=wind_speed_100m&wind_speed_unit=ms&timezone=Europe%2FIstanbul&format=csv`

The archive joins the first hours of successive model runs, so these results are an optimistic bound. Test NMSE: linear with forecasts 0.181, linear with cubed speeds 0.158, quadratic 0.159, QRC 125 shots 0.167 (also under realistic noise), QRC exact 0.220, classical random sigmoid features with 125-sample estimates 0.169. The reservoir's gain over the linear model comes from sampling noise acting as a regulariser, which classical random features reproduce.

## Parameter search

`scripts/run_param_sweep.py`: 36 local-encoding settings (Rabi 0.5/1/2 MHz, detuning 0.5/1/2/3 MHz, readout up to 2/4/8 µs), chosen on validation data at 125 shots. Chosen: 0.5 MHz, 0.5 MHz, 4 µs. Test NMSE at 125 shots under realistic noise: 0.059 (A) and 0.076 (B), against 0.060 and 0.081 for the default setting.

## Planned

- Ported to [Pulser](https://github.com/pasqal-io/Pulser): local encoding on a mock device with local detuning, global encoding on `AnalogDevice` (layout requirement lifted for emulation); still to do: Ruby's device specification and trap layout
- Parallel chains in one register; 8 evolution times × 125 shots per input (better than 2 times × 500 shots at the same budget in emulation)
- Hardware runs, shot sweep, comparison with the Aquila experiment (Kornjača et al. 2024, arXiv:2407.02553)

## Licence

MIT, see `LICENSE`.
