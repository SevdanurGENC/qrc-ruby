"""Fetch the public data into data/ (run from the repository root).

    python scripts/download_data.py

- Santa Fe laser series A: downloaded from a public copy.
- Open-Meteo wind-speed forecasts: downloaded as one CSV. Open-Meteo limits requests per
  address per day; if the download is refused, open the printed address in a browser and
  save the file as data/open-meteo-wind100m.csv.
- EPIAS wind generation: cannot be downloaded automatically (free account needed); the
  steps are printed below.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qrc_ruby.data import load_santa_fe, load_weather, weather_url  # noqa: E402

EPIAS_STEPS = """EPIAS wind generation (data/epias_ruzgar_saatlik_2024_2026.csv):
  1. Sign in at https://seffaflik.epias.com.tr (free account).
  2. Electricity > Generation > Real-time generation; period 2024-01-01 to 2026-12-25; export.
  3. Keep the date-time column and the wind column; save as CSV with the header
     date,wind_mwh  (date with its UTC offset, e.g. 2024-01-01T00:00:00+03:00)."""


def main():
    x = load_santa_fe()
    print(f"Santa Fe laser series: {len(x)} points -> data/santafe_laser.txt")
    try:
        wx = load_weather()
        print(f"Open-Meteo forecasts: {wx.shape[0]} hours x {wx.shape[1]} sites -> data/open-meteo-wind100m.csv")
    except Exception as e:  # daily limit reached or no network
        print(f"Open-Meteo download failed ({type(e).__name__}: {e}).")
        print("Open this address in a browser and save it as data/open-meteo-wind100m.csv:")
        print(weather_url())
    if Path("data/epias_ruzgar_saatlik_2024_2026.csv").exists():
        print("EPIAS wind generation: found.")
    else:
        print(EPIAS_STEPS)


if __name__ == "__main__":
    main()
