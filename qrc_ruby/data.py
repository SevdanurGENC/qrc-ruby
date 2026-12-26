"""Loaders for the two real time series used in the project."""
import urllib.request
from pathlib import Path

import numpy as np

SANTA_FE_URL = ("https://raw.githubusercontent.com/MaterialMan/CHARC/master/"
                "Support%20files/other/Datasets/laser.txt")


def load_santa_fe(path="data/santafe_laser.txt", download=True):
    """Santa Fe laser series A (10,093 points). Downloads a copy if missing."""
    p = Path(path)
    if not p.exists():
        if not download:
            raise FileNotFoundError(p)
        p.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(SANTA_FE_URL, p)
    return np.array([float(v) for v in p.read_text().split()])


WEATHER_SITES = {"Balikesir": (39.65, 27.88), "Canakkale": (40.15, 26.41), "Izmir": (38.80, 26.97),
                 "Manisa": (39.10, 27.60), "Tekirdag": (40.98, 27.51), "Mugla": (37.22, 27.80)}


def weather_url(start="2024-01-01", end="2026-12-25"):
    """Open-Meteo historical forecast request: 100 m wind speed at the six sites, one CSV."""
    lats = ",".join(f"{v[0]:.2f}" for v in WEATHER_SITES.values())
    lons = ",".join(f"{v[1]:.2f}" for v in WEATHER_SITES.values())
    return ("https://historical-forecast-api.open-meteo.com/v1/forecast?"
            f"latitude={lats}&longitude={lons}&start_date={start}&end_date={end}"
            "&hourly=wind_speed_100m&wind_speed_unit=ms&timezone=Europe%2FIstanbul&format=csv")


def load_weather(path="data/open-meteo-wind100m.csv", download=True):
    """Hourly 100 m wind-speed forecasts (m/s), one column per site, indexed by local time.

    The file is Open-Meteo's multi-location CSV: a table of locations, a blank line, then
    the data. Downloads it if missing (Open-Meteo has a daily request limit per address;
    if it is reached, open weather_url() in a browser and save the file at `path`).
    """
    import io
    import pandas as pd
    p = Path(path)
    if not p.exists():
        if not download:
            raise FileNotFoundError(p)
        p.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(weather_url(), p)
    _, data = p.read_text(encoding="utf-8").split("\n\n", 1)
    df = pd.read_csv(io.StringIO(data))
    df.columns = ["loc", "time", "speed"]
    wide = df.pivot(index="time", columns="loc", values="speed")
    wide.columns = [list(WEATHER_SITES)[i] for i in wide.columns]
    wide.index = pd.to_datetime(wide.index).tz_localize("Europe/Istanbul")
    return wide


def load_wind(path="data/epias_ruzgar_saatlik_2024_2026.csv"):
    """Hourly wind generation of Turkiye (MWh) from the EPIAS Transparency Platform.

    Export the 'Real-time generation' (Gercek Zamanli Uretim) data with a free
    account at https://seffaflik.epias.com.tr and save a CSV with columns
    date,wind_mwh. The raw data are not redistributed in this repository.
    """
    import pandas as pd
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"], utc=True).dt.tz_convert("Europe/Istanbul")
    return df.sort_values("date").reset_index(drop=True)
