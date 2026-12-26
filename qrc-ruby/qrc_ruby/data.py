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
