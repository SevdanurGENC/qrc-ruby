"""Quantum reservoir computing on neutral-atom arrays for time-series forecasting."""
from .reservoir import RydbergChainReservoir
from .baselines import nmse, lag_windows, Ridge, fit_predict, esn_states

__version__ = "0.1.0"
