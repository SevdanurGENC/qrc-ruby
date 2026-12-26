"""Pulser version of the single-step Rydberg-chain reservoir.

Local detuning Delta_i = dmax * (2 x_i - 1) is written as a global detuning of +dmax
plus a detuning-map (DMM) channel of -2 dmax weighted by w_i = 1 - x_i, because
Pulser's DMM only applies non-positive detuning with weights in [0, 1].

Note: Pulser's AnalogDevice (Rydberg level 60, the same C6 as our emulator) has no
DMM channel. Whether the target hardware supports local detuning must be confirmed;
otherwise a global-detuning encoding is needed.
"""
import dataclasses

import numpy as np
from pulser import Pulse, Register, Sequence
from pulser.devices import MockDevice
from pulser.waveforms import ConstantWaveform


def make_device(rydberg_level=60):
    """A mock device with DMM support and the Rydberg level of our emulator."""
    return dataclasses.replace(MockDevice, rydberg_level=rydberg_level)


def chain_register(n_atoms=8, spacing_um=6.0):
    return Register.from_coordinates([(i * spacing_um, 0.0) for i in range(n_atoms)], prefix="q")


def reservoir_sequence(x_window, duration_ns, register, device,
                       omega_mhz=1.0, detuning_mhz=1.0):
    """Sequence for one input window (values in [0, 1]) and one evolution time."""
    x = np.clip(np.asarray(x_window, float), 0, 1)
    omega, dmax = 2 * np.pi * omega_mhz, 2 * np.pi * detuning_mhz
    seq = Sequence(register, device)
    seq.declare_channel("rg", "rydberg_global")
    dmap = register.define_detuning_map({q: float(1 - xi) for q, xi in zip(register.qubit_ids, x)})
    seq.config_detuning_map(dmap, "dmm_0")
    seq.add_dmm_detuning(ConstantWaveform(duration_ns, -2 * dmax), "dmm_0")
    seq.add(Pulse.ConstantPulse(duration_ns, omega, dmax, 0.0), "rg", protocol="no-delay")
    return seq


def rydberg_occupations(n_atoms):
    """Occupation table for Pulser's basis order (|r> = basis 0, |g> = basis 1)."""
    return 1 - np.array([[int(b) for b in format(k, f"0{n_atoms}b")] for k in range(2 ** n_atoms)])


def emulate_probabilities(seq):
    """Exact basis-state probabilities at the end of the sequence (QutipEmulator)."""
    from pulser_simulation import QutipEmulator
    psi = QutipEmulator.from_sequence(seq).run().get_final_state().full().ravel()
    return np.abs(psi) ** 2
