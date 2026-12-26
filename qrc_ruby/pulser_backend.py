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


def global_encoding_sequence(x_window, readout_ns, register, device=None, segment_ns=252,
                             omega_mhz=1.0, detuning_mhz=1.0):
    """Global encoding, no local addressing: each value sets the global detuning for one
    segment (oldest first), then the chain evolves at zero detuning for `readout_ns`.

    Segment and readout durations should be multiples of the channel clock (4 ns).
    The default device is Pulser's AnalogDevice. Real hardware needs the register to be
    built from a trap layout; for emulation we lift that requirement.
    """
    if device is None:
        from pulser.devices import AnalogDevice
        device = dataclasses.replace(AnalogDevice, requires_layout=False)
    omega, dmax = 2 * np.pi * omega_mhz, 2 * np.pi * detuning_mhz
    seq = Sequence(register, device)
    seq.declare_channel("rg", "rydberg_global")
    for xv in np.clip(np.asarray(x_window, float), 0, 1):
        seq.add(Pulse.ConstantPulse(segment_ns, omega, dmax * (2 * xv - 1), 0.0), "rg")
    if readout_ns > 0:
        seq.add(Pulse.ConstantPulse(readout_ns, omega, 0.0, 0.0), "rg")
    return seq


def irregular_chain_register(n_atoms=8, seed=11, low_um=5.5, high_um=7.5):
    """Irregular chain used with the global encoding, centred on the origin."""
    gaps = np.random.default_rng(seed).uniform(low_um, high_um, n_atoms - 1)
    pos = np.concatenate([[0.0], np.cumsum(gaps)])
    return Register.from_coordinates([(p - pos.mean(), 0.0) for p in pos], prefix="q"), pos


def rydberg_occupations(n_atoms):
    """Occupation table for Pulser's basis order (|r> = basis 0, |g> = basis 1)."""
    return 1 - np.array([[int(b) for b in format(k, f"0{n_atoms}b")] for k in range(2 ** n_atoms)])


def emulate_probabilities(seq):
    """Exact basis-state probabilities at the end of the sequence (QutipEmulator)."""
    from pulser_simulation import QutipEmulator
    psi = QutipEmulator.from_sequence(seq).run().get_final_state().full().ravel()
    return np.abs(psi) ** 2
