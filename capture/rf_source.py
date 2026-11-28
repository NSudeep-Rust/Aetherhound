"""RF front-end abstraction: RTL-SDR, HackRF, or a simulated source.

All backends return 1-D numpy arrays of complex64 IQ samples.
"""
from __future__ import annotations

import sys
import time

import numpy as np


class RFSource:
    """Common interface for real and simulated complex-IQ RF sources."""

    name = "base"

    def open(self) -> None:
        """Open the source and prepare it for IQ reads."""
        raise NotImplementedError

    def set_center(self, hz: float) -> None:
        """Tune the source to the requested center frequency in hertz."""
        self.center_hz = hz

    def read_iq(self, n: int) -> np.ndarray:
        """Read ``n`` complex64 IQ samples from the source."""
        raise NotImplementedError

    def close(self) -> None:
        """Release source resources; safe for subclasses without resources."""
        pass

    def __enter__(self):
        """Open the source and return it for use as a context manager."""
        self.open()
        return self

    def __exit__(self, *exc):
        """Close the source and allow any active exception to propagate."""
        self.close()
        return False


class RTLSDRBackend(RFSource):
    """RTL-SDR implementation backed by the optional ``pyrtlsdr`` package."""

    name = "rtlsdr"

    def __init__(self, index: int, center_hz: float, rate: float, gain_db: float, gain_auto: bool):
        """Configure device index, tuning, sample rate, and gain mode."""
        self.index = index
        self.center_hz = center_hz
        self.rate = rate
        self.gain_db = gain_db
        self.gain_auto = gain_auto
        self._sdr = None

    def open(self) -> None:
        """Create and configure the RTL-SDR device connection."""
        from rtlsdr import RtlSdr  # pyrtlsdr

        self._sdr = RtlSdr(device_index=self.index)
        self._sdr.sample_rate = self.rate
        self._sdr.center_freq = self.center_hz
        self._sdr.gain = "auto" if self.gain_auto else self.gain_db

    def set_center(self, hz: float) -> None:
        """Update the requested center frequency and tune an open device."""
        self.center_hz = hz
        if self._sdr is not None:
            self._sdr.center_freq = hz

    def read_iq(self, n: int) -> np.ndarray:
        """Return ``n`` samples from the open SDR as complex64 IQ."""
        if self._sdr is None:
            raise RuntimeError("source not open")
        return np.asarray(self._sdr.read_samples(n), dtype=np.complex64)

    def close(self) -> None:
        """Close the device connection if it has been opened."""
        if self._sdr is not None:
            try:
                self._sdr.close()
            finally:
                self._sdr = None


class HackRFBackend(RFSource):
    """HackRF implementation backed by the optional ``pyhackrf`` package."""

    name = "hackrf"

    def __init__(self, center_hz: float, rate: float, gain_db: float):
        """Configure center frequency, sample rate, and receiver gain."""
        self.center_hz = center_hz
        self.rate = rate
        self.gain_db = gain_db
        self._hackrf = None

    def open(self) -> None:
        """Create, configure, and start receiving from the HackRF."""
        from pyhackrf import HackRF

        self._hackrf = HackRF()
        self._hackrf.sample_rate = int(self.rate)
        self._hackrf.center_freq = int(self.center_hz)
        self._hackrf.gain = int(self.gain_db)
        self._hackrf.start_rx()

    def set_center(self, hz: float) -> None:
        """Update the requested center frequency and tune an open receiver."""
        self.center_hz = hz
        if self._hackrf is not None:
            self._hackrf.center_freq = int(hz)

    def read_iq(self, n: int) -> np.ndarray:
        """Return ``n`` samples from the active receiver as complex64 IQ."""
        if self._hackrf is None:
            raise RuntimeError("source not open")
        return np.asarray(self._hackrf.read_samples(n), dtype=np.complex64)

    def close(self) -> None:
        """Stop reception and release the HackRF if it has been opened."""
        if self._hackrf is not None:
            try:
                self._hackrf.stop_rx()
                self._hackrf.close()
            finally:
                self._hackrf = None


class SimulatedBackend(RFSource):
    """Seeded complex noise with an optional absolute-frequency burst carrier."""

    name = "simulated"

    def __init__(
        self,
        center_hz: float,
        rate: float,
        carrier_hz: float = 433.92e6,
        burst_period_s: float = 2.0,
        duty_cycle: float = 0.25,
        seed: int = 2026,
    ):
        """Set simulation parameters and initialize deterministic state.

        The carrier is injected only when enabled and inside the tuned sample
        window. Reopening resets both the random generator and sample clock.
        """
        self.center_hz = center_hz
        self.rate = rate
        self.carrier_hz = carrier_hz
        self.burst_period_s = burst_period_s
        self.duty_cycle = duty_cycle
        self._seed = seed
        self._rng = np.random.default_rng(seed)
        self._n = 0
        self.inject_carrier = False

    def open(self) -> None:
        """Reset the deterministic noise generator and sample position."""
        self._n = 0
        self._rng = np.random.default_rng(self._seed)

    def set_center(self, hz: float) -> None:
        """Retune the simulated sample window to ``hz``."""
        self.center_hz = hz

    def read_iq(self, n: int) -> np.ndarray:
        """Generate ``n`` complex64 noise samples and any active carrier."""
        noise = (self._rng.normal(0, 0.5, n) + 1j * self._rng.normal(0, 0.5, n)).astype(np.complex64)

        offset = self.carrier_hz - self.center_hz
        if self.inject_carrier and abs(offset) < self.rate / 2:
            t = (np.arange(n) + self._n) / self.rate
            on = (np.mod(t, self.burst_period_s) < self.burst_period_s * self.duty_cycle)
            noise += (0.35 * on * np.exp(2j * np.pi * offset * t)).astype(np.complex64)

        self._n += n
        return noise


def open_rf_source(cfg) -> RFSource:
    """Open the configured RF backend and return its source.

    ``auto`` tries RTL-SDR, HackRF, then simulation. An explicitly selected
    real backend raises ``RuntimeError`` with collected errors if unavailable.
    """
    choice = cfg.backend
    order = ["rtlsdr", "hackrf", "simulated"] if choice == "auto" else [choice]

    errors: list[str] = []
    for name in order:
        if name == "rtlsdr":
            src = RTLSDRBackend(
                cfg.device_index, cfg.center_hz, cfg.sample_rate_hz, cfg.gain_db, cfg.gain_auto
            )
        elif name == "hackrf":
            src = HackRFBackend(cfg.center_hz, cfg.sample_rate_hz, cfg.gain_db)
        elif name == "simulated":
            return SimulatedBackend(
                cfg.center_hz,
                cfg.sample_rate_hz,
                carrier_hz=cfg.simulated_carrier_hz,
                burst_period_s=cfg.simulated_burst_period_s,
                duty_cycle=cfg.simulated_duty_cycle,
                seed=cfg.simulated_seed,
            )
        else:
            errors.append(f"unknown backend {name!r}")
            continue

        try:
            src.open()
            return src
        except Exception as exc:  # missing lib, no device, busy
            errors.append(f"{name}: {exc}")
            print(f"[!] RF backend {name} unavailable: {exc}", file=sys.stderr)

    raise RuntimeError("no RF source available: " + "; ".join(errors))
