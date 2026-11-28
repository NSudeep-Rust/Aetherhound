"""Central config loader. Parses config.toml once and exposes typed sections."""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_PATH = Path(__file__).resolve().parent / "config.toml"


@dataclass
class AudioCfg:
    """Audio input format and callback settings."""

    device: int = -1
    rate: int = 48000
    blocksize: int = 1024
    channels: int = 1


@dataclass
class BandCfg:
    """Audio passband and mains-notch filter settings."""

    lo_hz: float = 20.0
    hi_hz: float = 22000.0
    notch_base_hz: float = 50.0
    notch_harmonics: int = 8
    notch_q: float = 30.0


@dataclass
class DspCfg:
    """FFT and patch dimensions used by the audio DSP pipeline."""

    nfft: int = 512
    hop: int = 32
    patch: int = 64
    feature_transform: str = "log1p_ref_v1"


@dataclass
class DetectCfg:
    """Audio detector thresholds, timing, and calibration settings."""

    threshold_file: str = "models/threshold.txt"
    tone_threshold_file: str = "models/tone_threshold.txt"
    tone_min_hz: float = 200.0
    tone_max_hz: float = 18_000.0
    tone_window_bins: int = 17
    # A tone only arms the guard once it has toggled on/off at least
    # tone_keying_min_bursts times within the last tone_keying_window_patches
    # patches, at a frequency stable to within tone_keying_freq_tolerance_hz.
    # This is what tells a keyed covert carrier apart from a steady tone
    # (fan hum, a missed mains harmonic) or an isolated noise blip, both of
    # which only ever produce a single burst. See dsp/keying.py.
    tone_keying_window_patches: int = 150
    tone_keying_min_bursts: int = 2
    tone_keying_freq_tolerance_hz: float = 200.0
    armed_frames: int = 2
    clear_frames: int = 4
    hold_s: float = 1.5
    clear_ratio: float = 0.7
    silence_rms: float = 1e-6
    # Calibration writes the operational trip point directly.  Keeping this at
    # one prevents undocumented, stacked safety factors at inference time.
    threat_margin: float = 1.0
    sensor_loss_s: float = 5.0
    stream_warmup_s: float = 0.05
    calibration_quantile: float = 0.99
    calibration_headroom: float = 1.05


@dataclass
class LogCfg:
    """Persistent event-log location."""

    db: str = "events.db"


@dataclass
class RFCfg:
    """RF source, spectrum, baseline, and confirmation settings."""

    enabled: bool = False
    backend: str = "auto"
    device_index: int = 0
    center_hz: float = 100e6
    sample_rate_hz: float = 2.4e6
    gain_db: float = 28.0
    gain_auto: bool = False
    nfft: int = 2048
    frames_per_spectrum: int = 4
    baseline_path: str = "models/rf_baseline.npz"
    z_threshold: float = 6.0
    min_bins_over: int = 3
    peak_search_lo_hz: float = 300e3
    peak_search_hi_hz: float = 800e3
    # M-of-N confirmation: arm THREAT_DETECTED once rf_armed_frames hits land
    # within the last rf_window_frames sweeps, rather than requiring them to
    # be consecutive. A duty-cycled/bursty carrier is not guaranteed to show
    # up on every sweep, so a strict "N in a row" rule can leave it stuck in
    # ARMED forever; counting hits within a trailing window does not.
    rf_armed_frames: int = 3
    rf_window_frames: int = 10
    rf_clear_frames: int = 15
    band_plan: list = field(default_factory=lambda: [[400e6, 470e6]])
    simulated_carrier_hz: float = 433.92e6
    simulated_burst_period_s: float = 2.0
    simulated_duty_cycle: float = 0.25
    simulated_seed: int = 2026


@dataclass
class WaterfallCfg:
    """Dimensions and dB limits for spectrum waterfall displays."""

    width: int = 108
    height: int = 26
    floor_db: float = -85.0
    ceil_db: float = -25.0


@dataclass
class UICfg:
    """Terminal refresh and alert-sound settings."""

    refresh_hz: int = 30
    buzzer: bool = True
    buzzer_hz: float = 2200.0
    buzzer_cooldown_s: float = 2.0


@dataclass
class SweepCfg:
    """Frequency coverage and retune settings for wideband RF sweeps."""

    enabled: bool = True
    band_plan: list = field(default_factory=lambda: [[400e6, 470e6]])
    # Must stay <= rf.sample_rate_hz * (1 - 2*edge_guard_fraction) (1.92 MHz at
    # the RFCfg defaults below) or Config.validate() raises. A bare Config()
    # with no config.toml -- e.g. in tests -- hits validate() with enabled=True,
    # so this default has to satisfy that window, not just document it.
    step_hz: float = 1.9e6
    dwell_ms: float = 15.0
    dc_guard_bins: int = 42
    edge_guard_fraction: float = 0.10


@dataclass
class BearingCfg:
    """Optional multi-position bearing-estimation settings."""

    enabled: bool = False
    positions: list = field(default_factory=lambda: [0, 90, 180, 270])
    hold_s: float = 0.4
    target_bandwidth_hz: float = 100e3


@dataclass
class Config:
    """Complete application configuration, grouped by subsystem."""

    audio: AudioCfg = field(default_factory=AudioCfg)
    band: BandCfg = field(default_factory=BandCfg)
    dsp: DspCfg = field(default_factory=DspCfg)
    detect: DetectCfg = field(default_factory=DetectCfg)
    log: LogCfg = field(default_factory=LogCfg)
    rf: RFCfg = field(default_factory=RFCfg)
    sweep: SweepCfg = field(default_factory=SweepCfg)
    bearing: BearingCfg = field(default_factory=BearingCfg)
    waterfall: WaterfallCfg = field(default_factory=WaterfallCfg)
    ui: UICfg = field(default_factory=UICfg)

    def validate(self) -> None:
        """Raise ``ValueError`` when settings are internally inconsistent."""
        if self.band.lo_hz >= self.band.hi_hz:
            raise ValueError("band.lo_hz must be < band.hi_hz")
        nyquist = self.audio.rate / 2
        if self.band.hi_hz >= nyquist:
            raise ValueError(
                f"band.hi_hz {self.band.hi_hz} must be below Nyquist {nyquist}; "
                f"raise audio.rate"
            )
        if self.dsp.nfft % 2:
            raise ValueError("dsp.nfft must be even")
        if not 0 <= self.detect.tone_min_hz < self.detect.tone_max_hz < nyquist:
            raise ValueError("tone detection band must be inside the audio Nyquist range")
        if self.detect.tone_window_bins < 3 or self.detect.tone_window_bins % 2 == 0:
            raise ValueError("detect.tone_window_bins must be an odd integer >= 3")
        if self.detect.tone_keying_window_patches < 2:
            raise ValueError("detect.tone_keying_window_patches must be at least 2")
        if self.detect.tone_keying_min_bursts < 2:
            raise ValueError("detect.tone_keying_min_bursts must be at least 2 (a single burst never proves toggling)")
        if self.detect.tone_keying_freq_tolerance_hz < 0:
            raise ValueError("detect.tone_keying_freq_tolerance_hz must not be negative")
        if self.detect.stream_warmup_s < 0:
            raise ValueError("detect.stream_warmup_s must not be negative")
        if self.detect.armed_frames < 1 or self.detect.clear_frames < 1:
            raise ValueError("detect frame counts must be positive")
        if self.detect.hold_s < 0 or not 0 < self.detect.clear_ratio <= 1:
            raise ValueError("detect hold_s/clear_ratio are invalid")
        if not 0 < self.detect.calibration_quantile < 1:
            raise ValueError("detect.calibration_quantile must be in (0, 1)")
        if self.detect.calibration_headroom < 1:
            raise ValueError("detect.calibration_headroom must be >= 1")
        if self.rf.enabled and self.rf.center_hz - self.rf.sample_rate_hz / 2 < 0:
            raise ValueError("rf window extends below 0 Hz")
        if self.rf.peak_search_lo_hz >= self.rf.peak_search_hi_hz:
            raise ValueError("rf peak search band inverted")
        if self.rf.rf_armed_frames < 1:
            raise ValueError("rf.rf_armed_frames must be positive")
        if self.rf.rf_window_frames < self.rf.rf_armed_frames:
            raise ValueError("rf.rf_window_frames must be >= rf.rf_armed_frames")
        if self.sweep.enabled:
            usable_hz = self.rf.sample_rate_hz * (1 - 2 * self.sweep.edge_guard_fraction)
            if not 0 <= self.sweep.edge_guard_fraction < 0.5:
                raise ValueError("sweep.edge_guard_fraction must be in [0, 0.5)")
            if not 0 < self.sweep.step_hz <= usable_hz:
                raise ValueError("sweep.step_hz must fit inside the usable RF window")
            for lo, hi in self.sweep.band_plan:
                if lo >= hi:
                    raise ValueError(f"sweep band inverted: {lo}-{hi}")


def _fill(section: str, obj, data: dict) -> None:
    """Apply one TOML section to its dataclass, rejecting unknown keys."""
    unknown = sorted(set(data) - set(obj.__dataclass_fields__))
    if unknown:
        raise ValueError(f"unknown config key(s) in [{section}]: {', '.join(unknown)}")
    for key, value in data.items():
        setattr(obj, key, value)


def load_config(path: str | Path | None = None) -> Config:
    """Load, validate, and return configuration from TOML or defaults.

    When ``path`` is omitted, the repository's ``config.toml`` is used if it
    exists; otherwise the dataclass defaults provide a complete configuration.
    """
    path = Path(path) if path else DEFAULT_PATH
    raw: dict = {}
    if path.exists():
        with path.open("rb") as fh:
            raw = tomllib.load(fh)

    cfg = Config()
    sections = ("audio", "band", "dsp", "detect", "log", "rf", "sweep", "bearing", "waterfall", "ui")
    unknown_sections = sorted(set(raw) - set(sections))
    if unknown_sections:
        raise ValueError(f"unknown config section(s): {', '.join(unknown_sections)}")
    for section in sections:
        if section in raw and isinstance(raw[section], dict):
            _fill(section, getattr(cfg, section), raw[section])
    # Detection and sweep must use one source of truth.  Keeping this assignment
    # here prevents an RF detector from silently using the dataclass default.
    cfg.rf.band_plan = [list(band) for band in cfg.sweep.band_plan]
    cfg.validate()
    return cfg
