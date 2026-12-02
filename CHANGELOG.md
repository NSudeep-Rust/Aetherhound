# Changelog

Notable repository changes, summarized from Git history. Dates follow the recorded commit dates.

## 2026-12-02 — Days 9 and 10

- Added contributor-facing setup and testing documentation, including fixture preparation, test expectations, and the virtual self-test.
- Added regression coverage for SQLite event filtering, CSV/JSONL output, and the fan-Morse encoder's dry-run path.

## 2026-12-01 — Automated checks

- Added GitHub Actions checks for the test suite and virtual detector self-test on pushes and pull requests.
- Removed unused imports and an unused local binding without changing detection behavior.

## 2026-11-28 to 2026-11-30 — Documentation and regression coverage

- Documented the acoustic detection design, calibration trade-offs, and limits of synthetic-fixture validation; corrected stale README claims.
- Added API docstrings for configuration, RF capture/sweeps, audio processing, the detector, and microphone input.
- Added tests for fixed-reference normalization and streaming patch assembly.

## 2026-11-12 to 2026-11-19 — Detection and demo hardening

- Improved streamed audio processing, silence handling, dashboard behavior, and virtual/real-room workflows.
- Added keyed-tone confirmation, a recording-grouped training/validation split, and burst-tolerant RF confirmation.
- Added virtual rack-estimation and Morse demonstration tools, event-log export, and an optional native RF-spectrum implementation with a benchmark.
- Fixed fresh-checkout and test portability issues, and corrected/regenerated model and RF calibration artifacts.

The project uses a simulated audio/RF demo by default. Hardware adapter support and virtual localization are implementation paths, not claims of completed physical deployment or validated field accuracy.
