# Testing and virtual verification

This guide covers the repository's supported software checks. Run commands from the project root. No microphone, SDR, GPU, or model retraining is required for the standard test and self-test workflow.

## Set up a fresh checkout

```bash
git clone https://github.com/NSudeep-Rust/Aetherhound.git
cd Aetherhound
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
```

Use Python 3.11 or newer because the configuration loader uses `tomllib`. `requirements-dev.txt` includes the runtime dependencies and pytest. It does not install the separate training stack in `requirements-train.txt`.

On Linux, PortAudio and libsndfile system libraries may be required by the runtime packages:

```bash
sudo apt-get update
sudo apt-get install -y libportaudio2 libsndfile1
```

## Run the regression suite

```bash
python -m pytest -q
```

`data/` is generated and gitignored. If the four canonical test fixtures are missing, `tests/conftest.py` creates them from the seeded synthetic normal and attack generators and slices them into spectrogram patches. Running `pytest -q` is sufficient to prepare these small fixtures automatically.

The suite includes audio DSP, detector state, normalization, streaming, Morse timing, RF spectrum/sweeps, RF hit-window confirmation, event export, and virtual localization checks. Tests that require optional packages or a compiled native library skip when those extras are unavailable, so the reported test/skip counts can vary by environment.

## Verify the supplied virtual detector

```bash
python deploy/run_app.py --self-test
```

The self-test should print these three success checks:

```text
PASS: 128 baseline patches stay below both calibrated guards
PASS: saved attack fixture reaches THREAT_DETECTED
PASS: tonal guard localises a simulated covert carrier
```

This is a deterministic fixture sanity check, not a general real-world accuracy measurement.

## Start a short dashboard demo

```bash
python deploy/run_app.py --scenario baseline --duration 15
python deploy/run_app.py --scenario attack --duration 15
python deploy/run_app.py --scenario attack --simulated-rf --inject --duration 20
```

The first command replays the normal virtual WAV, the second replays the generated acoustic attack, and the third also enables a software-generated RF carrier. These commands do not open an SDR. Press Ctrl+C to stop a dashboard that has no `--duration` limit.

For headless transition output:

```bash
python deploy/run_app.py --scenario attack --no-ui --duration 12
```

## Optional full data generation and retraining

The normal pytest/self-test workflow does not need training data. `tools/bootstrap.sh` runs the generator's full entry point, which also creates a large augmented training dataset. Use it only when you intend to train or calibrate, and make sure you have sufficient memory and disk space.

Retraining is a separate workflow that needs `requirements-train.txt` and is not part of ordinary CI:

```bash
python -m pip install -r requirements-train.txt
bash tools/bootstrap.sh
python train/run_training.py
python train/calibrate_threshold.py
python export/export_onnx.py
python -m pytest -q
python deploy/run_app.py --self-test
```

Training and calibration replace model or threshold artifacts. Do not run these commands just to demonstrate the supplied model.

## GitHub Actions

`.github/workflows/tests.yml` installs the runtime/test requirements on Python 3.12, runs `python -m pytest -q`, and runs `python deploy/run_app.py --self-test` for pushes and pull requests.
