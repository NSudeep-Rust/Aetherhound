# Acoustic Detection Design

The acoustic path uses two complementary guards over each 64-frame magnitude
spectrogram patch. Either guard can contribute to an anomaly; the live engine
then applies its state-machine timing before reporting `THREAT_DETECTED`.
This design is intended for the project's simulated covert-channel demo. The
fixture results below are not a field-accuracy claim.

## Guard 1: Autoencoder reconstruction error

The autoencoder is trained on clean-room patches. At inference, the runtime
normalizes a patch with the saved fixed reference scale in
`models/ref_scale.txt`, runs the ONNX model, and computes the mean squared
reconstruction error. The operational trip point is
`models/threshold.txt` multiplied by `detect.threat_margin` (1.0 in the
default configuration).

The current calibration records an AE trip point of about `0.004532` in
`models/calibration.json`. Calibration uses the 99th percentile of held-out
clean patches with 1.05 headroom. It complements the tone guard by responding
to broader anomalies that do not form a strong narrow spectral line.

The augmented synthetic training set samples clean audio gains from 0.2x to
5x. As a separate inference check, all 468 patches in the saved clean fixture
remain below the current AE trip point when their magnitudes are scaled by 4x
(maximum score about `0.003564`, versus the `0.004532` trip point). At 5x,
223 of those 468 patches exceed the trip point. These checks describe the
current synthetic fixture and exported model only; they do not guarantee that
any real room, microphone, or gain change will be tolerated. For a real-room
demo, record representative normal sounds into a separate room profile with
`python train/calibrate_room.py`.

## Guard 2: Tonal prominence and keying

`dsp/features.py` finds the strongest spectral bin in the configured 200 Hz
to 18 kHz band and measures its level against the local median spectrum. The
current threshold in `models/tone_threshold.txt` is about `5.738 dB` above
that local floor. Because both the peak and its local reference shift
together with a uniform gain change, this prominence score is gain-invariant;
on the saved clean patch checked during this review, it was unchanged by 4x
scaling.

A single threshold crossing is not enough to classify the line as keyed.
`dsp/keying.py` tracks tone-presence decisions over the trailing 150 patches
and requires at least two distinct on-bursts whose frequencies cluster within
200 Hz. This rejects a steady line and isolated blips while allowing a
repeating keyed carrier. Silence resets this history. The confirmed tonal
guard is combined with the AE guard using an OR condition, followed by the
live engine's anomaly and clearing counters.

## Keyed-attack coverage and trade-offs

The synthetic attack in `mock/generate_signals.py` places a 4 kHz tone on the
audio using real Morse timing. `tests/test_keying.py` checks that a steady
tone and isolated blip do not qualify, that repeated same-frequency bursts
do qualify, and that unrelated-frequency blips do not cluster. The virtual
detection tests check calibrated attack-patch scores and the recorded carrier
frequency; the app self-test checks that the saved attack reaches
`THREAT_DETECTED` while its first 128 clean patches remain below the AE trip
point and threat state.

The guards make different trade-offs. The AE can detect changes that are not
narrow tones, but its reconstruction score depends on matching the training
and inference scale distribution. The tonal guard directly targets narrow,
keyed carriers and is less sensitive to uniform gain, but it can miss a
carrier that is masked by a stronger line or whose frequency changes beyond
the clustering tolerance. Requiring repeated bursts rejects steady hum and
one-off noise peaks, at the cost of waiting for enough on/off evidence before
the tonal guard qualifies. These tests use generated audio and deterministic
fixtures; they do not establish performance on arbitrary real-world attacks
or rooms.
