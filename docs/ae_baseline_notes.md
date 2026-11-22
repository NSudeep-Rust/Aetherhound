# Autoencoder baseline (before changes)

Ran tools/ae_vs_attack_check.py against the shipped ONNX model.

- AE trip threshold: 0.00453
- Clean false alarms: 0/468
- Attack patches caught by the autoencoder alone: 0/468
- Attack median score 0.00021 vs trip 0.00453

Detection in the demo comes from the tonal/keying guard, not the autoencoder.

## Results table

| | Shipped model | My retrained control |
|---|---|---|
| AE trip | 0.00453 | 0.00316 |
| Attack median | 0.00021 | 0.00068 |
| Caught by AE alone | 0/468 | 0/468 |
| False alarms | 0/468 | 0/468 |

Control = retrained with 40 recordings, 20 epochs, default settings.

## Experiment A: narrower bottleneck (48 -> 8 channels)
Trip 0.01260, attack median 0.00189, attack max 0.00331, trip/median 6.6x
(control 4.6x). AE alone caught 0/468, false alarms 0/468. Not an improvement:
clean loud recordings scored high too, so the trip rose faster than attacks.
Calibration's 181/468 includes the tonal guard (AE OR tone), not AE alone.

## Experiment B: Sigmoid removed from decoder output
Val loss 0.000376, trip 0.000994, attack median 0.00013, max 0.00071.
Trip/median 7.5x, trip/max 1.4x (control 1.7x). 61 tests pass.
Reason: features exceed 1.0 for ~half the training patches, but Sigmoid
caps outputs at 1.0, so loud clean audio was penalised.

## Finding: Sigmoid output cap limited the autoencoder
Problem: the autoencoder alone caught 0/468 attack patches. Reconstruction error
followed loudness, not attacks.
Cause: features exceed 1.0 for about half the training patches (tools/feature_range_check.py),
but the decoder's Sigmoid cannot output above 1.0.
Change: removed the Sigmoid (train/model.py).
Result: trip 0.00316 -> 0.00099; validation loss ~0.0004; 61 tests pass.
Still open: the autoencoder alone still catches 0/468. Next: narrower bottleneck (experiment C).