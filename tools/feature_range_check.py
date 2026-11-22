import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from dsp.normalization import load_reference_scale, normalise_spectrogram

ref = load_reference_scale()
for name in ["baseline_patches", "baseline_patches_augmented", "test_patches"]:
    patches = np.load(f"data/{name}.npy")
    norm = normalise_spectrogram(patches, ref)
    peak = norm.reshape(len(norm), -1).max(axis=1)
    print("%-28s share with a value > 1.0: %5.1f%%   max %.2f" % (name, 100 * (peak > 1).mean(), peak.max()))