"""The shared preprocessing and three input representations used for training."""

import mne
import numpy as np


BANDS = {
    "single": ((4, 45),),
    "multiband": ((4, 8), (8, 13), (13, 30), (30, 45)),
    "ifnet2band": ((4, 16), (16, 40)),
}


def common_reference(epoch):
    """Replace high-variance channels using row neighbours, then apply broadband CAR."""
    x = np.array(epoch, dtype=np.float32, copy=True)
    variance = np.var(x, axis=1, dtype=np.float64)
    median = np.median(variance)
    if median > 0:
        bad = variance > 5 * median
        for channel in np.flatnonzero(bad):
            neighbours = [i for i in (channel - 1, channel + 1)
                          if 0 <= i < len(x) and not bad[i]]
            x[channel] = np.mean(x[neighbours] if neighbours else x[~bad], axis=0)
    x = x.astype(np.float64)
    return (x - x.mean(axis=0, keepdims=True)).astype(np.float32)


def band_input(trunk, sfreq, representation):
    """Apply the archived per-window MNE IIR filters and per-band channel z-score."""
    bands = []
    for low, high in BANDS[representation]:
        options = dict(method="iir", iir_params={"ftype": "butter", "order": 4},
                       phase="zero", verbose=False)
        x = mne.filter.filter_data(trunk.astype(np.float64), sfreq, low, high, **options)
        x = mne.filter.notch_filter(x, sfreq, freqs=50.0, **options)
        # The training inputs were rounded to float32 between filtering and z-scoring.
        x = x.astype(np.float32).astype(np.float64)
        scale = np.maximum(x.std(axis=1, keepdims=True), 1e-8)
        bands.append(((x - x.mean(axis=1, keepdims=True)) / scale).astype(np.float32))
    return bands[0] if representation == "single" else np.stack(bands)
