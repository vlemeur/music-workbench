"""Mel filterbank in pure numpy, numerically identical to ``librosa.filters.mel``.

Replicates librosa defaults used by MSST's mel_band_roformer
(``htk=False`` i.e. Slaney mel scale, ``norm='slaney'``) so this module does not
need librosa. Only the pieces librosa uses are implemented.
"""

from __future__ import annotations

import numpy as np


def hz_to_mel(frequencies: np.ndarray, htk: bool = False) -> np.ndarray:
    frequencies = np.asarray(frequencies, dtype=np.float64)
    if htk:
        return 2595.0 * np.log10(1.0 + frequencies / 700.0)

    f_min = 0.0
    f_sp = 200.0 / 3
    mels = (frequencies - f_min) / f_sp

    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = np.log(6.4) / 27.0

    log_t = frequencies >= min_log_hz
    mels[log_t] = min_log_mel + np.log(frequencies[log_t] / min_log_hz) / logstep
    return mels


def mel_to_hz(mels: np.ndarray, htk: bool = False) -> np.ndarray:
    mels = np.asarray(mels, dtype=np.float64)
    if htk:
        return 700.0 * (10.0 ** (mels / 2595.0) - 1.0)

    f_min = 0.0
    f_sp = 200.0 / 3
    freqs = f_min + f_sp * mels

    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = np.log(6.4) / 27.0

    log_t = mels >= min_log_mel
    freqs[log_t] = min_log_hz * np.exp(logstep * (mels[log_t] - min_log_mel))
    return freqs


def mel_frequencies(n_mels: int, fmin: float, fmax: float) -> np.ndarray:
    min_mel = hz_to_mel(np.array([fmin]))[0]
    max_mel = hz_to_mel(np.array([fmax]))[0]
    mels = np.linspace(min_mel, max_mel, n_mels)
    return mel_to_hz(mels)


def mel_filterbank(
    sample_rate: int,
    n_fft: int,
    n_mels: int = 60,
    fmin: float = 0.0,
    fmax: float | None = None,
) -> np.ndarray:
    """Slaney-scale mel filterbank, matching ``librosa.filters.mel`` defaults."""
    if fmax is None:
        fmax = float(sample_rate) / 2

    n_freqs = 1 + n_fft // 2
    fft_freqs = np.linspace(0.0, float(sample_rate) / 2, n_freqs)

    mel_f = mel_frequencies(n_mels + 2, fmin, fmax)

    fdiff = np.diff(mel_f)
    ramps = np.subtract.outer(mel_f, fft_freqs)

    weights = np.zeros((n_mels, n_freqs), dtype=np.float64)
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))

    # Slaney-style normalization
    enorm = 2.0 / (mel_f[2 : n_mels + 2] - mel_f[:n_mels])
    weights *= enorm[:, np.newaxis]

    return weights
