"""Spectral measurements: how much aliasing does an oscillator produce?

The measurement renders exactly ``window`` seconds of a waveform whose
frequency is a whole number of DFT bins, so every true harmonic *and* every
aliased partial (``|m * sr - k * f|``) lands exactly on a bin with no
leakage. The power in the true harmonics below Nyquist is measured with the
Goertzel algorithm; everything else (total power minus DC minus harmonics,
by Parseval) is aliasing. The result is the alias-to-signal ratio in dB:
``-40`` means the aliased partials together carry 1/10000 of the power of
the wanted harmonics.
"""

import math

from .osc import Oscillator, SyncedOscillator

DEFAULT_WINDOW = 0.1  # seconds; bins are 1 / window = 10 Hz apart


def goertzel_power(samples, k):
    """Return |X[k]|^2 for the length-N DFT of ``samples`` at integer bin ``k``."""
    n = len(samples)
    coeff = 2.0 * math.cos(2.0 * math.pi * k / n)
    s1 = s2 = 0.0
    for x in samples:
        s0 = x + coeff * s1 - s2
        s2 = s1
        s1 = s0
    return s1 * s1 + s2 * s2 - coeff * s1 * s2


def snap_frequency(freq, sample_rate=44100, window=DEFAULT_WINDOW):
    """Round ``freq`` to the nearest whole DFT bin of the measurement window."""
    n = int(round(sample_rate * window))
    k = max(1, int(round(freq * n / float(sample_rate))))
    return k * sample_rate / float(n)


def alias_ratio_db(samples, freq, sample_rate=44100):
    """Alias-to-harmonic power ratio (dB) of a periodic signal at ``freq``.

    ``freq`` must sit exactly on a DFT bin of ``len(samples)`` (see
    :func:`snap_frequency`); otherwise spectral leakage would be counted as
    aliasing and a ValueError is raised.
    """
    n = len(samples)
    k0 = freq * n / float(sample_rate)
    if n == 0 or abs(k0 - round(k0)) > 1e-6 or round(k0) < 1:
        raise ValueError("freq %.4f Hz is not on a DFT bin for %d samples"
                         % (freq, n))
    k0 = int(round(k0))
    mean = sum(samples) / n
    total = sum(x * x for x in samples) / n - mean * mean
    harmonic = 0.0
    k = k0
    while 2 * k < n:  # strictly below Nyquist
        # One-sided power of a real sinusoid at bin k is 2 |X[k]|^2 / N^2.
        harmonic += 2.0 * goertzel_power(samples, k) / (n * n)
        k += k0
    alias = max(total - harmonic, 0.0)
    if harmonic <= 0.0:
        raise ValueError("no harmonic power found at %.4f Hz" % freq)
    if alias <= harmonic * 1e-15:
        return -150.0
    return 10.0 * math.log10(alias / harmonic)


def oscillator_alias_db(waveform, freq, sample_rate=44100, antialias=True,
                        pulse_width=0.5, window=DEFAULT_WINDOW):
    """Render ``waveform`` at ``freq`` (snapped to a bin) and measure aliasing.

    Returns ``(snapped_freq, alias_db)``.
    """
    f = snap_frequency(freq, sample_rate, window)
    n = int(round(sample_rate * window))
    osc = Oscillator(waveform, sample_rate, pulse_width, antialias)
    return f, alias_ratio_db(osc.render(f, n), f, sample_rate)


def render_sync(freq, ratio, n, waveform="saw", sample_rate=44100,
                band_limited=True, pulse_width=0.5):
    """Render ``n`` samples of a slave hard-synced to a master at ``freq``.

    The slave runs at ``freq * ratio``. With ``band_limited`` the sync reset
    is PolyBLEP-corrected (:class:`~hardsync.osc.SyncedOscillator`);
    otherwise the slave is a plain PolyBLEP oscillator whose phase is simply
    reset, so only its own edges are smoothed.
    """
    master = Oscillator("saw", sample_rate)
    f2 = freq * ratio
    dt1 = freq / float(sample_rate)
    out = []
    if band_limited:
        slave = SyncedOscillator(waveform, sample_rate, pulse_width)
        for _ in range(n):
            master.step(freq)
            out.append(slave.step(f2, master.phase / dt1 if master.wrapped else None))
    else:
        slave = Oscillator(waveform, sample_rate, pulse_width)
        for _ in range(n):
            master.step(freq)
            out.append(slave.step(f2))
            if master.wrapped:
                slave.reset(master.phase * ratio)
    return out


def sync_alias_db(freq, ratio, waveform="saw", sample_rate=44100,
                  band_limited=True, window=DEFAULT_WINDOW):
    """Aliasing (dB) of a hard-synced slave; returns ``(snapped_freq, db)``.

    A synced slave repeats at the master's period, so its wanted partials
    are the master's harmonics and the bin-exact method applies unchanged.
    """
    f = snap_frequency(freq, sample_rate, window)
    n = int(round(sample_rate * window))
    samples = render_sync(f, ratio, n, waveform, sample_rate, band_limited)
    return f, alias_ratio_db(samples, f, sample_rate)
