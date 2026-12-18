"""RBJ "Audio EQ Cookbook" biquad filters (lowpass, highpass, bandpass).

Coefficients follow Robert Bristow-Johnson's cookbook formulas and are
normalised by a0. Processing uses the transposed direct form II structure,
which keeps two state variables and is numerically well behaved in floats.
"""

import math

FILTER_TYPES = ("lowpass", "highpass", "bandpass")


def rbj_coefficients(kind, cutoff, q, sample_rate):
    """Return normalised ``(b0, b1, b2, a1, a2)`` for an RBJ biquad."""
    if kind not in FILTER_TYPES:
        raise ValueError("unknown filter type %r (expected one of %s)"
                         % (kind, ", ".join(FILTER_TYPES)))
    if q <= 0:
        raise ValueError("q must be positive")
    nyquist = 0.5 * sample_rate
    cutoff = min(max(cutoff, 10.0), nyquist * 0.98)
    w0 = 2.0 * math.pi * cutoff / sample_rate
    cw = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * q)
    if kind == "lowpass":
        b0 = (1.0 - cw) / 2.0
        b1 = 1.0 - cw
        b2 = b0
    elif kind == "highpass":
        b0 = (1.0 + cw) / 2.0
        b1 = -(1.0 + cw)
        b2 = b0
    else:  # bandpass, constant 0 dB peak gain
        b0 = alpha
        b1 = 0.0
        b2 = -alpha
    a0 = 1.0 + alpha
    a1 = -2.0 * cw
    a2 = 1.0 - alpha
    return (b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0)


class Biquad(object):
    """Second-order IIR filter with cookbook coefficients."""

    __slots__ = ("kind", "sample_rate", "cutoff", "q",
                 "b0", "b1", "b2", "a1", "a2", "z1", "z2")

    def __init__(self, kind="lowpass", cutoff=1000.0, q=0.7071,
                 sample_rate=44100):
        self.kind = kind
        self.sample_rate = float(sample_rate)
        self.z1 = 0.0
        self.z2 = 0.0
        self.set(cutoff, q)

    def set(self, cutoff, q=None):
        """Recompute coefficients for a new cutoff (and optionally Q)."""
        if q is not None:
            self.q = float(q)
        self.cutoff = float(cutoff)
        (self.b0, self.b1, self.b2,
         self.a1, self.a2) = rbj_coefficients(self.kind, self.cutoff,
                                              self.q, self.sample_rate)

    def reset(self):
        self.z1 = 0.0
        self.z2 = 0.0

    def process_sample(self, x):
        y = self.b0 * x + self.z1
        self.z1 = self.b1 * x - self.a1 * y + self.z2
        self.z2 = self.b2 * x - self.a2 * y
        return y

    def process(self, samples):
        """Filter an iterable of samples, returning a new list."""
        b0, b1, b2, a1, a2 = self.b0, self.b1, self.b2, self.a1, self.a2
        z1, z2 = self.z1, self.z2
        out = []
        append = out.append
        for x in samples:
            y = b0 * x + z1
            z1 = b1 * x - a1 * y + z2
            z2 = b2 * x - a2 * y
            append(y)
        self.z1, self.z2 = z1, z2
        return out

    def magnitude(self, freq):
        """Magnitude response |H(e^jw)| at ``freq`` Hz."""
        w = 2.0 * math.pi * freq / self.sample_rate
        z1 = complex(math.cos(-w), math.sin(-w))
        z2 = z1 * z1
        num = self.b0 + self.b1 * z1 + self.b2 * z2
        den = 1.0 + self.a1 * z1 + self.a2 * z2
        return abs(num / den)
