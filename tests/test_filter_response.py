"""Time-domain biquad checks against closed-form answers.

``test_filter.py`` checks the analytic ``magnitude()`` response. These tests
close the gap to the time domain: the impulse and step responses produced by
``Biquad.process`` must match the closed form obtained from the filter's
poles by partial fractions, and the spectrum of the rendered impulse
response must match ``magnitude()``.

With poles p1, p2 (roots of z^2 + a1 z + a2) the transfer function splits as

    H(z) = C + r1 / (1 - p1 z^-1) + r2 / (1 - p2 z^-1),   C = b2 / a2

so h[0] = C + r1 + r2, h[n] = r1 p1^n + r2 p2^n for n >= 1, and the step
response is the running sum s[n] = C + sum_i r_i (1 - p_i^(n+1)) / (1 - p_i).
"""

import cmath
import math
import unittest

from hardsync.filter import Biquad

CASES = [
    ("lowpass", 1000.0, 0.7071),
    ("lowpass", 5000.0, 4.0),
    ("highpass", 300.0, 0.9),
    ("highpass", 8000.0, 2.5),
    ("bandpass", 1500.0, 3.0),
    ("bandpass", 250.0, 0.6),
]
SR = 44100


def closed_form(f):
    """Return (C, [(r1, p1), (r2, p2)]) for Biquad ``f``."""
    b0, b1, b2, a1, a2 = f.b0, f.b1, f.b2, f.a1, f.a2
    disc = cmath.sqrt(a1 * a1 - 4.0 * a2)
    p1 = (-a1 + disc) / 2.0
    p2 = (-a1 - disc) / 2.0
    c = b2 / a2

    def residue(p, other):
        # (1 - p z^-1) H(z) evaluated at z = p: the C term and the other
        # pole's term both vanish there, leaving r for this pole.
        return (b0 + b1 / p + b2 / (p * p)) / (1.0 - other / p)

    r1 = residue(p1, p2)
    r2 = residue(p2, p1)
    return c, [(r1, p1), (r2, p2)]


def impulse_closed(f, n):
    c, terms = closed_form(f)
    out = []
    for k in range(n):
        v = sum(r * p ** k for r, p in terms)
        if k == 0:
            v += c
        out.append(v.real)
    return out


def step_closed(f, n):
    c, terms = closed_form(f)
    return [(c + sum(r * (1 - p ** (k + 1)) / (1 - p) for r, p in terms)).real
            for k in range(n)]


class ClosedFormResponseTests(unittest.TestCase):
    N = 2000

    def test_impulse_response_matches_closed_form(self):
        for kind, fc, q in CASES:
            f = Biquad(kind, fc, q, SR)
            got = f.process([1.0] + [0.0] * (self.N - 1))
            want = impulse_closed(f, self.N)
            err = max(abs(a - b) for a, b in zip(got, want))
            self.assertLess(err, 1e-9, (kind, fc, q, err))

    def test_step_response_matches_closed_form(self):
        for kind, fc, q in CASES:
            f = Biquad(kind, fc, q, SR)
            got = f.process([1.0] * self.N)
            want = step_closed(f, self.N)
            err = max(abs(a - b) for a, b in zip(got, want))
            self.assertLess(err, 1e-9, (kind, fc, q, err))

    def test_step_response_settles_to_dc_gain(self):
        # Lowpass passes DC (unity gain); highpass and bandpass block it.
        expected = {"lowpass": 1.0, "highpass": 0.0, "bandpass": 0.0}
        for kind, fc, q in CASES:
            f = Biquad(kind, fc, q, SR)
            settled = f.process([1.0] * 20000)[-1]
            self.assertAlmostEqual(settled, expected[kind], places=6,
                                   msg=(kind, fc, q))

    def test_impulse_spectrum_matches_magnitude(self):
        # DFT of the rendered impulse response at a handful of frequencies.
        # The responses decay far below 1e-12 within 8192 samples, so the
        # truncated DFT equals H(e^jw) to high precision.
        n = 8192
        for kind, fc, q in CASES:
            f = Biquad(kind, fc, q, SR)
            h = f.process([1.0] + [0.0] * (n - 1))
            for freq in (50.0, fc / 2.0, fc, fc * 1.5, 12000.0):
                w = 2.0 * math.pi * freq / SR
                re = sum(x * math.cos(w * k) for k, x in enumerate(h))
                im = sum(x * math.sin(w * k) for k, x in enumerate(h))
                mag = math.hypot(re, im)
                self.assertAlmostEqual(mag, f.magnitude(freq), places=7,
                                       msg=(kind, fc, q, freq))


if __name__ == "__main__":
    unittest.main()
