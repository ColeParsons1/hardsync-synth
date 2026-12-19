"""Band-limited hard sync: SyncedOscillator vs a plain phase reset."""

import cmath
import math
import unittest

from hardsync.analysis import render_sync, snap_frequency, sync_alias_db
from hardsync.osc import Oscillator, SyncedOscillator

SR = 44100


def ideal_synced_saw(freq, ratio, n, sr=SR):
    """Exact band-limited synced saw: the Fourier series of the continuous
    waveform x(t) = 2 frac(ratio * t / T) - 1, truncated below Nyquist."""
    bps = [0.0] + [j / ratio for j in range(1, int(math.ceil(ratio)))
                   if j / ratio < 1.0] + [1.0]
    kmax = int((sr / 2.0 - 1e-9) / freq)
    coeffs = []
    for k in range(kmax + 1):
        w = 2.0 * math.pi * k
        c = 0.0
        for t0, t1 in zip(bps, bps[1:]):
            # On [t0, t1) the waveform is a + b t with the wrap count fixed.
            a = -1.0 - 2.0 * math.floor(ratio * t0 + 1e-12)
            b = 2.0 * ratio
            if k == 0:
                c += a * (t1 - t0) + b * (t1 * t1 - t0 * t0) / 2.0
                continue
            iw = -1j * w
            prim = lambda t: ((a + b * t) / iw - b / (iw * iw)) * cmath.exp(iw * t)
            c += prim(t1) - prim(t0)
        coeffs.append(c)
    out = []
    for m in range(n):
        v = coeffs[0].real
        for k in range(1, kmax + 1):
            v += 2.0 * (coeffs[k] * cmath.exp(2j * math.pi * k * freq * m / sr)).real
        out.append(v)
    return out


def error_db(signal, ideal):
    mean = sum(ideal) / len(ideal)
    e = sum((a - b) ** 2 for a, b in zip(signal, ideal))
    p = sum((b - mean) ** 2 for b in ideal)
    return 10.0 * math.log10(e / p)


class SyncedOscillatorTests(unittest.TestCase):
    def test_matches_plain_oscillator_without_sync(self):
        for wave in ("saw", "square", "pulse", "sine", "triangle"):
            for f in (110.0, 1234.5, 5000.0):
                a = Oscillator(wave, SR, 0.3).render(f, 3000)
                osc = SyncedOscillator(wave, SR, 0.3)
                b = [osc.step(f) for _ in range(3000)]
                self.assertLess(max(abs(x - y) for x, y in zip(a, b)), 1e-12,
                                (wave, f))

    def test_reset_lands_on_master_period(self):
        # 441 Hz at 44.1 kHz = exactly 100 samples per master cycle.
        s = render_sync(441.0, 2.37, 1000)
        for i in range(300, 400):
            self.assertAlmostEqual(s[i], s[i + 100], places=9)

    def test_naive_mode_resets_phase(self):
        osc = SyncedOscillator("saw", SR, antialias=False)
        osc.phase = 0.5
        osc.step(441.0, 0.25)
        self.assertAlmostEqual(osc.phase, 0.25 * 441.0 / SR)

    def test_closer_to_ideal_than_plain_reset(self):
        # Total error against the exact band-limited waveform.
        for f in (440.0, 880.0):
            f = snap_frequency(f)
            for ratio in (1.5, 2.37):
                ideal = ideal_synced_saw(f, ratio, 800)
                bl = error_db(render_sync(f, ratio, 800), ideal)
                plain = error_db(render_sync(f, ratio, 800, band_limited=False),
                                 ideal)
                self.assertLess(bl, plain - 1.0, (f, ratio, bl, plain))

    def test_aliasing_floor_improves_at_higher_pitches(self):
        # Measured (saw, ratio 1.5): 440 Hz -30.1 -> -32.1 dB,
        # 880 Hz -26.8 -> -30.1 dB.
        for wave in ("saw", "square"):
            for f in (440.0, 880.0):
                plain = sync_alias_db(f, 1.5, wave, band_limited=False)[1]
                bl = sync_alias_db(f, 1.5, wave)[1]
                self.assertLess(bl, plain - 1.0, (wave, f, plain, bl))


if __name__ == "__main__":
    unittest.main()
