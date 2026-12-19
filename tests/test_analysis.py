import math
import unittest

from hardsync.analysis import (alias_ratio_db, goertzel_power,
                               oscillator_alias_db, snap_frequency)

SR = 44100
N = 4410  # 0.1 s window, 10 Hz bins


def tone(parts):
    """Sum of (freq, amplitude) sines over the measurement window."""
    return [sum(a * math.sin(2 * math.pi * f * i / SR) for f, a in parts)
            for i in range(N)]


class MeasurementTests(unittest.TestCase):
    def test_goertzel_matches_direct_dft(self):
        x = tone([(440.0, 0.7), (1000.0, 0.2)])
        for k in (44, 100, 123):
            re = sum(v * math.cos(2 * math.pi * k * i / N) for i, v in enumerate(x))
            im = sum(v * math.sin(2 * math.pi * k * i / N) for i, v in enumerate(x))
            self.assertAlmostEqual(goertzel_power(x, k), re * re + im * im,
                                   delta=1e-6 * (re * re + im * im) + 1e-9)

    def test_known_inharmonic_partial_reads_exact_ratio(self):
        # A 1 kHz partial at 1/100 the amplitude of a 440 Hz tone is not a
        # harmonic of 440 Hz, so it reads as -40 dB of "aliasing".
        self.assertAlmostEqual(alias_ratio_db(tone([(440.0, 1.0), (1000.0, 0.01)]), 440.0),
                               -40.0, places=6)

    def test_pure_harmonics_have_no_aliasing(self):
        x = tone([(440.0, 1.0), (880.0, 0.5), (1320.0, 0.25)])
        self.assertLess(alias_ratio_db(x, 440.0), -120.0)

    def test_dc_offset_is_not_aliasing(self):
        x = [v + 0.3 for v in tone([(440.0, 1.0)])]
        self.assertLess(alias_ratio_db(x, 440.0), -120.0)

    def test_off_bin_frequency_is_rejected(self):
        with self.assertRaises(ValueError):
            alias_ratio_db(tone([(440.0, 1.0)]), 443.0)

    def test_snap_frequency(self):
        self.assertEqual(snap_frequency(443.0), 440.0)
        self.assertEqual(snap_frequency(1.0), 10.0)


class AliasingFloorTests(unittest.TestCase):
    """PolyBLEP regressions should fail a number, not go unheard."""

    FREQS = (110.0, 440.0, 1230.0)

    def test_sine_is_alias_free(self):
        for f in self.FREQS:
            self.assertLess(oscillator_alias_db("sine", f)[1], -120.0)

    def test_polyblep_beats_naive_by_14_db(self):
        for wave in ("saw", "square", "pulse"):
            for f in self.FREQS:
                naive = oscillator_alias_db(wave, f, antialias=False,
                                            pulse_width=0.3)[1]
                blep = oscillator_alias_db(wave, f, pulse_width=0.3)[1]
                self.assertLess(blep, naive - 14.0, (wave, f, naive, blep))

    def test_polyblep_absolute_floor(self):
        # Measured: saw -41.3 / -35.4 / -29.8 dB at 110 / 440 / 1230 Hz.
        limits = {110.0: -39.0, 440.0: -33.0, 1230.0: -27.0}
        for wave in ("saw", "square"):
            for f, limit in limits.items():
                self.assertLess(oscillator_alias_db(wave, f)[1], limit, (wave, f))

    def test_aliasing_grows_with_pitch(self):
        db = [oscillator_alias_db("saw", f)[1] for f in self.FREQS]
        self.assertEqual(db, sorted(db))


if __name__ == "__main__":
    unittest.main()
