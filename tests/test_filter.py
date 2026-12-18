import math
import random
import unittest

from hardsync.filter import Biquad, rbj_coefficients
from hardsync.osc import Oscillator


def rms(xs):
    return math.sqrt(sum(x * x for x in xs) / len(xs))


def sine(freq, n, sr=44100):
    return Oscillator("sine", sr).render(freq, n)


class BiquadTests(unittest.TestCase):
    def test_lowpass_attenuates_white_noise(self):
        rng = random.Random(42)
        noise = [rng.uniform(-1, 1) for _ in range(44100)]
        filtered = Biquad("lowpass", 500.0, 0.7071).process(noise)
        # White noise power is spread to 22 kHz; a 500 Hz LP keeps ~2-3 % of it.
        self.assertLess(rms(filtered), 0.3 * rms(noise))
        self.assertGreater(rms(filtered), 0.05 * rms(noise))

    def test_lowpass_passes_low_and_cuts_high_sines(self):
        n = 22050
        lo = Biquad("lowpass", 1000.0).process(sine(100.0, n))
        hi = Biquad("lowpass", 1000.0).process(sine(10000.0, n))
        self.assertAlmostEqual(rms(lo[2000:]), rms(sine(100.0, n)), delta=0.01)
        self.assertLess(rms(hi[2000:]), 0.02)

    def test_highpass_cuts_low_sines(self):
        n = 22050
        lo = Biquad("highpass", 2000.0).process(sine(50.0, n))
        hi = Biquad("highpass", 2000.0).process(sine(12000.0, n))
        self.assertLess(rms(lo[2000:]), 0.01)
        self.assertGreater(rms(hi[2000:]), 0.65)

    def test_unity_gain_at_dc_and_nyquist(self):
        lp = Biquad("lowpass", 1234.0)
        hp = Biquad("highpass", 1234.0)
        self.assertAlmostEqual(lp.magnitude(0.0), 1.0, places=9)
        self.assertAlmostEqual(hp.magnitude(22050.0), 1.0, places=9)
        self.assertAlmostEqual(lp.magnitude(1234.0), 0.7071, places=3)

    def test_bandpass_peak_at_center(self):
        bp = Biquad("bandpass", 1000.0, q=4.0)
        self.assertAlmostEqual(bp.magnitude(1000.0), 1.0, places=6)
        self.assertLess(bp.magnitude(100.0), 0.1)

    def test_sample_and_block_processing_agree(self):
        rng = random.Random(1)
        xs = [rng.uniform(-1, 1) for _ in range(500)]
        a = Biquad("lowpass", 800.0, 2.0)
        b = Biquad("lowpass", 800.0, 2.0)
        self.assertEqual(a.process(xs), [b.process_sample(x) for x in xs])

    def test_bad_arguments(self):
        with self.assertRaises(ValueError):
            rbj_coefficients("notch", 100.0, 1.0, 44100)
        with self.assertRaises(ValueError):
            rbj_coefficients("lowpass", 100.0, 0.0, 44100)


if __name__ == "__main__":
    unittest.main()
