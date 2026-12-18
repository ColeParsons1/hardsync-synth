import math
import unittest

from hardsync.osc import Oscillator, polyblep


class OscillatorTests(unittest.TestCase):
    def test_sine_matches_math_sin(self):
        sr, f = 44100, 440.0
        samples = Oscillator("sine", sr).render(f, 2000)
        for i, s in enumerate(samples):
            self.assertAlmostEqual(s, math.sin(2 * math.pi * f * i / sr), places=9)

    def test_naive_saw_ramp(self):
        osc = Oscillator("saw", 100, antialias=False)
        samples = osc.render(10.0, 10)  # 10 samples per cycle
        expected = [2 * (i / 10.0) - 1 for i in range(10)]
        for a, b in zip(samples, expected):
            self.assertAlmostEqual(a, b, places=12)

    def test_naive_square_and_pulse_duty_cycle(self):
        sq = Oscillator("square", 1000, antialias=False).render(10.0, 100)
        self.assertEqual(sq.count(1.0), 50)
        self.assertEqual(sq.count(-1.0), 50)
        pl = Oscillator("pulse", 1000, pulse_width=0.25, antialias=False).render(10.0, 100)
        self.assertEqual(pl.count(1.0), 25)
        self.assertEqual(pl.count(-1.0), 75)

    def test_triangle_range(self):
        tri = Oscillator("triangle", 44100).render(100.0, 441)
        self.assertAlmostEqual(min(tri), -1.0, places=2)
        self.assertAlmostEqual(max(tri), 1.0, places=2)

    def test_antialiased_waves_bounded_and_zero_mean(self):
        for wave in ("saw", "square", "pulse"):
            s = Oscillator(wave, 44100, pulse_width=0.5).render(441.0, 4410)
            self.assertLessEqual(max(abs(x) for x in s), 1.0 + 1e-9, wave)
            self.assertAlmostEqual(sum(s) / len(s), 0.0, places=2, msg=wave)

    def test_polyblep_only_near_edges(self):
        self.assertEqual(polyblep(0.5, 0.01), 0.0)
        self.assertNotEqual(polyblep(0.001, 0.01), 0.0)
        self.assertNotEqual(polyblep(0.999, 0.01), 0.0)

    def test_wrapped_flag_once_per_cycle(self):
        osc = Oscillator("saw", 1000)
        wraps = 0
        for _ in range(1000):
            osc.step(10.0)
            wraps += osc.wrapped
        self.assertEqual(wraps, 10)

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            Oscillator("wobble")
        with self.assertRaises(ValueError):
            Oscillator("pulse", pulse_width=1.0)


if __name__ == "__main__":
    unittest.main()
