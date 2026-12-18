import unittest

from hardsync.env import ADSR, ATTACK, DECAY, IDLE, RELEASE, SUSTAIN


class ADSRTests(unittest.TestCase):
    def make(self):
        # 1000 Hz "sample rate" keeps stage lengths readable: 10/20/-/30 samples
        return ADSR(attack=0.010, decay=0.020, sustain=0.5, release=0.030,
                    sample_rate=1000)

    def test_starts_idle(self):
        env = self.make()
        self.assertEqual(env.stage, IDLE)
        self.assertEqual(env.next(), 0.0)

    def test_attack_is_linear_and_reaches_one(self):
        env = self.make()
        env.gate_on()
        levels = [env.next() for _ in range(10)]
        for i, lvl in enumerate(levels[:-1]):
            self.assertAlmostEqual(lvl, (i + 1) / 10.0)
        self.assertEqual(levels[-1], 1.0)
        self.assertEqual(env.stage, DECAY)

    def test_decay_then_sustain_holds(self):
        env = self.make()
        env.gate_on()
        for _ in range(10):
            env.next()
        decay = [env.next() for _ in range(20)]
        self.assertTrue(all(a > b for a, b in zip(decay, decay[1:])))
        self.assertEqual(decay[-1], 0.5)
        self.assertEqual(env.stage, SUSTAIN)
        for _ in range(500):
            self.assertEqual(env.next(), 0.5)

    def test_release_ramps_to_zero_and_goes_idle(self):
        env = self.make()
        env.gate_on()
        for _ in range(100):
            env.next()
        env.gate_off()
        self.assertEqual(env.stage, RELEASE)
        rel = [env.next() for _ in range(30)]
        self.assertAlmostEqual(rel[0], 0.5 * (1 - 1 / 30.0))
        self.assertEqual(rel[-1], 0.0)
        self.assertEqual(env.stage, IDLE)
        self.assertFalse(env.active)

    def test_release_during_attack_starts_from_current_level(self):
        env = self.make()
        env.gate_on()
        for _ in range(5):
            env.next()
        env.gate_off()
        first = env.next()
        self.assertLess(first, 0.5)
        self.assertGreater(first, 0.45)

    def test_retrigger_continues_from_level(self):
        env = self.make()
        env.gate_on()
        for _ in range(100):
            env.next()
        env.gate_off()
        for _ in range(15):
            env.next()
        before = env.level
        env.gate_on()
        self.assertEqual(env.stage, ATTACK)
        self.assertGreaterEqual(env.next(), before)

    def test_render_lengths(self):
        lv = self.make().render(gate_samples=50, total_samples=100)
        self.assertEqual(len(lv), 100)
        self.assertEqual(lv[49], 0.5)
        self.assertEqual(lv[-1], 0.0)

    def test_invalid_sustain(self):
        with self.assertRaises(ValueError):
            ADSR(sustain=1.5)


if __name__ == "__main__":
    unittest.main()
