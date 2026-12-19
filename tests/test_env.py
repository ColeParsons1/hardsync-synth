import unittest

from hardsync.env import (ADSR, ATTACK, DECAY, IDLE, RELEASE, SUSTAIN,
                          curve_fraction, curve_inverse, curve_mean)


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



class CurveTests(unittest.TestCase):
    SR = 10000
    N = 2000  # samples per stage (0.2 s at 10 kHz)

    def stage_levels(self, k):
        env = ADSR(0.2, 0.2, 0.25, 0.2, self.SR, curve=k)
        env.gate_on()
        attack = [env.next() for _ in range(self.N)]
        decay = [env.next() for _ in range(self.N)]
        env.gate_off()
        release = [env.next() for _ in range(self.N)]
        return attack, decay, release

    def test_curve_mean_formula(self):
        # Midpoint-rule integral of g over [0, 1] vs the closed form.
        for k in (-6.0, -1.0, 0.0, 0.5, 3.0, 12.0):
            m = 100000
            num = sum(curve_fraction((i + 0.5) / m, k) for i in range(m)) / m
            self.assertAlmostEqual(num, curve_mean(k), places=9, msg=k)

    def test_stage_means_match_analytic_integral(self):
        # Rendered samples sit at u = i/N for i = 1..N, a right Riemann sum,
        # so the mean is within ~1/(2N) of the analytic mean.
        tol = 1.0 / self.N
        for k in (-6.0, 0.0, 4.0, 10.0):
            attack, decay, release = self.stage_levels(k)
            g = curve_mean(k)
            self.assertAlmostEqual(sum(attack) / self.N, g, delta=tol, msg=k)
            # decay: 1 - (1 - S) g, S = 0.25
            self.assertAlmostEqual(sum(decay) / self.N, 1.0 - 0.75 * g,
                                   delta=tol, msg=k)
            # release from sustain: S (1 - g)
            self.assertAlmostEqual(sum(release) / self.N, 0.25 * (1.0 - g),
                                   delta=tol, msg=k)

    def test_endpoints_are_exact_for_any_curve(self):
        for k in (-6.0, 4.0):
            attack, decay, release = self.stage_levels(k)
            self.assertEqual(attack[-1], 1.0)
            self.assertEqual(decay[-1], 0.25)
            self.assertEqual(release[-1], 0.0)
            self.assertTrue(all(a < b for a, b in zip(attack, attack[1:])))

    def test_positive_curve_is_fast_first(self):
        attack, _, release = self.stage_levels(5.0)
        self.assertGreater(attack[self.N // 4], 0.7)   # linear would be 0.25
        self.assertLess(release[self.N // 4], 0.25 * 0.3)

    def test_zero_curve_is_the_linear_envelope(self):
        a = ADSR(0.01, 0.02, 0.5, 0.03, 1000).render(40, 80)
        b = ADSR(0.01, 0.02, 0.5, 0.03, 1000, curve=0.0).render(40, 80)
        self.assertEqual(a, b)

    def test_retrigger_resumes_from_current_level(self):
        env = ADSR(0.1, 0.1, 0.5, 0.1, 1000, curve=4.0)
        env.gate_on()
        for _ in range(60):
            env.next()
        env.gate_off()
        for _ in range(30):
            env.next()
        before = env.level
        env.gate_on()
        after = env.next()
        self.assertGreater(after, before)
        self.assertLess(after - before, 0.05)

    def test_inverse_round_trips(self):
        for k in (-5.0, 0.0, 3.0):
            for u in (0.0, 0.1, 0.5, 0.9, 1.0):
                self.assertAlmostEqual(curve_inverse(curve_fraction(u, k), k), u)

    def test_rejects_extreme_curve(self):
        with self.assertRaises(ValueError):
            ADSR(curve=50.0)



class FastRenderTests(unittest.TestCase):
    """ADSR.render builds stages as lists; it must equal stepping next()."""

    @staticmethod
    def stepped(env, gate, total):
        env.gate_on()
        out = []
        for i in range(total):
            if i == gate:
                env.gate_off()
            out.append(env.next())
        return out

    def test_matches_next_for_every_stage_boundary(self):
        import itertools
        for a, d, s, r, k in itertools.product((0, 0.003, 0.01), (0, 0.02),
                                               (0.0, 0.5, 1.0), (0.001, 0.01),
                                               (0.0, 4.0)):
            for gate in (0, 1, 2, 5, 13, 30, 40):
                for total in (0, 1, 10, 35, 80):
                    fast = ADSR(a, d, s, r, 1000, k)
                    slow = ADSR(a, d, s, r, 1000, k)
                    x = fast.render(gate, total)
                    y = self.stepped(slow, gate, total)
                    case = (a, d, s, r, k, gate, total)
                    self.assertEqual(len(x), len(y), case)
                    for p, q in zip(x, y):
                        self.assertAlmostEqual(p, q, places=12, msg=case)
                    # The generator is left in the same state, too.
                    self.assertEqual((fast.stage, fast._i), (slow.stage, slow._i), case)
                    self.assertAlmostEqual(fast.level, slow.level, places=12)
                    self.assertAlmostEqual(fast.next(), slow.next(), places=12)

    def test_render_from_active_state_retriggers(self):
        env = ADSR(0.01, 0.02, 0.5, 0.03, 1000)
        env.gate_on()
        for _ in range(5):
            env.next()
        levels = env.render(10, 20)
        self.assertGreater(levels[0], 0.5)  # resumed mid-attack, not from 0


if __name__ == "__main__":
    unittest.main()
