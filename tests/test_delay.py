import unittest

from hardsync.patch import PatchError, normalize_patch
from hardsync.render import apply_delay, render_sequence


class DelayTests(unittest.TestCase):
    def test_impulse_gives_geometric_echoes(self):
        out = apply_delay([1.0] + [0.0] * 9, 100, 0.05, 0.5, 0.8)  # d = 5
        self.assertEqual(out[0], 1.0)
        for k in range(1, 8):
            self.assertAlmostEqual(out[5 * k], 0.8 * 0.5 ** (k - 1), places=12)
        self.assertEqual(sum(1 for i, v in enumerate(out) if v and i % 5), 0)

    def test_tail_reaches_the_floor(self):
        out = apply_delay([1.0], 1000, 0.01, 0.5, 1.0, floor_db=-60.0)
        # 0.5^k < 1e-3 needs k = 10 repeats; the tail holds all of them.
        self.assertGreaterEqual(len(out), 1 + 10 * 10)
        self.assertLess(abs(out[-1]), 1e-3)

    def test_zero_feedback_is_a_single_echo(self):
        out = apply_delay([1.0, 0.0], 10, 0.3, 0.0, 0.5)
        self.assertEqual(out, [1.0, 0.0, 0.0, 0.5, 0.0])

    def test_patch_delay_lengthens_and_keeps_dry_signal(self):
        dry_p = normalize_patch({"amp_env": {"release": 0.01}})
        wet_p = normalize_patch({"amp_env": {"release": 0.01},
                                 "delay": {"time": 0.1, "feedback": 0.3, "mix": 0.5}})
        dry = render_sequence(dry_p, "A3:1", 240, sample_rate=8000)
        wet = render_sequence(wet_p, "A3:1", 240, sample_rate=8000)
        self.assertGreater(len(wet), len(dry) + 800)
        # Before the first echo arrives (800 samples) the two are identical.
        self.assertEqual(wet[:800], dry[:800])

    def test_delayed_part_mixes_into_buffer_at_offset(self):
        p = normalize_patch({"delay": {"time": 0.05, "mix": 0.4}})
        alone = render_sequence(p, "A3:1", 240, sample_rate=8000)
        buf = render_sequence(p, "A3:1", 240, sample_rate=8000, buf=[], offset=0.5)
        self.assertEqual(buf[:4000], [0.0] * 4000)
        self.assertEqual(buf[4000:4000 + len(alone)], alone)

    def test_rejects_bad_delay_settings(self):
        for bad in ({"delay": {"feedback": 1.0}}, {"delay": {"time": 0}},
                    {"delay": {"mix": 2}}, {"delay": {"echo": 1}}):
            with self.assertRaises(PatchError, msg=repr(bad)):
                normalize_patch(bad)


if __name__ == "__main__":
    unittest.main()
