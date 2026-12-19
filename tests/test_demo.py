import os
import unittest

from hardsync.demo import PARTS, PATCH_DIR, render_demo
from hardsync.patch import load_patch
from hardsync.render import peak


class DemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # 8 kHz keeps the four-part render quick.
        cls.samples, cls.names = render_demo(sample_rate=8000)

    def test_every_part_patch_exists_and_loads(self):
        for fname, notes, bpm, offset, vel in PARTS:
            p = load_patch(os.path.join(PATCH_DIR, fname))
            self.assertGreater(bpm, 0)
            self.assertGreaterEqual(offset, 0)
            self.assertTrue(notes.strip(), p["name"])

    def test_names_follow_part_order(self):
        self.assertEqual(self.names, ["Square Bass", "Pulse Pad", "Saw Lead",
                                      "Hard Sync Lead"])

    def test_mix_is_normalised_and_long_enough(self):
        self.assertAlmostEqual(peak(self.samples), 10 ** (-1 / 20.0), places=9)
        # The longest part is 4 beats at 120 bpm = 2 s; the sync lead starts
        # at 1 s and its echo rings out for several more seconds.
        self.assertGreaterEqual(len(self.samples), 4 * 8000)
        self.assertLess(len(self.samples), 8 * 8000)

    def test_demo_is_deterministic(self):
        again, _ = render_demo(sample_rate=8000)
        self.assertEqual(again, self.samples)


if __name__ == "__main__":
    unittest.main()
