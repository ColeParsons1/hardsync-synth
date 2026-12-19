import os
import shutil
import tempfile
import unittest

from hardsync.patch import DEFAULT_PATCH, PatchError, load_patch, normalize_patch, save_patch

PATCH_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "patches")


class PatchTests(unittest.TestCase):
    def test_defaults_fill_missing_keys(self):
        p = normalize_patch({"osc1": {"wave": "square"}})
        self.assertEqual(p["osc1"]["wave"], "square")
        self.assertEqual(p["osc1"]["level"], DEFAULT_PATCH["osc1"]["level"])
        self.assertEqual(p["filter"], DEFAULT_PATCH["filter"])

    def test_bundled_patches_load(self):
        names = [f for f in os.listdir(PATCH_DIR)
                 if f.endswith(".json") and not f.startswith(".")]
        self.assertGreaterEqual(len(names), 4)
        for name in names:
            p = load_patch(os.path.join(PATCH_DIR, name))
            self.assertIn("name", p)

    def test_every_bundled_patch_renders_its_sequence(self):
        import math
        from hardsync.render import peak, render_sequence
        for name in sorted(os.listdir(PATCH_DIR)):
            if not name.endswith(".json") or name.startswith("."):
                continue
            p = load_patch(os.path.join(PATCH_DIR, name))
            self.assertIsNotNone(p["sequence"], name)
            out = render_sequence(p, sample_rate=8000)
            self.assertGreater(len(out), 8000, name)
            self.assertTrue(all(math.isfinite(x) for x in out), name)
            self.assertGreater(peak(out), 0.05, name)

    def test_rejects_unknown_keys_and_bad_values(self):
        for bad in ({"fliter": {}},
                    {"osc1": {"wave": "noise"}},
                    {"filter": {"type": "comb"}},
                    {"filter": {"cutoff": 5}},
                    {"amp_env": {"sustain": 2}},
                    {"osc2": {"pulse_width": 0}},
                    {"sequence": {"bpm": 100}},
                    {"sequence": {"notes": "A4:1", "bpm": 0}},
                    {"sequence": {"notes": "A4:1", "bpm": "fast"}},
                    {"sequence": {"notes": "A4:1", "tempo": 90}},
                    {"sequence": {"notes": "H4:1"}},
                    {"sequence": {"notes": 42}}):
            with self.assertRaises(PatchError, msg=repr(bad)):
                normalize_patch(bad)

    def test_rejects_wrong_value_types(self):
        # Each of these used to slip through (or crash later with a
        # TypeError traceback during rendering).
        for bad in ({"osc2": {"sync": "false"}},
                    {"osc2": {"sync": 1}},
                    {"osc1": {"pulse_width": "0.5"}},
                    {"osc1": {"level": True}},
                    {"noise": "lots"},
                    {"gain": None},
                    {"seed": [1, 2]},
                    {"seed": 1.5},
                    {"name": 7},
                    {"amp_env": {"attack": "0.1"}},
                    {"amp_env": {"release": float("inf")}},
                    {"amp_env": {"release": 120}},
                    {"filter_env": {"decay": float("nan")}},
                    {"filter": {"cutoff": float("nan")}},
                    {"amp_env": {"curve": 50}},
                    {"filter_env": {"curve": "exp"}}):
            with self.assertRaises(PatchError, msg=repr(bad)):
                normalize_patch(bad)

    def test_accepts_string_seed_and_integer_numbers(self):
        p = normalize_patch({"seed": "lead-1", "gain": 1, "noise": 0})
        self.assertEqual(p["seed"], "lead-1")

    def test_save_load_round_trip(self):
        tmp = tempfile.mkdtemp()
        try:
            p = normalize_patch({"osc2": {"sync": True, "pitch_env": 12}})
            path = os.path.join(tmp, "p.json")
            save_patch(p, path)
            self.assertEqual(load_patch(path), p)
            with open(path, "w") as fh:
                fh.write("{not json")
            with self.assertRaises(PatchError):
                load_patch(path)
        finally:
            shutil.rmtree(tmp)


if __name__ == "__main__":
    unittest.main()
