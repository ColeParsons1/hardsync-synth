import contextlib
import io
import os
import shutil
import tempfile
import unittest
import wave

from hardsync.__main__ import main

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLUCK = os.path.join(ROOT, "patches", "pluck.json")


def run_cli(argv):
    """Run the CLI in-process; return (exit code, stdout, stderr)."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = main(argv)
        except SystemExit as exc:  # argparse errors
            code = exc.code
    return code, out.getvalue(), err.getvalue()


class CliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def path(self, name):
        return os.path.join(self.tmp, name)

    def test_render_writes_wav(self):
        out = self.path("r.wav")
        code, stdout, _ = run_cli(["render", "--patch", PLUCK, "--out", out,
                                   "--notes", "E4:1/4"])
        self.assertEqual(code, 0)
        self.assertIn("patch: Highpass Pluck", stdout)
        with wave.open(out, "rb") as w:
            self.assertEqual(w.getframerate(), 44100)

    def test_rate_before_subcommand_is_honoured(self):
        out = self.path("r.wav")
        code, _, _ = run_cli(["--rate", "22050", "render", "--patch", PLUCK,
                              "--out", out, "--notes", "E4:1/4"])
        self.assertEqual(code, 0)
        with wave.open(out, "rb") as w:
            self.assertEqual(w.getframerate(), 22050)

    def test_rate_after_subcommand_is_honoured(self):
        out = self.path("r.wav")
        run_cli(["render", "--patch", PLUCK, "--out", out, "--notes", "E4:1/4",
                 "--rate", "32000"])
        with wave.open(out, "rb") as w:
            self.assertEqual(w.getframerate(), 32000)

    def test_out_before_subcommand_is_honoured(self):
        out = self.path("early.wav")
        code, stdout, _ = run_cli(["--out", out, "render", "--patch", PLUCK,
                                   "--notes", "E4:1/4"])
        self.assertEqual(code, 0)
        self.assertTrue(os.path.exists(out))
        self.assertIn(out, stdout)

    def test_missing_patch_is_a_clean_error(self):
        code, _, err = run_cli(["render", "--patch", self.path("nope.json"),
                                "--out", self.path("x.wav")])
        self.assertEqual(code, 2)
        self.assertIn("error:", err)

    def test_bad_tempo_is_a_clean_error(self):
        for bpm in ("0", "-100", "nan"):
            code, _, err = run_cli(["render", "--patch", PLUCK, "--out",
                                    self.path("t.wav"), "--bpm", bpm])
            self.assertEqual(code, 2, bpm)
            self.assertIn("error: bpm must be", err)
            self.assertFalse(os.path.exists(self.path("t.wav")))

    def test_bad_sample_rate_is_rejected(self):
        for rate in ("0", "-44100", "100", "10000000", "fast"):
            code, _, err = run_cli(["--demo", "--rate", rate,
                                    "--out", self.path("d.wav")])
            self.assertEqual(code, 2, rate)
            self.assertIn("argument --rate", err)
            code, _, err = run_cli(["render", "--patch", PLUCK, "--rate", rate,
                                    "--out", self.path("d.wav")])
            self.assertEqual(code, 2, rate)
        self.assertFalse(os.path.exists(self.path("d.wav")))

    def test_empty_note_string_is_rejected(self):
        code, _, err = run_cli(["render", "--patch", PLUCK, "--notes", " ",
                                "--out", self.path("e.wav")])
        self.assertEqual(code, 2)
        self.assertIn("empty", err)
        self.assertFalse(os.path.exists(self.path("e.wav")))

    def test_alias_reports_polyblep_gain(self):
        code, stdout, _ = run_cli(["alias", "--wave", "saw", "--freqs", "440"])
        self.assertEqual(code, 0)
        row = [line for line in stdout.splitlines() if line.startswith("saw")][0]
        _, freq, naive, blep, gain = row.split()
        self.assertEqual(float(freq), 440.0)
        self.assertGreater(float(gain), 14.0)
        self.assertAlmostEqual(float(naive) - float(blep), float(gain), delta=0.11)

    def test_alias_rejects_bad_arguments(self):
        self.assertEqual(run_cli(["alias", "--freqs", "5"])[0], 2)
        self.assertEqual(run_cli(["alias", "--wave", "noise"])[0], 2)
        self.assertEqual(run_cli(["alias", "--pulse-width", "1.5"])[0], 2)

    def read_peak(self, path):
        import struct
        with wave.open(path, "rb") as w:
            data = w.readframes(w.getnframes())
        return max(abs(v) for v in struct.unpack("<%dh" % (len(data) // 2), data))

    def test_peak_db_sets_normalisation_target(self):
        out = self.path("p.wav")
        code, stdout, _ = run_cli(["render", "--patch", PLUCK, "--out", out,
                                   "--notes", "E4:1/4", "--peak-db", "-6"])
        self.assertEqual(code, 0)
        self.assertIn("peak -6.0 dBFS", stdout)
        self.assertAlmostEqual(self.read_peak(out) / 32767.0, 10 ** (-6 / 20.0),
                               places=4)

    def test_legato_changes_gate_length(self):
        short, full = self.path("s.wav"), self.path("f.wav")
        run_cli(["render", "--patch", PLUCK, "--out", short, "--notes", "E4:4",
                 "--legato", "0.1"])
        run_cli(["render", "--patch", PLUCK, "--out", full, "--notes", "E4:4",
                 "--legato", "1"])
        with open(short, "rb") as a, open(full, "rb") as b:
            self.assertNotEqual(a.read(), b.read())

    def test_bad_legato_and_peak_are_rejected(self):
        for extra in (["--legato", "0"], ["--legato", "1.5"],
                      ["--peak-db", "3"], ["--peak-db", "-100"]):
            code, _, err = run_cli(["render", "--patch", PLUCK, "--out",
                                    self.path("b.wav")] + extra)
            self.assertEqual(code, 2, extra)
            self.assertIn("error:", err)

    def test_show_prints_loadable_resolved_patch(self):
        import json
        from hardsync.patch import load_patch, normalize_patch
        code, stdout, _ = run_cli(["show", PLUCK])
        self.assertEqual(code, 0)
        shown = json.loads(stdout)
        self.assertEqual(shown, load_patch(PLUCK))
        self.assertEqual(normalize_patch(shown), shown)
        self.assertIn("pulse_width", shown["osc1"])  # a default filled in

    def test_show_reports_bad_patch(self):
        bad = self.path("bad.json")
        with open(bad, "w") as fh:
            fh.write('{"fliter": {}}')
        code, _, err = run_cli(["show", bad])
        self.assertEqual(code, 2)
        self.assertIn("unknown patch key 'fliter'", err)

    def test_bad_a4_is_a_clean_error(self):
        code, _, err = run_cli(["render", "--patch", PLUCK, "--a4", "1000",
                                "--out", self.path("a.wav")])
        self.assertEqual(code, 2)
        self.assertIn("error: a4 must be", err)

    def test_patches_lists_bundled_patches(self):
        code, stdout, _ = run_cli(["patches"])
        self.assertEqual(code, 0)
        self.assertIn("saw_lead.json", stdout)
        self.assertIn("[sync]", stdout)


if __name__ == "__main__":
    unittest.main()
