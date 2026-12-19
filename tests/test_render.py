import hashlib
import os
import shutil
import struct
import tempfile
import unittest
import wave

from hardsync.patch import normalize_patch
from hardsync.render import (normalize, note_to_freq, parse_events, parse_notes,
                             render_sequence, to_pcm16, write_wav)
from hardsync.voice import Voice


class NoteTests(unittest.TestCase):
    def test_note_to_freq(self):
        self.assertAlmostEqual(note_to_freq("A4"), 440.0)
        self.assertAlmostEqual(note_to_freq("A3"), 220.0)
        self.assertAlmostEqual(note_to_freq("C4"), 261.6256, places=3)
        self.assertAlmostEqual(note_to_freq("C#4"), note_to_freq("Db4"))
        with self.assertRaises(ValueError):
            note_to_freq("H2")

    def test_parse_notes_with_chords_and_rests(self):
        ev = parse_notes("A4:1/2 r:1 C4+E4:1.5")
        self.assertEqual(len(ev), 3)
        self.assertEqual(ev[0][1], 0.5)
        self.assertEqual(ev[1], ([], 1.0))
        self.assertEqual(len(ev[2][0]), 2)
        with self.assertRaises(ValueError):
            parse_notes("A4")

    def test_parse_velocity_suffix(self):
        ev = parse_events("A4:1/2@0.5 r:1 C4+E4:1@1 G4:1")
        self.assertEqual([e[2] for e in ev], [0.5, 1.0, 1.0, 1.0])
        self.assertEqual(ev[0][1], 0.5)
        self.assertEqual(parse_notes("A4:1/2@0.5")[0][1], 0.5)
        for bad in ("A4:1@", "A4:1@loud", "A4:1@1.5", "A4:1@-0.1", "A4:1@nan"):
            with self.assertRaises(ValueError, msg=bad):
                parse_events(bad)


class WavTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_wav_header_and_duration(self):
        path = os.path.join(self.tmp, "t.wav")
        dur = write_wav(path, [0.0] * 66150)
        self.assertAlmostEqual(dur, 1.5)
        with wave.open(path, "rb") as w:
            self.assertEqual(w.getnchannels(), 1)
            self.assertEqual(w.getsampwidth(), 2)
            self.assertEqual(w.getframerate(), 44100)
            self.assertEqual(w.getnframes(), 66150)
            self.assertEqual(w.getcomptype(), "NONE")
        with open(path, "rb") as fh:
            head = fh.read(44)
        self.assertEqual(head[:4], b"RIFF")
        self.assertEqual(head[8:16], b"WAVEfmt ")
        self.assertEqual(struct.unpack("<H", head[20:22])[0], 1)  # PCM
        self.assertEqual(os.path.getsize(path), 44 + 66150 * 2)

    def test_pcm_clipping(self):
        data = struct.unpack("<4h", to_pcm16([2.0, -2.0, 0.5, 0.0]))
        self.assertEqual(data, (32767, -32767, 16384, 0))

    def test_normalize_peak(self):
        out = normalize([0.1, -0.5, 0.25])
        self.assertAlmostEqual(max(abs(x) for x in out), 10 ** (-1 / 20.0))
        self.assertAlmostEqual(max(abs(x) for x in normalize(out, 0.5)), 0.5)


class SynthesisTests(unittest.TestCase):
    PATCH = {
        "osc1": {"wave": "saw"},
        "osc2": {"wave": "square", "level": 0.3, "detune_cents": 7},
        "noise": 0.1,
        "filter": {"cutoff": 1500, "env_amount": 2},
        "amp_env": {"attack": 0.01, "decay": 0.05, "sustain": 0.5, "release": 0.05},
        "seed": 7,
    }

    def test_render_is_deterministic(self):
        p = normalize_patch(self.PATCH)
        a = to_pcm16(render_sequence(p, "A3:1/2 C4+E4:1/2", 120))
        b = to_pcm16(render_sequence(p, "A3:1/2 C4+E4:1/2", 120))
        self.assertEqual(hashlib.sha256(a).hexdigest(),
                         hashlib.sha256(b).hexdigest())

    def test_seed_changes_noise(self):
        p1 = normalize_patch(self.PATCH)
        p2 = normalize_patch(dict(self.PATCH, seed=8))
        self.assertNotEqual(render_sequence(p1, "A3:1/4", 120),
                            render_sequence(p2, "A3:1/4", 120))

    def test_chord_notes_get_independent_noise(self):
        # Noise-only patch with no keytracking: identical noise in every
        # chord note would sum coherently (3x the RMS of one note); independent
        # noise sums in power (about sqrt(3) = 1.73x).
        p = normalize_patch({"osc1": {"level": 0.0}, "noise": 1.0,
                             "filter": {"cutoff": 20000},
                             "amp_env": {"attack": 0.0, "sustain": 1.0}})
        rms = lambda xs: (sum(x * x for x in xs) / len(xs)) ** 0.5
        one = rms(render_sequence(p, "A3:1", 240, sample_rate=8000))
        three = rms(render_sequence(p, "A3+C4+E4:1", 240, sample_rate=8000))
        self.assertLess(three / one, 2.2)
        self.assertGreater(three / one, 1.3)

    def test_repeated_notes_get_different_noise(self):
        p = normalize_patch({"osc1": {"level": 0.0}, "noise": 1.0,
                             "amp_env": {"attack": 0.0, "sustain": 1.0,
                                         "release": 0.001}})
        out = render_sequence(p, "A3:1 A3:1", 240, sample_rate=8000, legato=1.0)
        step = 2000  # one beat at 240 bpm and 8 kHz
        self.assertNotEqual(out[100:300], out[step + 100:step + 300])

    def test_note_length_includes_release(self):
        p = normalize_patch(self.PATCH)
        samples = Voice(p, 44100).render_note(220.0, 0.1)
        # 0.1 s gate + 0.05 s release, within a sample or two
        self.assertAlmostEqual(len(samples), int(0.15 * 44100), delta=2)
        self.assertLess(abs(samples[-1]), 0.05)

    def test_long_release_tail_is_not_truncated(self):
        p = normalize_patch(dict(self.PATCH, amp_env={"attack": 0.001, "decay": 0.01,
                                                       "sustain": 1.0, "release": 5.0}))
        sr = 8000
        samples = Voice(p, sr).render_note(220.0, 0.1)
        # 0.1 s gate + the full 5 s release, not cut off at 4 s.
        self.assertAlmostEqual(len(samples), int(5.1 * sr), delta=2)
        tail = samples[-200:]
        self.assertLess(max(abs(x) for x in tail), 0.01)

    def test_sequence_length_matches_tempo(self):
        p = normalize_patch(self.PATCH)
        out = render_sequence(p, "A3:1 r:1", 120)  # 2 beats at 120 bpm = 1 s
        self.assertEqual(len(out), 44100)

    def test_rejects_bad_tempo_and_offset(self):
        p = normalize_patch(self.PATCH)
        for bpm in (0, -120, float("nan"), float("inf"), True, "fast"):
            with self.assertRaises(ValueError, msg=repr(bpm)):
                render_sequence(p, "A3:1", bpm)
        with self.assertRaises(ValueError):
            render_sequence(p, "A3:1", 120, buf=[], offset=-0.5)

    def test_note_velocity_scales_level(self):
        p = normalize_patch({"amp_env": {"attack": 0.0, "sustain": 1.0,
                                         "release": 0.001}})
        loud = render_sequence(p, "A3:1", 240, sample_rate=8000)
        soft = render_sequence(p, "A3:1@0.25", 240, sample_rate=8000)
        for a, b in zip(loud, soft):
            self.assertAlmostEqual(b, 0.25 * a, places=12)

    def test_a4_tuning_reference(self):
        self.assertAlmostEqual(parse_events("A4:1", a4=432.0)[0][0][0], 432.0)
        self.assertAlmostEqual(parse_events("A3:1", a4=415.0)[0][0][0], 207.5)
        # A sine at 432 Hz with sync-free defaults completes 432 cycles/s:
        # count upward zero crossings over one second.
        p = normalize_patch({"osc1": {"wave": "sine"}, "filter": {"cutoff": 20000},
                             "amp_env": {"attack": 0.0, "sustain": 1.0}})
        out = render_sequence(p, "A4:2", 120, sample_rate=8000, legato=1.0, a4=432.0)
        seg = out[100:8100]
        ups = sum(1 for a, b in zip(seg, seg[1:]) if a < 0.0 <= b)
        self.assertIn(ups, (431, 432, 433))
        for bad in (300.0, 500.0, float("nan"), "440"):
            with self.assertRaises(ValueError, msg=repr(bad)):
                render_sequence(p, "A4:1", 120, a4=bad)

    def test_hard_sync_locks_period_to_master(self):
        """With sync on, the slave's waveform repeats at the master's period."""
        p = normalize_patch({
            "osc1": {"wave": "sine", "level": 0.0},
            "osc2": {"wave": "saw", "level": 1.0, "sync": True,
                     "detune_cents": 700},
            "filter": {"cutoff": 20000},
            "amp_env": {"attack": 0.0, "decay": 0.0, "sustain": 1.0},
        })
        sr = 44100
        freq = 441.0  # exactly 100 samples per master cycle
        s = Voice(p, sr).render_note(freq, 0.1)
        period = 100
        # Compare two cycles after the filter has settled.
        a = s[2000:2000 + period]
        b = s[2000 + period:2000 + 2 * period]
        self.assertLess(max(abs(x - y) for x, y in zip(a, b)), 1e-6)
        # Without sync the detuned saw does not repeat every 100 samples.
        p["osc2"]["sync"] = False
        u = Voice(p, sr).render_note(freq, 0.1)
        a = u[2000:2000 + period]
        b = u[2000 + period:2000 + 2 * period]
        self.assertGreater(max(abs(x - y) for x, y in zip(a, b)), 0.1)



class CommittedSampleTests(unittest.TestCase):
    def test_out_wav_matches_a_fresh_render(self):
        """The committed out.wav is exactly what the README command makes."""
        import contextlib
        import io
        from hardsync.__main__ import main
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        tmp = tempfile.mkdtemp()
        try:
            fresh = os.path.join(tmp, "out.wav")
            with contextlib.redirect_stdout(io.StringIO()):
                main(["render", "--patch", os.path.join(root, "patches", "saw_lead.json"),
                      "--out", fresh])
            with open(fresh, "rb") as a, open(os.path.join(root, "out.wav"), "rb") as b:
                self.assertEqual(a.read(), b.read())
        finally:
            shutil.rmtree(tmp)


if __name__ == "__main__":
    unittest.main()
