"""A monophonic subtractive voice: 2 oscillators + noise -> biquad -> VCA.

Signal flow per sample::

    LFO --vibrato--> osc1 ---------------\\
                      | wrap (hard sync)  +--> mix --> biquad --> x amp env --> out
                      v                  /       ^ cutoff from filter env,
    filter env --> osc2 pitch ---------/          keytracking
    noise -----------------------------/

When ``osc2.sync`` is true, osc2's phase is reset every time osc1 completes a
cycle. Sweeping osc2's pitch above osc1 (via ``osc2.pitch_env``) then gives
the classic tearing hard-sync lead sound while the perceived pitch stays
locked to osc1.
"""

import math
import random

from .env import ADSR
from .filter import Biquad
from .osc import Oscillator, SyncedOscillator

CONTROL_PERIOD = 16  # samples between filter coefficient updates
MIDDLE_C = 261.6255653005986


def noise_seed(seed, note_index):
    """Seed for a note's noise generator.

    Note 0 uses the patch seed unchanged; later notes get a derived string
    seed (``random.Random`` hashes strings deterministically).
    """
    if note_index == 0:
        return seed
    return "%s/%d" % (seed, note_index)


class Voice(object):
    def __init__(self, patch, sample_rate=44100):
        self.patch = patch
        self.sample_rate = sample_rate

    def render_note(self, freq, duration, velocity=1.0, max_release=None,
                    note_index=0):
        """Render one note: ``duration`` seconds of gate plus its release tail.

        The tail runs until the amp envelope's release finishes. Passing
        ``max_release`` (seconds) truncates it earlier, which can click.

        Returns a list of float samples. Rendering is fully deterministic for
        a given patch and ``note_index``: noise comes from a generator seeded
        with ``patch['seed']`` and the note's index, so every note in a
        sequence (and every note of a chord) gets its own noise.
        """
        p = self.patch
        sr = self.sample_rate
        o1p, o2p, fp = p["osc1"], p["osc2"], p["filter"]
        osc1 = Oscillator(o1p["wave"], sr, o1p["pulse_width"])
        sync = bool(o2p["sync"])
        # A synced slave band-limits its reset jumps as well as its own edges.
        osc2 = (SyncedOscillator if sync else Oscillator)(
            o2p["wave"], sr, o2p["pulse_width"])
        ae = p["amp_env"]
        fe = p["filter_env"]
        amp_env = ADSR(ae["attack"], ae["decay"], ae["sustain"], ae["release"],
                       sr, ae["curve"])
        flt_env = ADSR(fe["attack"], fe["decay"], fe["sustain"], fe["release"],
                       sr, fe["curve"])
        flt = Biquad(fp["type"], fp["cutoff"], fp["resonance"], sr)
        rng = random.Random(noise_seed(p["seed"], note_index))

        l1, l2, noise = o1p["level"], o2p["level"], p["noise"]
        inv_sr = 1.0 / sr
        ratio2 = 2.0 ** (o2p["octave"] + o2p["detune_cents"] / 1200.0)
        pitch_env = o2p["pitch_env"]
        base_cut = fp["cutoff"] * 2.0 ** (fp["keytrack"] * math.log(freq / MIDDLE_C, 2))
        env_amt = fp["env_amount"]
        lfo_rate = p["lfo"]["rate"]
        vib = p["lfo"]["vibrato_cents"]
        gain = p["gain"] * velocity
        two_pi_lfo = 2.0 * math.pi * lfo_rate / sr

        gate_n = max(1, int(round(duration * sr)))
        if max_release is None:
            # Release always starts from the gate-off sample and lasts exactly
            # release_n samples, so this bound is never hit early.
            limit = gate_n + amp_env.release_n + 1
        else:
            limit = gate_n + int(max_release * sr)
        amp_env.gate_on()
        flt_env.gate_on()
        out = []
        append = out.append
        i = 0
        fenv = 0.0
        while i < limit:
            if i == gate_n:
                amp_env.gate_off()
                flt_env.gate_off()
            fenv = flt_env.next()
            if i % CONTROL_PERIOD == 0:
                flt.set(base_cut * 2.0 ** (env_amt * fenv))
            f1 = freq
            if vib:
                f1 = freq * 2.0 ** (vib * math.sin(two_pi_lfo * i) / 1200.0)
            f2 = f1 * ratio2
            if pitch_env:
                f2 *= 2.0 ** (pitch_env * fenv / 12.0)
            s = l1 * osc1.step(f1)
            if sync:
                # The master wrapped osc1.phase / dt1 samples before the next
                # sample; the slave resets at that sub-sample instant (after
                # producing this sample) and band-limits the jump.
                at = osc1.phase / (f1 * inv_sr) if osc1.wrapped else None
                v2 = osc2.step(f2, at)
                if l2:
                    s += l2 * v2
            elif l2:
                s += l2 * osc2.step(f2)
            if noise:
                s += noise * (2.0 * rng.random() - 1.0)
            a = amp_env.next()
            append(flt.process_sample(s) * a * gain)
            i += 1
            if i > gate_n and not amp_env.active:
                break
        return out
