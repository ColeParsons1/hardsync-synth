"""Note sequences and WAV output (44.1 kHz, mono, 16-bit PCM via ``wave``)."""

import math
import re
import struct
import wave
from fractions import Fraction

from .voice import Voice

SAMPLE_RATE = 44100
NOTE_OFFSETS = {"C": -9, "D": -7, "E": -5, "F": -4, "G": -2, "A": 0, "B": 2}
_NOTE_RE = re.compile(r"^([A-Ga-g])([#b]?)(-?\d)$")

MIN_A4 = 400.0
MAX_A4 = 480.0
MIN_BPM = 1.0
MAX_BPM = 1000.0

DEFAULT_NOTES = "A3:1/2 C4:1/2 E4:1/2 A4:1/2 G4:1/2 E4:1/2 D4:1 A3:2"


def note_to_freq(name, a4=440.0):
    """Convert scientific pitch (``A4``, ``C#5``, ``Bb2``) to Hz."""
    m = _NOTE_RE.match(name.strip())
    if not m:
        raise ValueError("bad note name %r" % name)
    letter, accidental, octave = m.groups()
    semis = NOTE_OFFSETS[letter.upper()] + (int(octave) - 4) * 12
    if accidental == "#":
        semis += 1
    elif accidental == "b":
        semis -= 1
    return a4 * 2.0 ** (semis / 12.0)


def parse_notes(text):
    """Parse ``"A3:1/2 C4+E4:1 r:1/4"`` into ``[(freqs, beats), ...]``.

    Each token is ``NOTE[+NOTE...]:BEATS[@VELOCITY]``; ``r`` is a rest. Beats
    may be an integer, decimal or fraction. A list of frequencies allows
    chords. Velocities are dropped here; see :func:`parse_events`.
    """
    return [(freqs, beats) for freqs, beats, _ in parse_events(text)]


def parse_events(text, a4=440.0):
    """Like :func:`parse_notes` but return ``(freqs, beats, velocity)``.

    An optional ``@VELOCITY`` suffix (0 to 1, default 1) scales that note's
    level, e.g. ``"A3:1/2@0.5 A3:1/2"`` plays a soft then a full note.
    """
    events = []
    for token in text.split():
        velocity = 1.0
        if "@" in token:
            token, vel = token.rsplit("@", 1)
            try:
                velocity = float(vel)
            except ValueError:
                raise ValueError("bad velocity %r in %r" % (vel, token + "@" + vel))
            if not 0.0 <= velocity <= 1.0:  # also rejects nan
                raise ValueError("velocity must be within [0, 1] in %r"
                                 % (token + "@" + vel))
        if ":" not in token:
            raise ValueError("note token %r needs ':beats'" % token)
        pitch, beats = token.rsplit(":", 1)
        try:
            b = float(Fraction(beats))
        except (ValueError, ZeroDivisionError):
            raise ValueError("bad duration in %r" % token)
        if b <= 0:
            raise ValueError("duration must be positive in %r" % token)
        if pitch.lower() == "r":
            freqs = []
        else:
            freqs = [note_to_freq(n, a4) for n in pitch.split("+")]
        events.append((freqs, b, velocity))
    return events


def check_bpm(bpm):
    """Return ``bpm`` as a float, rejecting non-numeric, zero or absurd tempos."""
    if isinstance(bpm, bool):
        raise ValueError("bpm must be a number, got %r" % (bpm,))
    try:
        value = float(bpm)
    except (TypeError, ValueError):
        raise ValueError("bpm must be a number, got %r" % (bpm,))
    if not MIN_BPM <= value <= MAX_BPM:
        raise ValueError("bpm must be within [%g, %g], got %g"
                         % (MIN_BPM, MAX_BPM, value))
    return value


def mix_into(buf, samples, start):
    """Add ``samples`` into ``buf`` beginning at index ``start`` (growing it)."""
    end = start + len(samples)
    if end > len(buf):
        buf.extend([0.0] * (end - len(buf)))
    for j, s in enumerate(samples):
        buf[start + j] += s
    return buf


def render_sequence(patch, notes=None, bpm=None, sample_rate=SAMPLE_RATE,
                    legato=0.9, velocity=1.0, buf=None, offset=0.0, a4=440.0):
    """Render a note string with ``patch`` and return float samples.

    ``legato`` is the fraction of each step the gate is held. Notes are mixed
    additively so release tails overlap the next note. When ``buf`` is given
    the result is mixed into it starting ``offset`` seconds in. ``a4`` is
    the tuning reference in Hz.
    """
    if isinstance(a4, bool) or not isinstance(a4, (int, float)) \
            or not MIN_A4 <= a4 <= MAX_A4:
        raise ValueError("a4 must be within [%g, %g] Hz" % (MIN_A4, MAX_A4))
    seq = patch.get("sequence") or {}
    if notes is None:
        notes = seq.get("notes", DEFAULT_NOTES)
    if bpm is None:
        bpm = seq.get("bpm", 120)
    bpm = check_bpm(bpm)
    if offset < 0:
        raise ValueError("offset must be >= 0 seconds")
    beat = 60.0 / bpm
    voice = Voice(patch, sample_rate)
    delay = patch.get("delay") or {}
    wet = delay.get("mix", 0.0) > 0.0
    if wet:
        # Render this part on its own so the echoes apply only to it.
        target, out, t = buf, [], 0.0
    else:
        out = buf if buf is not None else []
        t = offset
    index = 0
    for freqs, beats, note_vel in parse_events(notes, a4):
        dur = beats * beat
        start = int(round(t * sample_rate))
        for f in freqs:
            mix_into(out, voice.render_note(f, dur * legato, velocity * note_vel,
                                            note_index=index), start)
            index += 1
        t += dur
    end = int(round(t * sample_rate))
    if len(out) < end:
        out.extend([0.0] * (end - len(out)))
    if wet:
        out = apply_delay(out, sample_rate, delay["time"], delay["feedback"],
                          delay["mix"])
        start = int(round(offset * sample_rate))
        if target is not None:
            return mix_into(target, out, start)
        if start:
            out = [0.0] * start + out
    return out


def apply_delay(samples, sample_rate, time, feedback, mix, floor_db=-60.0):
    """Feedback echo: ``y = x + mix * w`` with ``w[n] = x[n-d] + feedback * w[n-d]``.

    ``d`` is ``time`` seconds rounded to samples. The output is extended
    until the echoes have decayed by ``floor_db`` (at most 10 s of tail),
    so the last repeat is not cut off.
    """
    d = max(1, int(round(time * sample_rate)))
    repeats = 1
    if feedback > 0.0:
        repeats = 1 + int(math.ceil((floor_db / 20.0) * math.log(10.0)
                                    / math.log(feedback)))
    tail = min(d * repeats, int(10 * sample_rate))
    x = list(samples) + [0.0] * tail
    w = [0.0] * len(x)
    for n in range(d, len(x)):
        w[n] = x[n - d] + feedback * w[n - d]
    return [a + mix * b for a, b in zip(x, w)]


def peak(samples):
    return max((abs(s) for s in samples), default=0.0)


PEAK_TARGET = 10.0 ** (-1.0 / 20.0)  # exactly -1 dBFS


def normalize(samples, target=PEAK_TARGET):
    """Scale so the absolute peak equals ``target`` (default -1 dBFS)."""
    pk = peak(samples)
    if pk == 0.0:
        return list(samples)
    g = target / pk
    return [s * g for s in samples]


def to_pcm16(samples):
    """Clip to [-1, 1] and pack as little-endian signed 16-bit frames."""
    ints = []
    for s in samples:
        if s > 1.0:
            s = 1.0
        elif s < -1.0:
            s = -1.0
        ints.append(int(round(s * 32767.0)))
    return struct.pack("<%dh" % len(ints), *ints)


def write_wav(path, samples, sample_rate=SAMPLE_RATE):
    """Write mono 16-bit PCM WAV. Returns the duration in seconds."""
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(to_pcm16(samples))
    return len(samples) / float(sample_rate)


def dbfs(level):
    return -math.inf if level <= 0 else 20.0 * math.log10(level)
