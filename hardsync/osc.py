"""Phase-accumulator oscillators: sine, saw, square, pulse and triangle.

Saw, square and pulse use PolyBLEP correction around their discontinuities,
which removes most of the audible aliasing a naive implementation produces
without needing oversampling. Set ``antialias=False`` to get the textbook
naive waveforms (useful for tests and for a harsher, lo-fi sound).

Each oscillator records whether its phase wrapped on the last step in
``wrapped``. A :class:`~hardsync.voice.Voice` uses that flag to implement hard
sync: when the master oscillator wraps, the slave's phase is reset.
"""

import math

TWO_PI = 2.0 * math.pi
WAVEFORMS = ("sine", "saw", "square", "pulse", "triangle")


def polyblep(t, dt):
    """Polynomial band-limited step residual for phase ``t`` in [0, 1).

    ``dt`` is the phase increment per sample (freq / sample_rate). The
    returned value is subtracted from (or added to) a naive waveform at a
    discontinuity to smooth it over one sample on either side.
    """
    if dt <= 0.0:
        return 0.0
    if t < dt:
        x = t / dt
        return x + x - x * x - 1.0
    if t > 1.0 - dt:
        x = (t - 1.0) / dt
        return x * x + x + x + 1.0
    return 0.0


class Oscillator(object):
    """A single audio-rate oscillator driven one sample at a time."""

    __slots__ = ("waveform", "sample_rate", "pulse_width", "antialias",
                 "phase", "wrapped")

    def __init__(self, waveform="sine", sample_rate=44100, pulse_width=0.5,
                 antialias=True, phase=0.0):
        if waveform not in WAVEFORMS:
            raise ValueError("unknown waveform %r (expected one of %s)"
                             % (waveform, ", ".join(WAVEFORMS)))
        if not 0.0 < pulse_width < 1.0:
            raise ValueError("pulse_width must be strictly between 0 and 1")
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        self.waveform = waveform
        self.sample_rate = float(sample_rate)
        self.pulse_width = float(pulse_width)
        self.antialias = bool(antialias)
        self.phase = phase % 1.0
        self.wrapped = False

    def reset(self, phase=0.0):
        """Jump to ``phase`` (cycles, wrapped into [0, 1))."""
        self.phase = phase % 1.0

    def step(self, freq):
        """Return the current sample and advance the phase by one sample."""
        dt = freq / self.sample_rate
        t = self.phase
        w = self.waveform
        if w == "sine":
            v = math.sin(TWO_PI * t)
        elif w == "saw":
            v = 2.0 * t - 1.0
            if self.antialias:
                v -= polyblep(t, dt)
        elif w == "triangle":
            v = 1.0 - 4.0 * abs(t - 0.5)
        else:
            pw = 0.5 if w == "square" else self.pulse_width
            v = 1.0 if t < pw else -1.0
            if self.antialias:
                v += polyblep(t, dt)
                v -= polyblep((t + 1.0 - pw) % 1.0, dt)
        t += dt
        if t >= 1.0:
            t -= math.floor(t)
            self.wrapped = True
        else:
            self.wrapped = False
        self.phase = t
        return v

    def render(self, freq, n):
        """Render ``n`` samples at a constant frequency."""
        step = self.step
        return [step(freq) for _ in range(n)]
