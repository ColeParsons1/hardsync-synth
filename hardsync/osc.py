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


def _naive(waveform, t, pulse_width):
    """Naive (aliasing) waveform value at phase ``t`` in [0, 1)."""
    if waveform == "sine":
        return math.sin(TWO_PI * t)
    if waveform == "saw":
        return 2.0 * t - 1.0
    if waveform == "triangle":
        return 1.0 - 4.0 * abs(t - 0.5)
    pw = 0.5 if waveform == "square" else pulse_width
    return 1.0 if t < pw else -1.0


class SyncedOscillator(Oscillator):
    """A slave oscillator whose hard-sync resets are band-limited too.

    A plain :class:`Oscillator` only PolyBLEP-corrects its own edges. When a
    master resets it mid-cycle the waveform jumps by an arbitrary amount at a
    sub-sample instant, and that jump aliases like a naive saw. This class
    tracks every discontinuity inside each sample interval (its own edges
    and the sync reset), and applies the PolyBLEP residual for each one
    scaled by the actual jump height: ``(h/2) d^2`` on the sample before the
    edge and ``-(h/2) (1-d)^2`` on the sample after, where ``d`` is the
    edge's distance to the next sample.

    Without a reset its output equals :class:`Oscillator` with PolyBLEP (to
    rounding), so it is a drop-in replacement for osc2.
    """

    __slots__ = ("_carry",)

    def __init__(self, *args, **kwargs):
        Oscillator.__init__(self, *args, **kwargs)
        # After-edge correction owed to the next sample; None until the first
        # step, which mirrors Oscillator's onset smoothing at phase 0.
        self._carry = None

    def _edges(self, phase, dt, tau0, tau1, events):
        """Append (tau, jump) for edges crossed moving from ``phase`` at
        ``tau0`` to ``tau1`` (fractions of the sample interval)."""
        w = self.waveform
        if w in ("sine", "triangle") or dt <= 0.0:
            return
        if w == "saw":
            edges = ((1.0, -2.0),)
        else:
            pw = 0.5 if w == "square" else self.pulse_width
            edges = ((pw, -2.0), (1.0, 2.0))
        end = phase + dt * (tau1 - tau0)
        base = math.floor(phase)
        for cycle in (base, base + 1.0):
            for at, jump in edges:
                p = cycle + at
                if phase < p <= end:
                    events.append((tau0 + (p - phase) / dt, jump))

    def step(self, freq, sync_at=None):
        """Return the current sample and advance one sample.

        ``sync_at`` is ``None`` or the fraction of this sample interval
        *remaining* after the master wrapped (``master.phase / master_dt``),
        i.e. the reset happens at ``1 - sync_at`` into the interval.
        """
        if not self.antialias:
            v = _naive(self.waveform, self.phase, self.pulse_width)
            t = self.phase + freq / self.sample_rate
            self.wrapped = t >= 1.0
            self.phase = t - math.floor(t)
            if sync_at is not None:
                self.phase = (min(max(sync_at, 0.0), 1.0)
                              * freq / self.sample_rate) % 1.0
            return v
        dt = freq / self.sample_rate
        t = self.phase
        if self._carry is None:
            # Oscillator treats a phase below dt as "just after the wrap
            # edge"; do the same on the first sample so both agree exactly.
            self._carry = 0.0
            if self.waveform in ("saw", "square", "pulse") and 0.0 < dt and t < dt:
                x = t / dt
                edge = -2.0 if self.waveform == "saw" else 2.0
                self._carry = -0.5 * edge * (1.0 - x) * (1.0 - x)
        v = _naive(self.waveform, t, self.pulse_width) + self._carry
        events = []
        if sync_at is None:
            self._edges(t, dt, 0.0, 1.0, events)
            end = t + dt
            self.wrapped = end >= 1.0
        else:
            d = min(max(sync_at, 0.0), 1.0)
            tr = 1.0 - d
            self._edges(t, dt, 0.0, tr, events)
            pre = (t + dt * tr) % 1.0
            jump = _naive(self.waveform, 0.0, self.pulse_width) - \
                _naive(self.waveform, pre, self.pulse_width)
            if jump:
                events.append((tr, jump))
            self._edges(0.0, dt, tr, 1.0, events)
            end = dt * d
            self.wrapped = True
        carry = 0.0
        for tau, h in events:
            dist = 1.0 - tau
            v += 0.5 * h * dist * dist
            carry -= 0.5 * h * (1.0 - dist) * (1.0 - dist)
        self._carry = carry
        self.phase = end - math.floor(end)
        return v
