"""ADSR envelope generator with linear or exponential stages.

Stages are counted in whole samples so their lengths are exact:
an attack of ``a`` seconds reaches 1.0 after ``round(a * sample_rate)``
samples. Releasing from any stage ramps linearly from the current level to
zero over the release time, so a note released during its attack does not
click.

``curve`` bends every stage. With progress ``u`` in [0, 1] through a stage,
the stage moves by the fraction

    g(u) = (1 - exp(-k u)) / (1 - exp(-k))        (k = curve, g = u at k = 0)

of its distance. ``k > 0`` moves fast first and settles slowly (the
analog-style "exponential" attack, decay and release); ``k < 0`` starts slow.
The mean of g over a stage is 1 / (1 - exp(-k)) - 1 / k, which the tests use
to check the rendered curve against its analytic integral.
"""

import math

IDLE = "idle"
ATTACK = "attack"
DECAY = "decay"
SUSTAIN = "sustain"
RELEASE = "release"


MAX_CURVE = 20.0


def curve_fraction(u, k):
    """Shape function g(u) for curve ``k`` (see the module docstring)."""
    if k == 0.0:
        return u
    return (1.0 - math.exp(-k * u)) / (1.0 - math.exp(-k))


def curve_inverse(g, k):
    """Inverse of :func:`curve_fraction`: the progress u with g(u) = ``g``."""
    if k == 0.0:
        return g
    return -math.log(1.0 - g * (1.0 - math.exp(-k))) / k


def curve_mean(k):
    """Analytic mean of g(u) over [0, 1]."""
    if k == 0.0:
        return 0.5
    return 1.0 / (1.0 - math.exp(-k)) - 1.0 / k


def _samples(seconds, sample_rate):
    if seconds < 0:
        raise ValueError("envelope times must be >= 0")
    return max(1, int(round(seconds * sample_rate)))


class ADSR(object):
    """Attack / decay / sustain / release envelope, one sample per ``next()``."""

    __slots__ = ("attack_n", "decay_n", "sustain", "release_n", "curve",
                 "stage", "level", "_i", "_release_from")

    def __init__(self, attack=0.01, decay=0.1, sustain=0.7, release=0.2,
                 sample_rate=44100, curve=0.0):
        if not 0.0 <= sustain <= 1.0:
            raise ValueError("sustain must be within [0, 1]")
        if not -MAX_CURVE <= curve <= MAX_CURVE:
            raise ValueError("curve must be within [-%g, %g]"
                             % (MAX_CURVE, MAX_CURVE))
        self.curve = float(curve)
        self.attack_n = _samples(attack, sample_rate)
        self.decay_n = _samples(decay, sample_rate)
        self.release_n = _samples(release, sample_rate)
        self.sustain = float(sustain)
        self.stage = IDLE
        self.level = 0.0
        self._i = 0
        self._release_from = 0.0

    @property
    def active(self):
        return self.stage != IDLE

    def gate_on(self):
        """Start (or retrigger) the attack from the current level."""
        self.stage = ATTACK
        # Retrigger smoothly: resume the attack ramp at the current level.
        level = min(max(self.level, 0.0), 1.0)
        self._i = int(round(curve_inverse(level, self.curve) * self.attack_n))

    def gate_off(self):
        """Enter the release stage from wherever the envelope is."""
        if self.stage != IDLE:
            self.stage = RELEASE
            self._i = 0
            self._release_from = self.level

    def _shape(self, u):
        return curve_fraction(u, self.curve)

    def next(self):
        """Advance one sample and return the new level."""
        st = self.stage
        if st == ATTACK:
            self._i += 1
            if self._i >= self.attack_n:
                self.level = 1.0
                self.stage = DECAY
                self._i = 0
            else:
                self.level = self._shape(self._i / self.attack_n)
        elif st == DECAY:
            self._i += 1
            if self._i >= self.decay_n:
                self.level = self.sustain
                self.stage = SUSTAIN
                self._i = 0
            else:
                self.level = 1.0 - (1.0 - self.sustain) * self._shape(
                    self._i / self.decay_n)
        elif st == SUSTAIN:
            self.level = self.sustain
        elif st == RELEASE:
            self._i += 1
            if self._i >= self.release_n:
                self.level = 0.0
                self.stage = IDLE
                self._i = 0
            else:
                self.level = self._release_from * (1.0 - self._shape(
                    self._i / self.release_n))
        return self.level

    def render(self, gate_samples, total_samples):
        """Gate on for ``gate_samples``, then release; return ``total_samples`` levels.

        From the idle state this builds each stage as a list in one pass
        (the same values ``next()`` would produce); otherwise it steps.
        """
        if self.stage != IDLE or self.level != 0.0:
            self.gate_on()
            out = []
            for i in range(total_samples):
                if i == gate_samples:
                    self.gate_off()
                out.append(self.next())
            return out
        shape = self._shape
        an, dn, rn, sus = self.attack_n, self.decay_n, self.release_n, self.sustain
        gate = min(gate_samples, total_samples)
        out = [shape(j / an) for j in range(1, min(an, gate + 1))]
        if len(out) < gate:
            out.append(1.0)
            depth = 1.0 - sus
            out.extend(1.0 - depth * shape(j / dn)
                       for j in range(1, min(dn, gate - len(out) + 1)))
            if len(out) < gate:
                out.append(sus)
                out.extend([sus] * (gate - len(out)))
        start = out[-1] if out else 0.0
        if gate < total_samples:
            rel = total_samples - gate
            out.extend(start * (1.0 - shape(j / rn)) for j in range(1, min(rn, rel + 1)))
            if len(out) < total_samples:
                out.append(0.0)
                out.extend([0.0] * (total_samples - len(out)))
        # Leave the generator in the state next() would have reached.
        if gate < total_samples:
            done = total_samples - gate
            if done >= rn:
                self.stage, self._i, self.level = IDLE, 0, 0.0
            else:
                self.stage, self._i = RELEASE, done
                self._release_from, self.level = start, out[-1]
        else:
            self._sync_gated(gate, out[-1] if out else 0.0)
        return out

    def _sync_gated(self, n, level):
        """Set the state after ``n`` gated samples from idle."""
        an, dn = self.attack_n, self.decay_n
        self.level = level
        if n < an:
            self.stage, self._i = ATTACK, n
        elif n < an + dn:
            self.stage, self._i = DECAY, n - an
        else:
            self.stage, self._i = SUSTAIN, 0
