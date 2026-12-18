"""Linear ADSR envelope generator.

Stages are counted in whole samples so their lengths are exact:
an attack of ``a`` seconds reaches 1.0 after ``round(a * sample_rate)``
samples. Releasing from any stage ramps linearly from the current level to
zero over the release time, so a note released during its attack does not
click.
"""

IDLE = "idle"
ATTACK = "attack"
DECAY = "decay"
SUSTAIN = "sustain"
RELEASE = "release"


def _samples(seconds, sample_rate):
    if seconds < 0:
        raise ValueError("envelope times must be >= 0")
    return max(1, int(round(seconds * sample_rate)))


class ADSR(object):
    """Attack / decay / sustain / release envelope, one sample per ``next()``."""

    __slots__ = ("attack_n", "decay_n", "sustain", "release_n",
                 "stage", "level", "_i", "_release_from")

    def __init__(self, attack=0.01, decay=0.1, sustain=0.7, release=0.2,
                 sample_rate=44100):
        if not 0.0 <= sustain <= 1.0:
            raise ValueError("sustain must be within [0, 1]")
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
        self._i = int(round(self.level * self.attack_n))

    def gate_off(self):
        """Enter the release stage from wherever the envelope is."""
        if self.stage != IDLE:
            self.stage = RELEASE
            self._i = 0
            self._release_from = self.level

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
                self.level = self._i / self.attack_n
        elif st == DECAY:
            self._i += 1
            if self._i >= self.decay_n:
                self.level = self.sustain
                self.stage = SUSTAIN
                self._i = 0
            else:
                self.level = 1.0 - (1.0 - self.sustain) * self._i / self.decay_n
        elif st == SUSTAIN:
            self.level = self.sustain
        elif st == RELEASE:
            self._i += 1
            if self._i >= self.release_n:
                self.level = 0.0
                self.stage = IDLE
                self._i = 0
            else:
                self.level = self._release_from * (1.0 - self._i / self.release_n)
        return self.level

    def render(self, gate_samples, total_samples):
        """Gate on for ``gate_samples``, then release; return ``total_samples`` levels."""
        self.gate_on()
        out = []
        for i in range(total_samples):
            if i == gate_samples:
                self.gate_off()
            out.append(self.next())
        return out
