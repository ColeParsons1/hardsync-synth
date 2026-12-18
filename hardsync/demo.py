"""A short multi-part demo: square bass, pulse pad, saw lead and sync lead.

All four parts are rendered with patches from ``patches/`` and mixed into a
single mono buffer, so the demo exercises every oscillator shape, both filter
types used by the bundled patches, the envelopes and hard sync.
"""

import os

from .patch import load_patch
from .render import SAMPLE_RATE, normalize, render_sequence

PATCH_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "patches")

# (patch file, notes, bpm, start offset in seconds, velocity)
PARTS = [
    ("square_bass.json",
     "A1:1/2 A1:1/2 A2:1/2 A1:1/2 F1:1/2 F1:1/2 G1:1/2 G1:1/2", 120, 0.0, 0.8),
    ("pulse_pad.json", "A3+C4+E4:2 F3+A3+C4:1 G3+B3+D4:1", 120, 0.0, 0.7),
    ("saw_lead.json", "E4:1/2 A4:1/2 C5:1/2 B4:1/2", 120, 0.0, 0.6),
    ("sync_lead.json", "A4:1/2 G4:1/2 E4:1/2 D4:1/2", 120, 1.0, 0.55),
]


def render_demo(sample_rate=SAMPLE_RATE, patch_dir=PATCH_DIR):
    """Return (samples, part_names) for the demo mix."""
    buf = []
    names = []
    for fname, notes, bpm, offset, vel in PARTS:
        patch = load_patch(os.path.join(patch_dir, fname))
        render_sequence(patch, notes, bpm, sample_rate, velocity=vel,
                        buf=buf, offset=offset)
        names.append(patch["name"])
    return normalize(buf), names
