"""JSON patch format: load, validate and fill in defaults.

A patch is a nested dictionary. Any key may be omitted; missing values are
taken from :data:`DEFAULT_PATCH`. Unknown top-level sections are rejected so
typos ("fliter") fail loudly instead of being silently ignored.
"""

import copy
import json

from .env import ADSR
from .filter import FILTER_TYPES
from .osc import WAVEFORMS
from .render import check_bpm, parse_notes

DEFAULT_PATCH = {
    "name": "init",
    "osc1": {"wave": "saw", "pulse_width": 0.5, "level": 0.7},
    "osc2": {"wave": "saw", "pulse_width": 0.5, "level": 0.0,
             "octave": 0, "detune_cents": 0.0, "sync": False,
             "pitch_env": 0.0},
    "noise": 0.0,
    "filter": {"type": "lowpass", "cutoff": 2000.0, "resonance": 0.7071,
               "env_amount": 0.0, "keytrack": 0.0},
    "amp_env": {"attack": 0.005, "decay": 0.1, "sustain": 0.8,
                "release": 0.2},
    "filter_env": {"attack": 0.005, "decay": 0.2, "sustain": 0.0,
                   "release": 0.2},
    "lfo": {"rate": 5.0, "vibrato_cents": 0.0},
    "gain": 0.8,
    "seed": 1,
    "sequence": None,
}

_NUMERIC_RANGES = {
    ("osc1", "level"): (0.0, 2.0),
    ("osc2", "level"): (0.0, 2.0),
    ("osc2", "octave"): (-4, 4),
    ("osc2", "detune_cents"): (-1200.0, 1200.0),
    ("osc2", "pitch_env"): (-48.0, 48.0),
    ("filter", "cutoff"): (10.0, 22000.0),
    ("filter", "resonance"): (0.1, 30.0),
    ("filter", "env_amount"): (-10.0, 10.0),
    ("filter", "keytrack"): (0.0, 2.0),
    ("lfo", "rate"): (0.0, 50.0),
    ("lfo", "vibrato_cents"): (0.0, 1200.0),
}


class PatchError(ValueError):
    """Raised when a patch is malformed."""


def _merge(base, override, path=""):
    out = copy.deepcopy(base)
    for key, value in override.items():
        if key not in base:
            raise PatchError("unknown patch key %r" % (path + key))
        if isinstance(base[key], dict) and value is not None:
            if not isinstance(value, dict):
                raise PatchError("%r must be an object" % (path + key))
            out[key] = _merge(base[key], value, path + key + ".")
        else:
            out[key] = copy.deepcopy(value)
    return out


def normalize_patch(data):
    """Return a complete, validated copy of the patch dictionary ``data``."""
    if not isinstance(data, dict):
        raise PatchError("patch must be a JSON object")
    p = _merge(DEFAULT_PATCH, data)

    for osc in ("osc1", "osc2"):
        if p[osc]["wave"] not in WAVEFORMS:
            raise PatchError("%s.wave must be one of %s"
                             % (osc, ", ".join(WAVEFORMS)))
        pw = p[osc]["pulse_width"]
        if not 0.0 < pw < 1.0:
            raise PatchError("%s.pulse_width must be between 0 and 1" % osc)
    if p["filter"]["type"] not in FILTER_TYPES:
        raise PatchError("filter.type must be one of %s"
                         % ", ".join(FILTER_TYPES))
    for (section, key), (lo, hi) in _NUMERIC_RANGES.items():
        value = p[section][key]
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise PatchError("%s.%s must be a number" % (section, key))
        if not lo <= value <= hi:
            raise PatchError("%s.%s=%r outside [%s, %s]"
                             % (section, key, value, lo, hi))
    for env in ("amp_env", "filter_env"):
        e = p[env]
        try:
            ADSR(e["attack"], e["decay"], e["sustain"], e["release"])
        except (TypeError, ValueError) as exc:
            raise PatchError("%s: %s" % (env, exc))
    if not 0.0 <= p["noise"] <= 2.0:
        raise PatchError("noise must be within [0, 2]")
    if not 0.0 < p["gain"] <= 4.0:
        raise PatchError("gain must be within (0, 4]")
    seq = p["sequence"]
    if seq is not None:
        if not isinstance(seq, dict) or not isinstance(seq.get("notes"), str):
            raise PatchError("sequence must be an object with a 'notes' string")
        unknown = sorted(set(seq) - {"notes", "bpm"})
        if unknown:
            raise PatchError("unknown patch key 'sequence.%s'" % unknown[0])
        seq.setdefault("bpm", 120)
        try:
            seq["bpm"] = check_bpm(seq["bpm"])
            parse_notes(seq["notes"])
        except ValueError as exc:
            raise PatchError("sequence: %s" % exc)
    return p


def load_patch(path):
    """Read a JSON patch file and return the normalised patch."""
    with open(path, "r", encoding="utf-8") as fh:
        try:
            data = json.load(fh)
        except ValueError as exc:
            raise PatchError("%s: invalid JSON (%s)" % (path, exc))
    return normalize_patch(data)


def save_patch(patch, path):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(patch, fh, indent=2, sort_keys=True)
        fh.write("\n")
