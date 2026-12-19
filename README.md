# HardSync

**Offline software synthesizer: oscillators, filters, envelopes, WAV rendering.**

HardSync is a small subtractive synthesizer written in pure Python (standard
library only). You describe a sound as a JSON *patch* (two oscillators, noise,
a resonant biquad filter, two ADSR envelopes, vibrato) plus a short note
sequence, and HardSync renders it sample-by-sample to a 44.1 kHz, mono,
16-bit WAV file. It is named after its party trick: **hard oscillator sync**,
where the second oscillator is reset every time the first one completes a
cycle, which gives the tearing, vocal lead sound of classic analog synths.

It renders offline (not in real time), so the code favours clarity over speed:
every stage is a readable class you can step through one sample at a time.

## The hard system: the numerically-verified signal chain

The core engine of HardSync is the **verified signal chain**: oscillators,
RBJ biquads, ADSR envelopes and WAV rendering, each checked against
analytic expectations rather than "sounds about right". The hard problem
is **DSP correctness to tolerance** — a synth is a stack of numeric
formulas, and every stage here has a number it must hit:

- **Sine oscillator vs. `math.sin`**: every sample compared against
  `math.sin(2*pi*f*i/sr)` with `assertAlmostEqual(..., places=9)` —
  agreement to 1e-9.
- **Filters verified spectrally**: the analytic `magnitude()` response of
  each biquad must be exactly 1.0 at DC (lowpass) and Nyquist (highpass)
  to 1e-9, the constant-peak bandpass must hit 1.0 at its center to 1e-6,
  and the lowpass must read 0.7071 at cutoff. Time-domain checks: a
  lowpass passes a below-cutoff sine with RMS within 0.01 of the input
  and cuts an above-cutoff sine below 0.02 RMS; a highpass cuts a low
  sine below 0.01 RMS; block and sample-at-a-time processing agree.
- **Envelopes verified stage-by-stage**: linear attack hits exactly
  `(i+1)/n` per sample and reaches 1.0, decay lands on sustain and
  holds, release ramps to zero from *whatever level it was at* when
  released, and retriggering continues from the current level.
- **Render-level checks**: `A4`/`A3` parse to exactly 440/220 Hz, note
  lengths include release tails to within 2 samples, PCM clips, peak
  normalization lands on its target, hard sync locks the slave's period
  to the master's to within 1e-6, and renders are deterministic — the
  committed `out.wav` is byte-identical to a fresh render of
  `patches/saw_lead.json` (re-verified today).

**Scored by** the test suite. Measured on this repository (macOS,
Python 3.9):

```
$ python3 -m unittest discover -s tests
Ran 104 tests in 11.5s   OK

render performance (measured, best of 3):
  single voice : 3.07 s of audio rendered in 0.62 s (~5.0x audio/compute)
  4-part demo  : 2.85 s of audio rendered in 3.33 s (~0.86x audio/compute,
                 measured before the sync lead's echo tail was added)
```

Scale it must handle, and does: 44.1 kHz rendering of full note
sequences with chords, rests and overlapping release tails (the bundled
patches render 1.3–3.1 s melodies; the four-voice demo mix is 5.55 s including the sync lead's echo tail).
Time-domain filter behaviour is pinned down too: each biquad's impulse and
step responses match the closed form derived from its poles (partial
fractions) to 1e-9, and the DFT of the rendered impulse response matches
`magnitude()` to 1e-7 (`tests/test_filter_response.py`).

Aliasing is measured, not guessed: `hardsync/analysis.py` renders a
waveform at a frequency that sits exactly on a DFT bin, measures the true
harmonics with Goertzel, and counts everything else as aliasing (Parseval).
Measured alias-to-signal ratios (44.1 kHz):

| wave | 110 Hz naive / PolyBLEP | 440 Hz | 1230 Hz | 3520 Hz |
| --- | --- | --- | --- | --- |
| saw | -25.2 / -41.3 dB | -19.1 / -35.4 | -14.4 / -29.8 | -9.9 / -26.5 |
| square | -27.0 / -43.0 dB | -20.9 / -36.9 | -16.4 / -32.5 | -11.4 / -26.8 |
| triangle | -76.7 dB | -58.8 | -45.5 | -31.4 |

`tests/test_analysis.py` fails if PolyBLEP stops beating the naive
waveforms by at least 14 dB or the saw/square floors rise.

Hard-sync resets are band-limited as well (`SyncedOscillator`): every jump
inside a sample interval, including the reset itself, gets a PolyBLEP
residual scaled by its real height. Measured on a synced saw (ratio 1.5),
plain reset vs band-limited: aliasing -30.1 -> -32.1 dB at 440 Hz and
-26.8 -> -30.1 dB at 880 Hz; total error against the exact Fourier series
of the synced waveform drops 1.7-3.1 dB (`tests/test_sync.py`). At 110 Hz
the alias figure is unchanged within 0.6 dB, since the slave's own edges
dominate there.

## Features implemented

- **Oscillators** (`hardsync/osc.py`): sine, saw, square, variable-width pulse
  and triangle, driven by a phase accumulator. Saw/square/pulse use
  **PolyBLEP** correction to cut aliasing; pass `antialias=False` for the
  naive waveforms.
- **Filters** (`hardsync/filter.py`): RBJ "Audio EQ Cookbook" biquads:
  lowpass, highpass and constant-peak bandpass, in transposed direct form II,
  plus a `magnitude(freq)` helper for inspecting the frequency response.
- **Envelopes** (`hardsync/env.py`): sample-exact ADSR with click-free
  release from any stage and smooth retriggering. Stages are linear by
  default or bent by a `curve` setting, g(u) = (1 - e^(-ku)) / (1 - e^(-k)),
  and the rendered stage means are tested against the analytic integral
  1/(1 - e^(-k)) - 1/k. The bundled `pluck` uses `curve: 5` for a natural decay.
- **Voice** (`hardsync/voice.py`): osc1 + osc2 (octave, detune, pitch-envelope
  sweep) + seeded white noise -> biquad (cutoff modulated by the filter envelope
  and keyboard tracking, updated every 16 samples) -> amplitude envelope.
  Optional **hard sync** of osc2 to osc1, with the reset jump
  PolyBLEP-corrected at its sub-sample position, and LFO vibrato.
- **Patches** (`hardsync/patch.py`): JSON patches with defaults for every key,
  range checking, and loud errors for unknown keys (typos such as `"fliter"`).
- **Rendering** (`hardsync/render.py`): note strings such as
  `"A3:1/2 C4+E4:1 r:1/4 G3:1@0.5"` (notes, chords, rests, fractional
  beats, per-note velocity), additive
  mixing so release tails overlap, peak normalisation to -1 dBFS, and 16-bit
  PCM WAV output through the stdlib `wave` module.
- **Delay** (`render.apply_delay`): an optional per-patch feedback echo
  (`"delay": {"time": 0.375, "feedback": 0.4, "mix": 0.3}` on `sync_lead`)
  whose tail runs until the repeats fall 60 dB.
- **Demo** (`hardsync/demo.py`): a four-part mix (square bass, pulse pad, saw
  lead, sync lead) that exercises every module.
- **Deterministic**: the same patch and notes always produce byte-identical
  WAV files. Noise is seeded from `patch["seed"]` plus the note's index, so
  each note of a sequence or chord gets its own (reproducible) noise and
  chord noise sums in power rather than coherently.
- **Bundled patches** in `patches/`: `saw_lead`, `sync_lead`, `square_bass`,
  `pulse_pad`, `pluck`, `breath_flute` (sine + breath noise through a
  keytracked bandpass, with echo) and `glass_bell` (sine plus a detuned
  two-octave partial with a curved decay). A test renders every bundled
  sequence and checks it is finite and audible.
- A rendered sample, **`out.wav`** (about 3 s, 270 KB), is committed so you
  can listen without running anything.

## Requirements

- Python 3.9 or newer (tested with 3.9.6)
- No third-party packages

## Usage

All commands run from the repository root.

### Render a patch

```
$ python3 -m hardsync render --patch patches/saw_lead.json --out out.wav
patch: Saw Lead (patches/saw_lead.json)
wrote out.wav: 3.07 s, 135226 samples @ 44100 Hz mono 16-bit, peak -1.0 dBFS (rendered in 1.2 s)
```

Each bundled patch carries its own short `sequence`. Override it with
`--notes` and `--bpm`:

```
$ python3 -m hardsync render --patch patches/sync_lead.json --out sync.wav --notes "A4:1 E5:1" --bpm 100
patch: Hard Sync Lead (patches/sync_lead.json)
wrote sync.wav: 1.34 s, 59094 samples @ 44100 Hz mono 16-bit, peak -1.0 dBFS (rendered in 0.4 s)
```

`--legato` sets how much of each step the gate is held (default 0.9;
lower is more staccato) and `--peak-db` the normalisation target:

```
$ python3 -m hardsync render --patch patches/saw_lead.json --out stac.wav --legato 0.3 --peak-db -6
patch: Saw Lead (patches/saw_lead.json)
wrote stac.wav: 2.95 s, 130295 samples @ 44100 Hz mono 16-bit, peak -6.0 dBFS (rendered in 0.8 s)
```

`--a4` retunes everything to a different reference pitch (400-480 Hz):

```
$ python3 -m hardsync render --patch patches/glass_bell.json --a4 432 --out bell432.wav
patch: Glass Bell (patches/glass_bell.json)
wrote bell432.wav: 4.28 s, 188748 samples @ 44100 Hz mono 16-bit, peak -1.0 dBFS (rendered in 1.4 s)
```

Append `@VELOCITY` (0 to 1) to a note to accent it:

```
$ python3 -m hardsync render --patch patches/square_bass.json --out accents.wav --notes "A1:1/2@1 A1:1/2@0.4 A2:1/2@0.7 A1:1/2@0.4"
patch: Square Bass (patches/square_bass.json)
wrote accents.wav: 1.05 s, 46525 samples @ 44100 Hz mono 16-bit, peak -1.0 dBFS (rendered in 0.3 s)
```

### Render the demo mix

```
$ python3 -m hardsync --demo
parts: Square Bass, Pulse Pad, Saw Lead, Hard Sync Lead
wrote demo.wav: 5.55 s, 244759 samples @ 44100 Hz mono 16-bit, peak -1.0 dBFS (rendered in 3.9 s)
```

Use `--demo --out somewhere.wav` to choose the file name.

### List bundled patches

```
$ python3 -m hardsync patches
breath_flute.json  Breath Flute     osc1=sine     osc2=triangle filter=bandpass@900Hz
glass_bell.json    Glass Bell       osc1=sine     osc2=sine     filter=lowpass@6000Hz
pluck.json         Highpass Pluck   osc1=triangle osc2=square   filter=highpass@220Hz
pulse_pad.json     Pulse Pad        osc1=pulse    osc2=pulse    filter=lowpass@1400Hz
saw_lead.json      Saw Lead         osc1=saw      osc2=saw      filter=lowpass@900Hz
square_bass.json   Square Bass      osc1=square   osc2=saw      filter=lowpass@260Hz
sync_lead.json     Hard Sync Lead   osc1=saw      osc2=saw      filter=lowpass@3200Hz  [sync]
```

### Show a patch with every default

```
$ python3 -m hardsync show patches/glass_bell.json
{
  "amp_env": {
    "attack": 0.001,
    "curve": 6,
    "decay": 1.2,
    "release": 0.8,
    "sustain": 0.0
  },
  "delay": {
    "feedback": 0.35,
    "mix": 0.0,
    "time": 0.25
  },
  ...
```

The output is valid patch JSON, so it is a handy starting point for a new
patch.

### Measure aliasing

```
$ python3 -m hardsync alias
aliasing (alias power / harmonic power) at 44100 Hz, 0.10 s window
wave        freq Hz   naive dB   polyblep     gain
saw           110.0      -25.2      -41.3     16.1
saw           440.0      -19.1      -35.4     16.2
saw          1760.0      -12.9      -28.7     15.8
saw          3520.0       -9.9      -26.5     16.6
square        110.0      -27.0      -43.0     16.0
square        440.0      -20.9      -36.9     16.0
square       1760.0      -14.6      -29.6     15.1
square       3520.0      -11.4      -26.8     15.3
pulse         110.0      -26.2      -42.2     16.0
pulse         440.0      -20.1      -36.1     16.0
pulse        1760.0      -14.2      -31.5     17.3
pulse        3520.0      -11.1      -29.7     18.6
```

Choose waveforms and pitches with `--wave triangle sine --freqs 440,5000`;
frequencies are snapped to the 10 Hz bins of the measurement window, and
`--pulse-width` sets the pulse duty cycle (default 0.3).

### Listening

Open `out.wav` in any audio player (`afplay out.wav` on macOS,
`aplay out.wav` on Linux). To play it in a browser, serve the repo:

```
python3 -m http.server 8000
```

and open http://localhost:8000/out.wav.

### Run the tests

```
$ python3 -m unittest discover -s tests -v
...
Ran 104 tests in 11.5s

OK
```

The suite checks that the sine oscillator equals `math.sin`, naive
saw/square/pulse shapes and duty cycles, every ADSR stage (attack ramp, decay
to sustain, sustain hold, release, retrigger), that a lowpass biquad lowers the
RMS of white noise and passes/blocks sines on the right side of the cutoff,
highpass and bandpass responses, WAV header fields and duration, PCM clipping,
patch validation, render determinism, and that hard sync locks the slave's
period to the master.

## Patch format

Every key is optional; anything omitted takes the default from
`hardsync/patch.py`.

```json
{
  "name": "Saw Lead",
  "osc1": {"wave": "saw", "level": 0.55},
  "osc2": {"wave": "saw", "level": 0.45, "detune_cents": 9,
           "octave": 0, "sync": false, "pitch_env": 0},
  "noise": 0.0,
  "filter": {"type": "lowpass", "cutoff": 900, "resonance": 2.2,
             "env_amount": 2.6, "keytrack": 0.5},
  "amp_env": {"attack": 0.006, "decay": 0.25, "sustain": 0.75, "release": 0.18},
  "filter_env": {"attack": 0.004, "decay": 0.35, "sustain": 0.25, "release": 0.2},
  "lfo": {"rate": 5.5, "vibrato_cents": 6},
  "delay": {"time": 0.25, "feedback": 0.35, "mix": 0.0},
  "gain": 0.8,
  "seed": 1,
  "sequence": {"bpm": 132, "notes": "A3:1/2 C4:1/2 E4:1/2 A4:1/2"}
}
```

| Key | Meaning |
| --- | --- |
| `osc*.wave` | `sine`, `saw`, `square`, `pulse`, `triangle` |
| `osc*.pulse_width` | duty cycle for `pulse`, between 0 and 1 |
| `osc2.octave`, `osc2.detune_cents` | pitch offset of osc2 relative to osc1 |
| `osc2.sync` | reset osc2 whenever osc1 wraps (hard sync) |
| `osc2.pitch_env` | semitones of osc2 pitch sweep driven by the filter envelope |
| `filter.type` | `lowpass`, `highpass`, `bandpass` |
| `filter.resonance` | biquad Q (0.707 = flat Butterworth) |
| `filter.env_amount` | octaves the filter envelope adds to the cutoff |
| `filter.keytrack` | 1.0 = cutoff follows the note pitch exactly |
| `amp_env.curve`, `filter_env.curve` | stage shape: 0 = linear, > 0 fast-then-slow (exponential-style), < 0 slow start; range -20..20 |
| `lfo.vibrato_cents` | vibrato depth |
| `delay.time`, `delay.feedback`, `delay.mix` | feedback echo on the patch's part: seconds (0.001-2), repeat gain (0-0.95), wet level (0 = off, the default) |
| `sequence.notes` | `NOTE[+NOTE...]:BEATS[@VELOCITY]` tokens, `r` for rests |

Values are type-checked when a patch loads: numbers must be JSON numbers
(not strings or booleans), `osc2.sync` must be `true`/`false`, `seed` is an
integer or string, envelope stage times are limited to 0–30 s, and
`sequence.bpm` must be within 1–1000. A bad value fails with a message such
as `error: osc2.sync must be true or false, got 'false'`.

## Library usage

```python
from hardsync.patch import normalize_patch
from hardsync.render import render_sequence, normalize, write_wav

patch = normalize_patch({
    "osc1": {"wave": "saw", "level": 0.0},
    "osc2": {"wave": "saw", "level": 0.9, "sync": True, "pitch_env": 24},
    "filter": {"cutoff": 3000},
})
samples = render_sequence(patch, "E4:1/2 G4:1/2 A4:1", bpm=120)
write_wav("sync.wav", normalize(samples))
```

Lower-level pieces work on their own too:

```python
from hardsync.osc import Oscillator
from hardsync.filter import Biquad

saw = Oscillator("saw", 44100).render(110.0, 44100)
dark = Biquad("lowpass", 600.0, q=4.0).process(saw)
```

## Project layout

```
hardsync/
  osc.py      oscillators + PolyBLEP
  filter.py   RBJ biquads
  env.py      ADSR
  voice.py    subtractive voice with hard sync
  patch.py    JSON patch format
  render.py   note parsing, mixing, WAV output
  demo.py     four-part demo mix
  analysis.py aliasing measurement (Goertzel + Parseval)
  __main__.py CLI
patches/      bundled JSON patches
tests/        unittest suite
out.wav       rendered sample of patches/saw_lead.json
```

## Roadmap

Future work is dominated by tightening the numerical verification, not by
new synth features:

- Polyphonic voice allocation with note stealing instead of one voice per
  note, and stereo output with panning and a simple delay/reverb send.

## License

Released under the MIT License. See [LICENSE](LICENSE).
