"""Command-line interface: ``python3 -m hardsync``."""

import argparse
import os
import sys
import time

from .demo import PATCH_DIR, render_demo
from .osc import WAVEFORMS
from .patch import PatchError, load_patch
from .render import SAMPLE_RATE, dbfs, normalize, peak, render_sequence, write_wav


MIN_RATE = 8000
MAX_RATE = 192000


def sample_rate_arg(text):
    """argparse type for --rate: an integer number of Hz in a sane range."""
    try:
        rate = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError("%r is not an integer" % text)
    if not MIN_RATE <= rate <= MAX_RATE:
        raise argparse.ArgumentTypeError(
            "%d Hz is outside %d-%d Hz" % (rate, MIN_RATE, MAX_RATE))
    return rate


def _report(path, samples, sr, elapsed):
    print("wrote %s: %.2f s, %d samples @ %d Hz mono 16-bit, peak %.1f dBFS "
          "(rendered in %.1f s)" % (path, len(samples) / float(sr), len(samples),
                                     sr, dbfs(peak(samples)), elapsed))


def cmd_render(args):
    try:
        patch = load_patch(args.patch)
    except (OSError, PatchError) as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 2
    if not 0.0 < args.legato <= 1.0:
        print("error: --legato must be within (0, 1]", file=sys.stderr)
        return 2
    if not -60.0 <= args.peak_db <= 0.0:
        print("error: --peak-db must be within [-60, 0]", file=sys.stderr)
        return 2
    t0 = time.time()
    try:
        samples = render_sequence(patch, args.notes, args.bpm, args.rate,
                                  legato=args.legato, a4=args.a4)
    except ValueError as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 2
    if not samples:
        print("error: the note sequence is empty", file=sys.stderr)
        return 2
    samples = normalize(samples, 10.0 ** (args.peak_db / 20.0))
    out = args.out or "out.wav"
    write_wav(out, samples, args.rate)
    print("patch: %s (%s)" % (patch["name"], args.patch))
    _report(out, samples, args.rate, time.time() - t0)
    return 0


def cmd_demo(args):
    t0 = time.time()
    samples, names = render_demo(args.rate)
    out = args.out or "demo.wav"
    write_wav(out, samples, args.rate)
    print("parts: %s" % ", ".join(names))
    _report(out, samples, args.rate, time.time() - t0)
    return 0


def cmd_patches(args):
    for fname in sorted(os.listdir(PATCH_DIR)):
        if fname.endswith(".json") and not fname.startswith("."):
            p = load_patch(os.path.join(PATCH_DIR, fname))
            print("%-18s %-16s osc1=%-8s osc2=%-8s filter=%s@%gHz%s" % (
                fname, p["name"], p["osc1"]["wave"], p["osc2"]["wave"],
                p["filter"]["type"], p["filter"]["cutoff"],
                "  [sync]" if p["osc2"]["sync"] else ""))
    return 0


def _freq_list(text):
    try:
        freqs = [float(x) for x in text.split(",") if x.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError("expected comma-separated Hz values")
    if not freqs or any(not 10.0 <= f <= 20000.0 for f in freqs):
        raise argparse.ArgumentTypeError("frequencies must be within 10-20000 Hz")
    return freqs


def cmd_alias(args):
    from .analysis import oscillator_alias_db
    rate = args.rate
    print("aliasing (alias power / harmonic power) at %d Hz, %.2f s window"
          % (rate, 0.1))
    print("%-9s %9s %10s %10s %8s" % ("wave", "freq Hz", "naive dB",
                                     "polyblep", "gain"))
    for wave in args.wave:
        for f in args.freqs:
            if f >= rate / 2.0:
                continue
            fs, naive = oscillator_alias_db(wave, f, rate, antialias=False,
                                            pulse_width=args.pulse_width)
            _, blep = oscillator_alias_db(wave, f, rate,
                                          pulse_width=args.pulse_width)
            print("%-9s %9.1f %10.1f %10.1f %8.1f" % (wave, fs, naive, blep,
                                                     naive - blep))
    return 0


def cmd_show(args):
    """Print a patch with every default filled in, as loadable JSON."""
    import json
    try:
        patch = load_patch(args.patch)
    except (OSError, PatchError) as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 2
    print(json.dumps(patch, indent=2, sort_keys=True))
    return 0


def build_parser():
    ap = argparse.ArgumentParser(
        prog="python3 -m hardsync",
        description="HardSync offline synthesizer: render JSON patches to WAV.")
    ap.add_argument("--demo", action="store_true",
                    help="render the built-in multi-part demo (to --out or demo.wav)")
    ap.add_argument("--out", default=None, help="output WAV path (demo.wav for --demo, out.wav for render)")
    ap.add_argument("--rate", type=sample_rate_arg, default=SAMPLE_RATE,
                    help="sample rate in Hz (default 44100)")
    sub = ap.add_subparsers(dest="cmd")
    r = sub.add_parser("render", help="render a patch's note sequence to WAV")
    r.add_argument("--patch", required=True, help="path to a JSON patch")
    # SUPPRESS keeps the subcommand from overwriting options given before
    # it (``--rate 22050 render ...``) with its own defaults.
    r.add_argument("--out", default=argparse.SUPPRESS,
                   help="output WAV path (default out.wav)")
    r.add_argument("--notes", default=None,
                   help='override notes, e.g. "A3:1/2 C4+E4:1 r:1/4"')
    r.add_argument("--bpm", type=float, default=None, help="override tempo")
    r.add_argument("--a4", type=float, default=440.0,
                   help="tuning reference for A4 in Hz, 400-480 (default 440)")
    r.add_argument("--legato", type=float, default=0.9,
                   help="fraction of each step the gate is held, (0, 1] (default 0.9)")
    r.add_argument("--peak-db", type=float, default=-1.0,
                   help="normalise the peak to this level in dBFS (default -1)")
    r.add_argument("--rate", type=sample_rate_arg, default=argparse.SUPPRESS,
                   help="sample rate in Hz (default 44100)")
    sub.add_parser("patches", help="list bundled patches")
    sh = sub.add_parser("show", help="print a patch with all defaults filled in")
    sh.add_argument("patch", help="path to a JSON patch")
    a = sub.add_parser("alias", help="measure oscillator aliasing, naive vs PolyBLEP")
    a.add_argument("--wave", nargs="+", default=["saw", "square", "pulse"],
                   choices=WAVEFORMS, help="waveforms to measure")
    a.add_argument("--freqs", type=_freq_list, default=[110.0, 440.0, 1760.0, 3520.0],
                   help="comma-separated frequencies (snapped to 10 Hz bins)")
    a.add_argument("--pulse-width", type=float, default=0.3,
                   help="duty cycle for the pulse wave (default 0.3)")
    a.add_argument("--rate", type=sample_rate_arg, default=argparse.SUPPRESS,
                   help="sample rate in Hz (default 44100)")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.demo:
        return cmd_demo(args)
    if args.cmd == "render":
        return cmd_render(args)
    if args.cmd == "patches":
        return cmd_patches(args)
    if args.cmd == "show":
        return cmd_show(args)
    if args.cmd == "alias":
        if not 0.0 < args.pulse_width < 1.0:
            print("error: --pulse-width must be between 0 and 1", file=sys.stderr)
            return 2
        return cmd_alias(args)
    build_parser().print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
