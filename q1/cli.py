"""The q1 command."""
import argparse
import json
import os
import signal
import sys
import threading
import time

from . import __version__, analysis, storage
from .acquisition import Acquisition
from .characterise import Model, characterise
from .drivers import Replay, Simulated, discover, find
from .platform import Mode, Platform, default_dir


def say(*a):
    try:
        print(*a, flush=True)
    except BrokenPipeError:
        pass


def make_driver_factory(a):
    if getattr(a, "audio_file", None):
        from .drivers.audio import AudioFile
        return lambda: AudioFile(a.audio_file, a.detector)
    if getattr(a, "audio", None) is not None:
        from .drivers.audio import AudioInput
        dev = None if a.audio in ("", "default") else (int(a.audio) if a.audio.isdigit() else a.audio)
        return lambda: AudioInput(a.detector, dev, a.samplerate)
    if getattr(a, "simulate", False):
        return lambda: Simulated(per_minute=a.rate, speed=None if a.fast else 1.0)
    if getattr(a, "replay", None):
        return lambda: Replay(a.replay)
    return lambda: find(a.serial)


def cmd_devices(a):
    found = discover()
    if not found:
        say("No supported detector found on USB."); return 1
    for cls, port, sn, desc in found:
        say(f"  {port:12} {cls.__name__:16} serial {sn or '-':20} {desc}")
    return 0


def cmd_record(a):
    if getattr(a, "audio", None) is not None or not (a.simulate or a.audio_file or a.replay):
        raise RuntimeError("Use q1-recovery capture for live audio; USB capture remains locked.")
    out = a.out
    w = None
    n = [0]
    stop = threading.Event()

    def on_status(kind, msg, info):
        nonlocal w
        say(f"[{kind}] {msg}")
        if kind == "running" and w is None:
            w = storage.writer(out, storage.meta_for(info))

    def on_event(e):
        if w and not (a.events and n[0] >= a.events):
            w.write(e); n[0] += 1
            if n[0] % 10 == 0:
                sys.stdout.write(f"\r  {n[0]} events"); sys.stdout.flush()
            if a.events and n[0] >= a.events: stop.set()

    acq = Acquisition(make_driver_factory(a), on_event, on_status, reconnect=False).start()
    end = time.time() + a.minutes * 60 if a.minutes else None
    try:
        while not stop.is_set() and (end is None or time.time() < end) and acq.thread.is_alive():
            time.sleep(0.5)
            if w: w.flush()
    except KeyboardInterrupt:
        pass
    acq.stop()
    if w: w.close()
    say(f"\nSaved {n[0]} events to {out}")
    return 0


def step_for(a, meta, ev):
    """Digitisation step: --step if given; for audio, 1 ms of samples; otherwise 1 tick."""
    if a.step:
        return a.step
    origin = meta.get("timestamp_origin") or (ev[0].timestamp_origin if ev else "")
    clock = int(meta.get("clock_frequency_hz") or (ev[0].clock_frequency_hz if ev else 1))
    return max(1, clock // 1000) if origin == "audio-sample-clock" else 1


def cmd_analyse(a):
    meta, ev = storage.read_events(a.file)
    if meta.get("read_warning"): say("Note:", meta["read_warning"])
    gap = 2000 if "GENESIS" in meta.get("model", "") else None
    res = analysis.analyse(ev, a.bits, a.permutations, gap, step=step_for(a, meta, ev))
    say(analysis.report_markdown(res))
    base = os.path.splitext(a.file)[0]
    with open(a.json or base + ".analysis.json", "w") as f:
        json.dump(res, f, indent=1)
    with open(base + ".analysis.md", "w") as f:
        f.write(analysis.report_markdown(res) + "\n")
    if a.plots:
        from .plots import save_plots
        say("Figures:", ", ".join(save_plots(res, a.plots)))
    say(f"\nSaved {base}.analysis.json and .md")
    return 0


def cmd_characterise(a):
    meta, ev = storage.read_events(a.file)
    comp = storage.read_events(a.compare)[1] if a.compare else None
    gap = 2000 if "GENESIS" in meta.get("model", "") else None
    m = characterise(ev, a.noise, a.bits, a.permutations, gap, comp, step=step_for(a, meta, ev))
    m.model, m.firmware, m.serial = meta.get("model", m.model), meta.get("firmware", ""), meta.get("serial", "")
    m.simulated = m.simulated or bool(meta.get("simulated"))
    m.save(a.out)
    say(f"Model saved to {a.out}")
    say(f"  {'QUALIFIED' if m.qualified else 'NOT QUALIFIED'}" + (": " + "; ".join(m.reasons) if m.reasons else ""))
    say(f"  rate {m.rate_low_per_min:.1f} to {m.rate_high_per_min:.1f}/min; min-entropy {m.h_sample:.2f} bits/sample "
        f"(90B {m.h_90b:.2f}, model {m.h_model:.3f}); health cutoffs RCT {m.rct_cutoff}, APT {m.apt_cutoff}/{m.apt_window}")
    need = m.events_needed(320)
    say(f"  events per 256-bit seed: {need if need else 'none possible'}")
    if m.simulated: say("  Built from simulated or replayed data: usable in laboratory mode only.")
    return 0 if m.qualified else 1


def cmd_run(a):
    from .gates import IPC_REASON
    raise RuntimeError(IPC_REASON + " Use q1-recovery capture or practice.")


def cmd_status(a):
    from .gates import IPC_REASON
    raise RuntimeError(IPC_REASON + " Use q1-recovery capture or practice.")


def cmd_random(a):
    from .gates import IPC_REASON
    raise RuntimeError(IPC_REASON + " Use q1-recovery capture or practice.")


def cmd_audio_devices(a):
    from .drivers.audio import input_devices
    for i, name, fs in input_devices():
        say(f"  {i:3}  {name}  ({fs} Hz)")
    return 0


def cmd_synth_audio(a):
    """Practice recording: SIMULATED clicks in noise, as a WAV file."""
    import numpy as np
    from scipy.io import wavfile
    from .drivers.audio import synth
    x, tr, _ = synth(a.minutes * 60, a.rate, a.samplerate, interferers=a.noises, seed=a.seed)
    wavfile.write(a.out, a.samplerate, (x * 32767).clip(-32768, 32767).astype(np.int16))
    say(f"Wrote {a.out}: {len(tr)} SIMULATED clicks, {a.noises} interfering noises, {a.minutes} minutes.")
    return 0


def cmd_convert(a):
    meta, ev = storage.read_events(a.src)
    w = storage.writer(a.dst, meta)
    for e in ev: w.write(e)
    w.close()
    say(f"Wrote {len(ev)} events to {a.dst}")
    return 0


def cmd_requalify(a):
    from .gates import IPC_REASON
    raise RuntimeError(IPC_REASON + " Use q1-recovery capture or practice.")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="q1", description="Q1 entropy platform. LABORATORY USE ONLY.")
    ap.add_argument("--version", action="version", version=__version__)
    ap.add_argument("--dir", default=default_dir(), help="data folder (default: Q1 in your home folder)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def source(p):
        p.add_argument("--serial", help="USB serial number of the detector, if several are connected")
        p.add_argument("--simulate", action="store_true", help="simulated detector")
        p.add_argument("--rate", type=float, default=20.0, help="simulated events per minute")
        p.add_argument("--fast", action="store_true", help="simulated events as fast as possible")
        p.add_argument("--replay", help="replay a recording (laboratory mode)")
        p.add_argument("--audio", nargs="?", const="default", help="listen through a sound input (name or number; "
                       "default input if none given)")
        p.add_argument("--audio-file", help="run the click detector over a WAV file (laboratory mode)")
        p.add_argument("--detector", default="AUDIO-CLICKS", help="what is clicking, e.g. SOEKS-F4 (audio only)")
        p.add_argument("--samplerate", type=int, default=48000, help="audio sample rate")

    sub.add_parser("devices", help="list connected detectors")
    p = sub.add_parser("record", help="record events to a file"); p.add_argument("out", help=".q1ev, .csv or .jsonl")
    p.add_argument("--minutes", type=float); p.add_argument("--events", type=int); source(p)
    p = sub.add_parser("analyse", aliases=["analyze"], help="run the analysis engine on a recording")
    p.add_argument("file"); p.add_argument("--bits", type=int, default=8); p.add_argument("--permutations", type=int, default=10000)
    p.add_argument("--json"); p.add_argument("--plots", help="folder for figures (needs matplotlib)")
    p.add_argument("--step", type=int, help="digitisation step in ticks (default: 1; audio: 1 ms)")
    p = sub.add_parser("characterise", aliases=["characterize"], help="qualify a source and build its entropy model")
    p.add_argument("file"); p.add_argument("--noise", type=float, help="detector noise limit, events per minute (data sheet)")
    p.add_argument("--compare", help="a second recording under different conditions (e.g. lamp on)")
    p.add_argument("--bits", type=int, default=8); p.add_argument("--permutations", type=int, default=10000)
    p.add_argument("--out", default="q1-model.json")
    p.add_argument("--step", type=int, help="digitisation step in ticks (default: 1; audio: 1 ms)")
    p = sub.add_parser("run", help="run the platform and its local service")
    p.add_argument("--mode", choices=Mode.ALL, default=Mode.SCIENTIFIC); p.add_argument("--model")
    p.add_argument("--format", choices=[".q1ev", ".csv", ".jsonl"], default=".q1ev"); p.add_argument("--quiet", action="store_true"); source(p)
    sub.add_parser("status", help="status of the running service")
    p = sub.add_parser("random", help="get random bytes from the running service"); p.add_argument("n", type=int)
    p.add_argument("--physical", action="store_true", help="refuse an OS-only fallback")
    p.add_argument("--lab", action="store_true", help="laboratory mode: synthetic bytes for experiments")
    p = sub.add_parser("convert", help="convert between .q1ev, .csv, .jsonl (and read GENESIS .txt)")
    p.add_argument("src"); p.add_argument("dst")
    sub.add_parser("requalify", help="operator: start renewed qualification after a lock-out")
    sub.add_parser("audio-devices", help="list sound inputs")
    p = sub.add_parser("synth-audio", help="write a SIMULATED clicking-counter WAV for practice")
    p.add_argument("out"); p.add_argument("--minutes", type=float, default=10); p.add_argument("--rate", type=float, default=20)
    p.add_argument("--samplerate", type=int, default=48000); p.add_argument("--noises", type=int, default=0)
    p.add_argument("--seed", type=int)
    a = ap.parse_args(argv)
    fn = dict(devices=cmd_devices, record=cmd_record, analyse=cmd_analyse, analyze=cmd_analyse, characterise=cmd_characterise,
              characterize=cmd_characterise, run=cmd_run, status=cmd_status, random=cmd_random, convert=cmd_convert,
              requalify=cmd_requalify, **{"audio-devices": cmd_audio_devices, "synth-audio": cmd_synth_audio})[a.cmd]
    try:
        return fn(a)
    except Exception as e:
        if os.environ.get("Q1_DEBUG"): raise
        say(f"Error: {e}")
        return 1
