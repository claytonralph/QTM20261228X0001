"""Audio capture: hear a detector's clicks through a microphone or line input. Read-only and hardware-independent:
any counter that clicks once per detected particle can be used (for example a SOEKS dosimeter with its per-particle
sound on).

Time stamps come from the sound card's own sample clock (clock_frequency_hz = sample rate, origin
'audio-sample-clock'), not from the computer's clock. At 48 kHz one tick is 20.8 us, so the 1 us target isn't met;
1-millisecond is a nominal diagnostic scale, NOT a verified bound on detector timing or entropy.

PRIVACY: sound is processed in memory, block by block; only event times, widths, candidate features and aggregate diagnostics are kept. No waveform is saved.
SECURITY: other sounds near the microphone (or deliberately played clicks) can become false events. Sustained excursions and clipped regions are rejected, but faithful fake clicks cannot be distinguished.
Use a quiet, acoustically isolated setup; no physical credit is permitted."""
import queue
import time

import numpy as np

from ..events import DeviceInfo
from .base import Disconnected, Driver, Heartbeat, Pulse


from ..acoustic import ClickDetector,build_detector,DEFAULT_PROFILE
from ..clock import CallbackClock


class _AudioDriver(Driver):
    def _setup(self, fs, profile=None, **detector):
        self.fs = int(fs)
        if profile is not None and detector:raise ValueError("Choose named profile or custom detector settings")
        self.det = build_detector(self.fs,profile) if profile is not None else ClickDetector(self.fs,**detector)
        self.pending, self.pos, self.next_beat, self.missing = [], 0, self.fs, False
        self.finished=False

    def set_sample_limit(self, samples):
        if type(samples) is not int or samples<=0 or samples<getattr(self,"pos",0):raise ValueError("Invalid capture extent")
        self.sample_limit=samples

    def _append(self,events):
        for onset,width in events:
            self.pending.append(Pulse(onset,width,self.missing))
            self.missing=False

    def _finish(self):
        if not self.finished:
            self._append(self.det.finish());self.finished=True

    def _feed(self,block,overflow=False):
        if overflow:raise Disconnected("Audio timing continuity lost; capture invalidated.")
        limit=getattr(self,"sample_limit",None)
        if self.finished:return
        if limit is not None:block=block[:limit-self.pos]
        try:
            if len(block):
                self._append(self.det.process(block,self.pos));self.pos+=len(block)
            if limit is not None and self.pos==limit:self._finish()
        except ValueError as e:raise Disconnected(str(e)) from e
        while self.pos>=self.next_beat:
            self.pending.append(Heartbeat(self.next_beat));self.next_beat+=self.fs


class AudioInput(_AudioDriver):
    """Live capture from a sound input (needs the `sounddevice` package; it includes PortAudio on Windows).

    detector: what is clicking, e.g. "SOEKS-F4" (Q1 can't identify the counter through sound, so you name it).
    device: sound device name or number (None = system default)."""
    def __init__(self, detector="AUDIO-CLICKS", device=None, samplerate=48000, blocksize=2048, profile=None, **detector_opts):
        if profile is not None and detector_opts:raise ValueError("Choose named profile or custom settings")
        self.detector, self.device, self.fs, self.blocksize = detector, device, samplerate, blocksize
        self.opts=detector_opts if detector_opts else {"profile":profile or DEFAULT_PROFILE}
        self.stream = None

    def open(self):
        if self.stream is not None:raise ValueError("Sound input already open")
        import sounddevice as sd
        self.q = queue.Queue(maxsize=200)
        self._setup(self.fs, **self.opts)
        self.callback_clock=CallbackClock(self.fs)

        def cb(indata, frames, t, status):
            try:
                if frames!=len(indata) or frames<=0 or frames>max(65536,4*self.blocksize) or indata.ndim!=2 or indata.shape[1]!=1:
                    self.q_overflow=True; return
                if status:
                    self.q_overflow=True;return
                try:adc_time=float(t.inputBufferAdcTime)
                except (AttributeError,TypeError,ValueError,OverflowError):adc_time=None
                self.q.put_nowait((indata[:, 0].copy(),False,adc_time))
            except Exception:
                # Callback exceptions must not vanish into PortAudio.
                self.q_overflow = True
        self.q_overflow = False
        expected=getattr(self,"expected_input",None)
        try:
            dev = sd.query_devices(self.device, "input")
        except Exception as e:
            raise Disconnected(f"Can't query the sound input: {e}") from e
        if expected is not None and expected != dict(index=self.device,name=dev["name"],hostapi=int(dev["hostapi"]),sample_rate_hz=self.fs,channels=1):
            raise ValueError("Input identity changed before stream creation")
        try:
            self.stream = sd.InputStream(device=self.device, channels=1, samplerate=self.fs, dtype="float32",
                                         blocksize=self.blocksize, callback=cb)
            actual_rate=float(self.stream.samplerate)
            actual_index=int(self.stream.device)
            actual=sd.query_devices(actual_index,"input")
            if (actual_rate!=self.fs or actual["name"]!=dev["name"] or actual["hostapi"]!=dev["hostapi"] or
                (isinstance(self.device,int) and self.device!=actual_index)):
                raise ValueError("Input device/rate changed")
            self.input_identity=dict(index=actual_index,name=actual["name"],hostapi=int(actual["hostapi"]),sample_rate_hz=self.fs,channels=1)
            if expected is not None and expected!=self.input_identity:raise ValueError("Input identity changed before stream start")
            for flag in (getattr(self,"cancel_open",None),getattr(self,"stop_open",None)):
                if flag is not None and flag.is_set():raise InterruptedError("Capture stopped before stream start")
            self.stream.start()
        except Exception as e:
            self.close()
            if isinstance(e,InterruptedError):raise
            raise Disconnected(f"Can't open the sound input: {e}") from e
        name = dev["name"]
        self.info = DeviceInfo(self.detector, f"unknown (heard through audio input '{name}' at {self.fs} Hz)", name,
                               f"audio:{name}", self.fs, timestamp_origin="audio-sample-clock", measures_width=True,
                               reports_missing=True, heartbeat=True, max_width_ticks=self.det.max_width)
        self.last_block = time.monotonic()
        return self

    def read(self, timeout=0.5):
        end = time.monotonic() + timeout
        if self.q_overflow:raise Disconnected("Audio queue overflow")
        while not self.pending:
            if self.finished:return None
            left = end - time.monotonic()
            if left <= 0:
                return None
            if self.q_overflow: raise Disconnected("Audio queue overflow")
            if not self.stream.active:
                raise Disconnected("The sound input stopped (unplugged or taken by another program).")
            try:
                block, over, adc_time = self.q.get(timeout=min(left, 0.5))
            except queue.Empty:
                if time.monotonic() - self.last_block > 5:
                    raise Disconnected("No audio from the sound input for 5 seconds.")
                continue
            self.last_block = time.monotonic()
            if self.q_overflow:
                over = True
            self.callback_clock.observe(len(block),adc_time)
            self._feed(block, over)
        return self.pending.pop(0)

    def close(self):
        try:
            if self.stream is not None:
                stream,self.stream=self.stream,None
                try:
                    if stream.active:stream.stop()
                finally:stream.close()
        finally:
            # Release queued raw audio even on close failure. No recording is saved.
            q=getattr(self,"q",None)
            if q is not None:
                try:
                    while True:q.get_nowait()
                except queue.Empty:pass


class AudioFile(_AudioDriver):
    """Run the click detector over a WAV file. Laboratory mode and analysis only: flagged as replayed data."""
    def __init__(self, path, detector="AUDIO-FILE", block_s=0.05, **detector_opts):
        self.path, self.detector, self.block_s, self.opts = path, detector, block_s, detector_opts

    def open(self):
        from scipy.io import wavfile
        fs, data = wavfile.read(self.path)
        if data.ndim > 1:
            data = data[:, 0]
        if data.dtype.kind == "u":
            mid=(np.iinfo(data.dtype).max+1)/2
            data=(data.astype(np.float32)-mid)/mid
        elif data.dtype.kind == "i":
            data=data.astype(np.float32)/(-np.iinfo(data.dtype).min)
        self.data = data.astype(np.float32)
        self._setup(fs, **self.opts)
        self.info = DeviceInfo(self.detector, "audio file", "", self.path, int(fs), timestamp_origin="audio-sample-clock",
                               measures_width=True, simulated=True, heartbeat=True, max_width_ticks=self.det.max_width)
        self.at, self.block = 0, int(self.block_s * fs)
        if self.block<=0:raise ValueError("Invalid WAV block duration")
        self.set_sample_limit(len(self.data))
        return self

    def read(self, timeout=0.5):
        while not self.pending:
            if self.at >= len(self.data):
                raise EOFError("End of audio file.")
            self._feed(self.data[self.at:self.at + self.block])
            self.at=self.pos
        return self.pending.pop(0)


def input_devices():
    """Sound inputs as a list of (index, name, default sample rate)."""
    import sounddevice as sd
    return [(i, d["name"], int(d["default_samplerate"])) for i, d in enumerate(sd.query_devices())
            if d["max_input_channels"] > 0]


def synth(seconds, per_minute=20.0, fs=48000, noise=0.01, click_hz=3500.0, click_s=0.004, amp=0.5,
          interferers=0, seed=None, dead_s=0.001):
    """SIMULATED microphone signal of a clicking counter, for practice and tests: Poisson clicks (decaying tone
    bursts), background noise, and optional loud broadband interfering sounds (0.1 to 0.3 s, like speech or a door).
    Returns (signal, true onset sample indices, interferer start indices)."""
    rng = np.random.default_rng(seed)
    n = round(seconds * fs)
    x = rng.normal(0, noise, n).astype(np.float32)
    t, onsets = 0.0, []
    while True:
        t += dead_s + rng.exponential(60 / per_minute)
        if t * fs >= n - fs * click_s:
            break
        onsets.append(int(t * fs))
    k = np.arange(int(click_s * fs))
    burst = (amp * np.sin(2 * np.pi * click_hz * k / fs) * np.exp(-k / (click_s * fs / 5))).astype(np.float32)
    for o in onsets:
        x[o:o + len(burst)] += burst
    starts = sorted(rng.integers(0, n - fs, interferers).tolist()) if interferers else []
    for s0 in starts:
        L = int(rng.uniform(0.1, 0.3) * fs)
        x[s0:s0 + L] += rng.normal(0, 0.3, L).astype(np.float32) * np.hanning(L).astype(np.float32)
    return x, np.array(onsets), np.array(starts)
