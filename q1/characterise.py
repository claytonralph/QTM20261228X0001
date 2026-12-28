"""Qualification: turn a characterisation recording into the entropy model Q1 runs on.

The model binds a device (model, firmware, serial, clock) to: its click-rate range, pulse-width range, the assessed
min-entropy per sample, and the health-test cutoffs derived from it. Physical entropy is credited only against a
qualified model."""
import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass, field

import numpy as np
from scipy import stats

from . import analysis
from .events import Flag

SAFETY = 0.5                  # only half of the assessed min-entropy is ever credited
MIN_EVENTS = 2000
ALPHA = 1e-6
RCT_ALPHA_LOG2 = 30           # health-test false-alarm rate 2^-30 (SP 800-90B allows 2^-20 to 2^-40)
APT_WINDOW = 512              # SP 800-90B window for non-binary samples


@dataclass
class Model:
    model: str
    firmware: str
    serial: str
    clock_frequency_hz: int
    bits: int
    events: int
    duration_s: float
    rate_low_per_min: float
    rate_high_per_min: float
    rate_per_min: float
    width_low_ticks: int
    width_high_ticks: int
    h_90b: float
    h_model: float
    h_sample: float
    noise_per_minute: float
    rct_cutoff: int
    apt_window: int
    apt_cutoff: int
    simulated: bool
    qualified: bool
    reasons: list = field(default_factory=list)
    created_utc: str = ""
    data_sha256: str = ""
    analysis_summary: dict = field(default_factory=dict)
    step_ticks: int = 1           # digitisation step: samples are (ticks // step) mod 2^bits
    timestamp_origin: str = "device"

    def save(self, path):
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=1)

    @classmethod
    def load(cls, path):
        return cls(**json.load(open(path)))

    def matches(self, info):
        return (info.model, info.firmware, info.clock_frequency_hz) == (self.model, self.firmware, self.clock_frequency_hz) \
            and (not self.serial or info.serial == self.serial) and self.timestamp_origin == info.timestamp_origin

    # ---- entropy credit
    def share(self):
        """Lower bound on the share of events that are decays rather than detector noise."""
        if self.noise_per_minute is None or not math.isfinite(self.rate_low_per_min) or self.rate_low_per_min <= 0 or not math.isfinite(self.noise_per_minute) or self.noise_per_minute < 0:
            return 0.0
        return max(0.0, 1 - self.noise_per_minute / self.rate_low_per_min)

    def credit(self, n_events):
        """Bits credited to n_events healthy events: SAFETY x (certain decay events, 2^-64 bound) x h_sample."""
        sh = self.share()
        if not self.simulated or not self.qualified or sh <= 0 or n_events <= 0 or not 0 < self.h_sample <= self.bits <= 8:
            return 0.0
        good = max(0, int(stats.binom.ppf(2.0 ** -64, n_events, sh)) - 1)
        return SAFETY * good * self.h_sample

    def events_needed(self, bits):
        if self.credit(100000) < bits:
            return None
        lo, hi = 0, 100000
        while hi - lo > 1:
            m = (lo + hi) // 2
            lo, hi = (lo, m) if self.credit(m) >= bits else (m, hi)
        return hi


def health_cutoffs(h):
    """SP 800-90B 4.4: repetition count cutoff 1 + ceil(-log2(alpha)/H); adaptive proportion cutoff
    1 + CRITBINOM(W, 2^-H, 1 - alpha)."""
    if not math.isfinite(h) or h <= 0: return (2**31 - 1, APT_WINDOW)
    rct = 1 + math.ceil(RCT_ALPHA_LOG2 / h)
    apt = 1 + int(stats.binom.isf(2.0 ** -RCT_ALPHA_LOG2, APT_WINDOW, 2.0 ** -h))
    return rct, min(apt, APT_WINDOW)


def characterise(events, noise_per_minute=None, bits=8, permutations=10000, firmware_gap_ticks=None,
                 comparison_events=None, step=1):
    """Analyse a characterisation recording and build the model. noise_per_minute: the most clicks per minute that
    could be the detector's own noise (data sheet). Without it the model is built but credits nothing."""
    if noise_per_minute is not None and (not math.isfinite(noise_per_minute) or noise_per_minute < 0):
        raise ValueError("Invalid detector noise bound")
    events, _ = analysis.clean(events)
    if len(events) < 60: raise ValueError("At least 60 retained events required.")
    t, w, f, clock = analysis.arrays(events)
    a = analysis.analyse(events, bits, permutations, firmware_gap_ticks, step=step)
    reasons = []
    first = events[0]
    sim = bool((f & (Flag.SIMULATED | Flag.REPLAYED)).all())
    if not sim: reasons.append("Physical qualification/release gate closed; candidate analysis only")
    k = len(t) - 1
    if clock <= 0 or np.any(np.diff(t) <= 0): raise ValueError("Invalid or discontinuous timestamp sequence")
    live = (t[-1] - t[0]) / clock
    lo = stats.chi2.isf(1 - ALPHA, 2 * k) / 2 / live * 60
    hi = stats.chi2.isf(ALPHA, 2 * k + 2) / 2 / live * 60
    ww = w[w >= 0]
    if len(ww) >= 50:
        med = float(np.median(ww[ww < 0xFFFE])) if (ww < 0xFFFE).any() else 0
        wlo, whi = int(med // 2), int(med * 2)
    else:
        wlo, whi = -1, -1
    # model-based entropy: position within a 2^bits-tick window, less the flatness loss at the highest rate
    h_model = bits - (hi / 60) * (1 << bits) * step / clock / math.log(2)
    h90 = a["min_entropy"]["h"]
    h = min(h_model, h90)
    if not math.isfinite(h) or h <= 0: reasons.append("no positive entropy estimate")
    if len(t) < MIN_EVENTS: reasons.append(f"fewer than {MIN_EVENTS} events")
    checks = dict(exponential=a["intervals"]["exponential_consistent"], poisson=a["counting"].get("poisson_consistent", False),
                  independent=a["autocorrelation"]["independent"],
                  serial=a["serial_correlation"]["samples"]["passed"] and a["serial_correlation"]["intervals"]["passed"],
                  no_periodic_interference=not a["spectral"]["mains_like"], quantisation=a["quantisation"]["passed"],
                  steady=a["drift"]["passed"])
    reasons += [f"failed: {k_}" for k_, v in checks.items() if not v]
    if (f & Flag.MISSING_BEFORE).any(): reasons.append("events were lost during the recording")
    if comparison_events is not None:
        if len(comparison_events) < 2: raise ValueError("Comparison needs at least two events")
        if any(e.clock_frequency_hz != clock for e in comparison_events): raise ValueError("Comparison clock mismatch")
        tc = np.array([e.timestamp_ticks for e in comparison_events])
        rc = (len(tc) - 1) / ((tc[-1] - tc[0]) / clock) * 60
        r0 = k / live * 60
        z = (rc - r0) / math.sqrt(r0**2 / len(t) + rc**2 / len(tc))
        checks["comparison_rate_same"] = abs(z) < 4.9
        if abs(z) >= 4.9: reasons.append("click rate differs between the two conditions (%.1f sigma)" % z)
    if noise_per_minute is None: reasons.append("no detector noise limit given: nothing will be credited")
    rct, apt = health_cutoffs(h)
    blob = b"".join(int(x).to_bytes(8, "little") for x in t)
    return Model(first.source.split(":")[0], "", "", clock, bits, len(t), live, lo, hi, k / live * 60, wlo, whi,
                 h90, h_model, h, noise_per_minute, rct, APT_WINDOW, apt, sim,
                 qualified=sim and not reasons,
                 reasons=reasons, created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                 data_sha256=hashlib.sha256(blob).hexdigest(),
                 analysis_summary=dict(checks=checks, min_entropy=a["min_entropy"], iid=a["iid"]["passed"] if a["iid"] else None),
                 step_ticks=step, timestamp_origin=first.timestamp_origin)


def bind(model, info):
    """Attach device identity (firmware, serial) from the driver that made the recording."""
    model.model, model.firmware, model.serial = info.model, info.firmware, info.serial
    return model
