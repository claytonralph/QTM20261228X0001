"""Q1 Analysis Engine: the scientific study of a recording. Every function takes plain arrays, so it works the same
for any detector. analyse() runs everything and returns a JSON-ready dict; report_markdown() turns it into text.

Digitisation (documented, reproducible): a sample is the low `bits` bits of the event's device time stamp,
timestamp_ticks mod 2**bits. With the GENESIS 2 MHz clock and bits=8, that is the position of the pulse within a
128-microsecond window, which radioactive decay leaves nearly uniform."""
import math

import numpy as np
from scipy import stats

from . import estimators
from .events import Flag

ALPHA = 1e-6


def digitise(ticks, bits=8, step=1):
    """Sample = (timestamp_ticks // step) mod 2**bits. step > 1 credits only coarser timing (audio: 1 ms)."""
    if not isinstance(bits, int) or not 1 <= bits <= 8 or not isinstance(step, int) or step < 1:
        raise ValueError("bits must be 1..8 and step positive")
    return ((np.asarray(ticks, np.int64) // step) % (1 << bits)).astype(np.int64)


def arrays(events):
    """(ticks, widths, flags, clock_hz) from a list of Events."""
    t = np.array([e.timestamp_ticks for e in events], np.int64)
    w = np.array([e.width_ticks for e in events], np.int64)
    f = np.array([e.quality_flags for e in events], np.int64)
    return t, w, f, (events[0].clock_frequency_hz if events else 1)


def width_mask(w):
    """True for events whose pulse width is within half to double the median (or all, if widths weren't measured).
    Electrical spikes and, with audio capture, voices, knocks and other sounds fall outside."""
    w = np.asarray(w)
    ok = np.ones(len(w), bool)
    known = w >= 0
    if known.sum() >= 50:
        med = np.median(w[known])
        ok = ~known | ((w >= med / 2) & (w <= med * 2))
    return ok


def clean(events):
    """Events with a normal pulse shape, and how many were set aside."""
    ok = width_mask([e.width_ticks for e in events]) & np.array([not bool(e.quality_flags & Flag.WIDTH_LONG) for e in events],dtype=bool)
    kept = [e for e, k in zip(events, ok) if k]
    return kept, len(events) - len(kept)


def segments(t, f):
    """Split at reconnections: intervals are only meaningful inside one connection."""
    cut = np.flatnonzero(f & Flag.FIRST_AFTER_CONNECT)
    cut = cut[cut > 0]
    return np.split(np.arange(len(t)), cut)


def intervals_of(t, f):
    return np.concatenate([np.diff(t[s]) for s in segments(t, f) if len(s) > 1] or [np.zeros(0, np.int64)])


def _anderson_expon(x):
    """Anderson-Darling A^2 for an exponential with estimated scale, Stephens' modification (1% point 1.957)."""
    x = np.sort(x)
    n = len(x)
    F = np.clip(-np.expm1(-x / x.mean()), 1e-300, 1 - 1e-16)
    i = np.arange(1, n + 1)
    a2 = -n - np.mean((2 * i - 1) * (np.log(F) + np.log1p(-F[::-1])))
    return a2 * (1 + 0.6 / n)


# ---------- 1. inter-event intervals and 2. probability distributions
def interval_analysis(iv, clock):
    s = iv / clock
    n = len(s)
    shift = s.min()                                       # MLE of the dead time for a shifted exponential
    lam = 1 / (s.mean() - shift)
    x = s - shift
    ks = stats.kstest(x, "expon", args=(0, 1 / lam))
    ad = _anderson_expon(x[x > 0])
    hist, edges = np.histogram(s, bins=50, range=(0, np.percentile(s, 99.5)))
    expected = n * (np.exp(-lam * np.clip(edges[:-1] - shift, 0, None)) - np.exp(-lam * np.clip(edges[1:] - shift, 0, None)))
    return dict(count=n, mean_s=float(s.mean()), sd_s=float(s.std(ddof=1)), cv=float(s.std(ddof=1) / s.mean()),
                min_s=float(s.min()), median_s=float(np.median(s)), p99_s=float(np.percentile(s, 99)),
                rate_per_min=float(60 / s.mean()), fitted_rate_per_min=float(lam * 60), fitted_shift_s=float(shift),
                ks_statistic=float(ks.statistic), ks_p=float(ks.pvalue),
                anderson_darling=float(ad), anderson_1pct_critical=1.957,
                histogram=dict(edges_s=edges.tolist(), counts=hist.tolist(), expected=expected.tolist()),
                exponential_consistent=bool(ks.pvalue > ALPHA), note="Fitted-parameter KS p-value is exploratory, not calibrated for qualification.")



def counting_statistics(t, clock, window_s=10.0):
    """Counts in fixed windows should be Poisson: Fano factor (variance/mean) near 1."""
    span = (t[-1] - t[0]) / clock
    k = int(span // window_s)
    if k < 10:
        return dict(windows=k, note="too short")
    c = np.histogram((t - t[0]) / clock, bins=k, range=(0, k * window_s))[0]
    fano = c.var(ddof=1) / c.mean()
    chi = (k - 1) * fano
    p = 2 * min(stats.chi2.sf(chi, k - 1), stats.chi2.cdf(chi, k - 1))
    return dict(windows=k, window_s=window_s, mean=float(c.mean()), fano=float(fano), dispersion_p=float(p),
                poisson_consistent=bool(p > ALPHA))


# ---------- 3. Shannon entropy and 4. min-entropy
def shannon(x, bits):
    c = np.bincount(x, minlength=1 << bits)
    p = c[c > 0] / len(x)
    h = float(-(p * np.log2(p)).sum())
    mm = h + (len(p) - 1) / (2 * len(x) * math.log(2))       # Miller-Madow bias correction
    return dict(plug_in=h, miller_madow=min(float(bits), mm), max=bits, distinct_values=int(len(p)),
                note="Descriptive only. Shannon entropy is never used for entropy credit.")


# ---------- 5. autocorrelation and 6. serial correlation
def autocorrelation(iv, lags=50):
    if len(iv)<3 or float(np.std(iv))==0: raise ValueError("Autocorrelation needs varying intervals")
    lags=min(lags,len(iv)-2)
    y = (iv - iv.mean()) / iv.std()
    n = len(y)
    r = np.array([float(y[:-k] @ y[k:]) / n for k in range(1, lags + 1)])
    q = n * (n + 2) * np.sum(r**2 / (n - np.arange(1, lags + 1)))
    p = stats.chi2.sf(q, lags)
    return dict(lags=lags, r=r.tolist(), max_abs=float(np.abs(r).max()), bound_99=float(2.576 / math.sqrt(n)),
                ljung_box_q=float(q), ljung_box_p=float(p), independent=bool(p > ALPHA))


def serial_correlation(v):
    v = np.asarray(v, float)
    a, b = v[:-1] - v[:-1].mean(), v[1:] - v[1:].mean()
    denom=math.sqrt((a @ a) * (b @ b))
    if denom==0: return dict(lag1=None,z=None,p=None,passed=False,note="constant series")
    r = float(a @ b / denom)
    z = r * math.sqrt(len(v))
    return dict(lag1=r, z=z, p=float(2 * stats.norm.sf(abs(z))), passed=bool(2 * stats.norm.sf(abs(z)) > ALPHA))


# ---------- 7. spectral analysis
def spectral(iv, clock, fmin=2.0, fmax=500.0, step=0.02, max_intervals=20000):
    """Search for periodic interference (mains 50/60 Hz and harmonics, switching supplies) in the interval phases.

    For exponential intervals the phases 2*pi*f*g aren't exactly uniform at low f, so the statistic subtracts the
    fitted shifted exponential's own characteristic function phi(f) = exp(2*pi*i*f*shift) / (1 - 2*pi*i*f*mu):
    z(f) = |sum(exp(i*theta) - phi)|^2 / (n * (1 - |phi|^2)), which is about Exp(1) under the null."""
    g = (iv / clock)[-max_intervals:]
    n = len(g)
    shift = g.min()
    mu = g.mean() - shift
    fs = np.arange(fmin, fmax, step)
    z = np.zeros(len(fs))
    for i in range(0, len(fs), 1000):
        f = fs[i:i + 1000]
        ph = 2 * np.pi * f[:, None] * g[None, :]
        phi = np.exp(2j * np.pi * f * shift) / (1 - 2j * np.pi * f * mu)
        c = np.cos(ph).sum(1) - n * phi.real
        sn = np.sin(ph).sum(1) - n * phi.imag
        z[i:i + 1000] = (c**2 + sn**2) / (n * (1 - np.abs(phi) ** 2))
    j = int(z.argmax())
    m = max(1.0, (fmax - fmin) * 2 * np.pi * g.mean())     # independent frequencies: resolution ~ 1/(2 pi mean gap)
    p_global = min(1.0, m * math.exp(-z[j]))
    top = np.argsort(z)[::-1][:5]
    return dict(peak_hz=float(fs[j]), peak_power=float(z[j]), p_global=p_global, independent_frequencies=m,
                top=[dict(hz=float(fs[k]), power=float(z[k])) for k in top], intervals_used=n,
                mains_like=bool(p_global < ALPHA), grid=dict(fmin=fmin, fmax=fmax, step=step))


# ---------- 9. dead time and 10. timestamp quantisation
def dead_time(iv, widths, clock, firmware_gap_ticks=None):
    s = np.sort(iv) / clock
    out = dict(shortest_interval_s=float(s[0]), shortest_5=[float(v) for v in s[:5]])
    if firmware_gap_ticks:
        out["firmware_dead_time_s"] = firmware_gap_ticks / clock
        out["note"] = ("The firmware ignores pulses within %.3f ms of the last, so the tube's own dead time (shorter) "
                       "can't be seen here." % (1e3 * firmware_gap_ticks / clock))
    w = widths[widths >= 0]
    if len(w):
        out["pulse_width_median_s"] = float(np.median(w) / clock)
        out["pulse_width_p1_p99_s"] = [float(np.percentile(w, 1) / clock), float(np.percentile(w, 99) / clock)]
    # non-paralysable dead-time estimate from the interval deficit near zero
    lam = 1 / (s.mean() - s[0])
    out["estimated_true_rate_per_min"] = float(60 / (s.mean() - s[0]))
    return out


def quantisation(t, iv, max_bits=12):
    g = int(np.gcd.reduce(iv[:5000])) if len(iv) else 0
    res = []
    for b in range(1, max_bits + 1):
        c = np.bincount(t % (1 << b), minlength=1 << b)
        e = len(t) / (1 << b)
        if e < 5:
            break
        p = stats.chi2.sf(((c - e) ** 2 / e).sum(), (1 << b) - 1)
        res.append(dict(bits=b, chi2_p=float(p), missing_codes=int((c == 0).sum()), passed=bool(p > ALPHA)))
    bit_bias = [float(abs(((t >> i) & 1).mean() - 0.5)) for i in range(max_bits)]
    return dict(interval_gcd_ticks=g, lattice=bool(g > 1), low_bits=res, bit_bias=bit_bias,
                uniform_up_to_bits=max([r["bits"] for r in res if r["passed"]] or [0]),
                passed=bool(g <= 1 and all(r["passed"] for r in res)))


# ---------- 11. restart analysis
def restart_analysis(sessions, bits=8, h=None, take=None):
    """sessions: list of sample arrays, each from just after a restart. 90B 3.1.4-style sanity check: no value may be
    too common in any row (restart) or column (position after restart). Needs several restarts."""
    if len(sessions) < 2:
        return dict(restarts=len(sessions), note="Needs at least 2 restarts.")
    n = take or min(len(s) for s in sessions)
    M = np.array([np.asarray(s[:n]) for s in sessions])
    r, c = M.shape
    row = max(np.bincount(x, minlength=1 << bits).max() for x in M)
    col = max(np.bincount(x, minlength=1 << bits).max() for x in M.T)
    out = dict(restarts=r, samples_each=c, max_row_count=int(row), max_column_count=int(col))
    if h:
        p = 2.0 ** -h
        a = 0.01 / (r + c)
        out.update(row_limit=int(stats.binom.isf(a, c, p)), column_limit=int(stats.binom.isf(a, r, p)))
        out["passed"] = bool(row <= out["row_limit"] and col <= out["column_limit"])
    first = M[:, 0]
    out["first_sample_values"] = first[:20].tolist()
    return out


# ---------- 12. long-term drift
def drift(t, widths, clock, windows=20):
    span = (t[-1] - t[0]) / clock
    k = min(windows, max(2, len(t) // 100))
    edges = np.linspace(t[0], t[-1] + 1, k + 1)
    idx = np.digitize(t, edges) - 1
    counts = np.bincount(idx, minlength=k)[:k]
    rate = counts / (span / k) * 60
    mid = np.arange(k)
    tau = stats.kendalltau(mid, counts)
    if not math.isfinite(float(tau.statistic)):
        tau = type("Trend",(),dict(statistic=0.,pvalue=1.))()
    chi = ((counts - counts.mean()) ** 2 / counts.mean()).sum()
    out = dict(windows=k, window_s=span / k, rate_per_min=rate.tolist(), kendall_tau=float(tau.statistic),
               trend_p=float(tau.pvalue), steady_p=float(stats.chi2.sf(chi, k - 1)))
    if (widths >= 0).all() and len(widths):
        wm = [float(np.median(widths[idx == i]) / clock) for i in range(k) if (idx == i).any()]
        out["width_median_s"] = wm
    out["passed"] = bool(out["trend_p"] > ALPHA and out["steady_p"] > ALPHA)
    return out


def analyse(events, bits=8, permutations=10000, firmware_gap_ticks=None, sessions=None, step=1):
    """Run the whole Analysis Engine on a list of Events. Returns a JSON-ready dict. Events with an unusual pulse
    width are set aside first (counted in 'set_aside'); intervals are recomputed over the events kept."""
    if len(events) < 60: raise ValueError("At least 60 events required for full analysis; use campaign comparison for short pilots.")
    if any(e.clock_frequency_hz <= 0 or e.timestamp_ticks < 0 for e in events): raise ValueError("Invalid clock/timestamp")
    if len({(e.source, e.clock_frequency_hz, e.timestamp_origin) for e in events}) != 1: raise ValueError("Mixed source/clock")
    raw_t, _, raw_flags, _ = arrays(events)
    if (raw_flags & Flag.MISSING_BEFORE).any(): raise ValueError("Acquisition loss; retain only for diagnostics")
    if (raw_flags[1:] & (Flag.RECONNECTED | Flag.FIRST_AFTER_CONNECT)).any() or np.any(np.diff(raw_t) <= 0):
        raise ValueError("Discontinuous capture; analyse sessions separately")
    events, set_aside = clean(events)
    if len(events) < 60: raise ValueError("Fewer than 60 retained events")
    t, w, f, clock = arrays(events)
    iv = intervals_of(t, f)
    if np.ptp(iv) == 0: raise ValueError("Constant intervals; source rejected")
    x = digitise(t, bits, step)
    out = dict(events=len(t), clock_frequency_hz=clock, duration_s=float((t[-1] - t[0]) / clock),
               source=events[0].source if events else "", digitisation=dict(method="(timestamp // step) mod 2**bits", bits=bits, step_ticks=step,
                                                                        resolution_s=step / clock),
               simulated=bool((f & (Flag.SIMULATED | Flag.REPLAYED)).any()), set_aside_unusual_width=set_aside, flagged_events=int((f != 0).sum() - (f & Flag.FIRST_AFTER_CONNECT > 0).sum()))
    out["intervals"] = interval_analysis(iv, clock)
    out["counting"] = counting_statistics(t, clock)
    out["shannon"] = shannon(x, bits)
    out["min_entropy"] = estimators.non_iid(x, bits)
    out["autocorrelation"] = autocorrelation(iv)
    out["serial_correlation"] = dict(samples=serial_correlation(x), intervals=serial_correlation(iv))
    out["spectral"] = spectral(iv, clock)
    out["iid"] = estimators.permutation_test(x, permutations) if permutations else None
    out["dead_time"] = dead_time(iv, w, clock, firmware_gap_ticks)
    out["quantisation"] = quantisation(t, iv)
    out["restart"] = restart_analysis(sessions, bits, out["min_entropy"]["h"]) if sessions else None
    out["drift"] = drift(t, w, clock)
    return out


def report_markdown(a):
    ok = lambda b: "pass" if b else "**FAIL**"
    L = [f"# Q1 analysis report", "",
         f"{a['events']} events from {a['source']} ({a.get('set_aside_unusual_width', 0)} with an unusual pulse shape set aside), {a['duration_s'] / 3600:.2f} h, clock {a['clock_frequency_hz']:,} Hz."
         + (" **SIMULATED DATA.**" if a["simulated"] else ""), "",
         "| Analysis | Result | Verdict |", "|---|---|---|"]
    i = a["intervals"]
    L.append(f"| Intervals | mean {i['mean_s']:.3f} s, rate {i['rate_per_min']:.1f}/min, CV {i['cv']:.3f} | |")
    L.append(f"| Exponential fit | KS p = {i['ks_p']:.2g}, AD = {i['anderson_darling']:.2f} | {ok(i['exponential_consistent'])} |")
    c = a["counting"]
    if "fano" in c:
        L.append(f"| Poisson counting | Fano factor {c['fano']:.3f} over {c['windows']} windows | {ok(c['poisson_consistent'])} |")
    s = a["shannon"]
    L.append(f"| Shannon entropy | {s['plug_in']:.3f} of {s['max']} bits per sample (descriptive) | |")
    m = a["min_entropy"]
    L.append(f"| Min-entropy (90B estimators) | {m['h']:.3f} bits per sample (original {m['h_original']:.2f}, "
             f"bitstring {m['h_bitstring']:.3f}/bit) | |")
    ac = a["autocorrelation"]
    L.append(f"| Autocorrelation | max |r| {ac['max_abs']:.3f} (99% band {ac['bound_99']:.3f}), Ljung-Box p {ac['ljung_box_p']:.2g} | {ok(ac['independent'])} |")
    sc = a["serial_correlation"]
    fmt = lambda v: f"{v:+.4f}" if v is not None else "undefined"
    L.append(f"| Serial correlation | samples {fmt(sc['samples']['lag1'])}, intervals {fmt(sc['intervals']['lag1'])} | "
             f"{ok(sc['samples']['passed'] and sc['intervals']['passed'])} |")
    sp = a["spectral"]
    L.append(f"| Spectral | strongest {sp['peak_hz']:.2f} Hz, power {sp['peak_power']:.1f}, global p {sp['p_global']:.2g} | {ok(not sp['mains_like'])} |")
    if a["iid"]:
        failed = [k for k, v in a["iid"]["statistics"].items() if not v["passed"]]
        L.append(f"| IID permutation test | {a['iid']['permutations']} permutations, {a['iid']['samples']} samples"
                 + (f"; failed: {', '.join(failed)}" if failed else "") + f" | {ok(a['iid']['passed'])} |")
    d = a["dead_time"]
    L.append(f"| Dead time | shortest interval {d['shortest_interval_s'] * 1e3:.3f} ms"
             + (f"; pulse width median {d['pulse_width_median_s'] * 1e6:.0f} us" if "pulse_width_median_s" in d else "") + " | |")
    q = a["quantisation"]
    L.append(f"| Quantisation | interval GCD {q['interval_gcd_ticks']} ticks; low bits uniform up to {q['uniform_up_to_bits']} bits | {ok(q['passed'])} |")
    if a["restart"]:
        r = a["restart"]
        L.append(f"| Restarts | {r['restarts']} restarts x {r.get('samples_each', 0)} samples | {ok(r.get('passed', True))} |")
    dr = a["drift"]
    L.append(f"| Drift | {dr['windows']} windows, trend p {dr['trend_p']:.2g}, steady p {dr['steady_p']:.2g} | {ok(dr['passed'])} |")
    L += ["", m["note"], "", "Passing finds no fault; it doesn't prove that the events are quantum."]
    return "\n".join(L)
