"""Offline verified campaign diagnostics. These never qualify or credit physical entropy."""
import math
import numpy as np
from scipy import stats
from . import campaign,analysis,estimators
from .events import Flag
NOTICE="Exploratory candidate diagnostics; physical entropy credit zero; not certification."
MAX_FULL_EVENTS=10000

def windows(t,fs,total,n=10):
    """Fixed exposure bins include silent prefixes/suffixes and zero-count bins."""
    n=min(n,total)
    edges=np.array([(i*total)//n for i in range(n+1)],dtype=np.int64)
    counts=np.histogram(t,bins=edges)[0].astype(int)
    seconds=np.diff(edges)/fs
    return dict(counts=counts.tolist(),exposure_s=seconds.tolist(),rates_per_min=(counts/seconds*60).tolist(),
                dispersion=(float(counts.var(ddof=1)/counts.mean()) if n>1 and counts.mean()>0 else None),
                note="Descriptive fixed-window counts, no independence or stationarity assumed.")

def phase_scan(t,fs,periods_ms=(1,2,5,10,20,50,100,200)):
    """Search timestamp phase concentration at explicitly listed grid periods."""
    result=[]
    for ms in periods_ms:
        p=max(1,round(fs*ms/1000))
        v=t%p
        if not len(v): peak=None;occupied=0
        else:
            hist=np.bincount(v,minlength=p);peak=float(hist.max()/len(v));occupied=int(np.count_nonzero(hist))
        result.append(dict(period_ms=ms,period_ticks=p,occupied=occupied,peak_fraction=peak))
    return result

TICK_MAX_INTERVALS=2048
TICK_ALPHA=.01
TICK_NOTE=("Exploratory candidate interval grid; fitted shifted-exponential phase null and approximate grid-count "
           "correction, not calibrated evidence of electronics, detector origin, or entropy. Constant clock-rate "
           "offset can shift a grid frequency; time-varying drift and jitter can obscure it. "
           "No grid found does not exclude a timer.")

def tick_scan(t,fs):
    """Bounded frequency scan of intervals instead of absolute timestamps.
    A grid may come from detector electronics, the capture path, or unrelated sounds.
    """
    x=np.asarray(t)
    if type(fs) is not int or not 8000<=fs<=192000 or x.ndim!=1 or x.dtype.kind not in "iu":
        raise ValueError("Invalid tick scan timestamps or rate")
    if len(x)<61:return dict(status="insufficient-events",minimum=61,notice=TICK_NOTE)
    if np.any(x[1:]<=x[:-1]) or np.any(x<0):raise ValueError("Tick scan needs increasing nonnegative timestamps")
    iv=np.diff(x.astype(np.int64))[-TICK_MAX_INTERVALS:]
    if np.any(iv<=0):raise ValueError("Invalid tick scan intervals")
    base=dict(intervals_available=len(x)-1,intervals_used=len(iv),physical_credit_bits=0,notice=TICK_NOTE)
    if np.all(iv==iv[0]):
        return dict(base,status="regular-intervals",interval_ms=float(iv[0]*1000/fs),
                    fundamental_hz=None,tick_period_ms=None)
    fmin,fmax,step=500.,min(5000.,fs/4),.05
    trials=math.ceil((fmax-fmin)/step)
    # Account for at most seven local fractional-peak scans (each <=~1600 bins).
    all_trials=trials+7*2000
    r=analysis.spectral(iv,fs,fmin=fmin,fmax=fmax,step=step,max_intervals=TICK_MAX_INTERVALS)
    if not math.isfinite(r["peak_power"]):
        return dict(base,status="diagnostic-rejected",fundamental_hz=None,tick_period_ms=None)
    p=min(1.,all_trials*math.exp(-max(0.,r["peak_power"])))
    found=p<TICK_ALPHA
    fundamental=None
    if found:
        fundamental=r["peak_hz"]
        for k in range(8,1,-1):
            f=r["peak_hz"]/k
            if f<20:continue
            sub=analysis.spectral(iv,fs,fmin=f*.998,fmax=f*1.002,step=step/4,max_intervals=TICK_MAX_INTERVALS)
            sp=sub["peak_power"]
            if math.isfinite(sp) and sp>=.25*r["peak_power"] and min(1.,all_trials*math.exp(-max(0.,sp)))<TICK_ALPHA:
                fundamental=sub["peak_hz"];break
    return _finite(dict(base,status="periodic-grid-found" if found else "no-grid-found",
                        peak_hz=r["peak_hz"],peak_power=r["peak_power"],grid=r["grid"],top=r["top"],
                        approximate_grid_p=p,trials_bound=all_trials,alpha=TICK_ALPHA,
                        fundamental_hz=fundamental,tick_period_ms=1000/fundamental if fundamental else None))

def diagnostic(path,full=True,permutations=0):
    m,s,ev,digest=campaign.load_verified(path)
    fs=m["sample_rate_hz"];t=np.asarray([e.timestamp_ticks for e in ev],np.int64)
    cleaned,removed=analysis.clean(ev);tt=np.asarray([e.timestamp_ticks for e in cleaned],np.int64)
    out=dict(schema="q1-science-recovery-1",capture_id=m.get("capture_id"),event_sha256=digest,role=m["role"],setup_id=m["setup_id"],
             provenance=m["provenance"],raw_candidate_summary=s,raw_windows=windows(t,fs,m["exposure_samples"]),
             filtered_candidates=len(cleaned),set_aside_width=removed,filtered_windows=windows(tt,fs,m["exposure_samples"]),
             phase_scan=phase_scan(tt,fs),physical_credit_bits=0,physical_qualification="BLOCKED",notice=NOTICE)
    if not full:out["full_analysis"]=dict(status="not-requested");return out
    out["tick_scan"]=tick_scan(tt,fs)
    if len(cleaned)<60:out["full_analysis"]=dict(status="insufficient-events",minimum=60);return out
    if len(cleaned)>MAX_FULL_EVENTS:out["full_analysis"]=dict(status="explicit-size-limit",max_events=MAX_FULL_EVENTS,note="Use separate session analysis; no silent truncation.");return out
    if type(permutations)!=int or not 0<=permutations<=1000:raise ValueError("Exploratory permutations 0..1000")
    # Keep diagnostics JSON-safe; scientific degeneracy must not look like a pass.
    try:
        # Legacy analysis uses raw candidates and applies its own same width filter.
        a=analysis.analyse(ev,bits=8,permutations=permutations,step=max(1,math.ceil(fs/1000)))
        out["full_analysis"]=dict(status="experimental-complete",results=_finite(a))
    except (ValueError,ArithmeticError,FloatingPointError) as e:
        out["full_analysis"]=dict(status="diagnostic-rejected",reason=str(e))
    return out

def _finite(v):
    if isinstance(v,dict):return {k:_finite(x) for k,x in v.items()}
    if isinstance(v,list):return [_finite(x) for x in v]
    if isinstance(v,np.generic):v=v.item()
    return None if type(v)==float and not math.isfinite(v) else v

def multi_session(paths):
    """Compare separately recorded signal/control sessions. Never stitch clocks."""
    if len(paths)<2 or len(paths)>100:raise ValueError("2..100 session archives required")
    records=[];seen=set();ids=set();ref=None;operator_stopped=0
    for path in paths:
        m,s,ev,h=campaign.load_verified(path)
        operator_stopped+=int(m.get("capture_plan",{}).get("ended_by")=="operator-stop")
        # Raw event digest contains header and metadata; actual event sequence fingerprint also detects renamed/rehashed exact copies.
        fingerprint=campaign.sha(campaign.obj_bytes([[e.timestamp_ticks,e.width_ticks,e.quality_flags] for e in ev]))
        if h in seen or (ev and fingerprint in seen) or (m.get("capture_id") and m["capture_id"] in ids):
            raise ValueError("Duplicate session data; refuse double counting")
        seen.update((h,fingerprint));ids.add(m.get("capture_id"))
        grouping=tuple(m[k] for k in ("setup_id","detector","sample_rate_hz","input_identity","provenance","role"))
        if ref is None:ref=(grouping,m["settings"],m.get("input_device"),campaign.effective_algorithm(m))
        elif ref!=(grouping,m["settings"],m.get("input_device"),campaign.effective_algorithm(m)):raise ValueError("Session setup/provenance/role mismatch")
        t=np.array([e.timestamp_ticks for e in ev],np.int64)
        records.append(dict(capture_id=m.get("capture_id"),event_sha256=h,exposure_s=m["exposure_s"],candidates=len(ev),rate_per_min=s["candidate_rate_per_min"],windows=windows(t,m["sample_rate_hz"],m["exposure_samples"])))
    seconds=sum(r["exposure_s"] for r in records);n=sum(r["candidates"] for r in records)
    expect=np.array([n*r["exposure_s"]/seconds for r in records])
    observed=np.array([r["candidates"] for r in records])
    chi=float(np.sum((observed-expect)**2/expect)) if n else None
    return dict(schema="q1-multi-session-recovery-1",setup_id=ref[0][0],role=ref[0][-1],provenance=ref[0][-2],sessions=records,total_exposure_s=seconds,
                candidates=n,candidate_rate_per_min=n/seconds*60,exploratory_heterogeneity_chi2=chi,
                exploratory_p=float(stats.chi2.sf(chi,len(records)-1)) if not operator_stopped and chi is not None and np.min(expect)>=5 else None,
                operator_stopped_sessions=operator_stopped,
                inference_note="Descriptive only: operator-selected exposure windows can bias comparisons." if operator_stopped else "Exploratory fixed-window heterogeneity; not physical qualification.",
                physical_credit_bits=0,physical_qualification="BLOCKED",notice=NOTICE+" Sessions remain separate; not restart certification.")
