"""Two independent USB input streams, aligned only by candidate timing.

Never assume independent PortAudio stream clocks share an epoch. An exploratory
affine alignment is learned on an early training slice and tested on a
disjoint holdout, with bounded search and no entropy credit.
"""
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import datetime,math,tempfile,threading
import numpy as np
from . import campaign,intelligence
from .drivers.audio import AudioInput,synth

MAX_OFFSET_S=1.0
MAX_DRIFT_PPM=500
STEP_PPM=20
TOL_S=.003
MIN_PAIRS=12
MAX_TRAIN_CANDIDATES=1500
MAX_TOTAL_CANDIDATES=10000
MAX_DIFFERENCES=200000
NOTE=("Independent USB streams: affine offset/rate is fitted from candidate coincidences, not a shared clock or ADC calibration. "
      "Even stable coincidences can be caused by ambient noise or deliberate replay; never authenticate a detector or credit entropy.")

def pairs(a,b,offset=0.,drift=0.):
    """Sorted one-to-one onset matching at a fixed alignment, no duplication."""
    i=j=0;out=[];scale=1+drift
    while i<len(a) and j<len(b):
        err=float(b[j]-(scale*a[i]+offset))
        if err< -TOL_S:j+=1
        elif err>TOL_S:i+=1
        else:out.append((i,j,err));i+=1;j+=1
    return out

def stats(a,b,p):
    n=len(p);err=np.array([x[2] for x in p])
    return dict(a_candidates=len(a),b_candidates=len(b),matched=n,unmatched_a=len(a)-n,unmatched_b=len(b)-n,
                fraction_a=n/len(a) if len(a) else None,fraction_b=n/len(b) if len(b) else None,
                median_abs_residual_ms=float(np.median(np.abs(err))*1000) if n else None,
                p95_abs_residual_ms=float(np.percentile(np.abs(err),95)*1000) if n else None)

def correlate(a_ticks,b_ticks,fs,total):
    if type(fs) is not int or not 8000<=fs<=192000 or type(total) is not int or total<=0:raise ValueError("Invalid alignment exposure")
    def checked(v):
        v=np.asarray(v)
        if v.ndim!=1 or (len(v) and v.dtype.kind not in "iu") or np.any(v<0) or np.any(v>=total) or np.any(v[1:]<=v[:-1]):raise ValueError("Invalid candidate onset sequence")
        return v.astype(float)/fs
    a,b=checked(a_ticks),checked(b_ticks);duration=total/fs
    end=min(duration*.4,60.)
    base=dict(schema="q1-independent-clock-alignment-1",a_candidates=len(a),b_candidates=len(b),duration_s=duration,
              training_end_s=end,max_offset_s=MAX_OFFSET_S,max_drift_ppm=MAX_DRIFT_PPM,
              grid_step_ppm=STEP_PPM,match_tolerance_ms=TOL_S*1000,physical_credit_bits=0,notice=NOTE)
    if max(len(a),len(b))>MAX_TOTAL_CANDIDATES:return dict(base,status="resource-limit")
    # Train using early interior of A; exclude a guard interval before the holdout.
    margin=MAX_OFFSET_S+duration*MAX_DRIFT_PPM*1e-6+TOL_S
    ta=a[(a>=margin)&(a<end)];tb=b[(b>=0)&(b<end+margin)]
    if end+2*margin>=duration or min(len(ta),len(tb))<MIN_PAIRS:return dict(base,status="insufficient-training")
    if max(len(ta),len(tb))>MAX_TRAIN_CANDIDATES:return dict(base,status="resource-limit")
    hypotheses=[]
    bins=int(math.ceil(2*MAX_OFFSET_S/TOL_S))+2
    for ppm in range(-MAX_DRIFT_PPM,MAX_DRIFT_PPM+1,STEP_PPM):
        drift=ppm*1e-6;pred=(1+drift)*ta
        lo=np.searchsorted(tb,pred-MAX_OFFSET_S);hi=np.searchsorted(tb,pred+MAX_OFFSET_S,side="right")
        if int(np.sum(hi-lo))>MAX_DIFFERENCES:return dict(base,status="resource-limit")
        d=np.concatenate([tb[l:h]-v for l,h,v in zip(lo,hi,pred) if h>l]) if np.any(hi>lo) else np.empty(0)
        if not len(d):continue
        idx=np.clip(np.floor((d+MAX_OFFSET_S)/TOL_S).astype(int),0,bins-1)
        h=np.bincount(idx,minlength=bins)
        # Adjacent bins prevent an alignment falling at a bin boundary from being lost.
        h2=h[:-1]+h[1:]
        for _ in range(3):
            k=int(np.argmax(h2));votes=int(h2[k])
            if votes<MIN_PAIRS:break
            local=d[(idx==k)|(idx==k+1)];offset=float(np.median(local))
            p=pairs(ta,tb,offset,drift)
            if len(p)>=MIN_PAIRS:
                hypotheses.append((len(p),float(np.median([abs(x[2]) for x in p])),offset,drift))
            h2[max(0,k-2):min(len(h2),k+3)]=0
    if not hypotheses:return dict(base,status="no-training-alignment")
    hypotheses.sort(key=lambda x:(-x[0],x[1],abs(x[3]),abs(x[2]),x[2],x[3]))
    best=hypotheses[0];n,_,offset,drift=best
    # Reject an alternative alignment mapping training midpoint materially differently.
    other=max((v[0] for v in hypotheses[1:] if abs((v[2]-offset)+(v[3]-drift)*end/2)>2*TOL_S),default=0)
    if other>=.85*n:return dict(base,status="ambiguous-training",training_best_matches=n,alternative_matches=other)
    pt=pairs(ta,tb,offset,drift)
    # Refine affine fit on training matches only. Recheck bounded search envelope.
    aa=np.array([ta[i] for i,j,e in pt]);bb=np.array([tb[j] for i,j,e in pt]);center=aa-aa.mean()
    if len(aa)>=MIN_PAIRS and float(center@center)>0:
        slope=float(center@(bb-aa-(bb-aa).mean())/(center@center));off=float(np.median(bb-aa-slope*aa))
        if abs(slope)<=MAX_DRIFT_PPM*1e-6 and abs(off)<=MAX_OFFSET_S:
            refined=pairs(ta,tb,off,slope)
            if len(refined)>=len(pt):offset,drift,pt=off,slope,refined
    # Restrict denominators to overlapping, disjoint test interval: no training B candidates reused.
    start=end+2*margin;stop=min(duration,(duration-offset)/(1+drift))
    if stop<=start:return dict(base,status="insufficient-overlap")
    ha=a[(a>=start)&(a<stop)];b_start=(1+drift)*start+offset;b_stop=(1+drift)*stop+offset
    hb=b[(b>=b_start)&(b<b_stop)]
    held=pairs(ha,hb,offset,drift)
    train_stats=stats(ta,tb,pt);held_stats=stats(ha,hb,held)
    if len(pt)<MIN_PAIRS or len(pt)<.6*min(len(ta),len(tb)):status="weak-training-alignment"
    elif min(len(ha),len(hb))<MIN_PAIRS:status="insufficient-holdout"
    elif len(held)>=MIN_PAIRS and min(held_stats["fraction_a"],held_stats["fraction_b"])>=.6:status="exploratory-coincidence"
    else:status="review-holdout-mismatch"
    return dict(base,status=status,offset_s=offset,relative_rate_ppm=drift*1e6,alternative_matches=other,
                training=train_stats,holdout=held_stats,holdout_a_start_s=start,holdout_a_end_s=stop,
                holdout_b_start_s=b_start,holdout_b_end_s=b_stop)

def synthetic_pair(fs,seconds,role,seed=11):
    """Numerical shared event source with 73 ms offset and 120 ppm rate difference."""
    if role=="control":
        rng=np.random.default_rng(seed)
        return tuple(rng.normal(0,.008,round(fs*seconds)).astype(np.float32) for _ in range(2))
    x,truth,_=synth(seconds,per_minute=120,fs=fs,seed=seed)
    rng=np.random.default_rng(seed+1);y=rng.normal(0,.008,len(x)).astype(np.float32)
    n=round(.004*fs);k=np.arange(n);burst=.4*np.sin(2*np.pi*3500*k/fs)*np.exp(-k/max(1,n/5))
    for t in truth:
        o=round(t*1.000120+.073*fs)
        if 0<=o and o+n<=len(y):y[o:o+n]+=burst.astype(np.float32)
    return x,y

def _record_alignment(records,events):
    a,b=records["mic-a"],records["mic-b"]
    for k in ("setup_id","detector","sample_rate_hz","role","provenance","exposure_samples"):
        if a[k]!=b[k]:raise ValueError("Dual microphone setup mismatch: "+k)
    if a["capture_id"]==b["capture_id"]:raise ValueError("Duplicate dual capture")
    if a["provenance"]=="unverified-acoustic-candidates":
        if not a["input_device"] or not b["input_device"] or a["input_device"]["index"]==b["input_device"]["index"]:raise ValueError("Distinct input devices required")
        starts=[datetime.datetime.fromisoformat(v["started_utc"]) for v in (a,b)]
        stops=[datetime.datetime.fromisoformat(v["completed_utc"]) for v in (a,b)]
        if abs((starts[0]-starts[1]).total_seconds())>4 or max(starts)>=min(stops):raise ValueError("Concurrent acquisition metadata mismatch")
    r=correlate([e.timestamp_ticks for e in events["mic-a"]],[e.timestamp_ticks for e in events["mic-b"]],a["sample_rate_hz"],a["exposure_samples"])
    # Any capture integrity/quality alert suppresses a positive alignment status.
    r["interpretation"]="review-input-quality" if a["quality_alerts"] or b["quality_alerts"] else r["status"]
    return r

def capture(out,role,setup,seconds=120,fs=48000,detector="SOEKS-F4",devices=None,practice=False,confirmed=False,cancel=None,progress=None,driver_class=AudioInput):
    if not practice and confirmed is not True:raise ValueError("Explicit read-only dual capture confirmation required")
    if not practice and (not isinstance(devices,(tuple,list)) or len(devices)!=2 or any(type(d) is not int or d<0 for d in devices) or devices[0]==devices[1]):raise ValueError("Choose two distinct microphone indices")
    intelligence.check_config(seconds,fs,devices[0] if devices else None,practice)
    campaign.config(role,setup,seconds,fs,detector);out=intelligence.check_output(out)
    if cancel is not None and cancel.is_set():raise InterruptedError("Capture cancelled")
    local=threading.Event()
    class Cancel:
        def is_set(self):return local.is_set() or (cancel is not None and cancel.is_set())
    flag=Cancel();barrier=threading.Barrier(2,timeout=3)
    class PairedInput(driver_class):
        def open(self):
            super().open()
            try:barrier.wait()
            except BaseException:
                self.close();raise
            return self
    with tempfile.TemporaryDirectory(prefix="q1-dual-",dir=out.parent) as d:
        names=("mic-a","mic-b");paths={k:Path(d)/(k+".zip") for k in names}
        monitors={k:intelligence.GainMonitor(fs) for k in names}
        fixture=synthetic_pair(fs,seconds,role) if practice else (None,None)
        def run(i,k):
            return campaign.acquire(paths[k],role,setup,seconds,fs,detector,devices[i] if devices else None,
                                    practice=practice,observer=monitors[k],cancel=flag,driver_factory=PairedInput,
                                    practice_waveform=fixture[i],progress=(lambda n,t:progress(i,n,t)) if progress else None)
        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                work=[pool.submit(run,i,k) for i,k in enumerate(names)]
                try:
                    for f in as_completed(work):f.result()
                except BaseException:
                    local.set();barrier.abort();raise
            if flag.is_set():raise InterruptedError("Capture cancelled")
            rec={k:intelligence.capture_record(paths[k],monitors[k]) for k in names}
            ev={k:campaign.load_verified(paths[k])[2] for k in names}
            alignment=_record_alignment(rec,ev)
            report=dict(schema="q1-intelligence-dual-1",mode="synthetic-paired" if practice else "concurrent-independent-streams",
                        captures=rec,alignment=alignment,physical_credit_bits=0,notice=NOTE)
            return intelligence.pack(out,{k+".zip":paths[k] for k in names},report,flag)
        finally:
            for x in fixture:
                if x is not None:x.fill(0)

def validate(report,events):
    rec=report["captures"]
    expected_mode="synthetic-paired" if rec["mic-a"]["provenance"]=="synthetic-practice" else "concurrent-independent-streams"
    if report["mode"]!=expected_mode:raise ValueError("Dual provenance mismatch")
    if not campaign.equivalent(_record_alignment(rec,events),report["alignment"]):raise ValueError("Dual alignment report mismatch")
