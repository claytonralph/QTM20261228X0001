"""Opt-in, read-only acoustic intelligence. No waveform or template serialized.

The waveform reference is only a candidate similarity tool. It never filters
the underlying event archive, authenticates a detector or credits entropy.
"""
from pathlib import Path
import math, os, tempfile, zipfile
import numpy as np
from scipy import signal
from . import acoustic, campaign

NOTE="Exploratory acoustic diagnostics only; not detector identity, probability of decay, or physical entropy."
MAX_SECONDS=600
MAX_ROWS=100000
WINDOW_S=.012
SHIFT_S=.0005
THRESHOLD=.75
MIN_TRAIN=8
MAX_TRAIN=24
MAX_REFERENCE_ROWS=64
BANDS=((0,200),(200,750),(750,2000),(2000,6000),(6000,12000),(12000,24000),(24000,96001))

def dbfs(x):
    return float(20*math.log10(max(float(x),1e-6)))

def percentile(values,q):
    return float(np.percentile(values,q)) if len(values) else None

def recommendation(clipped,zero,total,peak95_db,floor_db):
    if clipped:return "reduce-input-gain-and-repeat",-6
    if zero==total:return "digital-silence-check-microphone",None
    if peak95_db is None:return "no-candidates-check-detector-audibility",None
    if peak95_db>dbfs(.70):return "reduce-input-gain-and-repeat",-3
    if peak95_db<dbfs(.10) and floor_db<dbfs(.02):return "try-small-manual-gain-increase-and-repeat",3
    if floor_db>dbfs(.03):return "reduce-ambient-noise-before-adjusting-gain",None
    return "keep-fixed-gain-for-paired-capture",0

def noise_label(zero,total,band):
    if zero==total:return "digital-silence"
    if sum(band)<.5:return "insufficient-ac-power"
    if band[0]+band[1]>=.65:return "low-frequency-dominant"
    if max(band)>=.70:return "single-band-dominant"
    return "mixed-band-background"

class GainMonitor:
    """Bounded per-frame level and band-power summaries, no waveform retention."""
    def __init__(self,fs):
        self.fs=fs;self.total=0;self.frames=[];self.candidate_peaks=[]
        self.bands=[];self.clipped=0;self.zero=0;self.peak=0.
    def on_frame(self,x,fs,start):
        if fs!=self.fs or start!=self.total or len(self.frames)>=math.ceil(MAX_SECONDS/acoustic.FRAME_S)+1:
            raise ValueError("Invalid or excessive diagnostic frame extent")
        v=np.asarray(x,dtype=np.float64)
        self.total+=len(v);self.clipped+=int(np.count_nonzero(np.abs(v)>=acoustic.CLIP_LEVEL));self.zero+=int(np.count_nonzero(v==0))
        peak=float(np.max(np.abs(v)));self.peak=max(self.peak,peak)
        dc=float(v.mean());rms=float(np.sqrt(np.mean((v-dc)**2)))
        self.frames.append((rms,peak,abs(dc)))
        p=np.abs(np.fft.rfft((v-dc)*np.hanning(len(v))))**2
        f=np.fft.rfftfreq(len(v),1/fs);den=float(p.sum())
        self.bands.append([float(p[(f>=lo)&(f<hi)].sum()/den) if den else 0. for lo,hi in BANDS])
    def on_candidate(self,x,fs,t,w,feature):
        if fs!=self.fs or len(self.candidate_peaks)>=MAX_ROWS:raise ValueError("Diagnostic candidate limit")
        self.candidate_peaks.append(float(np.max(np.abs(x))))
    def telemetry(self):
        if not self.bands:return None
        v=np.mean(self.bands[-20:],axis=0)
        return [float(x) for x in v]
    def report(self):
        if not self.frames:raise ValueError("No diagnostic exposure")
        a=np.asarray(self.frames);rms=a[:,0]
        # Take the quietest quartile of complete frame measurements, not a noise-only recording.
        quiet=np.argsort(rms,kind="stable")[:max(1,math.ceil(len(a)*.25))]
        band=np.mean(np.asarray(self.bands)[quiet],axis=0)
        peak95=percentile(self.candidate_peaks,95)
        floor=percentile(rms,25);headroom=-dbfs(self.peak) if self.peak else None
        advice,suggested=recommendation(self.clipped,self.zero,self.total,dbfs(peak95) if peak95 is not None else None,dbfs(floor))
        noise=noise_label(self.zero,self.total,band)
        return dict(schema="q1-mic-quality-1",sample_rate_hz=self.fs,exposure_samples=self.total,frame_count=len(a),
                    candidate_count=len(self.candidate_peaks),clipped_samples=self.clipped,zero_samples=self.zero,
                    peak_dbfs=dbfs(self.peak),headroom_db=headroom,frame_rms_dbfs_p25=dbfs(floor),
                    frame_rms_dbfs_p50=dbfs(percentile(rms,50)),frame_rms_dbfs_p95=dbfs(percentile(rms,95)),
                    median_abs_dc=float(np.median(a[:,2])),candidate_peak_dbfs_p95=dbfs(peak95) if peak95 is not None else None,
                    noise_hint=noise,quiet_frame_count=len(quiet),
                    quiet_band_fractions=[dict(low_hz=lo,high_hz=min(hi,self.fs/2),fraction=float(v)) for (lo,hi),v in zip(BANDS,band) if lo<=self.fs/2],
                    gain_advice=advice,suggested_manual_gain_change_db=suggested,physical_credit_bits=0,notice=NOTE+
                    " Levels are dBFS, not calibrated SPL. Gain is never changed by software. Repeat checks after manual adjustments.")

def shape(x,fs):
    """DC-removed, unit-energy first 12 ms of an accepted pulse, zero padded."""
    n=round(fs*WINDOW_S);v=np.asarray(x,dtype=np.float64)[:n].copy()
    if len(v)<8 or not np.isfinite(v).all():return None
    v-=v.mean();norm=float(np.linalg.norm(v))
    if norm<1e-10:return None
    y=np.zeros(n);y[:len(v)]=v/norm
    return y

def similarity(a,b,fs):
    """Positive normalized correlation within ±0.5 ms; no elastic time warping."""
    if a is None or b is None:return None
    n=round(fs*WINDOW_S)
    if a.shape!=(n,) or b.shape!=(n,):raise ValueError("Template shape mismatch")
    c=signal.correlate(a,b,mode="full",method="fft")
    lag=round(fs*SHIFT_S);k=n-1
    return float(np.clip(np.max(c[k-lag:k+lag+1]),0,1))

def score(ref,ref_width,x,width,fs):
    s=similarity(ref,x,fs)
    width_ok=(.5*ref_width<=width<=2*ref_width)
    return s,width_ok,bool(s is not None and s>=THRESHOLD and width_ok)

class Trainer(GainMonitor):
    """First capped chronological candidate windows; caller must clear in finally."""
    def __init__(self,fs):
        super().__init__(fs);self.examples=[];self.total_candidates=0
    def on_candidate(self,x,fs,t,w,feature):
        super().on_candidate(x,fs,t,w,feature);self.total_candidates+=1
        if len(self.examples)<MAX_REFERENCE_ROWS:
            self.examples.append((t,w,shape(x,fs)))
    def build(self):
        measured=[v for v in self.examples if v[2] is not None]
        if len(measured)<2*MIN_TRAIN:
            return None,dict(status="insufficient-reference-candidates",measured=len(measured),candidate_count=self.total_candidates,training_rows=[],heldout_rows=[])
        split=min(MAX_TRAIN,len(measured)//2);train=measured[:split];hold=measured[split:]
        matrix=np.eye(len(train))
        for i in range(len(train)):
            for j in range(i):
                matrix[i,j]=matrix[j,i]=similarity(train[i][2],train[j][2],self.fs)
        ref= train[int(np.argmax(np.median(matrix,axis=1)))][2].copy()
        width=float(np.median([x[1] for x in train]))
        def row(v):
            t,w,x=v;s,ok,match=score(ref,width,x,w,self.fs)
            return dict(onset=t,width=w,correlation=s,width_compatible=ok,compatible=match)
        tr=[row(v) for v in train];hr=[row(v) for v in hold]
        train_fraction=sum(v["compatible"] for v in tr)/len(tr);held_fraction=sum(v["compatible"] for v in hr)/len(hr)
        status="exploratory-reference" if min(train_fraction,held_fraction)>=.8 else "unstable-reference"
        result=dict(status=status,measured=len(measured),candidate_count=self.total_candidates,threshold=THRESHOLD,reference_width_samples=width,
                    training_rows=tr,heldout_rows=hr,training_compatible_fraction=train_fraction,heldout_compatible_fraction=held_fraction,
                    reference_window_ms=WINDOW_S*1000,maximum_shift_ms=SHIFT_S*1000,reference_examples_cap=MAX_REFERENCE_ROWS)
        if status!="exploratory-reference":
            ref.fill(0);return None,result
        return (ref,width),result
    def clear(self):
        for _,_,x in self.examples:
            if x is not None:x.fill(0)
        self.examples.clear()

class Scorer(GainMonitor):
    def __init__(self,fs,reference):
        super().__init__(fs);self.reference=reference;self.rows=[]
    def on_candidate(self,x,fs,t,w,feature):
        super().on_candidate(x,fs,t,w,feature)
        v=shape(x,fs)
        try:
            ref,width=self.reference
            s,ok,match=score(ref,width,v,w,fs)
            self.rows.append(dict(onset=t,width=w,correlation=s,width_compatible=ok,compatible=match))
        finally:
            if v is not None:v.fill(0)
    def scores(self):
        return dict(rows=self.rows,candidates=len(self.rows),compatible=sum(v["compatible"] for v in self.rows),
                    compatible_fraction=sum(v["compatible"] for v in self.rows)/len(self.rows) if self.rows else None)

def _capture(path,role,setup,seconds,fs,detector,device,practice,seed,monitor,cancel,progress=None,telemetry=None):
    return campaign.acquire(path,role,setup,seconds,fs,detector,device,practice=practice,seed=seed,
                            observer=monitor,cancel=cancel,progress=progress,telemetry=telemetry)

def check_config(seconds,fs,device,practice):
    if not math.isfinite(seconds) or not 1<=seconds<=MAX_SECONDS or (practice and seconds>120):
        raise ValueError("Intelligence exposure must be 1..600 seconds (practice max 120)")
    if type(fs) is not int or not 8000<=fs<=192000:raise ValueError("Invalid diagnostic rate")
    if not practice and (type(device) is not int or device<0):raise ValueError("Choose explicit microphone index")

def check_output(path):
    p=Path(path)
    if p.suffix.lower()!=".zip" or p.exists():raise ValueError("Choose a new diagnostic ZIP destination")
    p.parent.mkdir(parents=True,exist_ok=True)
    return p

def capture_record(path,monitor):
    m,s,ev,h=campaign.load_verified(path)
    q=monitor.report()
    if q["candidate_count"]!=len(ev) or q["exposure_samples"]!=m["exposure_samples"]:raise ValueError("Observer extent mismatch")
    return dict(capture_id=m["capture_id"],event_sha256=h,provenance=m["provenance"],input_device=m.get("input_device"),
                sample_rate_hz=m["sample_rate_hz"],role=m["role"],setup_id=m["setup_id"],detector=m["detector"],
                exposure_samples=m["exposure_samples"],started_utc=m["started_utc"],completed_utc=m["completed_utc"],quality_alerts=s.get("quality_alerts",[]),
                microphone_quality=q)

def pack(out,files,report,cancel=None):
    """Stage complete evidence, never overwrite. Hash binds nested capture archives."""
    out=check_output(out)
    data={name:Path(path).read_bytes() for name,path in files.items()}
    data["report.json"]=campaign.obj_bytes(report)
    data["SHA256SUMS.txt"]="".join(f"{campaign.sha(b)}  {n}\n" for n,b in sorted(data.items())).encode("ascii")
    if cancel is not None and cancel.is_set():raise InterruptedError("Capture cancelled")
    with tempfile.TemporaryDirectory(prefix="q1-intelligence-",dir=out.parent) as tmp:
        stage=Path(tmp)/"verified.zip"
        with zipfile.ZipFile(stage,"w",zipfile.ZIP_DEFLATED) as z:
            for n,b in data.items():z.writestr(n,b)
        verify(stage)
        if cancel is not None and cancel.is_set():raise InterruptedError("Capture cancelled")
        campaign.publication.publish(stage,out,cancel)
    return report

def microphone_check(out,setup,seconds=15,fs=48000,detector="SOEKS-F4",device=None,practice=False,confirmed=False,cancel=None,progress=None,telemetry=None):
    if not practice and confirmed is not True:raise ValueError("Explicit read-only confirmation required")
    check_config(seconds,fs,device,practice);out=check_output(out)
    with tempfile.TemporaryDirectory(prefix="q1-gain-",dir=out.parent) as d:
        p=Path(d)/"capture.zip";monitor=GainMonitor(fs)
        _capture(p,"signal",setup,seconds,fs,detector,device,practice,9,monitor,cancel,progress,telemetry)
        report=dict(schema="q1-intelligence-gain-1",capture=capture_record(p,monitor),physical_credit_bits=0,notice=NOTE)
        return pack(out,{"capture.zip":p},report,cancel)

def waveform_session(out,setup,seconds=120,fs=48000,detector="SOEKS-F4",device=None,practice=False,confirm=None,cancel=None,progress=None):
    """Explicitly confirmed sequential reference, matched control, independent pilot.
    Same settings throughout; only in-memory template, all captures retained as events.
    """
    check_config(seconds,fs,device,practice);out=check_output(out)
    def ask(stage):
        if cancel is not None and cancel.is_set():raise InterruptedError("Capture cancelled")
        if not practice and (confirm is None or confirm(stage) is not True):raise InterruptedError("Read-only capture not confirmed")
    with tempfile.TemporaryDirectory(prefix="q1-waveform-",dir=out.parent) as d:
        paths={k:Path(d)/(k+".zip") for k in ("reference","control","pilot")}
        trainer=Trainer(fs);reference=None;records={}
        try:
            ask("reference");_capture(paths["reference"],"signal",setup,seconds,fs,detector,device,practice,12,trainer,cancel,progress)
            records["reference"]=capture_record(paths["reference"],trainer)
            reference,model=trainer.build();trainer.clear()
            if reference is None or records["reference"]["quality_alerts"]:
                if reference is not None:reference[0].fill(0)
                reference=None
                report=dict(schema="q1-intelligence-waveform-1",status="inconclusive-reference",captures=records,reference=model,
                            control=None,pilot=None,physical_credit_bits=0,notice=NOTE)
                return pack(out,{"reference.zip":paths["reference"]},report,cancel)
            evals={}
            for stage,role,seed in (("control","control",91),("pilot","signal",35)):
                ask(stage);observer=Scorer(fs,reference)
                _capture(paths[stage],role,setup,seconds,fs,detector,device,practice,seed,observer,cancel,progress)
                records[stage]=capture_record(paths[stage],observer);evals[stage]=observer.scores()
                keys=("setup_id","detector","sample_rate_hz","provenance","input_device","exposure_samples")
                if any(records[stage][k]!=records["reference"][k] for k in keys):raise ValueError("Waveform session setup changed")
            c,p=evals["control"],evals["pilot"]
            # Any matched quiet-control candidate is a contamination warning, not source identification.
            status="review-input-quality" if any(r["quality_alerts"] for r in records.values()) else (
                "review-control-matches" if c["compatible"] else "insufficient-pilot" if p["candidates"]<MIN_TRAIN else
                "exploratory-pilot-compatible" if p["compatible_fraction"]>=.8 else "review-pilot-mismatch")
            report=dict(schema="q1-intelligence-waveform-1",status=status,captures=records,reference=model,
                        control=c,pilot=p,physical_credit_bits=0,notice=NOTE+" Zero control candidates do not establish false-positive rate.")
            return pack(out,{k+".zip":p for k,p in paths.items()},report,cancel)
        finally:
            trainer.clear()
            if reference is not None:reference[0].fill(0)

def _check_rows(rows,events,width_ref=None,complete=False):
    if not isinstance(rows,list) or len(rows)>MAX_ROWS:raise ValueError("Invalid waveform rows")
    lookup={e.timestamp_ticks:e.width_ticks for e in events};prev=-1
    if complete and len(rows)!=len(events):raise ValueError("Waveform score count mismatch")
    for r in rows:
        if set(r)!={"onset","width","correlation","width_compatible","compatible"} or type(r["onset"]) is not int or type(r["width"]) is not int or r["onset"]<=prev or lookup.get(r["onset"])!=r["width"]:raise ValueError("Waveform score/event mismatch")
        prev=r["onset"];s=r["correlation"]
        if s is not None and (type(s) not in (int,float) or not math.isfinite(s) or not 0<=s<=1):raise ValueError("Invalid waveform correlation")
        if type(r["width_compatible"]) is not bool or type(r["compatible"]) is not bool:raise ValueError("Invalid waveform score flag")
        if width_ref is not None and r["width_compatible"]!=(.5*width_ref<=r["width"]<=2*width_ref):raise ValueError("Waveform width flag mismatch")
        if r["compatible"]!=bool(s is not None and s>=THRESHOLD and r["width_compatible"]):raise ValueError("Waveform score flag mismatch")

def validate_gain(q,m,s,ev):
    fields={"schema","sample_rate_hz","exposure_samples","frame_count","candidate_count","clipped_samples","zero_samples",
            "peak_dbfs","headroom_db","frame_rms_dbfs_p25","frame_rms_dbfs_p50","frame_rms_dbfs_p95","median_abs_dc",
            "candidate_peak_dbfs_p95","noise_hint","quiet_frame_count","quiet_band_fractions","gain_advice",
            "suggested_manual_gain_change_db","physical_credit_bits","notice"}
    if not isinstance(q,dict) or set(q)!=fields or q["schema"]!="q1-mic-quality-1":raise ValueError("Invalid microphone diagnostic fields")
    fs=m["sample_rate_hz"];total=m["exposure_samples"];cq=s["capture_quality"];frames=math.ceil(total/round(fs*acoustic.FRAME_S))
    expected={"sample_rate_hz":fs,"exposure_samples":total,"candidate_count":len(ev),"clipped_samples":cq["clipped_samples"],
              "zero_samples":cq["zero_samples"],"frame_count":frames,"quiet_frame_count":math.ceil(frames*.25),"physical_credit_bits":0}
    if any(type(q[k]) is not int or q[k]!=v for k,v in expected.items()):raise ValueError("Microphone diagnostic extent mismatch")
    if not campaign.equivalent(q["peak_dbfs"],dbfs(cq["peak"])) or not campaign.equivalent(q["headroom_db"],-dbfs(cq["peak"]) if cq["peak"] else None):raise ValueError("Microphone peak mismatch")
    def num(x,lo,hi):
        return type(x) in (float,int) and math.isfinite(x) and lo-1e-9<=x<=hi+1e-9
    levels=[q["frame_rms_dbfs_p25"],q["frame_rms_dbfs_p50"],q["frame_rms_dbfs_p95"]]
    if not all(num(x,-120,1) for x in levels) or levels!=sorted(levels) or levels[-1]>q["peak_dbfs"]+1e-6 or not num(q["median_abs_dc"],0,1.00001):raise ValueError("Invalid microphone level summary")
    cand=q["candidate_peak_dbfs_p95"]
    if (cand is None)!=(len(ev)==0) or cand is not None and not num(cand,-120,q["peak_dbfs"]):raise ValueError("Invalid candidate peak")
    bands=q["quiet_band_fractions"];expected_bands=[(lo,min(hi,fs/2)) for lo,hi in BANDS if lo<=fs/2]
    if not isinstance(bands,list) or len(bands)!=len(expected_bands):raise ValueError("Invalid band summary")
    for v,(lo,hi) in zip(bands,expected_bands):
        if set(v)!={"low_hz","high_hz","fraction"} or (v["low_hz"],v["high_hz"])!=(lo,hi) or not num(v["fraction"],0,1):raise ValueError("Invalid band fraction")
    fractions=[v["fraction"] for v in bands]
    if sum(fractions)>1+1e-8 or q["noise_hint"]!=noise_label(q["zero_samples"],total,fractions):raise ValueError("Noise summary mismatch")
    if (q["gain_advice"],q["suggested_manual_gain_change_db"])!=recommendation(q["clipped_samples"],q["zero_samples"],total,cand,levels[0]):raise ValueError("Gain recommendation mismatch")

def verify(path):
    """Verify report envelope, nested captures, and recomputable score counts.
    A recording-free archive cannot re-derive raw waveform correlations or gain measurements.
    """
    with zipfile.ZipFile(path) as z:
        names=set(z.namelist())
        if len(names)!=len(z.namelist()) or any("/" in n or "\\" in n for n in names) or sum(x.file_size for x in z.infolist())>192*1024*1024:raise ValueError("Invalid diagnostic envelope")
        data={n:z.read(n) for n in names}
    required={"report.json","SHA256SUMS.txt"}
    if not required<=names:raise ValueError("Missing diagnostic records")
    expected="".join(f"{campaign.sha(data[n])}  {n}\n" for n in sorted(names-required|{"report.json"})).encode("ascii")
    if data["SHA256SUMS.txt"]!=expected:raise ValueError("Diagnostic SHA256 mismatch")
    r=campaign.strict_json(data["report.json"])
    if type(r.get("physical_credit_bits")) is not int or r["physical_credit_bits"]!=0:raise ValueError("Diagnostic credit forbidden")
    kind=r["schema"]
    base_fields={"schema","physical_credit_bits","notice"}
    if kind=="q1-intelligence-gain-1":
        expected_fields=base_fields|{"capture"};records={"capture":r["capture"]}
    elif kind=="q1-intelligence-waveform-1":
        expected_fields=base_fields|{"captures","status","reference","control","pilot"};records=r["captures"]
    elif kind=="q1-intelligence-dual-1":
        expected_fields=base_fields|{"captures","mode","alignment"};records=r["captures"]
    else:raise ValueError("Unknown diagnostic schema")
    if set(r)!=expected_fields or not isinstance(records,dict):raise ValueError("Unexpected diagnostic fields")
    if kind=="q1-intelligence-waveform-1" and set(records) not in ({"reference"},{"reference","control","pilot"}):raise ValueError("Unexpected waveform stages")
    if kind=="q1-intelligence-dual-1" and set(records)!={"mic-a","mic-b"}:raise ValueError("Unexpected dual channels")
    if names!=required|{k+".zip" for k in records}:raise ValueError("Diagnostic member mismatch")
    events={}
    with tempfile.TemporaryDirectory(prefix="q1-verify-") as d:
        for k,rec in records.items():
            fields={"capture_id","event_sha256","provenance","input_device","sample_rate_hz","role","setup_id","detector","exposure_samples",
                    "started_utc","completed_utc","quality_alerts","microphone_quality"}
            if not isinstance(rec,dict) or set(rec)!=fields:raise ValueError("Unexpected diagnostic capture fields")
            p=Path(d)/(k+".zip");p.write_bytes(data[k+".zip"])
            m,s,ev,h=campaign.load_verified(p);events[k]=ev
            for field,val in (("capture_id",m["capture_id"]),("event_sha256",h),("provenance",m["provenance"]),("input_device",m.get("input_device")),("sample_rate_hz",m["sample_rate_hz"]),("role",m["role"]),("setup_id",m["setup_id"]),("detector",m["detector"]),("exposure_samples",m["exposure_samples"]),("started_utc",m["started_utc"]),("completed_utc",m["completed_utc"]),("quality_alerts",s.get("quality_alerts",[]))):
                if rec[field]!=val:raise ValueError("Diagnostic capture binding mismatch: "+field)
            q=rec["microphone_quality"]
            validate_gain(q,m,s,ev)
    if kind=="q1-intelligence-waveform-1":
        model=r["reference"];width=model.get("reference_width_samples")
        base={"status","measured","candidate_count","training_rows","heldout_rows"}
        extra={"threshold","reference_width_samples","training_compatible_fraction","heldout_compatible_fraction",
               "reference_window_ms","maximum_shift_ms","reference_examples_cap"}
        if set(model)!=(base if width is None else base|extra):raise ValueError("Unexpected waveform reference fields")
        if type(model["measured"]) is not int or type(model["candidate_count"]) is not int or not 0<=model["measured"]<=min(MAX_REFERENCE_ROWS,len(events["reference"])) or model["candidate_count"]!=len(events["reference"]):raise ValueError("Invalid reference counts")
        if width is not None and (type(width) not in (int,float) or not math.isfinite(width) or width<=0):raise ValueError("Invalid reference width")
        tr,hr=model["training_rows"],model["heldout_rows"]
        _check_rows(tr+hr,events["reference"],width)
        if len(tr)>MAX_TRAIN or len(tr)+len(hr)>MAX_REFERENCE_ROWS:raise ValueError("Reference cap violated")
        if width is None:
            if tr or hr or model["measured"]>=2*MIN_TRAIN or model["status"]!="insufficient-reference-candidates":raise ValueError("Invalid insufficient reference")
        else:
            if len(tr)<MIN_TRAIN or len(hr)<MIN_TRAIN or len(tr)+len(hr)!=model["measured"] or len(tr)!=min(MAX_TRAIN,model["measured"]//2):raise ValueError("Insufficient reference rows")
            if width!=float(np.median([v["width"] for v in tr])) or (model["threshold"],model["reference_window_ms"],model["maximum_shift_ms"],model["reference_examples_cap"])!=(THRESHOLD,WINDOW_S*1000,SHIFT_S*1000,MAX_REFERENCE_ROWS):raise ValueError("Reference parameter mismatch")
            for rows,key in ((tr,"training_compatible_fraction"),(hr,"heldout_compatible_fraction")):
                if not campaign.equivalent(sum(v["compatible"] for v in rows)/len(rows),model[key]):raise ValueError("Reference summary mismatch")
            expected="exploratory-reference" if min(model["training_compatible_fraction"],model["heldout_compatible_fraction"])>=.8 else "unstable-reference"
            if model["status"]!=expected:raise ValueError("Reference status mismatch")
        if set(records)=={"reference"}:
            if r["status"]!="inconclusive-reference" or r["control"] is not None or r["pilot"] is not None:raise ValueError("Incomplete session claims")
        else:
            if width is None or model["status"]!="exploratory-reference" or min(model["training_compatible_fraction"],model["heldout_compatible_fraction"])<.8:raise ValueError("Unsupported waveform reference")
            keys=("setup_id","detector","sample_rate_hz","provenance","input_device","exposure_samples")
            if [records[k]["role"] for k in ("reference","control","pilot")]!=["signal","control","signal"] or len({v["capture_id"] for v in records.values()})!=3:raise ValueError("Waveform stage mismatch")
            if any(records[k][field]!=records["reference"][field] for k in ("control","pilot") for field in keys):raise ValueError("Waveform stage setup changed")
            for k in ("control","pilot"):
                x=r[k]
                if set(x)!={"rows","candidates","compatible","compatible_fraction"}:raise ValueError("Unexpected waveform score fields")
                rows=x["rows"];_check_rows(rows,events[k],width,True)
                n=sum(v["compatible"] for v in rows)
                if x["candidates"]!=len(rows) or x["compatible"]!=n or not campaign.equivalent(n/len(rows) if rows else None,x["compatible_fraction"]):raise ValueError("Waveform score summary mismatch")
            c,p=r["control"],r["pilot"]
            expected_status="review-input-quality" if any(v["quality_alerts"] for v in records.values()) else (
                "review-control-matches" if c["compatible"] else "insufficient-pilot" if p["candidates"]<MIN_TRAIN else
                "exploratory-pilot-compatible" if p["compatible_fraction"]>=.8 else "review-pilot-mismatch")
            if r["status"]!=expected_status:raise ValueError("Waveform decision mismatch")
    if kind=="q1-intelligence-dual-1":
        from . import dual
        dual.validate(r,events)
    return r
