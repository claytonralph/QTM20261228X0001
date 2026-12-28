"""Paired, simultaneous-profile acoustic calibration for operator setup only.
No waveform persistence, device writing, source authentication or physical credit.
"""
import datetime, itertools, math, os, re, tempfile, time, uuid, zipfile
from pathlib import Path
import numpy as np
from . import __version__,acoustic,campaign,advanced
from .drivers.audio import AudioInput,synth
from .clock import CallbackClock,validate as validate_clock,status as clock_status

SCHEMA="q1-acoustic-calibration-1"
ADVANCED_SCHEMA="q1-acoustic-calibration-2"
FILES={"metadata.json","candidates.json","summary.json","SHA256SUMS.txt"}
PROFILES=tuple(acoustic.PROFILES)
ADVANCED_PROFILES=acoustic.AVAILABLE_PROFILES
def profiles_for(m):
    if m["schema"]==SCHEMA:return PROFILES
    if m["schema"]==ADVANCED_SCHEMA:return ADVANCED_PROFILES
    raise ValueError("Unknown calibration schema")
MAX_SECONDS=120
MAX_CANDIDATES=50000
NOTICE="Candidate profile selection only. No physical entropy credit; not a detector identification or authentication."

class ProfileBank:
    """All profiles receive the same contiguous samples once, in memory."""
    def __init__(self,fs,advanced_mode=False):
        self.fs=fs;self.profiles=ADVANCED_PROFILES if advanced_mode else PROFILES
        self.primary=acoustic.ADVANCED if advanced_mode else "standard"
        self.detectors={p:acoustic.build_detector(fs,p) for p in self.profiles}
        self.events={p:[] for p in self.profiles};self.max_width=self.detectors[self.primary].max_width
    def _record(self,p,items):
        if len(self.events[p])+len(items)>MAX_CANDIDATES:raise ValueError("Calibration candidate limit exceeded")
        self.events[p].extend([int(t),int(w)] for t,w in items)
        return items
    def process(self,block,start):
        result={}
        for p,d in self.detectors.items():result[p]=self._record(p,d.process(block,start))
        return result[self.primary]
    def finish(self):
        result={}
        for p,d in self.detectors.items():result[p]=self._record(p,d.finish())
        return result[self.primary]
    def quality(self):return self.detectors[self.primary].quality()
    def telemetry(self):
        d=self.detectors[self.primary];return d.telemetry() if hasattr(d,"telemetry") else d.quality()
    def all_quality(self):return {p:d.quality() for p,d in self.detectors.items()}

class CalibrationInput(AudioInput):
    def _setup(self,fs,**opts):
        super()._setup(fs,**opts)
        self.det=ProfileBank(self.fs,advanced_mode=True)

def _config(role,setup,seconds,fs,detector):
    campaign.config(role,setup,seconds,fs,detector)
    if seconds>MAX_SECONDS:raise ValueError("Calibration exposure limited to 120 seconds")

def onset_agreement(a,b,fs):
    """One-to-one, order-preserving matching within 1 ms, not ground truth."""
    tol=max(1,round(fs/1000));i=j=matches=0;err=[]
    while i<len(a) and j<len(b):
        delta=b[j][0]-a[i][0]
        if delta < -tol:j+=1
        elif delta > tol:i+=1
        else:matches+=1;err.append(abs(delta));i+=1;j+=1
    return dict(matched=matches,only_first=len(a)-matches,only_second=len(b)-matches,
                median_abs_delta_ms=float(np.median(err))*1000/fs if err else None,
                max_abs_delta_ms=max(err)*1000/fs if err else None,tolerance_ticks=tol)


def _validate_raw(m,raw):
    fs,total=m["sample_rate_hz"],m["exposure_samples"]
    profiles=profiles_for(m)
    expected={"capture_id","profiles","quality","callback_clock"}|({"spectral"} if m["schema"]==ADVANCED_SCHEMA else set())
    if set(raw)!=expected or raw["capture_id"]!=m["capture_id"]:
        raise ValueError("Candidate session mismatch")
    if set(raw["profiles"])!=set(profiles) or set(raw["quality"])!=set(profiles):raise ValueError("Profile data mismatch")
    clock=raw["callback_clock"];validate_clock(clock,fs)
    if m["simulated"] and clock["blocks"]!=0:raise ValueError("Synthetic clock metadata mismatch")
    if not m["simulated"] and (clock["blocks"]<=0 or clock["blocks"]>total):raise ValueError("Clock block count mismatch")
    for p in profiles:
        ev=raw["profiles"][p];q=raw["quality"][p]
        if not isinstance(ev,list) or len(ev)>MAX_CANDIDATES:raise ValueError("Invalid candidate list")
        campaign.validate_quality(q,fs,total,len(ev),settings=m["settings"][p],version=m.get("version"))
        prev=-1;prev_end=-1
        for item in ev:
            if not isinstance(item,list) or len(item)!=2 or any(type(v) is not int for v in item):
                raise ValueError("Invalid candidate row")
            t,w=item
            if (not round(fs*acoustic.FRAME_S)<=t<total or t<=prev or t<prev_end or t+w>total or
                not max(2,math.ceil(fs*acoustic.MIN_WIDTH_S))<=w<round(fs*acoustic.options(p)["max_width_s"])):
                raise ValueError("Invalid candidate extent")
            prev=t;prev_end=t+w
    # Raw-level measurements must agree across all profiles of the same stream.
    keys=("samples","startup_samples","frame_samples","peak","rms","zero_samples","clipped_samples")
    for p in profiles:
        if not all(campaign.equivalent(raw["quality"]["standard"][k],raw["quality"][p][k]) for k in keys):
            raise ValueError("Shared input quality mismatch")
    if m["schema"]==ADVANCED_SCHEMA:advanced.validate(raw["spectral"],fs,total,raw["profiles"][acoustic.ADVANCED])

def summarize(m,raw):
    _validate_raw(m,raw)
    fs=m["sample_rate_hz"];seconds=m["exposure_s"]
    reports={};profiles=profiles_for(m)
    for p in profiles:
        ev=raw["profiles"][p];q=raw["quality"][p]
        reports[p]=dict(candidates=len(ev),rate_per_min=len(ev)*60/seconds,
                        median_width_ms=float(np.median([w for _,w in ev]))*1000/fs if ev else None,
                        quality=q,quality_alerts=acoustic.quality_alerts(q))
    if m["schema"]==ADVANCED_SCHEMA:
        reports[acoustic.ADVANCED]["spectral"]=advanced.summarize(raw["spectral"],fs,m["exposure_samples"],raw["profiles"][acoustic.ADVANCED])
        if raw["spectral"]["baseline_recoveries"]:reports[acoustic.ADVANCED]["quality_alerts"].append("noise-baseline-recovery")
    agreement={a+"__"+b:onset_agreement(raw["profiles"][a],raw["profiles"][b],fs)
               for a,b in itertools.combinations(profiles,2)}
    clock=raw["callback_clock"]
    return dict(schema=m["schema"],profiles=reports,agreement=agreement,callback_clock=clock,
                clock_status=clock_status(clock),
                physical_credit_bits=0,physical_qualification="BLOCKED",notice=NOTICE)

def _save(out,m,raw,cancel):
    s=summarize(m,raw)
    data={"metadata.json":campaign.obj_bytes(m),"candidates.json":campaign.obj_bytes(raw),
          "summary.json":campaign.obj_bytes(s)}
    data["SHA256SUMS.txt"]="".join(f"{campaign.sha(data[n])}  {n}\n" for n in sorted(data)).encode("ascii")
    with tempfile.TemporaryDirectory(prefix="q1-cal-",dir=out.parent) as tmp:
        stage=Path(tmp)/"stage.zip"
        with zipfile.ZipFile(stage,"w",compression=zipfile.ZIP_DEFLATED) as z:
            for n,b in data.items():z.writestr(n,b)
        verify(stage)
        if cancel is not None and cancel.is_set():raise InterruptedError("Calibration cancelled")
        campaign.publication.publish(stage,out,cancel)
    return s

def acquire(out,role,setup,seconds=60,fs=48000,detector="SOEKS-F4",device=None,
            practice=False,seed=12,cancel=None,progress=None,telemetry=None):
    """One input opening per role, and one shared sample extent for all profiles."""
    _config(role,setup,seconds,fs,detector)
    out=Path(out)
    if out.suffix.lower()!=".zip" or out.exists():raise ValueError("Choose new calibration .zip destination")
    if not practice and (type(device) is not int or device<0):
        raise ValueError("Choose explicit microphone index for calibration")
    if cancel is not None and cancel.is_set():raise InterruptedError("Calibration cancelled")
    out.parent.mkdir(parents=True,exist_ok=True)
    total=round(seconds*fs);duration=total/fs;started=campaign.utc();identity=None
    capture_id=uuid.uuid4().hex;clock=CallbackClock(fs).quality()
    if practice:
        bank=ProfileBank(fs,advanced_mode=True)
        if role=="signal":x,_,_=synth(duration,per_minute=60,fs=fs,seed=seed)
        else:x=np.random.default_rng(seed+1).normal(0,.01,total).astype(np.float32)
        for i in range(0,total,2048):
            if cancel is not None and cancel.is_set():raise InterruptedError("Calibration cancelled")
            bank.process(np.clip(x[i:i+2048],-1,1),i)
            if progress and i%(2048*16)==0:progress(min(i+2048,total),total)
        bank.finish()
    else:
        d=CalibrationInput(detector,device,fs)
        try:
            d.set_sample_limit(total);d.open()
            if d.info.simulated or d.info.clock_frequency_hz!=fs or d.info.timestamp_origin!="audio-sample-clock":
                raise ValueError("Invalid live provenance")
            for pulse in campaign.live_pulses(d,total,cancel,progress,telemetry):
                if pulse.missing_before:raise ValueError("Lost audio samples")
            bank=d.det;identity=d.input_identity;clock=d.callback_clock.quality()
        finally:d.close()
        if d.q_overflow:raise ValueError("Audio callback integrity failure")
    if cancel is not None and cancel.is_set():raise InterruptedError("Calibration cancelled")
    m=dict(schema=ADVANCED_SCHEMA,version=__version__,capture_id=capture_id,role=role,setup_id=setup,
           detector=detector,provenance="synthetic-practice" if practice else "unverified-acoustic-candidates",
           simulated=practice,sample_rate_hz=fs,exposure_samples=total,exposure_s=duration,
           input_device=identity,settings={p:acoustic.settings(p) for p in ADVANCED_PROFILES},
           started_utc=started,completed_utc=campaign.utc(),capture_status="complete",physical_credit_bits=0)
    raw=dict(capture_id=capture_id,profiles=bank.events,quality=bank.all_quality(),callback_clock=clock,spectral=bank.detectors[acoustic.ADVANCED].spectral())
    return _save(out,m,raw,cancel)

def load_verified(path):
    with zipfile.ZipFile(path) as z:
        if len(z.namelist())!=len(FILES) or set(z.namelist())!=FILES or sum(i.file_size for i in z.infolist())>16*1024*1024:
            raise ValueError("Invalid calibration archive members or size")
        data={n:z.read(n) for n in FILES}
    expected="".join(f"{campaign.sha(data[n])}  {n}\n" for n in sorted(FILES-{"SHA256SUMS.txt"})).encode("ascii")
    if data["SHA256SUMS.txt"]!=expected:raise ValueError("Calibration SHA256 mismatch")
    m=campaign.strict_json(data["metadata.json"]);raw=campaign.strict_json(data["candidates.json"]);s=campaign.strict_json(data["summary.json"])
    _config(m["role"],m["setup_id"],m["exposure_s"],m["sample_rate_hz"],m["detector"])
    fs,total=m["sample_rate_hz"],m["exposure_samples"]
    profiles=profiles_for(m)
    if (m["capture_status"]!="complete" or type(m["physical_credit_bits"]) is not int or m["physical_credit_bits"]!=0 or
        type(total) is not int or total/fs!=m["exposure_s"] or type(m["simulated"]) is not bool or
        m["provenance"]!=("synthetic-practice" if m["simulated"] else "unverified-acoustic-candidates") or
        m["settings"] not in ({p:acoustic.settings(p) for p in profiles},{p:acoustic.settings(p,legacy=True) for p in profiles}) or
        not isinstance(m["capture_id"],str) or not re.fullmatch(r"[a-f0-9]{32}",m["capture_id"])):
        raise ValueError("Invalid calibration metadata")
    a=datetime.datetime.fromisoformat(m["started_utc"]);b=datetime.datetime.fromisoformat(m["completed_utc"])
    if a.tzinfo is None or b.tzinfo is None or a>b:raise ValueError("Invalid session times")
    identity=m["input_device"]
    if m["simulated"]:
        if identity is not None:raise ValueError("Simulated input mismatch")
    elif (not isinstance(identity,dict) or set(identity)!={"index","name","hostapi","sample_rate_hz","channels"} or
          type(identity["index"]) is not int or identity["index"]<0 or type(identity["hostapi"]) is not int or
          identity["hostapi"]<0 or not isinstance(identity["name"],str) or not identity["name"] or
          identity["sample_rate_hz"]!=fs or identity["channels"]!=1):
        raise ValueError("Invalid input identity")
    if not campaign.equivalent(summarize(m,raw),s):raise ValueError("Calibration summary mismatch")
    return m,raw,s

def verify(path):
    m,_,s=load_verified(path);return m,s

def compare(signal,control):
    a,x,s=load_verified(signal);b,y,c=load_verified(control)
    if (a["role"],b["role"])!=("signal","control"):raise ValueError("Signal/control order required")
    for k in ("schema","setup_id","detector","sample_rate_hz","exposure_samples","input_device","settings","provenance","simulated"):
        if a[k]!=b[k]:raise ValueError("Calibration pair mismatch: "+k)
    if a["capture_id"]==b["capture_id"]:raise ValueError("Duplicate session")
    if any(x["profiles"].values()) and x["profiles"]==y["profiles"]:raise ValueError("Duplicate candidate sequences")
    alerts=[]
    for role,summary in (("signal",s),("control",c)):
        q=summary["profiles"]["standard"]["quality"]
        if q["clipped_samples"]:alerts.append(role+":clipping")
        if q["zero_samples"]==q["samples"]:alerts.append(role+":digital-silence")
        if summary["callback_clock"]["anomalies"]:alerts.append(role+":host-clock-review")
    options={};profiles=profiles_for(a)
    for p in profiles:
        n=s["profiles"][p]["candidates"];m=c["profiles"][p]["candidates"]
        options[p]=dict(signal_candidates=n,control_candidates=m,net_candidates=n-m,
                        control_fraction=m/n if n else None,
                        heuristic_eligible=(n>=10 and m<=n*.1 and not alerts and not {"noise-baseline-recovery","background-level-change"}.intersection(s["profiles"][p]["quality_alerts"]+c["profiles"][p]["quality_alerts"])),
                        signal_alerts=s["profiles"][p]["quality_alerts"],control_alerts=c["profiles"][p]["quality_alerts"])
    eligible=[p for p in profiles if options[p]["heuristic_eligible"]]
    choice=None
    if eligible:
        best=max(options[p]["net_candidates"] for p in eligible)
        # Prefer the conservative default when close to best observed excess.
        choice=next(p for p in eligible if options[p]["net_candidates"]>=.9*best)
    return dict(schema=a["schema"],capture_ids=[a["capture_id"],b["capture_id"]],setup_id=a["setup_id"],
                provenance=a["provenance"],exposure_s=a["exposure_s"],profiles=options,
                suggested_profile=choice,status="review-input-quality" if alerts else
                "experimental-suggestion" if choice else "insufficient-or-contaminated-candidates",
                quality_alerts=alerts,heuristic="At least 10 signal candidates, control <=10% of signal, no clipping/digital silence, observed host clock anomaly or profile noise recovery; prefer "+", then ".join(profiles)+" within 90% of largest eligible excess.",
                independent_pilot_required=True,physical_credit_bits=0,physical_qualification="BLOCKED",notice=NOTICE)
