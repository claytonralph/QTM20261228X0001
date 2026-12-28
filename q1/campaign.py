"""Read-only acoustic pilot. Candidate events, not physical entropy. No retained audio."""
import hashlib,json,math,os,re,tempfile,time,zipfile,uuid,datetime
from pathlib import Path
import numpy as np
from scipy import stats
from . import __version__,storage,acoustic,clock,advanced,publication
from .drivers.audio import AudioInput,ClickDetector,synth
from .drivers.base import Pulse
from .events import DeviceInfo,Event,Flag

SCHEMA="q1-paired-pilot-recovery-1"
FILES={"capture.q1ev","metadata.json","summary.json","SHA256SUMS.txt"}
ADVANCED_FILES=FILES|{"features.json"}
NOTICE="Candidate clicks only; physical entropy credit zero; not proof of decay."
def sha(b):return hashlib.sha256(b).hexdigest()
def obj_bytes(o):return (json.dumps(o,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()
def strict_json(data):
    def pairs(items):
        d={}
        for k,v in items:
            if k in d: raise ValueError("Duplicate JSON field: "+k)
            d[k]=v
        return d
    def invalid(value): raise ValueError("Non-finite JSON value: "+value)
    return json.loads(data,object_pairs_hook=pairs,parse_constant=invalid)
def config(role,setup,seconds,fs,detector):
    if role not in ("signal","control") or not isinstance(setup,str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}",setup):raise ValueError("Invalid role/setup")
    if type(fs)!=int or not 8000<=fs<=192000 or type(seconds) not in (int,float) or not math.isfinite(seconds) or not 1<=seconds<=86400:raise ValueError("Invalid exposure/sample rate")
    if not isinstance(detector,str) or not re.fullmatch(r"[A-Za-z0-9_. -]{1,80}",detector):raise ValueError("Invalid detector label")
def summary(events,fs,duration):
    t=np.array([e.timestamp_ticks for e in events],dtype=np.int64);w=np.array([e.width_ticks for e in events],dtype=np.int64)
    iv=np.diff(t);n=len(t);scales={}
    for ms in (1,2,5,10,20,50,100):
        step=max(1,math.ceil(fs*ms/1000));x=(t//step)%256
        scales[str(ms)]=dict(step_ticks=step,occupied_codes=int(len(np.unique(x))),most_common_count=int(np.bincount(x,minlength=256).max()) if n else 0)
    return dict(candidates=n,exposure_s=duration,candidate_rate_per_min=n/duration*60,
                poisson_rate_95_per_min=[float(stats.chi2.ppf(.025,2*n)/2/duration*60) if n else 0.,float(stats.chi2.ppf(.975,2*n+2)/2/duration*60)],
                interval_gcd_ticks=int(np.gcd.reduce(iv)) if len(iv) else None,
                median_interval_s=float(np.median(iv)/fs) if len(iv) else None,
                interval_cv=float(np.std(iv,ddof=1)/np.mean(iv)) if len(iv)>1 else None,
                median_width_ms=float(np.median(w)*1000/fs) if n else None,timing_scales_ms=scales,physical_credit_bits=0,notice=NOTICE)
def practice_pulses(role,fs,seconds,seed,profile=acoustic.DEFAULT_PROFILE,quality=None,cancel=None,progress=None,features=None,observer=None,practice_waveform=None,telemetry=None):
    if seconds>120:raise ValueError("Practice limited to 120 seconds")
    if practice_waveform is not None:
        x=np.asarray(practice_waveform)
        if x.ndim!=1 or len(x)!=round(fs*seconds):raise ValueError("Synthetic fixture extent mismatch")
    elif role=="signal":x,_,_=synth(seconds,per_minute=60,fs=fs,seed=seed)
    else:x=np.random.default_rng(seed+1).normal(0,.01,round(fs*seconds)).astype(np.float32)
    d=acoustic.build_detector(fs,profile)
    if observer is not None:d.observer=observer
    for i in range(0,len(x),2048):
        if cancel is not None and cancel.is_set():raise InterruptedError("Capture cancelled")
        for t,w in d.process(np.clip(x[i:i+2048],-1,1),i):yield Pulse(t,w)
        if i%(2048*16)==0:
            if progress:progress(min(i+2048,len(x)),len(x))
            if telemetry:telemetry(d.telemetry() if hasattr(d,"telemetry") else d.quality())
    for t,w in d.finish():yield Pulse(t,w)
    if progress:progress(len(x),len(x))
    if telemetry:telemetry(d.telemetry() if hasattr(d,"telemetry") else d.quality())
    if quality is not None:quality.update(d.quality())
    if features is not None and profile==acoustic.ADVANCED:features.update(d.spectral())
def live_pulses(d,target,cancel=None,progress=None,telemetry=None,stop=None):
    deadline=time.monotonic()+target/d.fs+20
    updated=-1.
    while (d.pos<target and not getattr(d,"finished",False)) or d.pending:
        if cancel is not None and cancel.is_set(): raise InterruptedError("Capture cancelled")
        if stop is not None and stop.is_set() and not d.finished:
            if d.q_overflow:raise ValueError("Audio timing/queue failure")
            if d.pos<d.fs:raise InterruptedError("Stopped before one second; no usable capture")
            # Only the consecutive samples already processed belong to the archive.
            # Flush the detector and any pending final events, never pad or use wall time.
            if getattr(d,"stream",None) is not None and not d.stream.active:raise ValueError("Audio input lost before stop")
            d.set_sample_limit(d.pos);d._finish()
            if not d.pending:break
        now=time.monotonic()
        if now-updated>=.25:
            if progress:progress(min(d.pos,target),target)
            if telemetry:telemetry(d.det.telemetry() if hasattr(d.det,"telemetry") else d.det.quality())
            updated=now
        if time.monotonic()>deadline or d.q_overflow:raise ValueError("Audio timing/queue failure")
        p=d.pending.pop(0) if d.finished else d.read(.5)
        if isinstance(p,Pulse):yield p
    if d.pos!=(getattr(d,"sample_limit",target) if stop is not None else target) or not d.finished or d.q_overflow:raise ValueError("Incomplete or discontinuous audio exposure")
    if progress:progress(d.pos,target)
    if telemetry:telemetry(d.det.telemetry() if hasattr(d.det,"telemetry") else d.det.quality())
def acquire(out,role,setup,seconds=600,fs=48000,detector="SOEKS-F4",device=None,practice=False,seed=9,driver_factory=AudioInput,cancel=None,progress=None,profile=acoustic.DEFAULT_PROFILE,telemetry=None,observer=None,practice_waveform=None,stop=None,expected_input=None,phase=None):
    config(role,setup,seconds,fs,detector);out=Path(out)
    if expected_input is not None and practice:raise ValueError("Input identity requires live capture")
    if stop is not None and practice:raise ValueError("Interactive stopping is live-only")
    if practice_waveform is not None and not practice:raise ValueError("Waveform fixture is synthetic-only")
    if observer is not None and profile!=acoustic.ADVANCED:raise ValueError("Diagnostic observer requires Advanced profile")
    settings=acoustic.settings(profile);quality={};features={};callback_clock=clock.CallbackClock(fs).quality()
    files=ADVANCED_FILES if profile==acoustic.ADVANCED else FILES
    if out.suffix.lower()!=".zip" or out.exists():raise ValueError("Choose new .zip destination")
    out.parent.mkdir(parents=True,exist_ok=True)
    total=round(seconds*fs);planned=total;duration=total/fs
    mode="synthetic-practice" if practice else "unverified-acoustic-candidates"
    d=None; capture_id=uuid.uuid4().hex; started=utc()
    if cancel is not None and cancel.is_set(): raise InterruptedError("Capture cancelled")
    if stop is not None and stop.is_set():raise InterruptedError("Stopped before capture began")
    with tempfile.TemporaryDirectory(prefix="q1-",dir=out.parent) as tmp:
        tmp=Path(tmp);events=[]
        try:
            if practice:
                if phase:phase("listening")
                info=DeviceInfo(detector,"synthetic-practice","practice","memory",fs,timestamp_origin="audio-sample-clock",measures_width=True,simulated=True)
                pulses=practice_pulses(role,fs,duration,seed,profile,quality,cancel,progress,features,**({"observer":observer} if observer is not None else {}),**({"practice_waveform":practice_waveform} if practice_waveform is not None else {}),**({"telemetry":telemetry} if telemetry is not None else {}))
            else:
                d=driver_factory(detector,device,fs,profile=profile) if driver_factory is AudioInput else driver_factory(detector,device,fs)
                if not callable(getattr(d,"set_sample_limit",None)):raise ValueError("Driver does not support exact sample exposure")
                d.set_sample_limit(total)
                if isinstance(d,AudioInput):
                    d.expected_input=expected_input;d.cancel_open=cancel;d.stop_open=stop
                d.open();info=d.info
                if expected_input is not None and getattr(d,"input_identity",None)!=expected_input:raise ValueError("Input identity changed before stream opened")
                if observer is not None:
                    if not isinstance(d.det,advanced.AdvancedClickDetector):raise ValueError("Observer requires Advanced detector")
                    d.det.observer=observer
                if info.simulated or info.clock_frequency_hz!=fs or info.timestamp_origin!="audio-sample-clock":raise ValueError("Invalid live provenance")
                if phase:phase("listening")
                pulses=live_pulses(d,total,cancel,progress,telemetry,stop)
            prev=None
            for p in pulses:
                if cancel is not None and cancel.is_set(): raise InterruptedError("Capture cancelled")
                if p.missing_before:raise ValueError("Lost audio samples")
                if not 0<=p.ticks<total or p.ticks+p.width>total:raise ValueError("Pulse outside exact exposure")
                if not max(2,math.ceil(fs*acoustic.MIN_WIDTH_S))<=p.width<round(fs*settings["max_width_s"]) or (prev is not None and p.ticks<=prev):raise ValueError("Invalid candidate pulse")
                flags=(int(Flag.SIMULATED) if practice else 0)|(int(Flag.FIRST_AFTER_CONNECT) if prev is None else 0)
                e=Event(len(events),p.ticks,-1 if prev is None else p.ticks-prev,fs,info.source,"audio-sample-clock",flags,p.width)
                events.append(e);prev=p.ticks
                if len(events)>100000:raise ValueError("Capture candidate limit exceeded")
            if stop is not None:
                total=d.pos;duration=total/fs
                config(role,setup,duration,fs,detector)
            plan={} if stop is None else {"capture_plan":{"planned_samples":planned,"ended_by":"operator-stop" if total<planned else "planned-limit"}}
            if d:
                quality.update(d.det.quality())
                callback_clock=d.callback_clock.quality()
                if profile==acoustic.ADVANCED:features.update(d.det.spectral())
        finally:
            if d:d.close()
        if d and d.q_overflow:raise ValueError("Audio callback integrity failure")
        if cancel is not None and cancel.is_set(): raise InterruptedError("Capture cancelled")
        if phase:phase("saving")
        # Bind acquisition identity, timestamps, and clock diagnostics to the event header.
        binding=dict(version=__version__,input_device=getattr(d,"input_identity",None) if d else None,callback_clock=callback_clock)
        # Publish a header only after the real exposure is known and the input is closed.
        w=storage.writer(str(tmp/"capture.q1ev"),storage.meta_for(info,provenance=mode,role=role,setup_id=setup,exposure_samples=total,physical_credit_bits=0,capture_id=capture_id,started_utc=started,acoustic_settings=settings,capture_binding=binding,**plan))
        try:
            for e in events:
                if e.timestamp_ticks+e.width_ticks>total:raise ValueError("Pulse beyond final exposure")
                w.write(e)
        finally:w.close()
        s=summary(events,fs,duration)
        validate_quality(quality,fs,total,len(events),settings=settings)
        s["capture_quality"]=quality;s["quality_alerts"]=acoustic.quality_alerts(quality)
        clock.validate(callback_clock,fs)
        s["callback_clock"]=callback_clock;s["clock_status"]=clock.status(callback_clock)
        if callback_clock["anomalies"]:s["quality_alerts"].append("host-clock-review")
        if profile==acoustic.ADVANCED:
            s["spectral"]=advanced.summarize(features,fs,total,[(e.timestamp_ticks,e.width_ticks) for e in events])
            if features["baseline_recoveries"]:s["quality_alerts"].append("noise-baseline-recovery")
            (tmp/"features.json").write_bytes(obj_bytes(dict(capture_id=capture_id,packet=features)))
        meta=dict(schema=SCHEMA,version=__version__,role=role,setup_id=setup,detector=detector,provenance=mode,simulated=practice,sample_rate_hz=fs,exposure_samples=total,exposure_s=duration,input_identity=info.serial,
                  settings=settings,
                  capture_status="complete",physical_credit_bits=0,notice=NOTICE,capture_id=capture_id,started_utc=started,completed_utc=utc(),input_device=getattr(d,"input_identity",None) if d else None,callback_clock=callback_clock,**plan)
        (tmp/"metadata.json").write_bytes(obj_bytes(meta));(tmp/"summary.json").write_bytes(obj_bytes(s))
        (tmp/"SHA256SUMS.txt").write_bytes("".join(f"{sha((tmp/n).read_bytes())}  {n}\n" for n in sorted(files-{"SHA256SUMS.txt"})).encode("ascii"))
        stage=tmp/"archive.zip"
        with zipfile.ZipFile(stage,"w",compression=zipfile.ZIP_DEFLATED) as z:
            for n in sorted(files):z.write(tmp/n,n)
        verify(stage)
        if cancel is not None and cancel.is_set():raise InterruptedError("Capture cancelled")
        publication.publish(stage,out,cancel)
    return s
def equivalent(a,b):
    if isinstance(a,dict):return isinstance(b,dict) and set(a)==set(b) and all(equivalent(v,b[k]) for k,v in a.items())
    if isinstance(a,list):return isinstance(b,list) and len(a)==len(b) and all(equivalent(x,y) for x,y in zip(a,b))
    if type(a)==float:return type(b) in (float,int) and math.isfinite(b) and math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-12)
    return type(a)==type(b) and a==b
def validate_quality(q,fs,total,n,settings=None,version=None):
    counts=("accepted","rejected_long","rejected_short","rejected_clipped","rejected_boundary","rejected_gap","rejected_startup",
            "clipped_samples","zero_samples","startup_samples","samples","frame_samples")
    levels=("peak","rms","max_filtered_noise","final_noise")
    if not isinstance(q,dict):raise ValueError("Invalid acoustic quality fields")
    new=settings is not None and settings.get("algorithm")==acoustic.RECOVERY_PROFILE
    claude_legacy=(version=="0.2.5.dev11+recovery.2" and settings is not None and settings.get("algorithm")==acoustic.PROFILE)
    expected={"profile",*counts,*levels}|({"noise_rebaselines"} if new or claude_legacy else set())
    if set(q)!=expected or q["profile"]!=acoustic.PROFILE:
        raise ValueError("Invalid acoustic quality fields")
    if "noise_rebaselines" in q:
        ceiling=total//max(1,round(fs*acoustic.FRAME_S)*round(acoustic.REBASELINE_S/acoustic.FRAME_S))
        if type(q["noise_rebaselines"]) is not int or not 0<=q["noise_rebaselines"]<=ceiling:raise ValueError("Invalid noise rebaseline count")
    if any(type(q[k]) is not int or not 0<=q[k]<=total for k in counts):raise ValueError("Invalid acoustic quality counts")
    if q["samples"]!=total or q["accepted"]!=n or q["frame_samples"]!=round(fs*acoustic.FRAME_S) or q["startup_samples"]!=min(total,q["frame_samples"]):
        raise ValueError("Acoustic exposure or candidate count mismatch")
    if any(type(q[k]) not in (int,float) or not math.isfinite(q[k]) or q[k]<0 for k in levels):raise ValueError("Invalid acoustic quality levels")
    if q["peak"]>1.00001 or q["rms"]>q["peak"]+1e-9 or q["zero_samples"]+q["clipped_samples"]>total or q["rejected_boundary"]>1:
        raise ValueError("Inconsistent acoustic level/counts")
def load_verified(path,include_spectral=False):
    """Read verified metadata, summary and events once; integrity is not authenticity."""
    with zipfile.ZipFile(path) as z:
        files=set(z.namelist())
        if len(z.namelist())!=len(files) or files not in (FILES,ADVANCED_FILES) or sum(i.file_size for i in z.infolist())>64*1024*1024:raise ValueError("Invalid archive members/size")
        data={n:z.read(n) for n in files}
    expected="".join(f"{sha(data[n])}  {n}\n" for n in sorted(files-{"SHA256SUMS.txt"}))
    if data["SHA256SUMS.txt"].decode()!=expected:raise ValueError("SHA256 mismatch")
    m=strict_json(data["metadata.json"]);s=strict_json(data["summary.json"])
    fs=m["sample_rate_hz"];total=m["exposure_samples"];sim=m["simulated"]
    settings=m.get("settings")
    expected_settings=dict(blocksize=2048,channels=1,sample_format="float32",sigma=8,highpass_hz=1000,hold_s=.001,min_gap_s=.003,max_width_s=.05)
    current=settings!=expected_settings
    if current:
        if not acoustic.recognised_settings(settings):
            raise ValueError("Unrecognised capture settings")
    spectral_present=current and settings.get("profile")==acoustic.ADVANCED
    if spectral_present!=(files==ADVANCED_FILES):raise ValueError("Spectral archive member mismatch")
    if "capture_id" in m:
        if not re.fullmatch(r"[a-f0-9]{32}",str(m["capture_id"])): raise ValueError("Invalid capture id")
        a=datetime.datetime.fromisoformat(m["started_utc"]);b=datetime.datetime.fromisoformat(m["completed_utc"])
        if a.tzinfo is None or b.tzinfo is None or a>b: raise ValueError("Invalid capture times")

    config(m["role"],m["setup_id"],m["exposure_s"],fs,m["detector"])
    if m["schema"]!=SCHEMA or m["capture_status"]!="complete" or type(m["physical_credit_bits"]) is not int or m["physical_credit_bits"]!=0 or type(sim)!=bool or type(total)!=int or total/fs!=m["exposure_s"]:raise ValueError("Invalid metadata")
    if m["provenance"]!=("synthetic-practice" if sim else "unverified-acoustic-candidates"):raise ValueError("Invalid provenance")
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/"capture.q1ev";p.write_bytes(data["capture.q1ev"]);h,ev=storage.read_events(str(p),max_events=100000)
    if h.get("read_warning") or h.get("clock_frequency_hz")!=fs or h.get("simulated") is not sim or h.get("exposure_samples")!=total or h.get("timestamp_origin")!="audio-sample-clock" or h.get("serial")!=m["input_identity"] or h.get("model")!=m["detector"]:raise ValueError("Event header mismatch")
    if "capture_binding" in h or m.get("version") in {"0.3.1.dev17+recovery.1","0.3.2.dev18+recovery.1"}:
        binding=h.get("capture_binding")
        expected=dict(version=m.get("version"),input_device=m.get("input_device"),callback_clock=m.get("callback_clock"))
        if not equivalent(binding,expected):raise ValueError("Input/clock metadata binding mismatch")
        inp=m.get("input_device")
        if sim:
            if inp is not None:raise ValueError("Synthetic capture has input identity")
        elif not isinstance(inp,dict) or set(inp)!={"index","name","hostapi","sample_rate_hz","channels"} or type(inp["index"]) is not int or inp["index"]<0 or type(inp["hostapi"]) is not int or inp["hostapi"]<0 or not isinstance(inp["name"],str) or not inp["name"] or inp["sample_rate_hz"]!=fs or inp["channels"]!=1:
            raise ValueError("Invalid bound input identity")
    if "capture_plan" in m or "capture_plan" in h:
        p=m.get("capture_plan")
        if not isinstance(p,dict) or set(p)!={"planned_samples","ended_by"} or h.get("capture_plan")!=p or sim:
            raise ValueError("Invalid capture plan")
        planned=p["planned_samples"]
        if type(planned)!=int or not total<=planned<=86400*fs or p["ended_by"]!=("operator-stop" if total<planned else "planned-limit"):
            raise ValueError("Invalid capture termination")
    for k in ("role","setup_id","provenance","physical_credit_bits"):
        if h.get(k)!=m[k]:raise ValueError("Event metadata mismatch")
    if "capture_id" in m and (h.get("capture_id")!=m["capture_id"] or h.get("started_utc")!=m["started_utc"]):raise ValueError("Capture session metadata mismatch")
    if current and h.get("acoustic_settings")!=settings:raise ValueError("Acoustic profile header mismatch")
    prev=None;prev_end=None
    for i,e in enumerate(ev):
        flag=(int(Flag.SIMULATED) if sim else 0)|(int(Flag.FIRST_AFTER_CONNECT) if i==0 else 0)
        if not current and e.width_ticks>=fs*.05:flag|=int(Flag.WIDTH_LONG)
        if current and (not max(2,math.ceil(fs*acoustic.MIN_WIDTH_S))<=e.width_ticks<round(fs*settings["max_width_s"]) or e.timestamp_ticks<round(fs*acoustic.FRAME_S) or e.timestamp_ticks+e.width_ticks>total):
            raise ValueError("Invalid acoustic candidate extent")
        if e.event_id!=i or not 0<=e.timestamp_ticks<total or e.quality_flags!=flag or e.width_ticks<=0 or e.interval_ticks!=(-1 if prev is None else e.timestamp_ticks-prev) or (prev is not None and e.timestamp_ticks<=prev):raise ValueError("Invalid event")
        if current and prev_end is not None and e.timestamp_ticks<prev_end:raise ValueError("Overlapping candidate pulses")
        prev=e.timestamp_ticks;prev_end=e.timestamp_ticks+e.width_ticks
    expected_summary=summary(ev,fs,total/fs)
    if current:
        q=s.get("capture_quality")
        validate_quality(q,fs,total,len(ev),settings=settings,version=m.get("version"))
        expected_summary.update(capture_quality=q,quality_alerts=acoustic.quality_alerts(q))
        if "callback_clock" in m:
            cc=m["callback_clock"];clock.validate(cc,fs)
            if (sim and cc["blocks"]!=0) or (not sim and not 0<cc["blocks"]<=total):
                raise ValueError("Clock block count mismatch")
            expected_summary.update(callback_clock=cc,clock_status=clock.status(cc))
            if cc["anomalies"]:expected_summary["quality_alerts"].append("host-clock-review")
    packet=None
    if spectral_present:
        feature_data=strict_json(data["features.json"])
        if set(feature_data)!={"capture_id","packet"} or feature_data["capture_id"]!=m["capture_id"]:raise ValueError("Spectral session mismatch")
        packet=feature_data["packet"]
        expected_summary["spectral"]=advanced.summarize(packet,fs,total,[(e.timestamp_ticks,e.width_ticks) for e in ev])
        if packet["baseline_recoveries"]:expected_summary["quality_alerts"].append("noise-baseline-recovery")
    if not equivalent(expected_summary,s):raise ValueError("Summary mismatch")
    result=(m,s,ev,sha(data["capture.q1ev"]))
    return (*result,packet) if include_spectral else result
def verify(path):
    m,s,_,_=load_verified(path);return m,s
def effective_algorithm(m):
    """B11 Claude debug changed extraction without changing its old settings marker."""
    s=m.get("settings",{})
    if s.get("algorithm")==acoustic.PROFILE and m.get("version")=="0.2.5.dev11+recovery.2":return "acoustic-v2-claude-debug"
    return s.get("algorithm")

def compare(signal,control):
    a,x=verify(signal);b,y=verify(control)
    if any(v.get("capture_plan",{}).get("ended_by")=="operator-stop" for v in (a,b)):raise ValueError("Operator-stopped windows are exploratory; use fixed-duration paired captures")
    if (a["role"],b["role"])!=("signal","control"):raise ValueError("Signal/control order required")
    for k in ("setup_id","detector","sample_rate_hz","exposure_samples","input_identity","settings","provenance","simulated"):
        if a[k]!=b[k]:raise ValueError("Pair mismatch: "+k)
    if effective_algorithm(a)!=effective_algorithm(b):raise ValueError("Pair mismatch: acquisition algorithm revision")
    if a.get("input_device")!=b.get("input_device"):raise ValueError("Pair mismatch: input device identity")
    if a.get("capture_id") is not None and a.get("capture_id")==b.get("capture_id"):raise ValueError("Duplicate capture identity")
    n,m=x["candidates"],y["candidates"]
    alerts={role:s.get("quality_alerts",["legacy-quality-not-recorded"]) for role,s in (("signal",x),("control",y))}
    p_excess=float(stats.binomtest(n,n+m,.5,alternative="greater").pvalue) if n+m else 1.
    pilot_status=("review-input-quality" if any(alerts.values()) else "no-candidate-excess" if n<=m else "candidate-excess-observed" if p_excess<.01 else "excess-not-significant")
    return dict(schema=SCHEMA,setup_id=a["setup_id"],provenance=a["provenance"],signal=x,control=y,
                rate_difference_per_min=x["candidate_rate_per_min"]-y["candidate_rate_per_min"],
                candidate_excess_p=p_excess,candidate_excess_alpha=.01,
                acoustic_pilot_status=pilot_status,quality_alerts=alerts,
                statistical_note="Exploratory conditional binomial comparison assumes independent equal-exposure counts under the null; not source authentication.",
                physical_credit_bits=0,physical_qualification="BLOCKED",notice=NOTICE)
