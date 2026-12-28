"""Advanced acoustic measurements. Candidate confidence is advisory only.
No stored waveform, no source authentication, no physical entropy credit.
"""
from collections import deque
import math
import numpy as np
from .acoustic import ClickDetector,CLIP_LEVEL,NOISE_FLOOR,FRAME_S

SCHEMA="q1-spectral-v1"
MAX_FEATURES=100000
NOTE="Quality score is an uncalibrated contrast/shape heuristic, not probability of a particle detection."

def feature_row(x,fs,t,w,noise):
    """Bounded feature vector of an already accepted candidate; no waveform serialization."""
    v=np.asarray(x,dtype=np.float64)
    if len(v)!=w or not np.isfinite(v).all():raise ValueError("Spectral window mismatch")
    v=v-np.mean(v)
    peak=float(np.max(np.abs(v)));rms=float(np.sqrt(np.mean(v*v)))
    contrast=float(np.clip(20*math.log10(max(peak,1e-12)/max(noise,NOISE_FLOOR)),-120,120))
    crest=peak/rms if rms else 0.
    if len(v)<8 or not rms:
        return dict(onset=t,width=w,feature_status="insufficient-samples",peak=peak,rms=rms,
                    crest_factor=crest,contrast_db=contrast,dominant_hz=None,centroid_hz=None,
                    bandwidth_hz=None,flatness=None,peak_bin_fraction=None,quality_score=None)
    windowed=v*np.hanning(len(v))
    # No zero-padding: resolution is determined by the actual excursion extent.
    power=np.abs(np.fft.rfft(windowed))**2;power[0]=0
    freq=np.fft.rfftfreq(len(v),1/fs);total=float(power.sum())
    if not total:
        return dict(onset=t,width=w,feature_status="insufficient-samples",peak=peak,rms=rms,
                    crest_factor=crest,contrast_db=contrast,dominant_hz=None,centroid_hz=None,
                    bandwidth_hz=None,flatness=None,peak_bin_fraction=None,quality_score=None)
    p=power/total;center=float(np.dot(freq,p))
    bandwidth=float(math.sqrt(max(0,float(np.dot((freq-center)**2,p)))))
    flat=float(np.exp(np.mean(np.log(np.maximum(p[1:],1e-30))))/max(np.mean(p[1:]),1e-30))
    peak_fraction=float(p.max())
    # Contrast and concentration reward clear pulses; broadband detector clicks
    # can be legitimate, so this score never rejects or credits candidates.
    score=float(np.clip(70*np.clip((contrast-10)/30,0,1)+30*np.clip(peak_fraction*3,0,1),0,100))
    return dict(onset=t,width=w,feature_status="measured",peak=peak,rms=rms,crest_factor=crest,
                contrast_db=contrast,dominant_hz=float(freq[int(np.argmax(p))]),centroid_hz=center,
                bandwidth_hz=bandwidth,flatness=float(np.clip(flat,0,1)),peak_bin_fraction=peak_fraction,quality_score=score)

class AdvancedClickDetector(ClickDetector):
    """Fixed-frame B11 onset logic with adaptive baseline and bounded spectral analysis."""
    def __init__(self,fs,**opts):
        super().__init__(fs,rebaseline=False,**opts)
        self.history=deque();self.history_samples=0
        self.max_history=self.max_width+self.hold+2*self.frame
        self.level_history=deque(maxlen=13)
        self.recoveries=0;self.advanced_rows=[];self.observer=None
    def _noise_policy(self,level,peak,max_abs):
        super()._noise_policy(level,peak,max_abs)
        # 260 ms of broadly stable nonclipped measurements are needed.
        # Only recover an active excursion already wider than the rejection limit.
        # This cannot chop a valid 75 ms tone into candidates.
        if peak<CLIP_LEVEL and max_abs<=7*level:self.level_history.append(level)
        else:self.level_history.clear()
        if len(self.level_history)!=self.level_history.maxlen:return
        mid=float(np.median(self.level_history))
        if min(self.level_history)<.6*mid or max(self.level_history)>1.6*mid:return
        if mid<=2*self.noise:return
        if self.in_click and self.last_above-self.onset+1<self.max_width:return
        self.noise=mid;self.recoveries+=1;self.level_history.clear()
        if self.in_click:self.active_threshold=self.sigma*mid
    def _frame(self,x):
        start=self.processed
        self.history.append((start,x.copy()));self.history_samples+=len(x)
        while self.history and self.history_samples-len(self.history[0][1])>=self.max_history:
            self.history_samples-=len(self.history.popleft()[1])
        if self.observer is not None:self.observer.on_frame(x,self.fs,start)
        out=super()._frame(x)
        for t,w in out:
            if len(self.advanced_rows)>=MAX_FEATURES:raise ValueError("Advanced feature candidate limit exceeded")
            parts=[]
            for pos,b in self.history:
                lo=max(t,pos);hi=min(t+w,pos+len(b))
                if hi>lo:parts.append(b[lo-pos:hi-pos])
            if not parts:raise ValueError("Spectral window missing")
            pulse=np.concatenate(parts)
            self.advanced_rows.append(feature_row(pulse,self.fs,t,w,self.noise))
            if self.observer is not None:self.observer.on_candidate(pulse,self.fs,t,w,self.advanced_rows[-1])
        return out
    def finish(self):
        try:return super().finish()
        finally:self.history.clear();self.history_samples=0
    def telemetry(self):
        result=dict(self.quality(),baseline_recoveries=self.recoveries,latest_feature=self.advanced_rows[-1].copy() if self.advanced_rows else None)
        if self.observer is not None and hasattr(self.observer,"telemetry"):result["band_fractions"]=self.observer.telemetry()
        return result
    def spectral(self):
        if not self.closed:raise ValueError("Spectral evidence requires complete exposure")
        return dict(schema=SCHEMA,rows=self.advanced_rows,baseline_recoveries=self.recoveries,note=NOTE)

_FIELDS=set(feature_row(np.array([1.,0.]),8000,0,2,1e-6))

def validate(packet,fs,total,events):
    if not isinstance(packet,dict) or set(packet)!={"schema","rows","baseline_recoveries","note"} or packet["schema"]!=SCHEMA or packet["note"]!=NOTE:
        raise ValueError("Invalid spectral schema")
    rows=packet["rows"]
    if not isinstance(rows,list) or len(rows)!=len(events) or len(rows)>MAX_FEATURES:raise ValueError("Spectral candidate count mismatch")
    r=packet["baseline_recoveries"]
    if type(r) is not int or not 0<=r<=total//max(1,round(fs*FRAME_S)):raise ValueError("Invalid baseline recovery count")
    for row,(t,w) in zip(rows,events):
        if not isinstance(row,dict) or set(row)!=_FIELDS or type(row["onset"]) is not int or type(row["width"]) is not int or (row["onset"],row["width"])!=(t,w):
            raise ValueError("Spectral event mismatch")
        if row["feature_status"] not in ("measured","insufficient-samples"):raise ValueError("Unknown spectral status")
        for key,lo,hi in (("peak",0,2.001),("rms",0,2.001),("crest_factor",0,math.sqrt(w)+1e-6),("contrast_db",-120,120)):
            v=row[key]
            if type(v) not in (int,float) or not math.isfinite(v) or not lo<=v<=hi:raise ValueError("Invalid spectral "+key)
        if row["rms"]>row["peak"]+1e-9:raise ValueError("Invalid spectral levels")
        for key,hi in (("dominant_hz",fs/2),("centroid_hz",fs/2),("bandwidth_hz",fs/2),
                       ("flatness",1),("peak_bin_fraction",1),("quality_score",100)):
            v=row[key]
            if row["feature_status"]=="measured":
                if w<8 or type(v) not in (int,float) or not math.isfinite(v) or not 0<=v<=hi:raise ValueError("Invalid spectral "+key)
            elif v is not None:raise ValueError("Insufficient spectral rows must not claim measurements")
        if row["feature_status"]=="measured":
            expected=float(np.clip(70*np.clip((row["contrast_db"]-10)/30,0,1)+30*np.clip(row["peak_bin_fraction"]*3,0,1),0,100))
            if not math.isclose(expected,row["quality_score"],rel_tol=1e-10,abs_tol=1e-10):raise ValueError("Spectral quality score mismatch")

def summarize(packet,fs,total,events):
    validate(packet,fs,total,events);rows=packet["rows"];good=[r for r in rows if r["feature_status"]=="measured"]
    def median(k):return float(np.median([r[k] for r in good])) if good else None
    return dict(schema=SCHEMA,candidates=len(rows),measured=len(good),insufficient=len(rows)-len(good),
                median_dominant_hz=median("dominant_hz"),median_centroid_hz=median("centroid_hz"),
                median_bandwidth_hz=median("bandwidth_hz"),median_contrast_db=median("contrast_db"),
                median_quality_score=median("quality_score"),baseline_recoveries=packet["baseline_recoveries"],note=NOTE)
