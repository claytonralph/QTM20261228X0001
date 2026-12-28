"""Fixed-frame, streaming acoustic candidate extraction. No physical credit."""
import math
import numpy as np
from scipy import signal

PROFILE="acoustic-v2"
FRAME_S=.02
MIN_WIDTH_S=.00008
CLIP_LEVEL=.999
NOISE_FLOOR=1e-6
RECOVERY_PROFILE="acoustic-v2-rebaseline-1"
REBASELINE_S=1.0
REBASELINE_RATIO=2.0
PROFILES={
    "standard":dict(sigma=8,highpass_hz=1000,hold_s=.001,min_gap_s=.003,max_width_s=.05),
    "sensitive":dict(sigma=6,highpass_hz=750,hold_s=.001,min_gap_s=.003,max_width_s=.05),
    "tone-beep":dict(sigma=8,highpass_hz=500,hold_s=.004,min_gap_s=.010,max_width_s=.2),
}
ADVANCED="advanced"
DEFAULT_PROFILE=ADVANCED
AVAILABLE_PROFILES=(ADVANCED,*PROFILES)
ADVANCED_OPTS=dict(sigma=6,highpass_hz=750,hold_s=.002,min_gap_s=.003,max_width_s=.2)

def options(profile):
    if profile==ADVANCED:return ADVANCED_OPTS.copy()
    if profile not in PROFILES:raise ValueError("Unknown acoustic profile")
    return PROFILES[profile].copy()

def build_detector(fs,profile=DEFAULT_PROFILE):
    if profile==ADVANCED:
        from .advanced import AdvancedClickDetector
        return AdvancedClickDetector(fs,**ADVANCED_OPTS)
    return ClickDetector(fs,**options(profile))

def settings(profile,legacy=False):
    if profile==ADVANCED:
        return dict(blocksize=2048,channels=1,sample_format="float32",algorithm="acoustic-v3-advanced",
                    profile=profile,frame_s=FRAME_S,min_width_s=MIN_WIDTH_S,clip_level=CLIP_LEVEL,
                    spectral_schema="q1-spectral-v1",baseline_policy="quiet-median-and-sustained-recovery-v1",**ADVANCED_OPTS)
    if profile not in PROFILES:raise ValueError("Unknown acoustic profile")
    return dict(blocksize=2048,channels=1,sample_format="float32",algorithm=PROFILE if legacy else RECOVERY_PROFILE,
                profile=profile,frame_s=FRAME_S,min_width_s=MIN_WIDTH_S,clip_level=CLIP_LEVEL,
                **({} if legacy else {"baseline_policy":"sustained-stable-floor-1s-v1","rebaseline_s":REBASELINE_S,"rebaseline_ratio":REBASELINE_RATIO}),**PROFILES[profile])

def recognised_settings(s):
    return isinstance(s,dict) and s.get("profile") in AVAILABLE_PROFILES and (s==settings(s["profile"]) or s==settings(s["profile"],legacy=True))

def quality_alerts(q):
    alerts=[]
    if q["clipped_samples"]:alerts.append("clipping-observed")
    if q["zero_samples"]==q["samples"]:alerts.append("digital-silence")
    if q["rejected_long"]:alerts.append("sustained-interference")
    if q["rejected_boundary"]:alerts.append("incomplete-terminal-excursion")
    if q["rejected_startup"]:alerts.append("startup-excursion")
    if q.get("noise_rebaselines"):alerts.append("background-level-change")
    return alerts

class ClickDetector:
    """Fixed internal frame grid independent of callback boundaries.
    A sustained excursion stays active until a genuine quiet gap, even if overlong.
    A cooldown excursion is discarded rather than retimestamped.
    """
    def __init__(self,fs,sigma=8.,highpass_hz=1000.,hold_s=.001,min_gap_s=.003,max_width_s=.05,rebaseline=True):
        if (type(fs) is not int or not 8000<=fs<=192000 or
            not all(math.isfinite(v) for v in (sigma,highpass_hz,hold_s,min_gap_s,max_width_s)) or
            not 2<=sigma<=100 or not 0<highpass_hz<fs/2 or not 0<hold_s<=.02 or
            not 0<=min_gap_s<=.2 or not MIN_WIDTH_S<max_width_s<=.2):
            raise ValueError("Unsupported acoustic detector settings")
        self.fs=fs;self.b,self.a=signal.butter(2,highpass_hz/(fs/2),"highpass")
        self.zi=np.zeros(max(len(self.a),len(self.b))-1)
        self.sigma=sigma;self.hold=max(1,round(hold_s*fs));self.min_gap=round(min_gap_s*fs)
        self.min_width=max(2,math.ceil(MIN_WIDTH_S*fs));self.max_width=round(max_width_s*fs)
        self.frame=max(1,round(FRAME_S*fs));self.noise=None
        from collections import deque
        self.rebaseline=bool(rebaseline);self.loud_levels=deque(maxlen=round(REBASELINE_S/FRAME_S))
        self.noise_rebaselines=0
        self.buf=np.empty(0,dtype=np.float64);self.received=self.processed=0
        self.in_click=False;self.onset=self.last_above=0;self.last_end=-10**12
        self.active_threshold=0.;self.active_clipped=self.active_suppressed=self.active_startup=False
        self.closed=False
        self.counts=dict(accepted=0,rejected_long=0,rejected_short=0,rejected_clipped=0,
                         rejected_boundary=0,rejected_gap=0,rejected_startup=0,
                         clipped_samples=0,zero_samples=0,startup_samples=0)
        self.peak=self.squares=self.max_noise=0.
    def process(self,block,start):
        block=np.asarray(block)
        if (self.closed or type(start) is not int or start!=self.received or
            block.ndim!=1 or not len(block) or block.dtype.kind not in "fiu" or
            not np.isfinite(block).all() or np.max(np.abs(block.astype(float)))>1.00001):
            raise ValueError("Invalid or discontinuous audio block")
        self.received+=len(block)
        x=np.concatenate((self.buf,block.astype(np.float64,copy=False)))
        out=[];end=len(x)//self.frame*self.frame
        for i in range(0,end,self.frame):out.extend(self._frame(x[i:i+self.frame]))
        self.buf=x[end:].copy();return out
    def _frame(self,x):
        start=self.processed;self.processed+=len(x)
        peak=float(np.max(np.abs(x)));self.peak=max(self.peak,peak);self.squares+=float(x@x)
        nclip=int(np.count_nonzero(np.abs(x)>=CLIP_LEVEL))
        self.counts["clipped_samples"]+=nclip
        self.counts["zero_samples"]+=int(np.count_nonzero(x==0))
        y,self.zi=signal.lfilter(self.b,self.a,x,zi=self.zi);a=np.abs(y)
        level=max(NOISE_FLOOR,float(1.4826*np.median(a)));self.max_noise=max(self.max_noise,level)
        if self.noise is None:
            self.noise=level;self.counts["startup_samples"]+=len(x)
            # If a detected excursion crosses the warm-up boundary, suppress its tail.
            threshold=self.sigma*level
            above=np.flatnonzero(a>threshold/2)
            if len(above) and len(x)-1-above[-1]<self.hold and np.max(a)>threshold:
                self.in_click=True;self.onset=int(above[0]);self.last_above=int(above[-1])
                self.active_threshold=threshold;self.active_startup=True;self.active_clipped=bool(nclip)
            return []
        self._noise_policy(level,peak,float(a.max()))
        thr=self.sigma*max(NOISE_FLOOR,self.noise)
        low=min(thr,self.active_threshold) if self.in_click else thr
        out=[]
        if self.in_click and nclip:self.active_clipped=True
        for i in np.flatnonzero(a>low/2):
            n=start+int(i)
            if self.in_click:
                if n-self.last_above>self.hold:self._end(out)
                elif a[i]>self.active_threshold/2:
                    self.last_above=n;continue
                else:continue
            if a[i]>thr:
                self.in_click=True;self.active_suppressed=n-self.last_end<self.min_gap
                self.active_startup=False;self.onset=self.last_above=n
                self.active_threshold=thr;self.active_clipped=bool(nclip)
        if self.in_click and self.processed-1-self.last_above>=self.hold:self._end(out)
        return out
    def _noise_policy(self,level,peak,max_abs):
        if not self.in_click and peak<CLIP_LEVEL and max_abs<self.sigma*self.noise:
            self.noise=.9*self.noise+.1*level
        if not self.rebaseline:return
        # Adapt to a sustained, broadly stable raised background, not a transient.
        # Do not forcibly close an excursion, split a valid beep, or hide clipping.
        if peak>=CLIP_LEVEL or level<REBASELINE_RATIO*self.noise:
            self.loud_levels.clear();return
        self.loud_levels.append(level)
        if len(self.loud_levels)<self.loud_levels.maxlen:return
        med=float(np.median(self.loud_levels))
        if min(self.loud_levels)<.6*med or max(self.loud_levels)>1.6*med:return
        if self.in_click and self.last_above-self.onset+1<self.max_width:return
        self.noise=med;self.noise_rebaselines+=1;self.loud_levels.clear()
        # A currently active overlong excursion will be rejected by normal _end.
        if self.in_click:self.active_threshold=self.sigma*med
    def _end(self,out):
        w=self.last_above-self.onset+1
        self.in_click=False;self.last_end=self.last_above
        if self.active_startup:self.counts["rejected_startup"]+=1
        elif self.active_suppressed:self.counts["rejected_gap"]+=1
        elif self.active_clipped:self.counts["rejected_clipped"]+=1
        elif w>=self.max_width:self.counts["rejected_long"]+=1
        elif w<self.min_width:self.counts["rejected_short"]+=1
        else:self.counts["accepted"]+=1;out.append((self.onset,w))
    def finish(self):
        """Flush exact samples; never invent a trailing quiet gap."""
        if self.closed:return []
        out=self._frame(self.buf) if len(self.buf) else []
        self.buf=np.empty(0,dtype=np.float64)
        if self.in_click:self.counts["rejected_boundary"]+=1;self.in_click=False
        self.closed=True;return out
    def quality(self):
        n=self.processed
        return dict(profile=PROFILE,samples=n,frame_samples=self.frame,
                    peak=self.peak,rms=math.sqrt(self.squares/n) if n else 0.,
                    max_filtered_noise=self.max_noise,final_noise=self.noise or 0.,**self.counts,**({"noise_rebaselines":self.noise_rebaselines} if self.rebaseline else {}))
