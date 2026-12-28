"""Optional ADC callback timing diagnostics. Nominal sample indices remain the
event clock. Host timestamps are not independent timing proof."""
import math

class CallbackClock:
    def __init__(self,fs):
        self.fs=fs;self.blocks=0;self.available=0;self.pairs=0
        self.anomalies=0;self.max_error_s=0.;self.previous=None
        self.tolerance_s=max(.002,4/fs)

    def observe(self,frames,adc_time):
        self.blocks+=1
        if not isinstance(adc_time,(int,float)) or not math.isfinite(adc_time) or adc_time<=0:
            self.previous=None;return
        self.available+=1
        if self.previous is not None:
            t,n=self.previous
            delta=adc_time-t
            # Absolute host reported timing is not retained.
            err=abs(delta-n/self.fs)
            self.pairs+=1;self.max_error_s=max(self.max_error_s,err)
            if delta<=0 or err>self.tolerance_s:self.anomalies+=1
        self.previous=(adc_time,frames)

    def quality(self):
        return dict(blocks=self.blocks,available=self.available,adjacent_pairs=self.pairs,
                    anomalies=self.anomalies,max_delta_error_s=self.max_error_s,tolerance_s=self.tolerance_s,
                    note="Host ADC metadata diagnostic only; not independent clock qualification.")

def validate(clock,fs):
    fields={"blocks","available","adjacent_pairs","anomalies","max_delta_error_s","tolerance_s","note"}
    if not isinstance(clock,dict) or set(clock)!=fields:raise ValueError("Invalid clock diagnostics")
    for k in ("blocks","available","adjacent_pairs","anomalies"):
        if type(clock[k]) is not int or clock[k]<0:raise ValueError("Invalid clock counts")
    if not 0<=clock["anomalies"]<=clock["adjacent_pairs"]<=max(0,clock["available"]-1) or clock["available"]>clock["blocks"]:
        raise ValueError("Inconsistent clock counts")
    for k in ("max_delta_error_s","tolerance_s"):
        if type(clock[k]) not in (int,float) or not math.isfinite(clock[k]) or clock[k]<0:raise ValueError("Invalid clock magnitude")
    if clock["tolerance_s"]!=max(.002,4/fs) or clock["note"]!=CallbackClock(fs).quality()["note"]:
        raise ValueError("Unknown clock method")
    if (clock["adjacent_pairs"]==0 and clock["max_delta_error_s"]!=0) or (clock["max_delta_error_s"]>clock["tolerance_s"] and not clock["anomalies"]):
        raise ValueError("Inconsistent clock magnitude")

def status(clock):
    if clock["anomalies"]:return "review-discontinuity"
    if not clock["adjacent_pairs"]:return "unavailable"
    if clock["available"]!=clock["blocks"]:return "partial-metadata"
    return "observed-no-large-gap"
