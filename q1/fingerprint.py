"""Experimental feature-domain click signature. No raw waveform or identity proof."""
import numpy as np
from . import calibration,campaign,acoustic

FEATURES=("width_ms","dominant_hz","centroid_hz","bandwidth_hz","crest_factor","flatness","peak_bin_fraction")
SCALE_FLOOR=np.array([.20,.12,.12,.20,.20,.08,.08])
THRESHOLD=3.
NOTE="Exploratory feature-domain similarity only; not a confidence probability, particle authentication, or entropy estimate."

def vector(row,fs):
    # Log transform positive dimensions; no waveform/template samples are stored.
    return np.array([np.log1p(row["width"]*1000/fs),np.log1p(row["dominant_hz"]),
                     np.log1p(row["centroid_hz"]),np.log1p(row["bandwidth_hz"]),
                     np.log1p(row["crest_factor"]),row["flatness"],row["peak_bin_fraction"]],dtype=float)

def matrix(rows,fs):
    return np.array([vector(r,fs) for r in rows if r["feature_status"]=="measured"],dtype=float).reshape(-1,len(FEATURES))

def distances(x,center,scale):
    return np.sqrt(np.mean(((x-center)/scale)**2,axis=1))

def train(signal,control):
    """Derive a diagnostic reference from one verified matched calibration pair."""
    result=calibration.compare(signal,control)
    a,x,_=calibration.load_verified(signal);b,y,_=calibration.load_verified(control)
    if a["schema"]!=calibration.ADVANCED_SCHEMA:raise ValueError("Advanced calibration pair required")
    fs=a["sample_rate_hz"]
    sig=matrix(x["spectral"]["rows"],fs);ctrl=matrix(y["spectral"]["rows"],fs)
    report=dict(schema="q1-feature-fingerprint-1",capture_ids=[a["capture_id"],b["capture_id"]],
                provenance=a["provenance"],setup_id=a["setup_id"],detector=a["detector"],
                sample_rate_hz=fs,input_device=a["input_device"],signal_measured=len(sig),control_measured=len(ctrl),
                threshold=THRESHOLD,physical_credit_bits=0,notice=NOTE)
    if (not result["profiles"][acoustic.ADVANCED]["heuristic_eligible"] or len(sig)<20 or
        result["profiles"][acoustic.ADVANCED]["signal_alerts"] or result["profiles"][acoustic.ADVANCED]["control_alerts"]):
        return dict(report,status="inconclusive-calibration",reference=None)
    split=len(sig)//2;training=sig[:split];held=sig[split:]
    center=np.median(training,axis=0);scale=np.maximum(1.4826*np.median(np.abs(training-center),axis=0),SCALE_FLOOR)
    hd=distances(held,center,scale);cd=distances(ctrl,center,scale)
    held_fraction=float(np.mean(hd<=THRESHOLD));control_fraction=float(np.mean(cd<=THRESHOLD)) if len(cd) else None
    status="exploratory-reference" if held_fraction>=.8 and (control_fraction is None or control_fraction<=.1) else "review-overlap-or-instability"
    return dict(report,status=status,reference=dict(features=list(FEATURES),center=center.tolist(),scale=scale.tolist(),
                training_count=split,held_out_count=len(held),held_out_compatible_fraction=held_fraction,
                control_compatible_fraction=control_fraction),
                caveat="No control candidates means overlap could not be estimated; the reference must be assessed on an independent session.")

def assess(signal,control,pilot):
    model=train(signal,control)
    m,s,events,digest,packet=campaign.load_verified(pilot,include_spectral=True)
    if m["settings"].get("profile")!=acoustic.ADVANCED or packet is None:raise ValueError("Advanced pilot archive required")
    for k in ("setup_id","detector","sample_rate_hz","input_device","provenance"):
        if m[k]!=model[k]:raise ValueError("Fingerprint setup mismatch: "+k)
    if m["capture_id"] in model["capture_ids"]:raise ValueError("Independent pilot capture required")
    if m["role"]!="signal":raise ValueError("Signal pilot required")
    out=dict(schema="q1-feature-fingerprint-assessment-1",capture_id=m["capture_id"],event_sha256=digest,
             calibration_ids=model["capture_ids"],calibration_status=model["status"],provenance=m["provenance"],
             physical_credit_bits=0,physical_qualification="BLOCKED",notice=NOTE)
    if model["status"]!="exploratory-reference":
        return dict(out,status="inconclusive-reference",measured=0,compatible=None,rows=[])
    if s.get("quality_alerts"):return dict(out,status="review-pilot-input-quality",measured=0,compatible=None,rows=[])
    rows=[r for r in packet["rows"] if r["feature_status"]=="measured"]
    mat=matrix(rows,m["sample_rate_hz"])
    ref=model["reference"];ds=distances(mat,np.array(ref["center"]),np.array(ref["scale"]))
    comparisons=[dict(onset=r["onset"],distance=float(d),compatible=bool(d<=THRESHOLD)) for r,d in zip(rows,ds)]
    return dict(out,status="exploratory-assessment",measured=len(rows),compatible=int(np.sum(ds<=THRESHOLD)),
                compatible_fraction=float(np.mean(ds<=THRESHOLD)) if len(ds) else None,rows=comparisons)
