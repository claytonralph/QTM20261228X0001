"""Local preferences (no consent, keys, recordings, or numeric input IDs)."""
from pathlib import Path
import json, os, tempfile
from . import campaign, microphones

DURATIONS={60:"1 minute",300:"5 minutes",600:"10 minutes",1800:"30 minutes",3600:"1 hour",10800:"3 hours"}
DEFAULTS=dict(rate=48000,seconds=600,role="signal",setup="pilot01",detector="SOEKS-F4",device=None,output=None)

def path():
    base=Path(os.environ["LOCALAPPDATA"]) if os.name=="nt" and os.environ.get("LOCALAPPDATA") else Path.home()/".q1-studio"
    return base/"VTM-Q1"/"preferences.json"

def device_key(d):
    return [d["name"],d.get("hostapi_name") or str(d["hostapi"])]

def validate(raw):
    if not isinstance(raw,dict) or set(raw)!=set(DEFAULTS):raise ValueError("Unknown preference fields")
    p=dict(raw)
    if type(p["rate"]) is not int or p["rate"] not in microphones.RATES or type(p["seconds"]) is not int or p["seconds"] not in DURATIONS:
        raise ValueError("Invalid saved rate/duration")
    campaign.config(p["role"],p["setup"],p["seconds"],p["rate"],p["detector"])
    if p["device"] is not None and (not isinstance(p["device"],list) or len(p["device"])!=2 or any(not isinstance(v,str) or not v or len(v)>512 or "\x00" in v for v in p["device"])):
        raise ValueError("Invalid saved input")
    if p["output"] is not None and (not isinstance(p["output"],str) or not p["output"] or len(p["output"])>4096 or "\x00" in p["output"] or not Path(p["output"]).is_absolute()):
        raise ValueError("Invalid saved output folder")
    return p

def load(p=None):
    p=Path(p) if p is not None else path()
    try:
        with p.open("rb") as f:data=f.read(32769)
        if len(data)>32768:raise ValueError("Preferences too large")
        return validate(campaign.strict_json(data)),None
    except FileNotFoundError:return dict(DEFAULTS),None
    except (ValueError,TypeError,OSError) as e:return dict(DEFAULTS),"Preferences could not be read; defaults restored."

def save(prefs,p=None):
    p=Path(p) if p is not None else path();prefs=validate(prefs);p.parent.mkdir(parents=True,exist_ok=True)
    temp=None
    try:
        with tempfile.NamedTemporaryFile(mode="wb",prefix=".q1-prefs-",dir=p.parent,delete=False) as f:
            temp=Path(f.name);f.write(campaign.obj_bytes(prefs));f.flush();os.fsync(f.fileno())
        os.replace(temp,p);temp=None
    finally:
        if temp is not None:temp.unlink(missing_ok=True)

def restore_index(devices,key):
    if key is None:return None
    matches=[i for i,d in enumerate(devices) if device_key(d)==key]
    return matches[0] if len(matches)==1 else None
