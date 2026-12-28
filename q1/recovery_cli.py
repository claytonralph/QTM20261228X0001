import argparse,json,platform,sys
from pathlib import Path
from . import __version__,campaign,scientific,acoustic,calibration,fingerprint,microphones,intelligence,dual
from .gates import PHYSICAL_REASON,IPC_REASON,USB_REASON
def write(path,value):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open("x",encoding="utf-8") as f:json.dump(value,f,indent=2,allow_nan=False);f.write("\n")
def audio_inventory():
    try:
        return microphones.inventory()
    except Exception as e:return dict(status="unavailable",error=str(e),devices=[])
def usb_inventory():
    try:
        from serial.tools import list_ports
        from .drivers.soeks import USB_IDS
        return dict(status="enumerated-not-opened",ports=[dict(port=p.device,description=p.description,vid=p.vid,pid=p.pid,serial=p.serial_number,manufacturer=p.manufacturer,possible_soeks=(p.vid,p.pid) in USB_IDS) for p in list_ports.comports()])
    except Exception as e:return dict(status="unavailable",error=str(e),ports=[])
def practice(directory):
    d=Path(directory);d.mkdir(parents=True,exist_ok=True);paths=[d/"SIMULATED-signal.zip",d/"SIMULATED-control.zip"]
    for role,p in zip(("signal","control"),paths):campaign.acquire(p,role,"practice01",30,practice=True)
    r=campaign.compare(*paths);write(d/"SIMULATED-comparison.json",r);return r
def preflight(directory):
    d=Path(directory);d.mkdir(parents=True,exist_ok=True)
    r=dict(version=__version__,python=sys.version,os=platform.platform(),audio=audio_inventory(),usb=usb_inventory(),physical_release=False,secure_ipc_release=False,usb_capture_release=False,practice=practice(d/"practice"))
    r["input_enumerated"]=bool(r["audio"]["devices"]);r["physical_ready"]=False;write(d/"PREFLIGHT.json",r);return r
def main(argv=None):
    ap=argparse.ArgumentParser(description="Q1 recovery: candidate capture only");ap.add_argument("--version",action="version",version=__version__)
    sub=ap.add_subparsers(dest="cmd",required=True)
    for n in ("practice","preflight","discovery"):
        p=sub.add_parser(n);p.add_argument("--out",required=True)
    p=sub.add_parser("capture");p.add_argument("--out",required=True);p.add_argument("--role",choices=["signal","control"],required=True);p.add_argument("--setup",required=True);p.add_argument("--seconds",type=float,default=600);p.add_argument("--samplerate",type=int,default=48000);p.add_argument("--device",type=int);p.add_argument("--detector",default="SOEKS-F4");p.add_argument("--confirm-read-only",action="store_true");p.add_argument("--profile",choices=list(acoustic.AVAILABLE_PROFILES),default=acoustic.DEFAULT_PROFILE)
    p=sub.add_parser("calibrate");p.add_argument("--out",required=True);p.add_argument("--role",choices=["signal","control"],required=True);p.add_argument("--setup",required=True);p.add_argument("--seconds",type=float,default=60);p.add_argument("--samplerate",type=int,default=48000);p.add_argument("--device",type=int);p.add_argument("--detector",default="SOEKS-F4");p.add_argument("--confirm-read-only",action="store_true");p.add_argument("--practice",action="store_true")
    p=sub.add_parser("verify-calibration");p.add_argument("archive")
    p=sub.add_parser("compare-calibration");p.add_argument("signal");p.add_argument("control");p.add_argument("--out")
    p=sub.add_parser("verify");p.add_argument("archive")
    p=sub.add_parser("compare");p.add_argument("signal");p.add_argument("control");p.add_argument("--out")
    p=sub.add_parser("analyse-campaign");p.add_argument("archive");p.add_argument("--out",required=True);p.add_argument("--summary-only",action="store_true");p.add_argument("--permutations",type=int,default=0)
    p=sub.add_parser("multi-session");p.add_argument("archives",nargs="+");p.add_argument("--out",required=True)
    p=sub.add_parser("probe-rates");p.add_argument("--device",type=int,required=True);p.add_argument("--out")
    p=sub.add_parser("fingerprint");p.add_argument("signal");p.add_argument("control");p.add_argument("--out")
    p=sub.add_parser("fingerprint-assess");p.add_argument("signal");p.add_argument("control");p.add_argument("pilot");p.add_argument("--out")
    for name,default in (("mic-quality",15),("waveform-session",120),("dual-capture",120)):
        p=sub.add_parser(name);p.add_argument("--out",required=True);p.add_argument("--setup",required=True)
        p.add_argument("--seconds",type=float,default=default);p.add_argument("--samplerate",type=int,default=48000)
        p.add_argument("--detector",default="SOEKS-F4");p.add_argument("--practice",action="store_true")
        p.add_argument("--confirm-read-only",action="store_true")
        if name=="dual-capture":
            p.add_argument("--devices",type=int,nargs=2);p.add_argument("--role",choices=["signal","control"],default="signal")
        else:p.add_argument("--device",type=int)
    p=sub.add_parser("verify-intelligence");p.add_argument("archive")
    sub.add_parser("audio-devices");sub.add_parser("gates");a=ap.parse_args(argv)
    try:
        if a.cmd=="practice":r=practice(a.out)
        elif a.cmd=="preflight":r=preflight(a.out)
        elif a.cmd=="capture":
            if not a.confirm_read_only:raise ValueError("Confirm intact detector, natural background only, no firmware/configuration writes.")
            r=campaign.acquire(a.out,a.role,a.setup,a.seconds,a.samplerate,a.detector,a.device,profile=a.profile)
        elif a.cmd=="calibrate":
            if not a.practice and not a.confirm_read_only:raise ValueError("Confirm intact detector, natural background only, no firmware/configuration writes.")
            r=calibration.acquire(a.out,a.role,a.setup,a.seconds,a.samplerate,a.detector,a.device,practice=a.practice)
        elif a.cmd=="verify-calibration":m,s=calibration.verify(a.archive);r=dict(metadata=m,summary=s)
        elif a.cmd=="compare-calibration":
            r=calibration.compare(a.signal,a.control)
            if a.out:write(a.out,r)
        elif a.cmd=="verify":m,s=campaign.verify(a.archive);r=dict(metadata=m,summary=s)
        elif a.cmd=="compare":
            r=campaign.compare(a.signal,a.control)
            if a.out:write(a.out,r)
        elif a.cmd=="discovery":r=usb_inventory();write(a.out,r)
        elif a.cmd=="analyse-campaign":r=scientific.diagnostic(a.archive,not a.summary_only,a.permutations);write(a.out,r)
        elif a.cmd=="multi-session":r=scientific.multi_session(a.archives);write(a.out,r)
        elif a.cmd=="probe-rates":
            r=microphones.probe_rates(a.device)
            if a.out:write(a.out,r)
        elif a.cmd=="fingerprint":
            r=fingerprint.train(a.signal,a.control)
            if a.out:write(a.out,r)
        elif a.cmd=="fingerprint-assess":
            r=fingerprint.assess(a.signal,a.control,a.pilot)
            if a.out:write(a.out,r)
        elif a.cmd=="mic-quality":
            r=intelligence.microphone_check(a.out,a.setup,a.seconds,a.samplerate,a.detector,a.device,a.practice,a.confirm_read_only)
        elif a.cmd=="waveform-session":
            if not a.practice and not a.confirm_read_only:raise ValueError("Confirm read-only natural background capture")
            def confirm(stage):
                message={"reference":"Detector per-event sound audible; fixed gain and geometry",
                         "control":"No audible detector clicks; keep gain and geometry fixed",
                         "pilot":"Independent detector signal; restore audible clicks without modifying hardware"}[stage]
                return input(message+". Confirm "+stage+" (YES): ").strip()=="YES"
            r=intelligence.waveform_session(a.out,a.setup,a.seconds,a.samplerate,a.detector,a.device,a.practice,confirm)
        elif a.cmd=="dual-capture":
            r=dual.capture(a.out,a.role,a.setup,a.seconds,a.samplerate,a.detector,a.devices,a.practice,a.confirm_read_only)
        elif a.cmd=="verify-intelligence":r=intelligence.verify(a.archive)
        elif a.cmd=="audio-devices":r=audio_inventory()
        else:r=dict(physical_release=False,secure_ipc_release=False,usb_capture_release=False,reasons=[PHYSICAL_REASON,IPC_REASON,USB_REASON])
        print(json.dumps(r,indent=2,allow_nan=False));return 2 if a.cmd in ("audio-devices","discovery") and r["status"]=="unavailable" else 0
    except (Exception,KeyboardInterrupt) as e:print("Q1 recovery:",e,file=sys.stderr);return 1
if __name__=="__main__":raise SystemExit(main())
