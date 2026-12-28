"""Guided Windows/native microphone acceptance. No automatic hardware access.
Saved evidence is candidate-only; never qualifies entropy."""
import argparse, datetime, json, sys
from pathlib import Path
from . import __version__,calibration,recovery_cli,fingerprint,microphones

def run(directory,practice=False,read=input,show=print):
    d=Path(directory);d.mkdir(parents=True,exist_ok=False)
    preflight=recovery_cli.preflight(d/"preflight")
    show(json.dumps(preflight["audio"],indent=2))
    if practice:
        a,b=d/"SIMULATED-calibration-signal.zip",d/"SIMULATED-calibration-control.zip"
        for path,role in ((a,"signal"),(b,"control")):
            calibration.acquire(path,role,"acceptance-practice",60,48000,practice=True)
    else:
        if not preflight["input_enumerated"]:
            show("No input enumerated. Stop; resolve microphone or sounddevice access.")
            return 2
        show("Select a real microphone, not loopback/stereo mix. Keep gain/geometry fixed. No detector modifications.")
        chosen=int(read("Microphone index: "))
        if chosen not in {v["index"] for v in preflight["audio"]["devices"]}:raise ValueError("Input index was not enumerated")
        rates=None
        try:
            rates=microphones.probe_rates(chosen)
            recovery_cli.write(d/"microphone-rates.json",rates)
            show("Reported mono float32 rates: "+", ".join(str(v["sample_rate_hz"]) for v in rates["rates"] if v["reported_supported"]))
        except Exception as e:
            show("Rate check unavailable: "+str(e)+". This is not a native ADC measurement.")
        fs=int(read("Sample rate [48000; use 96000/192000 only if supported]: ").strip() or "48000")
        if rates is not None and not any(v["sample_rate_hz"]==fs and v["reported_supported"] for v in rates["rates"]):raise ValueError("Selected rate was not reported supported")
        detector=read("Detector label [SOEKS-F4]: ").strip() or "SOEKS-F4"
        setup=read("Unique setup ID [pilot01]: ").strip() or "pilot01"
        a,b=d/"calibration-signal.zip",d/"calibration-control.zip"
        for path,role in ((a,"signal"),(b,"control")):
            calibration._config(role,setup,60,fs,detector)
            show("Signal: intact detector audible per-event clicks." if role=="signal" else "Quiet control: no audible detector clicks; keep other settings fixed.")
            if read("Confirm read-only natural background collection (YES): ").strip()!="YES":
                show("Cancelled; no complete calibration pair.");return 1
            def progress(n,total):
                # Called up to four times/sec; print only every approximately 10 seconds.
                pct=int(n*100/total)
                if pct//17!=progress.last:
                    progress.last=pct//17;show(f"{pct}% captured")
            progress.last=-1
            calibration.acquire(path,role,setup,60,fs,detector,chosen,progress=progress)
            show("Saved "+str(path))
    report=calibration.compare(a,b)
    recovery_cli.write(d/"calibration-comparison.json",report)
    reference=fingerprint.train(a,b)
    recovery_cli.write(d/"acoustic-fingerprint.json",reference)
    show(json.dumps(report,indent=2));show("Feature fingerprint status: "+reference["status"]);show("Candidate evidence only. Run an independent, longer pilot with fixed settings. Physical release locked.")
    return 0

def main(argv=None):
    p=argparse.ArgumentParser(description="Q1 guided microphone acceptance")
    p.add_argument("--out");p.add_argument("--practice",action="store_true")
    a=p.parse_args(argv)
    d=a.out or str(Path.cwd()/"Q1-OUTPUT"/("acceptance-"+datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")))
    try:
        print("Q1",__version__,"| physical credit zero")
        result=run(d,a.practice);print("Evidence directory:",d);return result
    except (Exception,KeyboardInterrupt) as e:
        print("Acceptance stopped:",e,file=sys.stderr);print("Evidence directory:",d,file=sys.stderr);return 1
if __name__=="__main__":raise SystemExit(main())
