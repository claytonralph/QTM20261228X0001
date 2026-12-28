"""Small Windows-first console operator. All inputs are handled as Python values, not shell text."""
import datetime
from pathlib import Path
from . import campaign,recovery_cli

def main():
    root=Path.cwd()/"Q1-OUTPUT"
    print("Q1 recovery | physical entropy release LOCKED | natural background only")
    print("1) Paired synthetic practice  2) F4 signal pilot (10 min)  3) Quiet control (10 min)  4) Read-only USB inventory  5) Mic check (15 s)")
    choice=input("Choose 1-5: ").strip()
    run=root/datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run.mkdir(parents=True,exist_ok=False)
    if choice=="1":print(recovery_cli.practice(run));return 0
    if choice=="4":
        r=recovery_cli.usb_inventory();recovery_cli.write(run/"SOEKS-DISCOVERY.json",r);print(r);return 0 if r["status"]!="unavailable" else 2
    if choice not in ("2","3","5"):print("Invalid selection");return 1
    print(recovery_cli.audio_inventory())
    setup=input("Setup ID (same for both captures, e.g. pilot01): ").strip()
    device=input("Microphone index (blank = system default): ").strip()
    rate=input("Sample rate (blank = 48000; same for both runs): ").strip()
    role="control" if choice=="3" else "signal"
    profile=input("Acoustic profile (advanced/standard/sensitive/tone-beep, blank=advanced): ").strip() or "advanced"
    detector=input("Detector label (blank=SOEKS-F4): ").strip() or "SOEKS-F4"
    print("Keep microphone, rate, location and configuration identical. Signal: intact F4, audible per-event clicks if supported. Control: quiet, no detector clicks audible. Do not modify hardware or acquire a radiation source.")
    if input("Confirm safe read-only collection (YES): ").strip()!="YES":return 1
    name="mic-check.zip" if choice=="5" else role+".zip"
    r=campaign.acquire(run/name,role,setup,15 if choice=="5" else 600,int(rate or "48000"),detector,int(device) if device else None,profile=profile)
    print("Saved:",run/name);print(r);return 0
if __name__=="__main__":
    try:raise SystemExit(main())
    except (Exception,KeyboardInterrupt) as e:
        print("Q1 operator:",e);raise SystemExit(1)
