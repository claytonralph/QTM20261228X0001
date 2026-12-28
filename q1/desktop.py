"""Windows-first standalone operator UI; no generator, key export, or release path."""
from pathlib import Path
import datetime,json,threading,queue
from . import __version__,campaign,scientific,recovery_cli,acoustic,calibration,fingerprint,microphones,intelligence,dual

def new_run(root):
    p=Path(root)/datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    p.mkdir(parents=True,exist_ok=False);return p

class Controller:
    """Headless-testable operator boundary."""
    def __init__(self,root):self.root=Path(root)
    def practice(self):p=new_run(self.root);return p,recovery_cli.practice(p)
    def preflight(self):p=new_run(self.root);return p,recovery_cli.preflight(p)
    def capture(self,role,setup,seconds,fs,device,confirmed,cancel=None,progress=None,profile=acoustic.DEFAULT_PROFILE,detector="SOEKS-F4",telemetry=None,name=None):
        if confirmed is not True:raise ValueError("Safe read-only collection must be confirmed")
        campaign.config(role,setup,seconds,fs,detector)
        acoustic.settings(profile)
        if name not in (None,"mic-check") or (name=="mic-check" and (role!="signal" or seconds!=15)):raise ValueError("Invalid microphone check name or extent")
        p=new_run(self.root)
        return p,campaign.acquire(p/((name or role)+".zip"),role,setup,seconds,fs,detector,device,cancel=cancel,progress=progress,profile=profile,telemetry=telemetry)
    def calibrate(self,role,setup,seconds,fs,device,confirmed,cancel=None,progress=None,detector="SOEKS-F4",telemetry=None):
        if confirmed is not True:raise ValueError("Safe read-only collection must be confirmed")
        if type(device) is not int or device<0:raise ValueError("Choose an explicit microphone index")
        calibration._config(role,setup,seconds,fs,detector)
        p=new_run(self.root)
        return p,calibration.acquire(p/("calibration-"+role+".zip"),role,setup,seconds,fs,detector,device,cancel=cancel,progress=progress,telemetry=telemetry)
    def compare_calibration(self,signal,control):
        p=new_run(self.root);r=calibration.compare(signal,control);recovery_cli.write(p/"calibration-comparison.json",r)
        if r["schema"]==calibration.ADVANCED_SCHEMA:
            f=fingerprint.train(signal,control);recovery_cli.write(p/"acoustic-fingerprint.json",f);r=dict(r,fingerprint=f)
        return p,r
    def probe_rates(self,device):
        p=new_run(self.root);r=microphones.probe_rates(device);recovery_cli.write(p/"microphone-rates.json",r);return p,r
    def fingerprint_assess(self,signal,control,pilot):
        p=new_run(self.root);r=fingerprint.assess(signal,control,pilot);recovery_cli.write(p/"fingerprint-assessment.json",r);return p,r
    def mic_quality(self,setup,fs,device,confirmed,detector="SOEKS-F4",cancel=None,progress=None,telemetry=None):
        if confirmed is not True:raise ValueError("Read-only confirmation required")
        p=new_run(self.root)
        return p,intelligence.microphone_check(p/"mic-quality.zip",setup,15,fs,detector,device,confirmed=True,cancel=cancel,progress=progress,telemetry=telemetry)
    def waveform(self,setup,seconds,fs,device,confirmed,confirm,detector="SOEKS-F4",cancel=None,progress=None):
        if confirmed is not True:raise ValueError("Read-only confirmation required")
        p=new_run(self.root)
        return p,intelligence.waveform_session(p/"waveform-session.zip",setup,seconds,fs,detector,device,confirm=confirm,cancel=cancel,progress=progress)
    def dual_capture(self,role,setup,seconds,fs,devices,confirmed,detector="SOEKS-F4",cancel=None,progress=None):
        if confirmed is not True:raise ValueError("Read-only confirmation required")
        p=new_run(self.root)
        return p,dual.capture(p/("dual-"+role+".zip"),role,setup,seconds,fs,detector,devices,confirmed=True,cancel=cancel,progress=progress)
    def inspect_intelligence(self,archive):
        p=new_run(self.root);r=intelligence.verify(archive);recovery_cli.write(p/"intelligence-report.json",r);return p,r
    def analyse(self,archive):
        p=new_run(self.root);r=scientific.diagnostic(archive);recovery_cli.write(p/"analysis.json",r);return p,r
    def compare(self,signal,control):
        p=new_run(self.root);r=campaign.compare(signal,control);recovery_cli.write(p/"comparison.json",r);return p,r
    def discover(self):
        p=new_run(self.root);r=recovery_cli.usb_inventory();recovery_cli.write(p/"SOEKS-discovery.json",r);return p,r

def main(parent=None,output=None,initial=None):
    import tkinter as tk
    from tkinter import ttk,filedialog,messagebox,simpledialog
    from tkinter.scrolledtext import ScrolledText
    root=tk.Toplevel(parent) if parent is not None else tk.Tk();root.title("VTM LABS | EVA-GENESIS QUANTUM Q1")
    root.geometry("1000x800");root.minsize(860,700)
    c=Controller(output if output is not None else Path.cwd()/"Q1-OUTPUT")
    messages=queue.Queue();cancel=threading.Event();active=[False];closing=[False];buttons=[]
    style=ttk.Style(root)
    if "clam" in style.theme_names():style.theme_use("clam")
    style.configure("Title.TLabel",font=("Segoe UI",22,"bold"),foreground="#17384b")
    style.configure("Gate.TLabel",foreground="#9a391e",font=("Segoe UI",11,"bold"))
    outer=ttk.Frame(root,padding=20);outer.pack(fill="both",expand=True)
    ttk.Label(outer,text="EVA-GENESIS QUANTUM Q1",style="Title.TLabel").pack(anchor="w")
    ttk.Label(outer,text=f"Scientific acquisition workstation · {__version__}").pack(anchor="w",pady=(0,8))
    ttk.Label(outer,text="PHYSICAL ENTROPY RELEASE LOCKED  ·  USB ENUMERATION ONLY",style="Gate.TLabel").pack(anchor="w")
    controls=ttk.LabelFrame(outer,text="Acoustic pilot setup",padding=12);controls.pack(fill="x",pady=12)
    setup=tk.StringVar(value="pilot01");fs=tk.StringVar(value="48000");secs=tk.StringVar(value="600");dev=tk.StringVar(value="");profile=tk.StringVar(value=acoustic.DEFAULT_PROFILE);detector=tk.StringVar(value="SOEKS-F4")
    if initial is not None:
        setup.set(initial.setup);fs.set(str(initial.rate));secs.set(str(initial.seconds));dev.set(str(initial.device));detector.set(initial.detector)
    form=[]
    for i,(label,var) in enumerate((("Setup ID",setup),("Sample rate",fs),("Seconds",secs),("Microphone index",dev))):
        ttk.Label(controls,text=label).grid(row=0,column=i,sticky="w",padx=5)
        w=ttk.Entry(controls,textvariable=var,width=16);w.grid(row=1,column=i,sticky="ew",padx=5);form.append(w)
        controls.columnconfigure(i,weight=1)
    ttk.Label(controls,text="Detector label").grid(row=2,column=0,sticky="w",padx=5,pady=(8,0))
    w=ttk.Entry(controls,textvariable=detector);w.grid(row=3,column=0,columnspan=2,sticky="ew",padx=5);form.append(w)
    ttk.Label(controls,text="Acoustic profile").grid(row=2,column=2,sticky="w",padx=5,pady=(8,0))
    w=ttk.Combobox(controls,textvariable=profile,values=acoustic.AVAILABLE_PROFILES,state="readonly");w.grid(row=3,column=2,columnspan=2,sticky="ew",padx=5);form.append(w)
    ttk.Label(controls,text="Keep signal/control settings identical. Blank input index = system default.").grid(row=4,column=0,columnspan=4,sticky="w",padx=5,pady=8)
    calbar=ttk.LabelFrame(outer,text="Calibration and fingerprint",padding=4);calbar.pack(fill="x")
    bar=ttk.LabelFrame(outer,text="Acquisition and analysis",padding=4);bar.pack(fill="x")
    advancedbar=ttk.LabelFrame(outer,text="Professional acoustics",padding=4);advancedbar.pack(fill="x")
    status=tk.StringVar(value="Ready. Start with preflight.");ttk.Label(outer,textvariable=status).pack(anchor="w",pady=6)
    pbar=ttk.Progressbar(outer,maximum=100);pbar.pack(fill="x")
    meter=tk.StringVar(value="No live audio measurements")
    ttk.Label(outer,textvariable=meter).pack(anchor="w",pady=(6,0))
    level=ttk.Progressbar(outer,maximum=100);level.pack(fill="x")
    bands=ttk.Frame(outer);bands.pack(fill="x",pady=(4,0))
    band_widgets=[]
    for i,label in enumerate(("0–200Hz","200–750","0.75–2k","2–6k","6–12k","12–24k","24k+")):
        col=ttk.Frame(bands);col.pack(side="left",fill="x",expand=True,padx=2)
        ttk.Label(col,text=label).pack(anchor="center");v=ttk.Progressbar(col,maximum=100);v.pack(fill="x");band_widgets.append(v)
    text=ScrolledText(outer,wrap="word",height=6,font=("Consolas",10));text.pack(fill="both",expand=True,pady=10);text.insert("end","Q1 retains candidate timestamps, widths, spectral features and quality metrics; no room audio. Candidates do not constitute qualified physical entropy.\n")
    def lock(value,cancellable=False):
        active[0]=value
        for b in buttons:b.configure(state="disabled" if value else "normal")
        for w in form:w.configure(state="disabled" if value else ("readonly" if w.winfo_class()=="TCombobox" else "normal"))
        stop.configure(state="normal" if value and cancellable else "disabled")
    def run(label,fn,cancellable=False):
        if active[0]:return
        cancel.clear();lock(True,cancellable);status.set(label);pbar["value"]=0;level["value"]=0;meter.set("No live audio measurements")
        for v in band_widgets:v["value"]=0
        def worker():
            try:
                path,result=fn()
                messages.put(("done",path,result))
            except Exception as e:messages.put(("error",str(e)))
        threading.Thread(target=worker,daemon=False).start()
    def button(label,command,parent=bar):
        b=ttk.Button(parent,text=label,command=command);i=len(parent.grid_slaves());b.grid(row=i//4,column=i%4,sticky="ew",padx=3,pady=3);parent.columnconfigure(i%4,weight=1);buttons.append(b)
    def capture(role,check=False):
        try:a=(setup.get(),15. if check else float(secs.get()),int(fs.get()),int(dev.get()) if dev.get() else None)
        except ValueError:messagebox.showerror("Invalid setup","Check numeric input fields.");return
        yes=messagebox.askyesno("Confirm read-only pilot","Intact detector, natural background only. No extra radiation source, no firmware changes. Keep microphone settings fixed. For control, ensure no detector clicks audible. Start capture?")
        chosen,label=profile.get(),detector.get()
        if yes:run("15-second microphone check" if check else role+" capture",
                   lambda:c.capture(role,*a,True,cancel,lambda n,total:messages.put(("progress",n,total)),
                                    profile=chosen,detector=label,telemetry=lambda q:messages.put(("telemetry",q)),name="mic-check" if check else None),
                   cancellable=True)
    def calibrate(role):
        try:a=(setup.get(),60.,int(fs.get()),int(dev.get()))
        except ValueError:messagebox.showerror("Choose microphone","Enter the explicit microphone index from Preflight.");return
        yes=messagebox.askyesno("Confirm acoustic calibration","60-second "+role+" trial: all four profiles share one microphone stream. Keep detector intact, use natural background only, keep microphone gain fixed. For quiet control, detector clicks must not be audible. Start?")
        label=detector.get()
        if yes:run("Calibration "+role,lambda:c.calibrate(role,*a,True,cancel,
                   lambda n,total:messages.put(("progress",n,total)),detector=label,
                   telemetry=lambda q:messages.put(("telemetry",q))),cancellable=True)
    def compare_calibration():
        a=filedialog.askopenfilename(parent=root,title="Select calibration signal",filetypes=[("Calibration ZIP","*.zip")])
        if not a:return
        b=filedialog.askopenfilename(parent=root,title="Select calibration control",filetypes=[("Calibration ZIP","*.zip")])
        if b:run("Compare calibration pair",lambda:c.compare_calibration(a,b))
    def rates():
        try:idx=int(dev.get())
        except ValueError:messagebox.showerror("Choose microphone","Enter an explicit microphone index from Preflight.");return
        run("Checking reported microphone sample rate support",lambda:c.probe_rates(idx))
    def assess_signature():
        paths=[]
        for title in ("Select calibration signal","Select calibration control","Select independent advanced pilot"):
            p=filedialog.askopenfilename(parent=root,title=title,filetypes=[("Q1 ZIP","*.zip")])
            if not p:return
            paths.append(p)
        run("Experimental feature fingerprint assessment",lambda:c.fingerprint_assess(*paths))
    def analyse():
        p=filedialog.askopenfilename(parent=root,filetypes=[("Q1 campaign archive","*.zip")])
        if p:run("Analysing verified campaign",lambda:c.analyse(p))
    def compare():
        a=filedialog.askopenfilename(parent=root,title="Select signal archive",filetypes=[("Q1 archive","*.zip")])
        if not a:return
        b=filedialog.askopenfilename(parent=root,title="Select quiet control archive",filetypes=[("Q1 archive","*.zip")])
        if b:run("Comparing verified pair",lambda:c.compare(a,b))
    def gain_check():
        try:a=(setup.get(),int(fs.get()),int(dev.get()))
        except ValueError:messagebox.showerror("Choose a microphone","Enter an explicit input index and sample rate.");return
        label=detector.get()
        if messagebox.askyesno("Read-only microphone assessment","15 seconds of intact detector sound and natural background only; gain will not be changed. Start?"):
            run("Microphone gain and noise assessment",lambda:c.mic_quality(*a,True,label,cancel,lambda n,t:messages.put(("progress",n,t)),lambda q:messages.put(("telemetry",q))),True)
    def waveform_check():
        try:a=(setup.get(),int(fs.get()),int(dev.get()))
        except ValueError:messagebox.showerror("Choose a microphone","Enter an explicit input index and sample rate.");return
        seconds=simpledialog.askinteger("Waveform session","Seconds per stage (reference, quiet control, independent pilot):",initialvalue=120,minvalue=15,maxvalue=600,parent=root)
        if seconds is None:return
        label=detector.get()
        if not messagebox.askyesno("Waveform matching","Three sequential read-only trials. Keep input gain fixed. No waveform or template is saved. Continue?"):return
        def confirm(stage):
            answer=[];ready=threading.Event();messages.put(("confirm-stage",stage,answer,ready))
            while not ready.wait(.1):
                if cancel.is_set():return False
            return bool(answer and answer[0]) and not cancel.is_set()
        run("Waveform session — three trials",lambda:c.waveform(a[0],seconds,a[1],a[2],True,confirm,label,cancel,lambda n,t:messages.put(("progress",n,t))),True)
    def dual_check(role):
        try:a=(setup.get(),float(secs.get()),int(fs.get()),int(dev.get()))
        except ValueError:messagebox.showerror("Choose microphones","Enter first explicit input index, rate and exposure.");return
        second=simpledialog.askinteger("Second USB microphone","Second microphone index (different physical input):",minvalue=0,parent=root)
        if second is None:return
        label=detector.get()
        if second==a[3]:messagebox.showerror("Distinct inputs","Choose two different microphone indices.");return
        if not messagebox.askyesno("Concurrent read-only inputs","Both microphones will capture concurrently; keep settings fixed. Natural background only. For control, ensure no detector clicks audible. Start?"):return
        def job():
            state=[0,0];lock_progress=threading.Lock()
            def prog(i,n,t):
                with lock_progress:
                    state[i]=n;messages.put(("progress",sum(state),2*t))
            return c.dual_capture(role,a[0],a[1],a[2],(a[3],second),True,label,cancel,prog)
        run("Dual microphone "+role,job,True)
    def inspect_intelligence():
        p=filedialog.askopenfilename(parent=root,title="Select acoustic intelligence ZIP",filetypes=[("Q1 archive","*.zip")])
        if p:run("Verifying diagnostic evidence",lambda:c.inspect_intelligence(p))
    button("Gain / noise",gain_check,advancedbar)
    button("Waveform session",waveform_check,advancedbar)
    button("Dual signal",lambda:dual_check("signal"),advancedbar)
    button("Dual control",lambda:dual_check("control"),advancedbar)
    button("Verify intelligence",inspect_intelligence,advancedbar)
    button("Calibration signal (60s)",lambda:calibrate("signal"),calbar)
    button("Calibration control (60s)",lambda:calibrate("control"),calbar)
    button("Compare calibration",compare_calibration,calbar)
    button("Mic rates",rates,calbar)
    button("Fingerprint",assess_signature,calbar)
    button("Preflight",lambda:run("Preflight",c.preflight));button("Practice",lambda:run("Synthetic practice",c.practice))
    button("Mic check",lambda:capture("signal",True));button("Signal",lambda:capture("signal"));button("Quiet control",lambda:capture("control"))
    button("Analyse ZIP",analyse);button("Compare pair",compare);button("USB inventory",lambda:run("USB enumeration",c.discover))
    stop=ttk.Button(outer,text="Cancel capture",command=lambda:(cancel.set(),status.set("Cancellation requested. No completed capture will be saved.")),state="disabled");stop.pack(anchor="e")
    after=[None]
    def destroy():
        if after[0] is not None:
            try:root.after_cancel(after[0])
            except Exception:pass
        root.destroy()
    def poll():
        try:
            while True:
                m=messages.get_nowait()
                if m[0]=="progress":pbar["value"]=100*m[1]/m[2]
                elif m[0]=="telemetry":
                    q=m[1];level["value"]=min(100,q["peak"]*100)
                    label=f"Session peak {q['peak']:.3f} | RMS {q['rms']:.4f} | candidates {q['accepted']} | clipped samples {q['clipped_samples']} | long rejects {q['rejected_long']}"
                    if q.get("baseline_recoveries") or q.get("noise_rebaselines"):label+=f" | baseline recovery {q.get('baseline_recoveries',q.get('noise_rebaselines',0))}"
                    latest=q.get("latest_feature")
                    if latest and latest["feature_status"]=="measured":label+=f" | last {latest['dominant_hz']:.0f} Hz, score {latest['quality_score']:.0f}/100 (advisory)"
                    meter.set(label)
                    if q.get("band_fractions") is not None:
                        for widget,v in zip(band_widgets,q["band_fractions"]):widget["value"]=100*v
                elif m[0]=="confirm-stage":
                    stage,answer,ready=m[1:]
                    prompt={"reference":"Detector sound audible, fixed microphone settings.",
                            "control":"Quiet control: no audible detector clicks; do not change gain or microphone placement.",
                            "pilot":"Independent signal trial: detector sound audible, same setup."}[stage]
                    answer.append(not cancel.is_set() and messagebox.askyesno("Confirm read-only "+stage,prompt+" Begin capture?",parent=root))
                    ready.set();pbar["value"]=0
                elif m[0]=="done":
                    path,result=m[1:];text.delete("1.0","end");text.insert("end",str(path)+"\n\n"+json.dumps(result,indent=2,allow_nan=False));status.set("Completed. Evidence saved locally: "+str(path));pbar["value"]=100;lock(False)
                else:status.set("Failed or cancelled: "+m[1]);text.insert("end","\n"+m[1]);lock(False)
        except queue.Empty:pass
        if closing[0] and not active[0]:destroy();return
        after[0]=root.after(100,poll)
    def close():
        if active[0]:
            closing[0]=True;cancel.set();status.set("Waiting for active task to finish safely.");return
        destroy()
    root.protocol("WM_DELETE_WINDOW",close);poll()
    if parent is None:root.mainloop()
    else:
        root.transient(parent);root.grab_set();parent.wait_window(root)
    return 0
if __name__=="__main__":raise SystemExit(main())
