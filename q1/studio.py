"""Q1 Studio: Windows-first single-toggle candidate acquisition.
No physical entropy or hardware write path. No recording of room audio.
"""
from dataclasses import dataclass
from pathlib import Path
from collections import deque
import os, sys, queue, threading, math, subprocess, datetime, uuid
import numpy as np
from . import __version__, acoustic, campaign, desktop, microphones, intelligence, studio_prefs

LIMITS=(15,*studio_prefs.DURATIONS)
BAD_NAMES=("loopback","stereo mix","what u hear","virtual cable","cable output","monitor of","wave out mix")

def output_root():
    # Keep evidence outside the installation and portable executable directory.
    return Path.home()/"Q1-OUTPUT"

def input_choices(devices):
    return [d for d in devices if not any(x in d["name"].casefold() for x in BAD_NAMES)]

def suggested_input(devices):
    """Suggest a visible input, never open it. Prefer a USB-named WASAPI device."""
    if not devices:return None
    def rank(d):
        return (("usb" in d["name"].lower()),("wasapi" in (d.get("hostapi_name") or "").lower()))
    return max(devices,key=rank)

@dataclass(frozen=True)
class Settings:
    device: int
    name: str
    hostapi: int
    rate: int=48000
    seconds: int=600
    role: str="signal"
    setup: str="pilot01"
    detector: str="SOEKS-F4"
    def validate(self):
        campaign.config(self.role,self.setup,self.seconds,self.rate,self.detector)
        if type(self.device) is not int or self.device<0 or type(self.hostapi) is not int or self.hostapi<0 or not isinstance(self.name,str) or not self.name:
            raise ValueError("Choose a microphone from the input list")
        if self.rate not in microphones.RATES or self.seconds not in LIMITS:
            raise ValueError("Choose a supported sample rate and session limit")
        if not input_choices([{"name":self.name}]):raise ValueError("Choose a physical microphone, not loopback")

def check_input(settings):
    import sounddevice as sd
    d=sd.query_devices(settings.device,"input")
    if d["name"]!=settings.name or int(d["hostapi"])!=settings.hostapi:
        raise ValueError("Microphone changed. Refresh inputs and select it again.")
    sd.check_input_settings(device=settings.device,channels=1,dtype="float32",samplerate=settings.rate)
    return True

class LiveMeter:
    """Only rolling aggregate metrics, no waveform or full spectrogram history."""
    def __init__(self,fs):
        self.fs=fs;self.frames=deque(maxlen=20);self.bands=deque(maxlen=20)
    def on_frame(self,x,fs,start):
        v=np.array(x,dtype=np.float64,copy=True);peak=float(np.max(np.abs(v)));v-=v.mean()
        rms=float(np.sqrt(np.mean(v*v)))
        p=np.abs(np.fft.rfft(v*np.hanning(len(v))))**2
        f=np.fft.rfftfreq(len(v),1/fs);den=float(p.sum())
        self.frames.append((peak,rms))
        self.bands.append([float(p[(f>=lo)&(f<hi)].sum()/den) if den else 0. for lo,hi in intelligence.BANDS])
    def on_candidate(self,*args):pass
    def telemetry(self):
        return list(np.mean(self.bands,axis=0)) if self.bands else None
    def levels(self):
        return (max(p for p,r in self.frames),float(np.sqrt(np.mean([r*r for p,r in self.frames])))) if self.frames else (0.,0.)

class Session:
    """Single-worker capture state, latest-only telemetry and verified terminal outcome."""
    def __init__(self,root,check=check_input,acquire=campaign.acquire):
        self.root=Path(root);self.check=check;self.acquire=acquire
        self.stop=threading.Event();self.cancel=threading.Event()
        self.lock=threading.Lock();self.latest=None;self.results=queue.Queue();self.worker=None
        self.state="idle";self.kind="capture";self.active_settings=None
    def update(self,**values):
        with self.lock:self.latest=dict(self.latest or {},**values)
    def snapshot(self):
        with self.lock:return dict(self.latest or {})
    def _begin(self,settings,kind,practice):
        if self.state!="idle" or (self.worker and self.worker.is_alive()):raise RuntimeError("Session already active")
        self.stop.clear();self.cancel.clear()
        with self.lock:self.latest={}
        self.state="starting";self.kind=kind;self.active_settings=settings
        root=self.root
        def work():
            p=None
            try:
                if not practice:self.check(settings)
                if self.stop.is_set() or self.cancel.is_set():raise InterruptedError("Stopped before microphone opened")
                prefix="SIMULATED-" if practice else ("MIC-CHECK-" if kind=="check" else "")
                stamp=datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
                p=root/(prefix+stamp+"-"+uuid.uuid4().hex[:8]);p.mkdir(parents=True,exist_ok=False)
                meter=LiveMeter(settings.rate)
                def telemetry(q):
                    peak,rms=meter.levels()
                    self.update(quality=q,peak_db=intelligence.dbfs(peak),rms_db=intelligence.dbfs(rms))
                def progress(n,t):self.update(samples=n,target=t)
                def phase(name):self.update(phase=name)
                options=dict(profile=acoustic.ADVANCED,cancel=self.cancel,progress=progress,telemetry=telemetry,observer=meter,phase=phase)
                if practice:options["practice"]=True
                else:
                    options["stop"]=self.stop
                    options["expected_input"]={"index":settings.device,"name":settings.name,"hostapi":settings.hostapi,"sample_rate_hz":settings.rate,"channels":1}
                target=p/(settings.role+".zip")
                self.acquire(target,settings.role,settings.setup,settings.seconds,settings.rate,settings.detector,
                    None if practice else settings.device,**options)
                m,s=campaign.verify(target)
                self.results.put(("saved",p,m,s))
            except BaseException as e:
                # Do not remove published evidence. Remove only an empty run directory;
                # the UI will never label an unverified result as saved.
                if p is not None:
                    try:p.rmdir()
                    except OSError:pass
                self.results.put(("error",type(e).__name__+": "+str(e)))
        self.worker=threading.Thread(target=work,name="q1-acoustic-capture",daemon=False)
        try:self.worker.start()
        except BaseException:self.worker=None;self.state="idle";raise
    def start(self,settings,confirmed,kind="capture"):
        if confirmed is not True:raise ValueError("Confirm safe read-only natural background collection")
        settings.validate()
        if kind not in ("capture","check") or (kind=="check" and (settings.seconds!=15 or settings.role!="signal")):
            raise ValueError("Invalid session type")
        self._begin(settings,kind,False)
    def start_demo(self):
        # Never open, enumerate or probe a physical device. Synthetic provenance
        # is mandatory in the actual archive, not just a UI label.
        self._begin(Settings(-1,"Simulated clicks",-1,16000,15,"signal","practice","SIMULATED"),"demo",True)
    def off(self):
        if self.state not in ("starting","running") or self.snapshot().get("phase")=="saving":return False
        self.state="stopping"
        if self.kind=="demo":self.cancel.set()
        else:self.stop.set()
        return True
    def discard(self):
        if self.state not in ("starting","running") or self.snapshot().get("phase")=="saving":return False
        self.state="stopping";self.cancel.set();return True
    def poll(self):
        snap=self.snapshot()
        if self.state!="idle":
            if snap.get("phase")=="saving":self.state="saving"
            elif self.state=="starting" and (snap.get("phase")=="listening" or snap.get("samples",0)>0):self.state="running"
        if self.worker is not None and not self.worker.is_alive():
            self.worker.join();self.worker=None;self.state="idle"
            try:return self.results.get_nowait()
            except queue.Empty:return ("error","Capture worker stopped without a result")
        return None

class BackgroundJob:
    """Read-only background query: no Tk calls in a worker, no microphone stream."""
    def __init__(self):
        self.thread=None;self.result=queue.Queue()
    @property
    def busy(self):return self.thread is not None
    def start(self,kind,fn):
        if self.busy:raise RuntimeError("Task already active")
        def work():
            try:self.result.put((kind,True,fn()))
            except BaseException as e:self.result.put((kind,False,str(e)))
        self.thread=threading.Thread(target=work,name="q1-query",daemon=True)
        try:self.thread.start()
        except BaseException:self.thread=None;raise
    def poll(self):
        if self.thread is None or self.thread.is_alive():return None
        self.thread.join();self.thread=None
        try:return self.result.get_nowait()
        except queue.Empty:return ("query",False,"Task ended without a result")

def open_folder(p):
    p=Path(p);p.mkdir(parents=True,exist_ok=True)
    if sys.platform=="win32":os.startfile(str(p))
    elif sys.platform=="darwin":subprocess.Popen(["open",str(p)])
    else:subprocess.Popen(["xdg-open",str(p)])


class Studio:
    """Main capture screen. Preferences are conveniences, never permission."""
    def __init__(self,root,session=None,enumerate_inputs=microphones.inventory,prefs_path=None):
        import tkinter as tk
        from tkinter import ttk
        self.root=root;self.prefs_path=prefs_path;self.prefs,self.pref_warning=studio_prefs.load(prefs_path)
        self.session=session or Session(self.prefs["output"] or output_root())
        self.enumerate_inputs=enumerate_inputs;self.jobs=BackgroundJob()
        self.devices=[];self.last_path=None;self.closing=False;self.pro_open=False;self.selection_key=self.prefs["device"]
        self.duration_map={label:s for s,label in studio_prefs.DURATIONS.items()}
        root.title("EVA-GENESIS QUANTUM Q1 | Acoustic Studio")
        root.geometry("940x700");root.minsize(760,620);root.configure(bg="#0d1725")
        style=ttk.Style(root)
        if "clam" in style.theme_names():style.theme_use("clam")
        style.configure("Studio.TCombobox",padding=5,font=("Segoe UI",11))
        style.configure("Studio.TButton",padding=8,font=("Segoe UI",10))
        style.configure("Studio.Horizontal.TProgressbar",background="#48dfb1",troughcolor="#293a4e",bordercolor="#293a4e",lightcolor="#48dfb1",darkcolor="#48dfb1")
        bg="#0d1725";panel="#17283b";fg="#f1f6fa";muted="#a9bbce";accent="#48dfb1"
        self.bg,self.panel,self.fg,self.muted=bg,panel,fg,muted
        def label(parent,text=None,var=None,size=11,color=fg,background=bg,bold=False,**kw):
            return tk.Label(parent,text=text,textvariable=var,font=("Segoe UI",size,"bold" if bold else "normal"),fg=color,bg=background,**kw)
        self.device=tk.StringVar();self.rate=tk.StringVar(value=str(self.prefs["rate"]));self.limit=tk.StringVar(value=studio_prefs.DURATIONS[self.prefs["seconds"]])
        self.role=tk.StringVar(value=self.prefs["role"]);self.role_label=tk.StringVar(value="Detector sound" if self.role.get()=="signal" else "Quiet control")
        self.setup=tk.StringVar(value=self.prefs["setup"]);self.detector=tk.StringVar(value=self.prefs["detector"])
        self.status=tk.StringVar(value="Choose your microphone to start, or try the simulation.")
        self.state_label=tk.StringVar(value="OFF");self.elapsed=tk.StringVar(value="00:00");self.count=tk.StringVar(value="0");self.cpm=tk.StringVar(value="—")
        self.quality=tk.StringVar(value="No measurements yet");self.meter_label=tk.StringVar(value="Input level —")
        self.last=tk.StringVar(value="No capture saved this session.");self.config_label=tk.StringVar();self.mode_label=tk.StringVar(value="REAL MICROPHONE · NOT RECORDING")
        self._after=None;self._refresh_after=None;self._last_render=None
        outer=tk.Frame(root,bg=bg,padx=22,pady=14);outer.pack(fill="both",expand=True)
        header=tk.Frame(outer,bg=bg);header.pack(fill="x")
        label(header,"VTM LABS  /  QUANTUM Q1",size=10,color=accent,bold=True).pack(anchor="w")
        titlebar=tk.Frame(header,bg=bg);titlebar.pack(fill="x")
        label(titlebar,"Acoustic Studio",size=24,bold=True).pack(side="left")
        label(titlebar,__version__,size=10,color=muted).pack(side="right",anchor="s")
        label(outer,"Candidate measurements only · physical entropy locked",color=muted,size=10).pack(anchor="w",pady=(0,10))
        inp=tk.Frame(outer,bg=panel,padx=14,pady=10);inp.pack(fill="x")
        label(inp,"MICROPHONE",color=muted,background=panel,bold=True,size=10).grid(row=0,column=0,sticky="w")
        self.combo=ttk.Combobox(inp,textvariable=self.device,state="readonly",style="Studio.TCombobox",width=38);self.combo.grid(row=1,column=0,sticky="ew",pady=(3,6))
        self.refresh_btn=ttk.Button(inp,text="Refresh",style="Studio.TButton",command=self.refresh);self.refresh_btn.grid(row=1,column=1,padx=(6,0))
        inp.columnconfigure(0,weight=1)
        opts=tk.Frame(inp,bg=panel);opts.grid(row=2,column=0,columnspan=2,sticky="ew")
        self.controls=[self.combo,self.refresh_btn]
        for caption,var,values in (("Session length",self.limit,tuple(self.duration_map)),("Capture type",self.role_label,("Detector sound","Quiet control"))):
            cell=tk.Frame(opts,bg=panel);cell.pack(side="left",fill="x",expand=True,padx=(0,8))
            label(cell,caption,background=panel,color=muted,size=10).pack(anchor="w")
            cb=ttk.Combobox(cell,textvariable=var,state="readonly",values=values,width=16,style="Studio.TCombobox");cb.pack(fill="x",pady=(2,0));self.controls.append(cb)
            cb.bind("<<ComboboxSelected>>",self.changed)
        self.settings_btn=ttk.Button(opts,text="Settings",command=self.configure_setup,style="Studio.TButton");self.settings_btn.pack(side="right",anchor="s");self.controls.append(self.settings_btn)
        label(inp,var=self.config_label,background=panel,color=muted,size=10).grid(row=3,column=0,columnspan=2,sticky="w",pady=(6,0))
        self.combo.bind("<<ComboboxSelected>>",self.changed)
        hero=tk.Frame(outer,bg=bg);hero.pack(fill="x",pady=(12,8))
        self.toggle=tk.Button(hero,text="▶  ON",command=self.toggle_click,font=("Segoe UI",20,"bold"),bg=accent,fg="#092a22",activebackground="#7af4cf",relief="flat",width=10,pady=9,cursor="hand2");self.toggle.pack(side="left",padx=(0,16))
        stats=tk.Frame(hero,bg=bg);stats.pack(side="left",fill="both",expand=True)
        for col,(caption,var) in enumerate((("STATUS",self.state_label),("EXPOSURE",self.elapsed),("CANDIDATES",self.count),("PER MINUTE",self.cpm))):
            f=tk.Frame(stats,bg=bg);f.grid(row=0,column=col,sticky="ew",padx=(0,8));stats.columnconfigure(col,weight=1)
            label(f,caption,color=muted,size=9,bold=True).pack(anchor="w");label(f,var=var,size=16,bold=True).pack(anchor="w")
        label(outer,var=self.mode_label,color=accent,size=10,bold=True).pack(anchor="w")
        self.progress=ttk.Progressbar(outer,maximum=100,style="Studio.Horizontal.TProgressbar");self.progress.pack(fill="x",pady=(4,8))
        meter=tk.Frame(outer,bg=panel,padx=14,pady=10);meter.pack(fill="both",expand=True)
        label(meter,var=self.meter_label,background=panel,bold=True).pack(anchor="w")
        self.meter=ttk.Progressbar(meter,maximum=60,style="Studio.Horizontal.TProgressbar");self.meter.pack(fill="x",pady=(4,5))
        label(meter,"Relative frequency-band energy · Hz (rolling)",background=panel,color=muted,size=10).pack(anchor="w")
        self.bands=tk.Canvas(meter,height=80,bg=panel,highlightthickness=0);self.bands.pack(fill="both",expand=True,pady=(3,3))
        self.band_values=[0.]*7;self.bands.bind("<Configure>",lambda e:self.paint_bands())
        qlab=label(meter,var=self.quality,background=panel,color=muted,wraplength=850,justify="left",anchor="w");qlab.pack(fill="x")
        status=label(outer,var=self.status,color=accent,wraplength=850,justify="left",anchor="w",size=10);status.pack(fill="x",pady=(8,3))
        lastlab=label(outer,var=self.last,color=muted,size=9,wraplength=850,justify="left",anchor="w");lastlab.pack(fill="x")
        foot=tk.Frame(outer,bg=bg);foot.pack(fill="x",pady=(7,0))
        for txt,fn in (("15s mic check",self.mic_check),("Try demo",self.demo),("Pro tools",self.pro),("Open captures",self.folder),("Verify ZIP",self.verify)):
            b=ttk.Button(foot,text=txt,style="Studio.TButton",command=fn);b.pack(side="left",padx=(0,5));self.controls.append(b)
            if txt=="15s mic check":self.mic_btn=b
        self.discard_btn=ttk.Button(foot,text="Discard",style="Studio.TButton",command=self.discard,state="disabled");self.discard_btn.pack(side="right")
        def resize(e):
            if e.widget is root:
                for w in (status,lastlab,qlab):w.configure(wraplength=max(400,e.width-65))
        root.bind("<Configure>",resize,add="+")
        root.protocol("WM_DELETE_WINDOW",self.close);self.show_config();self.render_state()
        self._refresh_after=root.after(50,self.refresh);self._after=root.after(100,self.poll)
    def seconds(self):return self.duration_map[self.limit.get()]
    def show_config(self):
        self.config_label.set(f"{self.detector.get()} · {int(self.rate.get()):,} Hz · Setup: {self.setup.get()}")
    def changed(self,event=None):
        self.role.set("signal" if self.role_label.get()=="Detector sound" else "control")
        i=self.combo.current()
        if 0<=i<len(self.devices):self.selection_key=studio_prefs.device_key(self.devices[i])
        self.save_prefs();self.show_config();self.render_state(force=True)
    def save_prefs(self):
        prefs=dict(rate=int(self.rate.get()),seconds=self.seconds(),role=self.role.get(),setup=self.setup.get(),detector=self.detector.get(),device=self.selection_key,output=str(self.session.root.resolve()))
        try:studio_prefs.save(prefs,self.prefs_path)
        except (ValueError,OSError) as e:self.pref_warning="Settings could not be saved: "+str(e)
    def paint_bands(self):
        c=self.bands;c.delete("all");w=max(1,c.winfo_width());h=max(40,c.winfo_height());step=w/7
        rate=self.session.active_settings.rate if self.session.state!="idle" and self.session.active_settings else int(self.rate.get())
        for i,(f,label) in enumerate(zip(self.band_values,("0–200","200–750","0.75–2k","2–6k","6–12k","12–24k","24k+"))):
            x=i*step;bottom=h-20;top=4;c.create_rectangle(x+6,top,x+step-6,bottom,fill="#293a4e",outline="")
            available=rate/2>intelligence.BANDS[i][0]
            if available and f>0:c.create_rectangle(x+6,bottom-(bottom-top)*min(1,max(0,f)),x+step-6,bottom,fill="#48dfb1",outline="")
            c.create_text(x+step/2,h-9,text=label if available else "N/A",fill=self.muted,font=("Segoe UI",9))
    def refresh(self):
        self._refresh_after=None
        if self.session.state!="idle" or self.pro_open or self.jobs.busy:return
        self.status.set("Checking input devices…");self.jobs.start("inventory",self.enumerate_inputs);self.render_state(force=True)
    def update_inventory(self,ok,value):
        self.devices=[];self.combo["values"]=[];self.device.set("")
        if not ok:
            self.status.set("Microphones unavailable. Connect your USB mic, check Windows microphone permissions, then Refresh. "+str(value));return
        try:
            self.devices=input_choices(value["devices"])
            labels=[f"[{d['index']}] {d['name']}  ({d.get('hostapi_name') or 'host API'})" for d in self.devices]
            self.combo["values"]=labels
            i=studio_prefs.restore_index(self.devices,self.selection_key)
            if i is not None:self.combo.current(i)
            elif self.selection_key is None and labels:self.combo.current(self.devices.index(suggested_input(self.devices)))
            if self.combo.current()>=0:
                self.status.set("Confirm the selected physical microphone, then press ON. Try the 15s mic check first.")
            elif labels:self.status.set("Previous microphone missing or ambiguous. Select the correct input.")
            else:self.status.set("No microphone found. Plug in your USB microphone, check Windows permissions, then Refresh; or try Demo.")
        except Exception as e:self.devices=[];self.combo["values"]=[];self.device.set("");self.status.set("Unable to list inputs: "+str(e))
        if self.pref_warning:self.status.set(self.status.get()+" "+self.pref_warning);self.pref_warning=None
    def settings(self,check=False):
        i=self.combo.current()
        if not 0<=i<len(self.devices):raise ValueError("Select your physical microphone or click Refresh")
        d=self.devices[i]
        return Settings(d["index"],d["name"],d["hostapi"],int(self.rate.get()),15 if check else self.seconds(),"signal" if check else self.role.get(),self.setup.get(),self.detector.get())
    def reset_view(self,kind):
        self.elapsed.set("00:00");self.count.set("0");self.cpm.set("—");self.quality.set("Waiting for measurements");self.last.set("Capture in progress; no new archive yet.")
        self.band_values=[0.]*7;self.meter["value"]=0;self.progress["value"]=0;self.meter_label.set("Input level —")
        self.mode_label.set("SIMULATED DEMO · NO MICROPHONE" if kind=="demo" else ("MICROPHONE CHECK · 15 SECONDS" if kind=="check" else ("REAL MICROPHONE · "+self.role_label.get().upper())))
        self.paint_bands();self.render_state(force=True)
    def begin(self,check=False):
        from tkinter import messagebox
        if self.session.state!="idle" or self.jobs.busy or self.pro_open:return
        try:
            s=self.settings(check);s.validate()
            prompt=f"{s.name}\n{s.rate:,} Hz · {'15-second microphone check' if check else self.role_label.get()}\n\nConfirm the intended physical microphone. Use the intact detector, natural background only, no hardware changes. Keep gain fixed. For quiet control, no detector clicks should be audible. Start?"
            if not messagebox.askyesno("Start read-only capture",prompt,parent=self.root):return
            self.selection_key=studio_prefs.device_key(self.devices[self.combo.current()]);self.save_prefs()
            kind="check" if check else "capture";self.session.start(s,True,kind=kind);self.reset_view(kind)
            self.status.set("Opening selected input…")
        except Exception as e:messagebox.showerror("Cannot start",str(e),parent=self.root)
    def toggle_click(self):
        if self.session.state!="idle":
            if self.session.off():self.status.set("Stopping input and verifying captured samples…");self.render_state(force=True)
        else:self.begin()
    def mic_check(self):self.begin(check=True)
    def demo(self):
        if self.session.state!="idle" or self.jobs.busy or self.pro_open:return
        try:self.session.start_demo();self.reset_view("demo");self.status.set("Running accelerated synthetic practice. No microphone is used.")
        except Exception as e:self.status.set("Demo unavailable: "+str(e))
    def render_state(self,force=False):
        state=self.session.state;busy=state!="idle" or self.jobs.busy or self.pro_open
        selected=0<=self.combo.current()<len(self.devices)
        marker=(state,busy,selected)
        if marker==self._last_render and not force:return
        self._last_render=marker
        for w in self.controls:w.configure(state="disabled" if busy else ("readonly" if w.winfo_class()=="TCombobox" else "normal"))
        if not busy:self.mic_btn.configure(state="normal" if selected else "disabled")
        self.state_label.set({"idle":"OFF","starting":"STARTING","running":"ON","stopping":"STOPPING","saving":"SAVING"}[state])
        active=state!="idle";self.toggle.configure(text="■  OFF" if active else "▶  ON",bg="#ffbf75" if active else "#48dfb1",state="normal" if state in ("starting","running") or (not busy and selected) else "disabled")
        self.discard_btn.configure(state="normal" if state in ("starting","running") else "disabled")
    def poll(self):
        from tkinter import messagebox
        job=self.jobs.poll()
        if job:
            kind,ok,data=job
            if kind=="inventory":self.update_inventory(ok,data)
            elif kind=="verify":
                if ok:
                    m,s=data
                    self.status.set("Archive verified: "+m["provenance"]);messagebox.showinfo("Verified candidate archive",f"{m['provenance']}\n{s['candidates']} candidates · {s['exposure_s']:.2f} s\nPhysical credit: zero",parent=self.root)
                else:self.status.set("Archive rejected: "+str(data));messagebox.showerror("Archive rejected",str(data),parent=self.root)
            self.render_state(force=True)
        r=self.session.poll()
        if r:
            self.render_state(force=True)
            if r[0]=="saved":
                _,p,m,s=r;self.last_path=p/(m["role"]+".zip")
                early=m.get("capture_plan",{}).get("ended_by")=="operator-stop"
                note="Synthetic demo saved." if m["simulated"] else ("Exploratory capture saved (stopped early)." if early else "Planned capture saved and verified.")
                self.status.set(note+" Open captures to view the ZIP.");self.last.set(str(self.last_path))
                self.count.set(str(s["candidates"]));self.cpm.set(f"{s['candidate_rate_per_min']:.1f}");self.set_elapsed(s["exposure_s"])
                self.progress["value"]=min(100,s["exposure_s"]/self.session.active_settings.seconds*100)
                hints=list(s["quality_alerts"])
                if self.session.kind=="check" and not hints:
                    hints.append("No candidates: check detector sound and microphone gain" if not s["candidates"] else "Candidates detected: repeat with quiet control")
                self.quality.set("Review: "+", ".join(hints) if hints else "No recorded quality alerts; not proof of decay.")
                self.mode_label.set("SIMULATED DEMO · SAVED" if m["simulated"] else "MICROPHONE CLOSED · VERIFIED ARCHIVE")
            else:
                self.status.set("Not saved: "+r[1]);self.last.set("No completed verified archive from this session.")
                self.mode_label.set("INPUT CLOSED · NO NEW VERIFIED CAPTURE")
            self.band_values=[0.]*7;self.paint_bands();self.meter["value"]=0;self.meter_label.set("Input closed")
            if self.closing:self.destroy();return
        elif self.session.state!="idle":
            self.render_state();q=self.session.snapshot()
            if self.session.state=="saving":self.status.set("Input closed. Verifying and saving evidence…")
            elif self.session.state=="running":self.status.set("Running synthetic practice." if self.session.kind=="demo" else "Listening. Press OFF to save early, or wait for the planned exposure.")
            if "samples" in q:
                sec=q["samples"]/self.session.active_settings.rate;self.set_elapsed(sec)
                self.progress["value"]=min(100,100*q["samples"]/max(1,q.get("target",1)))
                quality=q.get("quality",{});n=quality.get("accepted",0);self.count.set(str(n));self.cpm.set(f"{n*60/sec:.1f}" if sec else "—")
                if quality:
                    self.meter["value"]=max(0,min(60,q.get("peak_db",-120)+60));self.meter_label.set(f"Input peak {q.get('peak_db',-120):.1f} dBFS  ·  RMS {q.get('rms_db',-120):.1f} dBFS")
                    self.quality.set(f"Clipped samples: {quality['clipped_samples']} · Long rejects: {quality['rejected_long']} · Baseline recoveries: {quality.get('baseline_recoveries',0)}")
                    self.band_values=quality.get("band_fractions") or [0.]*7;self.paint_bands()
        self._after=self.root.after(100,self.poll)
    def set_elapsed(self,sec):
        n=int(sec);self.elapsed.set(f"{n//60:02d}:{n%60:02d}")
    def discard(self):
        from tkinter import messagebox
        if messagebox.askyesno("Discard session","Discard the current capture? If verification has already started, the completed archive may still be saved.",parent=self.root):
            if self.session.discard():self.status.set("Discard requested…");self.render_state(force=True)
    def configure_setup(self):
        import tkinter as tk
        from tkinter import ttk,filedialog,messagebox
        if self.session.state!="idle" or self.jobs.busy:return
        win=tk.Toplevel(self.root);win.title("Capture settings");win.transient(self.root);win.resizable(False,False);win.grab_set()
        frame=ttk.Frame(win,padding=16);frame.pack(fill="both",expand=True)
        rate=tk.StringVar(value=self.rate.get());setup=tk.StringVar(value=self.setup.get());detector=tk.StringVar(value=self.detector.get());out=tk.StringVar(value=str(self.session.root))
        for row,(text,var) in enumerate((("Sample rate (Hz)",rate),("Setup ID",setup),("Detector label",detector),("Capture folder",out))):
            ttk.Label(frame,text=text).grid(row=row,column=0,sticky="w",pady=5,padx=(0,8))
            w=ttk.Combobox(frame,textvariable=var,values=tuple(map(str,microphones.RATES)),state="readonly",width=32) if row==0 else ttk.Entry(frame,textvariable=var,width=35)
            w.grid(row=row,column=1,sticky="ew")
        def choose():
            p=filedialog.askdirectory(parent=win,initialdir=out.get())
            if p:out.set(p)
        ttk.Button(frame,text="Browse",command=choose).grid(row=3,column=2,padx=(5,0))
        ttk.Label(frame,text="48,000 Hz is recommended. Use the same setup, rate and gain for matched signal and control.\nHigher rates may be unsupported; Pro tools can check advertised rates.",wraplength=390,justify="left").grid(row=4,column=0,columnspan=3,sticky="w",pady=8)
        def apply():
            try:
                campaign.config(self.role.get(),setup.get(),self.seconds(),int(rate.get()),detector.get())
                p=Path(out.get()).expanduser()
                if not p.is_absolute():raise ValueError("Select an absolute capture folder")
                p.mkdir(parents=True,exist_ok=True)
                self.rate.set(rate.get());self.setup.set(setup.get());self.detector.set(detector.get());self.session.root=p
                self.save_prefs();self.show_config();self.paint_bands();win.destroy()
            except (ValueError,OSError) as e:messagebox.showerror("Invalid settings",str(e),parent=win)
        ttk.Button(frame,text="Save settings",command=apply).grid(row=5,column=1,sticky="e",pady=5)
        ttk.Button(frame,text="Cancel",command=win.destroy).grid(row=5,column=2,sticky="e")
        self.root.wait_window(win)
    def folder(self):
        from tkinter import messagebox
        try:open_folder(self.last_path.parent if self.last_path is not None and self.last_path.is_file() else self.session.root)
        except Exception as e:messagebox.showerror("Cannot open captures",str(e),parent=self.root)
    def verify(self):
        from tkinter import filedialog
        if self.jobs.busy or self.session.state!="idle":return
        p=filedialog.askopenfilename(parent=self.root,initialdir=str(self.last_path.parent if self.last_path else self.session.root),filetypes=[("Q1 capture","*.zip")])
        if p:self.status.set("Verifying archive…");self.jobs.start("verify",lambda:campaign.verify(p));self.render_state(force=True)
    def pro(self):
        if self.session.state!="idle" or self.jobs.busy or self.pro_open:return
        self.pro_open=True;self.render_state(force=True)
        try:
            try:s=self.settings()
            except ValueError:s=None
            desktop.main(parent=self.root,output=self.session.root,initial=s)
        finally:self.pro_open=False;self.render_state(force=True)
    def destroy(self):
        for token in (self._after,self._refresh_after):
            if token is not None:
                try:self.root.after_cancel(token)
                except Exception:pass
        self.root.destroy()
    def close(self):
        if self.pro_open:return
        if self.session.state!="idle":
            self.closing=True;self.session.off();self.status.set("Closing after capture is safely stopped or saved…");self.render_state(force=True)
        else:self.destroy()

def main():
    import tkinter as tk
    if len(sys.argv)==3 and sys.argv[1]=="--self-test":
        # Packaging smoke: imports the audio backend, checks locked gates and Tk,
        # but does not enumerate or open any microphone.
        import sounddevice, scipy
        from . import gates
        if any((gates.PHYSICAL_RELEASE,gates.SECURE_IPC_RELEASE,gates.USB_CAPTURE_RELEASE)):raise RuntimeError("Release gate open")
        import tempfile,time
        with tempfile.TemporaryDirectory(prefix="q1-studio-smoke-") as d:
            root=tk.Tk();root.withdraw()
            def forbidden(*args):raise AssertionError("Physical input opened by packaging smoke")
            sess=Session(Path(d)/"captures",check=forbidden)
            app=Studio(root,session=sess,enumerate_inputs=lambda:{"devices":[]},prefs_path=Path(d)/"prefs.json")
            try:
                deadline=time.monotonic()+20
                root.update()
                while time.monotonic()<deadline and (app._refresh_after is not None or app.jobs.busy):
                    root.update();time.sleep(.02)
                app.demo()
                while time.monotonic()<deadline and sess.state!="idle":
                    root.update();time.sleep(.02)
                if sess.state!="idle" or app.last_path is None:raise RuntimeError("Studio demo did not produce a verified result")
                m,_=campaign.verify(app.last_path)
                if m["simulated"] is not True:raise RuntimeError("Demo provenance invalid")
            finally:
                if sess.worker is not None and sess.worker.is_alive():sess.cancel.set();sess.worker.join()
                app.destroy()
        Path(sys.argv[2]).write_text(f"Q1 {__version__}\nTk Studio, synthetic demo, SciPy, sounddevice imports and gate check passed. No microphone opened.\n",encoding="utf-8")
        return 0
    root=tk.Tk()
    Studio(root);root.mainloop();return 0

if __name__=="__main__":raise SystemExit(main())
