import tempfile, threading, time, unittest, sys, os, zipfile
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from q1 import campaign, studio, gates, acoustic
from q1.drivers.base import Disconnected

class StudioTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        self.fs=16000;self.stop=threading.Event()
    def mock(self,seconds=2.6,fail=False,stop_error=False,changed=False):
        fs=self.fs;name="USB Microphone";stop=self.stop
        class Stream:
            def __init__(self,**kw):self.device=3;self.samplerate=fs;self.cb=kw["callback"];self.active=False
            def start(self):
                self.active=True;x=np.random.default_rng(41).normal(0,.001,round(fs*seconds)).astype(np.float32)
                for t in (.3,.8,1.3,1.8):
                    k=round(t*fs);n=50
                    if k+n<len(x):x[k:k+n]+=.65*np.sin(np.arange(n)*2*np.pi*3500/fs)*np.hanning(n)
                for i in range(0,len(x),2048):
                    v=x[i:i+2048,None];self.cb(v,len(v),SimpleNamespace(inputBufferAdcTime=1+i/fs),fail)
            def stop(self):
                self.active=False
                if stop_error:raise RuntimeError("stop failed")
            def close(self):self.active=False
        return SimpleNamespace(query_devices=lambda *_:{"name":"Other" if changed else name,"hostapi":0},InputStream=Stream)
    def acquire(self,**kw):
        path=self.root/"capture.zip"
        def progress(n,t):
            if n>=self.fs:self.stop.set()
        # Stop on an accepted later event (read loop may complete fast in synthetic fixture).
        class Observer(studio.LiveMeter):
            def on_candidate(ob,x,fs,t,w,feature):
                if t>=fs: self.stop.set()
        options=dict(stop=self.stop,observer=Observer(self.fs),profile=acoustic.ADVANCED)
        options.update(kw)
        with patch.dict(sys.modules,{"sounddevice":self.mock()}):
            campaign.acquire(path,"signal","test",60,self.fs,device=3,**options)
        return path
    def test_controlled_stop_uses_exposure_samples(self):
        p=self.acquire();m,s=campaign.verify(p)
        self.assertEqual(m["capture_plan"]["ended_by"],"operator-stop")
        self.assertGreaterEqual(m["exposure_samples"],self.fs);self.assertLess(m["exposure_samples"],60*self.fs)
        self.assertEqual(s["capture_quality"]["samples"],m["exposure_samples"])
        self.assertEqual(s["physical_credit_bits"],0)
        with zipfile.ZipFile(p) as z:self.assertEqual(set(z.namelist()),campaign.ADVANCED_FILES)
    def test_early_stop_not_fixed_pair(self):
        p=self.acquire()
        with self.assertRaisesRegex(ValueError,"exploratory"):campaign.compare(p,p)
    def test_planned_limit(self):
        p=self.root/"fixed.zip"
        with patch.dict(sys.modules,{"sounddevice":self.mock()}):
            campaign.acquire(p,"signal","test",1.1,self.fs,device=3,stop=self.stop)
        m,s=campaign.verify(p)
        self.assertEqual(m["capture_plan"]["ended_by"],"planned-limit");self.assertEqual(m["exposure_samples"],17600)
    def test_stop_before_open(self):
        self.stop.set();p=self.root/"empty.zip"
        with patch("q1.campaign.AudioInput.open",side_effect=AssertionError("Opened")):
            with self.assertRaises(InterruptedError):campaign.acquire(p,"signal","test",60,self.fs,stop=self.stop)
        self.assertFalse(p.exists())
    def test_stop_under_one_second(self):
        p=self.root/"short.zip"
        class Observer(studio.LiveMeter):
            def on_candidate(ob,*args):self.stop.set()
        with patch.dict(sys.modules,{"sounddevice":self.mock()}):
            with self.assertRaises(InterruptedError):campaign.acquire(p,"signal","test",60,self.fs,device=3,stop=self.stop,observer=Observer(self.fs))
        self.assertFalse(p.exists())
    def test_no_archive_on_overflow(self):
        p=self.root/"fail.zip"
        with patch.dict(sys.modules,{"sounddevice":self.mock(fail=True)}):
            with self.assertRaises((Disconnected,ValueError)):campaign.acquire(p,"signal","test",60,self.fs,device=3,stop=self.stop)
        self.assertFalse(p.exists())
    def test_close_error_no_archive(self):
        p=self.root/"fail.zip"
        with patch.dict(sys.modules,{"sounddevice":self.mock(stop_error=True)}):
            with self.assertRaises(RuntimeError):campaign.acquire(p,"signal","test",1.1,self.fs,device=3,stop=self.stop)
        self.assertFalse(p.exists())
    def test_input_mismatch_no_archive(self):
        p=self.root/"fail.zip"
        with patch.dict(sys.modules,{"sounddevice":self.mock(changed=True)}):
            with self.assertRaisesRegex(ValueError,"identity changed"):campaign.acquire(p,"signal","test",1.1,self.fs,device=3,stop=self.stop,expected_input={"name":"USB Microphone"})
        self.assertFalse(p.exists())
    def test_practice_stop_forbidden(self):
        with self.assertRaises(ValueError):campaign.acquire(self.root/"fake.zip","signal","test",1,self.fs,practice=True,stop=self.stop)
    def test_meter_no_mutation_or_raw(self):
        m=studio.LiveMeter(self.fs);v=np.random.default_rng(123).normal(size=320);before=v.copy()
        for k in range(300):m.on_frame(v,self.fs,k*320)
        self.assertTrue(np.array_equal(v,before));self.assertEqual(len(m.frames),20);self.assertEqual(len(m.bands),20)
        self.assertAlmostEqual(sum(m.telemetry()),1.0);self.assertEqual(len(m.telemetry()),7)
    def test_input_suggestion(self):
        devices=[dict(index=0,name="Stereo Mix",hostapi_name="WASAPI"),dict(index=1,name="Internal Mic",hostapi_name="WASAPI"),dict(index=2,name="USB Mic",hostapi_name="MME"),dict(index=3,name="USB Mic",hostapi_name="Windows WASAPI")]
        self.assertEqual(studio.suggested_input(studio.input_choices(devices))["index"],3)
    def test_invalid_settings(self):
        for s in (studio.Settings(-1,"a",0),studio.Settings(3,"Stereo Mix",0),studio.Settings(3,"USB",0,seconds=2),studio.Settings(3,"USB",0,rate=1000)):
            with self.assertRaises(ValueError):s.validate()
    def test_no_implicit_permission(self):
        s=studio.Session(self.root,check=lambda *a:self.fail("accessed"))
        with self.assertRaises(ValueError):s.start(studio.Settings(3,"USB",0),False)
        self.assertEqual(s.state,"idle")
    def test_session_stop_during_preflight(self):
        entered=threading.Event();release=threading.Event()
        def check(s):entered.set();release.wait(3)
        sess=studio.Session(self.root,check=check,acquire=lambda *a,**kw:self.fail("opened"))
        sess.start(studio.Settings(3,"USB",0),True)
        self.assertTrue(entered.wait(2));self.assertTrue(sess.off());release.set();sess.worker.join(3)
        r=sess.poll();self.assertEqual(r[0],"error");self.assertEqual(sess.state,"idle");self.assertFalse(list(self.root.iterdir()))
    def test_session_busy_and_failure_recovery(self):
        def bad(s):raise RuntimeError("device unavailable")
        sess=studio.Session(self.root,check=bad);s=studio.Settings(3,"USB",0)
        for i in range(2):
            sess.start(s,True)
            with self.assertRaises(RuntimeError):sess.start(s,True)
            sess.worker.join(3);self.assertEqual(sess.poll()[0],"error")
        self.assertEqual(sess.state,"idle")
    def test_session_successful_stop_and_reopen(self):
        sess=studio.Session(self.root,check=lambda s:True)
        settings=studio.Settings(3,"USB Microphone",0,rate=self.fs,seconds=60)
        with patch.dict(sys.modules,{"sounddevice":self.mock()}):
            for i in range(2):
                sess.start(settings,True)
                deadline=time.monotonic()+4
                while sess.snapshot().get("samples",0)<self.fs and time.monotonic()<deadline:
                    time.sleep(.025)
                self.assertGreaterEqual(sess.snapshot()["samples"],self.fs)
                self.assertTrue(sess.off());sess.worker.join(4)
                self.assertFalse(sess.worker.is_alive());r=sess.poll()
                self.assertEqual(r[0],"saved");self.assertEqual(sess.state,"idle")
                self.assertEqual(campaign.verify(r[1]/"signal.zip")[0]["capture_plan"]["ended_by"],"operator-stop")
        self.assertEqual(len(list(self.root.glob("*/signal.zip"))),2)
    def test_input_settings_host_recheck(self):
        s=studio.Settings(3,"USB mic",0)
        from unittest.mock import Mock
        probe=Mock()
        with patch.dict(sys.modules,{"sounddevice":SimpleNamespace(query_devices=lambda *a:{"name":"USB mic","hostapi":0},check_input_settings=probe)}):
            self.assertTrue(studio.check_input(s));probe.assert_called_once_with(device=3,channels=1,dtype="float32",samplerate=48000)
        with patch.dict(sys.modules,{"sounddevice":SimpleNamespace(query_devices=lambda *a:{"name":"Other","hostapi":0},check_input_settings=probe)}):
            with self.assertRaises(ValueError):studio.check_input(s)
    def test_gates(self):
        self.assertFalse(any((gates.PHYSICAL_RELEASE,gates.SECURE_IPC_RELEASE,gates.USB_CAPTURE_RELEASE)))
    @unittest.skipUnless(os.name=="nt" or os.environ.get("DISPLAY"),"Native GUI display unavailable")
    def test_tk_assembly_and_device_selection(self):
        import tkinter as tk
        root=tk.Tk()
        try:
            app=studio.Studio(root,session=studio.Session(self.root),enumerate_inputs=lambda:{"devices":[dict(index=3,name="USB Mic",hostapi=0,hostapi_name="WASAPI")]},prefs_path=self.root/"prefs.json")
            app.refresh();deadline=time.monotonic()+5
            while app.jobs.busy and time.monotonic()<deadline:root.update();time.sleep(.02)
            root.update_idletasks();self.assertEqual(app.settings().device,3)
            self.assertEqual(app.session.state,"idle");self.assertEqual(app.toggle["text"],"▶  ON")
            app.paint_bands()
        finally:root.destroy()

if __name__=="__main__":unittest.main()
