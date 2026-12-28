import os,sys,tempfile,time,threading,unittest,zipfile,struct
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch,Mock
import numpy as np
from q1 import campaign,studio,studio_prefs,storage,publication,gates
from q1.drivers.audio import AudioInput
from q1.drivers.base import Disconnected

class Batch17(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
    def practice(self,name="p.zip"):
        p=self.root/name;campaign.acquire(p,"signal","test",1.1,16000,practice=True);return p
    def rewrite(self,p,fn,name="tampered.zip"):
        with zipfile.ZipFile(p) as z:data={n:z.read(n) for n in z.namelist()}
        fn(data)
        data["SHA256SUMS.txt"]="".join(f"{campaign.sha(data[n])}  {n}\n" for n in sorted(data.keys()-{"SHA256SUMS.txt"})).encode()
        target=self.root/name
        with zipfile.ZipFile(target,"w",zipfile.ZIP_DEFLATED) as z:
            for n,b in data.items():z.writestr(n,b)
        return target
    def test_run_directory_unique_at_frozen_clock(self):
        from q1 import desktop
        import datetime
        instant=datetime.datetime(2026,1,1,tzinfo=datetime.timezone.utc)
        with patch("q1.publication.datetime.datetime") as clock:
            clock.now.return_value=instant
            dirs=[desktop.new_run(self.root) for _ in range(32)]
        self.assertEqual(len(set(dirs)),32)
        self.assertTrue(all(d.is_dir() and d.name.startswith("20260101T000000000000Z-") for d in dirs))
        (dirs[0]/"preserve").write_bytes(b"existing")
        self.assertEqual((dirs[0]/"preserve").read_bytes(),b"existing")
    def test_atomic_publication_no_overwrite(self):
        stage=self.root/"stage";stage.write_bytes(b"new")
        out=self.root/"out";out.write_bytes(b"existing")
        with self.assertRaises(FileExistsError):publication.publish(stage,out)
        self.assertEqual(out.read_bytes(),b"existing");self.assertEqual(stage.read_bytes(),b"new")
    def test_atomic_publication_complete(self):
        stage=self.root/"stage";stage.write_bytes(b"complete"*10000);out=self.root/"out"
        publication.publish(stage,out);self.assertEqual(out.read_bytes(),b"complete"*10000)
    def test_atomic_publication_cancel(self):
        stage=self.root/"stage";stage.write_bytes(b"new");out=self.root/"out";f=threading.Event();f.set()
        with self.assertRaises(InterruptedError):publication.publish(stage,out,f)
        self.assertFalse(out.exists())
    def test_atomic_publication_failure(self):
        stage=self.root/"s";stage.write_bytes(b"new");out=self.root/"o"
        target="q1.publication.os.rename" if os.name=="nt" else "q1.publication.os.link"
        with patch(target,side_effect=OSError("disk error")):
            with self.assertRaises(OSError):publication.publish(stage,out)
        self.assertFalse(out.exists())
    def test_campaign_publication_error_leaves_no_final(self):
        p=self.root/"bad.zip"
        with patch("q1.campaign.publication.publish",side_effect=OSError("full disk")):
            with self.assertRaises(OSError):campaign.acquire(p,"signal","test",1,16000,practice=True)
        self.assertFalse(p.exists());self.assertEqual(list(self.root.iterdir()),[])
    def test_phase_and_practice_telemetry(self):
        progress=[];quality=[];phase=[]
        p=self.root/"p.zip";campaign.acquire(p,"signal","test",1.1,16000,practice=True,progress=lambda n,t:progress.append((n,t)),telemetry=quality.append,phase=phase.append)
        self.assertEqual(phase,["listening","saving"]);self.assertEqual(progress[-1],(17600,17600));self.assertEqual(quality[-1]["samples"],17600)
    def test_canonical_manifest_no_platform_newlines(self):
        # A Windows text writer translates LF to CRLF. The archive requires
        # exact portable bytes and must never use write_text for its manifest.
        orig=Path.write_text
        def forbid_manifest_text(path,*args,**kwargs):
            if path.name=="SHA256SUMS.txt":raise AssertionError("Manifest must be binary")
            return orig(path,*args,**kwargs)
        with patch.object(Path,"write_text",forbid_manifest_text):
            p=self.practice()
        with zipfile.ZipFile(p) as z:
            data={n:z.read(n) for n in z.namelist()}
        manifest=data["SHA256SUMS.txt"]
        self.assertNotIn(b"\r",manifest)
        self.assertEqual(manifest,b"".join((campaign.sha(data[n])+"  "+n+"\n").encode("ascii") for n in sorted(data.keys()-{"SHA256SUMS.txt"})))
        data["SHA256SUMS.txt"]=manifest.replace(b"\n",b"\r\n")
        dest=self.root/"crlf.zip"
        with zipfile.ZipFile(dest,"w") as z:
            for n,b in data.items():z.writestr(n,b)
        with self.assertRaisesRegex(ValueError,"SHA256 mismatch"):campaign.verify(dest)
    def test_metadata_binding_tamper(self):
        p=self.practice()
        def edit(data):
            m=campaign.strict_json(data["metadata.json"]);m["input_device"]={"index":4,"name":"fake","hostapi":0,"sample_rate_hz":16000,"channels":1}
            data["metadata.json"]=campaign.obj_bytes(m)
        with self.assertRaisesRegex(ValueError,"binding mismatch"):campaign.verify(self.rewrite(p,edit))
    def test_metadata_credit_bool_rejected(self):
        p=self.practice()
        def edit(data):
            m=campaign.strict_json(data["metadata.json"]);m["physical_credit_bits"]=False;data["metadata.json"]=campaign.obj_bytes(m)
        with self.assertRaises(ValueError):campaign.verify(self.rewrite(p,edit))
    def test_event_header_duplicate_rejected(self):
        p=self.root/"dup.q1ev";j=b'{"clock_frequency_hz":16000,"clock_frequency_hz":16000}'
        p.write_bytes(b"Q1EV"+struct.pack("<HI",1,len(j))+j)
        with self.assertRaises(ValueError):storage.read_events(str(p))
    def test_event_header_nonfinite_rejected(self):
        p=self.root/"bad.q1ev";j=b'{"clock_frequency_hz":16000,"x":Infinity}'
        p.write_bytes(b"Q1EV"+struct.pack("<HI",1,len(j))+j)
        with self.assertRaises(ValueError):storage.read_events(str(p))
    def test_event_cap(self):
        from q1.events import Event
        p=self.root/"e.q1ev";w=storage.BinaryWriter(str(p),{"clock_frequency_hz":16000})
        w.write(Event(0,1,-1,16000,"mock","audio-sample-clock",0,2));w.close();w.close()
        with self.assertRaisesRegex(ValueError,"count"):storage.read_events(str(p),max_events=0)
    def test_writer_flush_error_closes_file(self):
        p=self.root/"e.q1ev";w=storage.BinaryWriter(str(p),{"clock_frequency_hz":16000})
        with patch.object(w,"_flush",side_effect=OSError("disk")):
            with self.assertRaises(OSError):w.close()
        self.assertTrue(w.f.closed)
    def test_identity_before_stream_creation(self):
        d=AudioInput(device=3,samplerate=16000)
        d.expected_input=dict(index=3,name="USB microphone",hostapi=0,sample_rate_hz=16000,channels=1)
        sd=SimpleNamespace(query_devices=lambda *a:{"name":"Changed","hostapi":0},InputStream=Mock(side_effect=AssertionError("stream created")))
        with patch.dict(sys.modules,{"sounddevice":sd}):
            with self.assertRaisesRegex(ValueError,"identity changed"):d.open()
        sd.InputStream.assert_not_called()
    def fake_sd(self,start_cb=None,changed=False):
        stream=SimpleNamespace(samplerate=16000,device=3,active=False,start=Mock(),stop=Mock(),close=Mock())
        def create(**kw):
            stream.callback=kw["callback"]
            def start():
                stream.active=True
                if start_cb:start_cb(stream.callback)
            stream.start.side_effect=start
            return stream
        n=[0]
        def query(*args):
            n[0]+=1
            return {"name":"Different" if changed and n[0]>1 else "USB microphone","hostapi":0}
        return SimpleNamespace(query_devices=query,InputStream=create),stream
    def test_identity_change_before_start_never_starts(self):
        sd,stream=self.fake_sd(changed=True)
        d=AudioInput(device=3,samplerate=16000)
        with patch.dict(sys.modules,{"sounddevice":sd}):
            with self.assertRaises(Disconnected):d.open()
        stream.start.assert_not_called();stream.close.assert_called_once()
    def test_cancel_between_creation_and_start(self):
        sd,stream=self.fake_sd();d=AudioInput(device=3,samplerate=16000);d.cancel_open=threading.Event();d.cancel_open.set()
        with patch.dict(sys.modules,{"sounddevice":sd}):
            with self.assertRaises(InterruptedError):d.open()
        stream.start.assert_not_called();stream.close.assert_called_once()
    def test_callback_exception_fail_closed(self):
        class Malformed:
            def __len__(self):raise RuntimeError("bad callback")
        sd,stream=self.fake_sd(lambda cb:cb(Malformed(),1,None,False))
        with patch.dict(sys.modules,{"sounddevice":sd}):
            d=AudioInput(device=3,samplerate=16000);d.open()
            with self.assertRaises(Disconnected):d.read()
            d.close()
        self.assertTrue(d.q_overflow)
    def test_close_drains_raw_queue(self):
        sd,stream=self.fake_sd(lambda cb:cb(np.zeros((16,1),np.float32),16,None,False))
        with patch.dict(sys.modules,{"sounddevice":sd}):
            d=AudioInput(device=3,samplerate=16000);d.open();self.assertEqual(d.q.qsize(),1);d.close();self.assertEqual(d.q.qsize(),0)
    def test_preferences_roundtrip_and_no_consent(self):
        p=self.root/"p.json";v=dict(studio_prefs.DEFAULTS,rate=96000,device=["My USB","WASAPI"],output=str(self.root))
        studio_prefs.save(v,p);actual,w=studio_prefs.load(p);self.assertEqual(actual,v);self.assertIsNone(w)
        with self.assertRaises(ValueError):studio_prefs.save(dict(v,confirmed=True),p)
    def test_preferences_corrupt_fallback(self):
        p=self.root/"p.json";p.write_text('{"bad":true}')
        actual,w=studio_prefs.load(p);self.assertEqual(actual,studio_prefs.DEFAULTS);self.assertIsNotNone(w)
    def test_preferences_ambiguous_and_index_change(self):
        key=["USB microphone","WASAPI"]
        a=dict(name=key[0],hostapi_name=key[1],hostapi=3,index=9);b=dict(a,index=11)
        self.assertEqual(studio_prefs.restore_index([a],key),0)
        self.assertIsNone(studio_prefs.restore_index([a,b],key));self.assertIsNone(studio_prefs.restore_index([],key))
    def test_preferences_atomic_write(self):
        p=self.root/"p.json";studio_prefs.save(studio_prefs.DEFAULTS,p)
        prev=p.read_bytes()
        with patch("q1.studio_prefs.os.replace",side_effect=OSError("replace failed")):
            with self.assertRaises(OSError):studio_prefs.save(dict(studio_prefs.DEFAULTS,rate=96000),p)
        self.assertEqual(p.read_bytes(),prev);self.assertEqual(list(self.root.iterdir()),[p])
    def test_demo_no_hardware_and_correct_provenance(self):
        def deny(*a):raise AssertionError("opened hardware")
        sess=studio.Session(self.root,check=deny)
        with patch("q1.campaign.AudioInput.open",side_effect=AssertionError("opened hardware")):
            sess.start_demo();sess.worker.join(10)
            self.assertFalse(sess.worker.is_alive())
            r=sess.poll();self.assertEqual(r[0],"saved");self.assertTrue(r[2]["simulated"]);self.assertEqual(r[2]["physical_credit_bits"],0)
            self.assertTrue(r[1].name.startswith("SIMULATED-"));self.assertEqual(sess.state,"idle")
    def test_saving_state_prevents_misleading_stop(self):
        entered=threading.Event();release=threading.Event()
        def acquire(*a,**kw):
            kw["phase"]("saving");entered.set();release.wait(3);raise OSError("test")
        sess=studio.Session(self.root,check=lambda s:True,acquire=acquire)
        sess.start(studio.Settings(3,"USB",0),True)
        self.assertTrue(entered.wait(2));sess.poll();self.assertEqual(sess.state,"saving")
        self.assertFalse(sess.discard());self.assertFalse(sess.off());release.set();sess.worker.join(3);self.assertEqual(sess.poll()[0],"error")
    def test_background_query_success_failure(self):
        b=studio.BackgroundJob()
        for expected,fn in ((True,lambda:7),(False,lambda:1/0)):
            b.start("query",fn);b.thread.join(2);r=b.poll();self.assertEqual(r[0],"query");self.assertEqual(r[1],expected);self.assertFalse(b.busy)
    def test_background_query_exclusion(self):
        b=studio.BackgroundJob();e=threading.Event();b.start("query",lambda:e.wait(2))
        with self.assertRaises(RuntimeError):b.start("query",lambda:None)
        e.set();b.thread.join(3);self.assertTrue(b.poll()[1])
    def test_multi_session_operator_stop_suppresses_inference(self):
        from q1 import scientific
        from q1.events import Event
        base=dict(setup_id="test",detector="SOEKS-F4",sample_rate_hz=16000,input_identity="mic",provenance="unverified-acoustic-candidates",role="signal",settings={},input_device=None,exposure_samples=16000,exposure_s=1.0)
        ev1=[Event(i,1000+i*100,-1 if i==0 else 100,16000,"mock","audio-sample-clock",0,10) for i in range(20)]
        ev2=[Event(i,1100+i*110,-1 if i==0 else 110,16000,"mock","audio-sample-clock",0,10) for i in range(20)]
        a=dict(base,capture_id="a",capture_plan={"ended_by":"operator-stop"});b=dict(base,capture_id="b")
        with patch("q1.scientific.campaign.load_verified",side_effect=[(a,dict(exposure_s=1,candidate_rate_per_min=1200),ev1,"a"),(b,dict(exposure_s=1,candidate_rate_per_min=1200),ev2,"b")]):
            r=scientific.multi_session(["a","b"])
        self.assertEqual(r["operator_stopped_sessions"],1);self.assertIsNone(r["exploratory_p"]);self.assertEqual(r["candidates"],40)
    def test_no_gate_changes(self):
        self.assertFalse(any((gates.PHYSICAL_RELEASE,gates.SECURE_IPC_RELEASE,gates.USB_CAPTURE_RELEASE)))

if __name__=="__main__":unittest.main()
