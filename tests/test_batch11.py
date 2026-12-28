"""Numerical fixtures and mocked input. No actual microphone or detector."""
import tempfile,unittest,sys,json,zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from q1 import acoustic,campaign
from q1.drivers.audio import _AudioDriver,AudioInput,AudioFile
from q1.drivers.base import Disconnected,Pulse

def capture(x,fs=48000,chunks=(2048,),profile="standard"):
    d=acoustic.ClickDetector(fs,**acoustic.PROFILES[profile]);out=[];i=0;j=0
    while i<len(x):
        b=x[i:i+chunks[j%len(chunks)]]
        out.extend(d.process(b,i));i+=len(b);j+=1
    out.extend(d.finish())
    return out,d.quality()

def tone(x,fs,t,dur,amp=.5,hz=3500):
    i=round(t*fs);k=np.arange(round(dur*fs));x[i:i+len(k)]+=amp*np.sin(2*np.pi*hz*k/fs)
    return i

def fixture(fs=48000):
    x=np.random.default_rng(5).normal(0,.002,fs*3)
    onsets=[tone(x,fs,.2,.003),tone(x,fs,1.7,.003),tone(x,fs,2.5,.003)]
    tone(x,fs,.7,.7);x[round(2.1*fs):round(2.103*fs)]=1
    return x,onsets

class DetectorV2(unittest.TestCase):
    def test_fragmentation_invariant(self):
        for fs in (16000,44100,48000,96000):
            with self.subTest(fs=fs):
                x,truth=fixture(fs);a,q=capture(x,fs)
                for chunks in ((513,2048,77,193),(16384,),(int(.02*fs),)):
                    self.assertEqual(capture(x,fs,chunks),(a,q))
                self.assertEqual(len(a),len(truth))
                self.assertTrue(all(abs(o-t)<=2 for (o,w),t in zip(a,truth)))
    def test_long_interference_not_divided(self):
        a,q=capture(fixture()[0]);self.assertEqual(q["rejected_long"],1)
        self.assertEqual(q["rejected_clipped"],1);self.assertEqual(len(a),3)
    def test_unfinished_pulse(self):
        fs=48000;x=np.zeros(fs);tone(x,fs,.99,.01)
        a,q=capture(x);self.assertFalse(a);self.assertEqual(q["rejected_boundary"],1)
    def test_final_partial_frame(self):
        fs=48000;x=np.random.default_rng(1).normal(0,.002,fs+600);t=tone(x,fs,1,.001)
        a,q=capture(x);self.assertEqual(len(a),1);self.assertLessEqual(abs(a[0][0]-t),2)
        self.assertEqual(q["samples"],len(x))
    def test_silence_and_startup(self):
        x=np.zeros(48001);a,q=capture(x)
        self.assertEqual(a,[]);self.assertEqual(q["zero_samples"],len(x));self.assertEqual(q["startup_samples"],960)
        self.assertEqual(acoustic.quality_alerts(q),["digital-silence"])
    def test_long_beep_profile(self):
        fs=48000;x=np.random.default_rng(4).normal(0,.002,fs);tone(x,fs,.2,.075,hz=1800)
        a,q=capture(x);self.assertEqual(len(a),0);self.assertEqual(q["rejected_long"],1)
        a,q=capture(x,profile="tone-beep");self.assertEqual(len(a),1);self.assertGreater(a[0][1]/fs,.05)
    def test_cooldown_does_not_create_late_onset(self):
        fs=48000;x=np.random.default_rng(1).normal(0,.002,fs)
        tone(x,fs,.1,.002);tone(x,fs,.104,.02)
        a,q=capture(x);self.assertEqual(len(a),1);self.assertEqual(q["rejected_gap"],1)
    def test_discontinuous_block(self):
        d=acoustic.ClickDetector(48000);d.process(np.zeros(10),0)
        for bad in (0,9,11):
            with self.assertRaisesRegex(ValueError,"discontinuous"):d.process(np.zeros(10),bad)
        self.assertEqual(d.received,10)
    def test_invalid_values(self):
        for b in (np.array([np.inf]),np.array([np.nan]),np.array([1.1]),np.array(["a"])):
            with self.assertRaises(ValueError):acoustic.ClickDetector(48000).process(b,0)
    def test_finish_idempotent(self):
        d=acoustic.ClickDetector(48000);d.process(np.zeros(100),0);d.finish();q=d.quality()
        self.assertEqual(d.finish(),[]);self.assertEqual(q,d.quality())
        with self.assertRaises(ValueError):d.process(np.zeros(10),100)
    def test_exact_limit_discards_overshoot(self):
        d=_AudioDriver();d.set_sample_limit(48001);d._setup(48000)
        x=np.zeros(50000);tone(x,48000,1.01,.003);d._feed(x)
        self.assertEqual(d.pos,48001);self.assertTrue(d.finished);self.assertFalse(any(isinstance(p,Pulse) for p in d.pending))
        self.assertEqual(d.det.quality()["samples"],48001)
    def test_identical_fake_not_authenticatable(self):
        x=np.zeros(48000);tone(x,48000,.2,.004)
        self.assertEqual(capture(x),capture(x.copy()));self.assertGreater(capture(x)[1]["accepted"],0)
    def test_pcm_uint8_silence(self):
        from scipy.io import wavfile
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"silence.wav";wavfile.write(p,16000,np.full(16007,128,np.uint8))
            a=AudioFile(str(p));a.open()
            with self.assertRaises(EOFError):
                while True:self.assertNotIsInstance(a.read(),Pulse)
            self.assertEqual(a.det.quality()["zero_samples"],16007);self.assertTrue(a.info.simulated)
    def test_unknown_profile(self):
        with self.assertRaises(ValueError):acoustic.settings("wrong")

class CampaignV2(unittest.TestCase):
    def setUp(self):self.tmp=tempfile.TemporaryDirectory();self.d=Path(self.tmp.name)
    def tearDown(self):self.tmp.cleanup()
    def rewrite(self,path,mutator):
        with zipfile.ZipFile(path) as z:data={n:z.read(n) for n in z.namelist()}
        mutator(data)
        data["SHA256SUMS.txt"]="".join(f"{campaign.sha(data[n])}  {n}\n" for n in sorted(set(data)-{"SHA256SUMS.txt"})).encode()
        p=self.d/"changed.zip"
        with zipfile.ZipFile(p,"w") as z:
            for n,b in data.items():z.writestr(n,b)
        return p
    def new(self,role="signal",profile="standard",seconds=2.123):
        p=self.d/(role+".zip");r=campaign.acquire(p,role,"Q1-test",seconds,16000,practice=True,profile=profile);return p,r
    def test_quality_and_exact_duration(self):
        p,r=self.new();m,s=campaign.verify(p)
        self.assertEqual(s,r);self.assertEqual(s["capture_quality"]["samples"],33968)
        self.assertEqual(s["capture_quality"]["accepted"],s["candidates"]);self.assertEqual(m["settings"]["profile"],"standard")
        self.assertEqual(s["physical_credit_bits"],0)
        with zipfile.ZipFile(p) as z:self.assertEqual(set(z.namelist()),campaign.FILES)
    def test_pair_profile_mismatch(self):
        a,_=self.new();b,_=self.new("control","sensitive")
        with self.assertRaisesRegex(ValueError,"settings"):campaign.compare(a,b)
    def test_rehashed_quality_count_mismatch(self):
        a,_=self.new()
        def change(data):
            s=json.loads(data["summary.json"]);s["capture_quality"]["samples"]-=1;data["summary.json"]=campaign.obj_bytes(s)
        with self.assertRaisesRegex(ValueError,"exposure"):campaign.verify(self.rewrite(a,change))
    def test_rehashed_profile_mismatch(self):
        a,_=self.new()
        def change(data):
            m=json.loads(data["metadata.json"]);m["settings"]=acoustic.settings("sensitive");data["metadata.json"]=campaign.obj_bytes(m)
        with self.assertRaisesRegex(ValueError,"profile header"):campaign.verify(self.rewrite(a,change))
    def test_rehashed_alert_mismatch(self):
        a,_=self.new()
        def change(data):
            s=json.loads(data["summary.json"]);s["quality_alerts"]=["fake"];data["summary.json"]=campaign.obj_bytes(s)
        with self.assertRaisesRegex(ValueError,"Summary mismatch"):campaign.verify(self.rewrite(a,change))
    def mock(self,fs,seconds=1.123,fail=False,malformed=False,stop_error=False):
        def query(dev,kind):return {"name":"MOCK microphone","hostapi":0}
        class Stream:
            def __init__(self,**kw):
                self.device=3;self.samplerate=fs;self.active=False;self.cb=kw["callback"];self.closed=False
            def start(self):
                self.active=True;x=np.random.default_rng(11).normal(0,.002,round(fs*seconds)+719).astype(np.float32)
                tone(x,fs,.3,.003);tone(x,fs,.8,.003)
                for i in range(0,len(x),2048):
                    v=x[i:i+2048,None];self.cb(v,len(v)-(1 if malformed else 0),None,fail)
            def stop(self):
                self.active=False
                if stop_error:raise RuntimeError("mock stop failure")
            def close(self):self.closed=True
        return SimpleNamespace(query_devices=query,InputStream=Stream)
    def test_mock_live_end_to_end(self):
        p=self.d/"mock.zip";q=[]
        with patch.dict(sys.modules,{"sounddevice":self.mock(16000)}):
            s=campaign.acquire(p,"signal","test",1.123,16000,device=3,telemetry=q.append)
        m,r=campaign.verify(p);self.assertEqual(s,r);self.assertEqual(s["candidates"],2)
        self.assertEqual(s["capture_quality"]["samples"],17968);self.assertEqual(m["input_device"]["index"],3)
        self.assertFalse(m["simulated"]);self.assertGreaterEqual(len(q),1);self.assertEqual(s["physical_credit_bits"],0)
    def test_callback_error_no_archive(self):
        for kw in (dict(fail=True),dict(malformed=True),dict(stop_error=True)):
            with self.subTest(kw=kw):
                p=self.d/"mock.zip"
                with patch.dict(sys.modules,{"sounddevice":self.mock(16000,**kw)}):
                    with self.assertRaises((Disconnected,ValueError,RuntimeError)):campaign.acquire(p,"signal","test",1.123,16000,device=3)
                self.assertFalse(p.exists())
    def test_stop_failure_closes_stream(self):
        with patch.dict(sys.modules,{"sounddevice":self.mock(16000,stop_error=True)}):
            d=AudioInput(device=3,samplerate=16000);d.open();stream=d.stream
            with self.assertRaises(RuntimeError):d.close()
            self.assertTrue(stream.closed);self.assertIsNone(d.stream)
if __name__=="__main__":unittest.main()
