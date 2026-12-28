"""Acoustic intelligence numerical and mocked acquisition tests (no physical hardware)."""
import contextlib,io,json,math,sys,tempfile,threading,unittest,zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from q1 import acoustic,campaign,dual,intelligence,recovery_cli
from q1.desktop import Controller

def pulse(fs=48000,f=3500,width=.004,amp=.4):
    k=np.arange(round(width*fs))
    return amp*np.sin(2*np.pi*f*k/fs)*np.exp(-k/(len(k)/5))

class ShapeTests(unittest.TestCase):
    def test_rates_gain_and_shift(self):
        for fs in (48000,96000,192000):
            x=pulse(fs);a=intelligence.shape(x,fs)
            b=intelligence.shape(.4*x+.13,fs)
            self.assertGreater(intelligence.similarity(a,b,fs),.999)
            self.assertGreater(intelligence.similarity(a,np.roll(a,round(fs*.00025)),fs),.98)
    def test_unrelated_frequency(self):
        fs=48000;a=intelligence.shape(pulse(fs),fs);b=intelligence.shape(pulse(fs,1000),fs)
        self.assertLess(intelligence.similarity(a,b,fs),intelligence.THRESHOLD)
    def test_width_gate(self):
        fs=48000;x=intelligence.shape(pulse(fs),fs)
        s,w,ok=intelligence.score(x,192,x,800,fs);self.assertGreater(s,.99);self.assertFalse(w);self.assertFalse(ok)
    def test_insufficient_shape(self):
        self.assertIsNone(intelligence.shape(np.zeros(100),48000));self.assertIsNone(intelligence.shape(np.ones(4),48000))
    def test_training_holdout(self):
        fs=48000;t=intelligence.Trainer(fs);x=pulse(fs)
        for i in range(20):t.on_candidate(x,fs,i*fs,len(x),{})
        ref,m=t.build();self.assertIsNotNone(ref);self.assertEqual(m["heldout_compatible_fraction"],1)
        saved=[a for _,_,a in t.examples];t.clear()
        self.assertTrue(all(not np.any(x) for x in saved));self.assertEqual(t.examples,[])
        ref[0].fill(0)
    def test_unstable_holdout(self):
        fs=48000;t=intelligence.Trainer(fs)
        for i in range(20):
            x=pulse(fs,3500 if i<10 else 1000);t.on_candidate(x,fs,i*fs,len(x),{})
        ref,m=t.build();self.assertIsNone(ref);self.assertEqual(m["status"],"unstable-reference");t.clear()
    def test_reference_cap(self):
        fs=16000;t=intelligence.Trainer(fs);x=pulse(fs)
        for i in range(80):t.on_candidate(x,fs,i*fs,len(x),{})
        self.assertEqual(len(t.examples),64);self.assertEqual(t.total_candidates,80);t.clear()

class GainTests(unittest.TestCase):
    def run_monitor(self,x,fs=48000,candidate=None):
        m=intelligence.GainMonitor(fs);n=round(fs*.02)
        for i in range(0,len(x),n):m.on_frame(x[i:i+n],fs,i)
        if candidate is not None:m.on_candidate(candidate,fs,0,len(candidate),{})
        return m,m.report()
    def test_silence(self):
        m,r=self.run_monitor(np.zeros(960));self.assertEqual(r["gain_advice"],"digital-silence-check-microphone")
        self.assertIsNone(r["suggested_manual_gain_change_db"])
    def test_clip(self):
        x=np.zeros(960);x[:10]=1
        m,r=self.run_monitor(x);self.assertEqual(r["clipped_samples"],10);self.assertEqual(r["suggested_manual_gain_change_db"],-6)
    def test_quiet_gain_advice(self):
        m,r=self.run_monitor(np.random.default_rng(1).normal(0,.002,48000),candidate=pulse(amp=.02))
        self.assertEqual(r["suggested_manual_gain_change_db"],3)
    def test_no_event_no_gain_raise(self):
        m,r=self.run_monitor(np.random.default_rng(1).normal(0,.002,48000))
        self.assertIsNone(r["suggested_manual_gain_change_db"]);self.assertIn("no-candidates",r["gain_advice"])
    def test_low_frequency_hint(self):
        fs=48000;x=.05*np.sin(2*np.pi*100*np.arange(fs)/fs)
        m,r=self.run_monitor(x);self.assertEqual(r["noise_hint"],"low-frequency-dominant")
        self.assertAlmostEqual(sum(m.telemetry()),1,places=7)
    def test_discontinuity(self):
        m=intelligence.GainMonitor(48000)
        with self.assertRaises(ValueError):m.on_frame(np.ones(960),48000,1)

class DualTests(unittest.TestCase):
    def fixture(self,fs=48000):
        rng=np.random.default_rng(5);a=np.cumsum(.01+rng.exponential(.5,300));a=a[a<119.8];b=1.00012*a+.073
        return np.rint(a*fs).astype(int),np.rint(b*fs).astype(int),fs,120*fs
    def test_offset_drift_and_holdout(self):
        a,b,fs,n=self.fixture();r=dual.correlate(a,b,fs,n)
        self.assertEqual(r["status"],"exploratory-coincidence")
        self.assertAlmostEqual(r["offset_s"],.073,places=3);self.assertAlmostEqual(r["relative_rate_ppm"],120,delta=3)
        self.assertEqual(r["holdout"]["matched"],r["holdout"]["a_candidates"])
        self.assertGreater(r["holdout_b_start_s"],r["training_end_s"]+dual.MAX_OFFSET_S)
    def test_unrelated_inputs(self):
        a,b,fs,n=self.fixture();rng=np.random.default_rng(7)
        b=np.cumsum(.01+rng.exponential(.5,300));b=np.rint(b[b<120]*fs).astype(int)
        self.assertNotEqual(dual.correlate(a,b,fs,n)["status"],"exploratory-coincidence")
    def test_holdout_mismatch(self):
        a,b,fs,n=self.fixture();rng=np.random.default_rng(7)
        b=b[b<50*fs];late=np.cumsum(.01+rng.exponential(.5,180))+52
        b=np.concatenate((b,np.rint(late[late<120]*fs).astype(int)))
        self.assertEqual(dual.correlate(a,b,fs,n)["status"],"review-holdout-mismatch")
    def test_ambiguous_grid(self):
        fs=48000;a=np.arange(1,119,.4);b=a+.07
        r=dual.correlate(np.rint(a*fs).astype(int),np.rint(b*fs).astype(int),fs,120*fs)
        self.assertEqual(r["status"],"ambiguous-training")
    def test_one_to_one(self):
        p=dual.pairs(np.array([1.,1.001,2.]),np.array([1.,2.]))
        self.assertEqual(len(p),2);self.assertEqual(len({j for i,j,e in p}),2)
    def test_sparse_invalid(self):
        self.assertEqual(dual.correlate([],[],48000,48000)["status"],"insufficient-training")
        with self.assertRaises(ValueError):dual.correlate([2,1],[],48000,48000)

class ArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory();cls.d=Path(cls.tmp.name)
        cls.g=cls.d/"gain.zip";cls.w=cls.d/"wave.zip";cls.z=cls.d/"dual.zip"
        intelligence.microphone_check(cls.g,"lab",15,16000,practice=True)
        intelligence.waveform_session(cls.w,"lab",60,16000,practice=True)
        dual.capture(cls.z,"signal","lab",60,16000,practice=True)
    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()
    def mutate(self,path,change,name):
        with zipfile.ZipFile(path) as z:data={n:z.read(n) for n in z.namelist()}
        r=json.loads(data["report.json"]);change(r);data["report.json"]=campaign.obj_bytes(r)
        data["SHA256SUMS.txt"]="".join(f"{campaign.sha(data[n])}  {n}\n" for n in sorted(set(data)-{"SHA256SUMS.txt"})).encode()
        p=self.d/name
        with zipfile.ZipFile(p,"w") as z:
            for n,b in data.items():z.writestr(n,b)
        return p
    def test_gain_envelope(self):
        r=intelligence.verify(self.g);self.assertEqual(r["schema"],"q1-intelligence-gain-1")
        self.assertEqual(r["capture"]["provenance"],"synthetic-practice")
        with zipfile.ZipFile(self.g) as z:self.assertEqual(set(z.namelist()),{"capture.zip","report.json","SHA256SUMS.txt"})
    def test_waveform_envelope(self):
        r=intelligence.verify(self.w);self.assertEqual(r["status"],"exploratory-pilot-compatible")
        self.assertGreaterEqual(r["pilot"]["compatible_fraction"],.8);self.assertEqual(r["physical_credit_bits"],0)
        with zipfile.ZipFile(self.w) as z:self.assertEqual(set(z.namelist()),{"reference.zip","control.zip","pilot.zip","report.json","SHA256SUMS.txt"})
        self.assertNotIn("template",r["reference"]);self.assertNotIn("waveform",r["reference"])
    def test_dual_envelope(self):
        r=intelligence.verify(self.z);self.assertEqual(r["mode"],"synthetic-paired");self.assertEqual(r["alignment"]["status"],"exploratory-coincidence")
    def test_rehashed_bad_gain(self):
        p=self.mutate(self.g,lambda r:r["capture"]["microphone_quality"].update(gain_advice="fake"),"tamper-gain.zip")
        with self.assertRaisesRegex(ValueError,"recommendation"):intelligence.verify(p)
    def test_unknown_reference_fields_rejected(self):
        p=self.mutate(self.w,lambda r:r["reference"].update(template=[0,1]),"unknown-reference.zip")
        with self.assertRaisesRegex(ValueError,"reference fields"):intelligence.verify(p)
    def test_rehashed_bad_score(self):
        p=self.mutate(self.w,lambda r:r["pilot"]["rows"][0].update(onset=-1),"tamper-score.zip")
        with self.assertRaisesRegex(ValueError,"score/event"):intelligence.verify(p)
    def test_rehashed_bad_dual(self):
        p=self.mutate(self.z,lambda r:r["alignment"].update(relative_rate_ppm=0),"tamper-dual.zip")
        with self.assertRaisesRegex(ValueError,"alignment report"):intelligence.verify(p)
    def test_sparse_reference(self):
        p=self.d/"sparse.zip";r=intelligence.waveform_session(p,"lab",1,16000,practice=True)
        self.assertEqual(r["status"],"inconclusive-reference");self.assertEqual(set(r["captures"]),{"reference"})
    def test_cancel_preserves_no_complete(self):
        p=self.d/"cancel.zip";c=threading.Event();c.set()
        with self.assertRaises(InterruptedError):intelligence.microphone_check(p,"lab",15,16000,practice=True,cancel=c)
        self.assertFalse(p.exists())
    def test_cli_and_controller_consent(self):
        p=self.d/"noconsent.zip"
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(recovery_cli.main(["mic-quality","--out",str(p),"--setup","lab","--device","0"]),1)
            self.assertEqual(recovery_cli.main(["dual-capture","--out",str(p),"--setup","lab","--devices","0","1"]),1)
        with self.assertRaises(ValueError):Controller(self.d).mic_quality("lab",16000,0,False)
        self.assertFalse(p.exists())
    def test_synthetic_fixture_refused_in_live(self):
        with self.assertRaisesRegex(ValueError,"synthetic-only"):
            campaign.acquire(self.d/"bad-live.zip","signal","lab",1,16000,practice_waveform=np.zeros(16000))
    def test_mock_live_dual_and_overflow(self):
        fs=16000
        def fake(fail=False):
            streams=[]
            def query(dev,kind):return dict(name="MOCK USB "+str(dev),hostapi=0)
            class Stream:
                def __init__(self,**kw):
                    self.device=kw["device"];self.samplerate=fs;self.cb=kw["callback"];self.active=False;self.closed=False;streams.append(self)
                def start(self):
                    self.active=True;x=np.random.default_rng(self.device).normal(0,.002,fs+300).astype(np.float32)
                    for i in range(0,len(x),2048):
                        v=x[i:i+2048,None];self.cb(v,len(v),SimpleNamespace(inputBufferAdcTime=1+i/fs),fail and self.device==1)
                def stop(self):self.active=False
                def close(self):self.closed=True
            return SimpleNamespace(query_devices=query,InputStream=Stream),streams
        module,streams=fake();p=self.d/"mockdual.zip"
        with patch.dict(sys.modules,{"sounddevice":module}):r=dual.capture(p,"signal","lab",1,fs,devices=(0,1),confirmed=True)
        self.assertEqual(r["captures"]["mic-a"]["exposure_samples"],fs);self.assertEqual(r["captures"]["mic-b"]["input_device"]["index"],1)
        self.assertTrue(all(s.closed for s in streams));self.assertEqual(r["mode"],"concurrent-independent-streams")
        module,streams=fake(True);p=self.d/"faileddual.zip"
        with patch.dict(sys.modules,{"sounddevice":module}):
            with self.assertRaises(Exception):dual.capture(p,"signal","lab",1,fs,devices=(0,1),confirmed=True)
        self.assertFalse(p.exists());self.assertTrue(all(s.closed for s in streams))
if __name__=="__main__":unittest.main()
