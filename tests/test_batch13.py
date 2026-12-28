"""Advanced acoustic numerical and mocked input tests; no physical qualification."""
import copy,json,sys,tempfile,unittest,zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from q1 import acoustic,advanced,calibration,campaign,fingerprint,microphones

def stream(x,fs,chunks=(2048,),profile="advanced"):
    d=acoustic.build_detector(fs,profile);ev=[];p=i=0
    while p<len(x):
        b=x[p:p+chunks[i%len(chunks)]];ev.extend(d.process(b,p));p+=len(b);i+=1
    ev.extend(d.finish())
    return d,ev

def tone(fs,seconds=2,duration=.075,amplitude=.4):
    x=np.random.default_rng(42).normal(0,.002,round(fs*seconds))
    t=np.arange(round(fs*duration));x[fs//2:fs//2+len(t)]+=amplitude*np.sin(2*np.pi*1800*t/fs)
    return x

class AdvancedTests(unittest.TestCase):
    def test_default(self):
        self.assertEqual(acoustic.DEFAULT_PROFILE,"advanced")
        self.assertIsInstance(acoustic.build_detector(48000),advanced.AdvancedClickDetector)
    def test_rates_and_fragmentation(self):
        for fs in (48000,96000,192000):
            x=tone(fs);a,ev=stream(x,fs);b,ev2=stream(x,fs,(13,977,4097,931))
            self.assertEqual(ev,ev2);self.assertEqual(a.spectral(),b.spectral());self.assertEqual(a.quality(),b.quality())
            self.assertEqual(len(ev),1)
            row=a.spectral()["rows"][0]
            self.assertLessEqual(abs(row["dominant_hz"]-1800),fs/row["width"])
            self.assertLessEqual(abs(ev[0][0]-fs//2),round(fs*.001))
            self.assertEqual(a.history_samples,0)
    def test_short_window(self):
        r=advanced.feature_row(np.array([0.,.1,-.1]),48000,42,3,.001)
        self.assertEqual(r["feature_status"],"insufficient-samples");self.assertIsNone(r["quality_score"])
    def test_score_validation(self):
        d,ev=stream(tone(48000),48000);p=d.spectral();advanced.validate(p,48000,96000,ev)
        q=copy.deepcopy(p);q["rows"][0]["quality_score"]=0
        with self.assertRaisesRegex(ValueError,"score mismatch"):advanced.validate(q,48000,96000,ev)
    def test_event_binding(self):
        d,ev=stream(tone(48000),48000);p=copy.deepcopy(d.spectral());p["rows"][0]["onset"]+=1
        with self.assertRaisesRegex(ValueError,"event mismatch"):advanced.validate(p,48000,96000,ev)
    def test_feature_cap(self):
        with patch("q1.advanced.MAX_FEATURES",0):
            with self.assertRaisesRegex(ValueError,"candidate limit"):stream(tone(48000),48000)
    def test_sustained_tone(self):
        d,ev=stream(tone(48000,duration=.45),48000)
        self.assertEqual(ev,[]);self.assertEqual(d.quality()["rejected_long"],1)
    def test_clipped_candidate(self):
        x=tone(48000);x[24050:24060]=1
        d,ev=stream(x,48000)
        self.assertFalse(ev);self.assertTrue(d.quality()["clipped_samples"])
    def test_history_bound(self):
        d=acoustic.build_detector(192000);x=np.random.default_rng(2).normal(0,.003,192000)
        for i in range(0,len(x),8192):
            d.process(x[i:i+8192],i);self.assertLess(d.history_samples,d.max_history+d.frame)
        d.finish();self.assertEqual(d.history_samples,0)
    def test_noise_step_recovery(self):
        for fs in (48000,96000,192000):
            x=np.random.default_rng(42).normal(0,.002,3*fs);x[fs:]*=12.5;t=np.arange(round(.005*fs))
            x[2*fs:2*fs+len(t)]+=.5*np.sin(2*np.pi*3500*t/fs)
            d,ev=stream(x,fs)
            self.assertEqual(d.recoveries,1);self.assertEqual(d.quality()["rejected_long"],1)
            self.assertEqual(len(ev),1);self.assertLess(abs(ev[0][0]-2*fs),fs*.001)
    def test_incomplete_spectral_refused(self):
        d=acoustic.build_detector(48000)
        with self.assertRaises(ValueError):d.spectral()
    def test_telemetry(self):
        d,ev=stream(tone(48000),48000);q=d.telemetry()
        self.assertEqual(q["latest_feature"]["onset"],ev[-1][0]);self.assertEqual(q["baseline_recoveries"],0)
        self.assertNotIn("latest_feature",d.quality())

class ArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory();cls.d=Path(cls.tmp.name)
        cls.a,cls.b,cls.p=(cls.d/n for n in ("cal-s.zip","cal-c.zip","pilot.zip"))
        calibration.acquire(cls.a,"signal","test13",60,16000,practice=True,seed=12)
        calibration.acquire(cls.b,"control","test13",60,16000,practice=True,seed=12)
        campaign.acquire(cls.p,"signal","test13",60,16000,practice=True,seed=35)
    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()
    def test_default_archive(self):
        with zipfile.ZipFile(self.p) as z:self.assertEqual(set(z.namelist()),campaign.ADVANCED_FILES)
        m,r,ev,digest,p=campaign.load_verified(self.p,include_spectral=True)
        self.assertEqual(m["settings"]["profile"],"advanced");self.assertEqual(r["physical_credit_bits"],0)
        self.assertEqual(len(p["rows"]),len(ev));self.assertGreater(len(ev),20)
    def test_four_profiles(self):
        m,r=calibration.verify(self.a);self.assertEqual(m["schema"],calibration.ADVANCED_SCHEMA)
        self.assertEqual(set(r["profiles"]),set(acoustic.AVAILABLE_PROFILES));self.assertEqual(len(r["agreement"]),6)
        c=calibration.compare(self.a,self.b);self.assertEqual(c["suggested_profile"],"advanced")
    def test_rehashed_feature_tamper(self):
        with zipfile.ZipFile(self.p) as z:data={n:z.read(n) for n in z.namelist()}
        v=json.loads(data["features.json"]);v["packet"]["rows"][0]["onset"]+=1;data["features.json"]=campaign.obj_bytes(v)
        data["SHA256SUMS.txt"]="".join(f"{campaign.sha(data[n])}  {n}\n" for n in sorted(set(data)-{"SHA256SUMS.txt"})).encode()
        out=self.d/"tampered.zip"
        with zipfile.ZipFile(out,"w") as z:
            for n,b in data.items():z.writestr(n,b)
        with self.assertRaisesRegex(ValueError,"event mismatch"):campaign.verify(out)
    def test_fingerprint(self):
        r=fingerprint.train(self.a,self.b)
        self.assertEqual(r["status"],"exploratory-reference");self.assertGreaterEqual(r["reference"]["held_out_compatible_fraction"],.8)
        self.assertIsNone(r["reference"]["control_compatible_fraction"])
        v=fingerprint.assess(self.a,self.b,self.p);self.assertEqual(v["status"],"exploratory-assessment")
        self.assertGreater(v["measured"],20);self.assertEqual(v["physical_credit_bits"],0)
        self.assertEqual(v["physical_qualification"],"BLOCKED")
    def test_setup_mismatch(self):
        out=self.d/"wrong.zip";campaign.acquire(out,"signal","different",3,16000,practice=True)
        with self.assertRaisesRegex(ValueError,"setup mismatch"):fingerprint.assess(self.a,self.b,out)
    def test_legacy_profile_available(self):
        out=self.d/"legacy.zip";campaign.acquire(out,"signal","test13",3,16000,practice=True,profile="standard")
        with zipfile.ZipFile(out) as z:self.assertEqual(set(z.namelist()),campaign.FILES)
        with self.assertRaisesRegex(ValueError,"Advanced pilot"):fingerprint.assess(self.a,self.b,out)

class MicrophoneTests(unittest.TestCase):
    def test_inventory_and_probe(self):
        dev={"name":"Mock USB studio input","hostapi":0,"max_input_channels":2,"default_samplerate":48000}
        def query(*args):return dev if args else [dev,dict(dev,max_input_channels=0)]
        def check(**kw):
            if kw["samplerate"] not in (48000,96000,192000):raise RuntimeError("unsupported")
        with patch.dict(sys.modules,{"sounddevice":SimpleNamespace(query_devices=query,query_hostapis=lambda:[{"name":"Mock API"}],check_input_settings=check,InputStream=lambda **kw:self.fail("must not open"))}):
            self.assertEqual(microphones.inventory()["devices"][0]["hostapi_name"],"Mock API")
            r=microphones.probe_rates(0);self.assertEqual([x["sample_rate_hz"] for x in r["rates"] if x["reported_supported"]],[48000,96000,192000])
            self.assertEqual(r["physical_credit_bits"],0)
    def test_device_change_refused(self):
        a,b={"name":"A","hostapi":0},{"name":"B","hostapi":0}
        with patch.dict(sys.modules,{"sounddevice":SimpleNamespace(query_devices=iter([a,b]).__next__,check_input_settings=lambda **kw:None)}):
            # query_devices takes device and direction.
            sys.modules["sounddevice"].query_devices=lambda *args:next(self.dev)
            self.dev=iter([a,b])
            with self.assertRaisesRegex(ValueError,"identity changed"):microphones.probe_rates(0)
if __name__=="__main__":unittest.main()
