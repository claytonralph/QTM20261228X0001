"""Simulated numerical fixtures and mocked native input only."""
import contextlib,io,json,tempfile,threading,unittest,uuid,sys,zipfile
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from q1 import calibration,campaign,acoustic,clock,recovery_cli,acceptance
from q1.desktop import Controller
from q1.drivers.base import Disconnected

def make_fixture(fs=16000,seconds=15,kind="tone",n=12,clip=False):
    x=np.random.default_rng(42).normal(0,.002,round(fs*seconds)).astype(np.float32)
    for i in range(n):
        start=round((.5+i)*fs);width=round((.075 if kind=="tone" else .003)*fs)
        t=np.arange(width);x[start:start+width]+=.4*np.sin(2*np.pi*(1800 if kind=="tone" else 3500)*t/fs)
    if clip:x[-100:]=1.
    return x

def bank_run(x,fs,chunks=(2048,)):
    bank=calibration.ProfileBank(fs);pos=0;i=0
    while pos<len(x):
        b=x[pos:pos+chunks[i%len(chunks)]]
        bank.process(b,pos);pos+=len(b);i+=1
    bank.finish();return bank

def fixture_archive(path,role,x,fs=16000,setup="cal-test",seed=None):
    bank=bank_run(x,fs)
    ident=uuid.uuid4().hex;now=campaign.utc()
    m=dict(schema=calibration.SCHEMA,version="numerical-test",capture_id=ident,role=role,setup_id=setup,
           detector="MOCK",provenance="synthetic-practice",simulated=True,sample_rate_hz=fs,exposure_samples=len(x),
           exposure_s=len(x)/fs,input_device=None,settings={p:acoustic.settings(p) for p in calibration.PROFILES},
           started_utc=now,completed_utc=now,capture_status="complete",physical_credit_bits=0)
    raw=dict(capture_id=ident,profiles=bank.events,quality=bank.all_quality(),callback_clock=clock.CallbackClock(fs).quality())
    return calibration._save(path,m,raw,None)

class ProfileBankTests(unittest.TestCase):
    def test_invariant_fragmentation(self):
        for fs in (16000,44100,48000):
            x=make_fixture(fs,15,"click",12);a=bank_run(x,fs)
            b=bank_run(x,fs,(13,1001,2048,777,8193))
            self.assertEqual(a.events,b.events);self.assertEqual(a.all_quality(),b.all_quality())
    def test_same_as_individual(self):
        fs=16000;x=make_fixture(fs,15,"click");a=bank_run(x,fs)
        for p in calibration.PROFILES:
            d=acoustic.ClickDetector(fs,**acoustic.PROFILES[p]);ev=[]
            for i in range(0,len(x),917):ev.extend(d.process(x[i:i+917],i))
            ev.extend(d.finish())
            self.assertEqual(a.events[p],[list(v) for v in ev]);self.assertEqual(a.all_quality()[p],d.quality())
    def test_one_to_one_agreement(self):
        r=calibration.onset_agreement([[100,4],[105,4],[300,4]],[[103,4],[400,4]],16000)
        self.assertEqual((r["matched"],r["only_first"],r["only_second"]),(1,2,1))
    def test_long_tone_profiles(self):
        b=bank_run(make_fixture(),16000)
        self.assertEqual(len(b.events["standard"]),0);self.assertEqual(len(b.events["tone-beep"]),12)
    def test_resource_limit(self):
        with patch("q1.calibration.MAX_CANDIDATES",1):
            with self.assertRaisesRegex(ValueError,"candidate limit"):bank_run(make_fixture(kind="click"),16000)
    def test_clock_continuity_optional(self):
        c=clock.CallbackClock(48000)
        for v in (1.,1.02,1.04):c.observe(960,v)
        q=c.quality();self.assertEqual(q["adjacent_pairs"],2);self.assertEqual(q["anomalies"],0);self.assertEqual(clock.status(q),"observed-no-large-gap")
        clock.validate(q,48000)
    def test_clock_gap_and_rollback(self):
        c=clock.CallbackClock(48000)
        for v in (1.,1.02,1.05,1.01):c.observe(960,v)
        q=c.quality();self.assertEqual(q["anomalies"],2);self.assertEqual(clock.status(q),"review-discontinuity")
    def test_missing_clock_no_invention(self):
        c=clock.CallbackClock(48000)
        for v in (1.,None,2.,0.,float("nan")):c.observe(960,v)
        self.assertEqual(c.quality()["available"],2);self.assertEqual(c.quality()["adjacent_pairs"],0);self.assertEqual(clock.status(c.quality()),"unavailable")
    def test_clock_partial(self):
        c=clock.CallbackClock(48000)
        for v in (None,1.,1.02):c.observe(960,v)
        self.assertEqual(clock.status(c.quality()),"partial-metadata")

class CalibrationTests(unittest.TestCase):
    def setUp(self):self.tmp=tempfile.TemporaryDirectory();self.d=Path(self.tmp.name)
    def tearDown(self):self.tmp.cleanup()
    def pair(self,kind="click",n=12,control_n=0,clip=False,silent=False):
        a,b=self.d/"a.zip",self.d/"b.zip"
        fixture_archive(a,"signal",make_fixture(kind=kind,n=n,clip=clip))
        fixture_archive(b,"control",np.zeros(240000) if silent else make_fixture(kind=kind,n=control_n))
        return a,b
    def test_click_recommends_standard(self):
        a,b=self.pair();r=calibration.compare(a,b)
        self.assertEqual(r["suggested_profile"],"standard");self.assertTrue(r["independent_pilot_required"]);self.assertEqual(r["physical_credit_bits"],0)
    def test_tone_recommends_tone_beep(self):
        a,b=self.pair(kind="tone");self.assertEqual(calibration.compare(a,b)["suggested_profile"],"tone-beep")
    def test_sparse_inconclusive(self):
        a,b=self.pair(n=2);r=calibration.compare(a,b)
        self.assertIsNone(r["suggested_profile"]);self.assertEqual(r["status"],"insufficient-or-contaminated-candidates")
    def test_contaminated_control(self):
        a,b=self.pair(control_n=6);self.assertIsNone(calibration.compare(a,b)["suggested_profile"])
    def test_clip_blocks_suggestion(self):
        a,b=self.pair(clip=True);r=calibration.compare(a,b)
        self.assertEqual(r["status"],"review-input-quality");self.assertIn("signal:clipping",r["quality_alerts"])
    def test_digital_silence_blocks(self):
        a,b=self.pair(silent=True);r=calibration.compare(a,b)
        self.assertIsNone(r["suggested_profile"]);self.assertIn("control:digital-silence",r["quality_alerts"])
    def test_pair_mismatch(self):
        a,b=self.pair()
        b.unlink();fixture_archive(b,"control",make_fixture(n=0),setup="different")
        with self.assertRaisesRegex(ValueError,"setup_id"):calibration.compare(a,b)
    def test_wrong_role(self):
        a,b=self.pair()
        with self.assertRaisesRegex(ValueError,"order"):calibration.compare(b,a)
    def test_duplicate_sequences(self):
        a,b=self.pair(control_n=12)
        with self.assertRaisesRegex(ValueError,"Duplicate"):calibration.compare(a,b)
    def test_archive_has_no_audio(self):
        a,b=self.pair();m,r=calibration.verify(a)
        with zipfile.ZipFile(a) as z:self.assertEqual(set(z.namelist()),calibration.FILES)
        self.assertEqual(m["provenance"],"synthetic-practice");self.assertEqual(r["physical_qualification"],"BLOCKED")
    def mutate(self,path,fn):
        with zipfile.ZipFile(path) as z:data={n:z.read(n) for n in z.namelist()}
        fn(data);data["SHA256SUMS.txt"]="".join(f"{campaign.sha(data[n])}  {n}\n" for n in sorted(set(data)-{"SHA256SUMS.txt"})).encode()
        out=self.d/"mutated.zip"
        with zipfile.ZipFile(out,"w") as z:
            for n,b in data.items():z.writestr(n,b)
        return out
    def test_rehashed_profile_count(self):
        a,b=self.pair()
        def f(d):
            v=json.loads(d["candidates.json"]);v["quality"]["standard"]["accepted"]+=1;d["candidates.json"]=campaign.obj_bytes(v)
        with self.assertRaisesRegex(ValueError,"candidate count"):calibration.verify(self.mutate(a,f))
    def test_rehashed_session(self):
        a,b=self.pair()
        def f(d):
            v=json.loads(d["candidates.json"]);v["capture_id"]="0"*32;d["candidates.json"]=campaign.obj_bytes(v)
        with self.assertRaisesRegex(ValueError,"session"):calibration.verify(self.mutate(a,f))
    def test_rehashed_shared_level(self):
        a,b=self.pair()
        def f(d):
            v=json.loads(d["candidates.json"]);v["quality"]["sensitive"]["rms"]=0.;d["candidates.json"]=campaign.obj_bytes(v)
        with self.assertRaisesRegex(ValueError,"Shared input"):calibration.verify(self.mutate(a,f))
    def test_rehashed_summary(self):
        a,b=self.pair()
        def f(d):
            v=json.loads(d["summary.json"]);v["profiles"]["standard"]["candidates"]+=1;d["summary.json"]=campaign.obj_bytes(v)
        with self.assertRaisesRegex(ValueError,"summary mismatch"):calibration.verify(self.mutate(a,f))
    def test_cancel_before_open(self):
        p=self.d/"cancel.zip";c=threading.Event();c.set()
        with patch("q1.calibration.CalibrationInput",side_effect=AssertionError("not allowed to open")):
            with self.assertRaises(InterruptedError):calibration.acquire(p,"signal","test",1,16000,device=3,cancel=c)
        self.assertFalse(p.exists())
    def test_explicit_mic_required(self):
        with patch("q1.calibration.CalibrationInput",side_effect=AssertionError("not allowed to open")):
            with self.assertRaisesRegex(ValueError,"explicit"):calibration.acquire(self.d/"x.zip","signal","test",1,16000)
    def mock(self,fs,seconds=1.123,fail=False,gap=False):
        def query(dev,kind):return {"name":"MOCK input","hostapi":0}
        class Stream:
            def __init__(self,**kw):
                self.device=3;self.samplerate=fs;self.active=False;self.cb=kw["callback"];self.closed=False
            def start(self):
                self.active=True;x=np.random.default_rng(7).normal(0,.002,round(fs*seconds)+719).astype(np.float32)
                t=np.arange(48);x[3000:3048]+=.4*np.sin(t)
                for i in range(0,len(x),2048):
                    v=x[i:i+2048,None];self.cb(v,len(v),SimpleNamespace(inputBufferAdcTime=1+i/fs+(.01 if gap and i>=4096 else 0)),fail)
            def stop(self):self.active=False
            def close(self):self.closed=True
        return SimpleNamespace(query_devices=query,InputStream=Stream)
    def test_mock_exact_extent(self):
        p=self.d/"mock.zip"
        with patch.dict(sys.modules,{"sounddevice":self.mock(16000)}):calibration.acquire(p,"signal","test",1.123,16000,device=3)
        m,r=calibration.verify(p)
        self.assertEqual(m["exposure_samples"],17968);self.assertEqual(m["input_device"]["index"],3)
        self.assertEqual(r["clock_status"],"observed-no-large-gap")
        self.assertEqual({q["quality"]["samples"] for q in r["profiles"].values()},{17968})
    def test_mock_clock_gap(self):
        p=self.d/"mock.zip"
        with patch.dict(sys.modules,{"sounddevice":self.mock(16000,gap=True)}):calibration.acquire(p,"signal","test",1.123,16000,device=3)
        m,r=calibration.verify(p);self.assertEqual(r["clock_status"],"review-discontinuity")
    def test_regular_capture_clock_gap(self):
        p=self.d/"mock.zip"
        with patch.dict(sys.modules,{"sounddevice":self.mock(16000,gap=True)}):campaign.acquire(p,"signal","test",1.123,16000,device=3)
        m,r=campaign.verify(p);self.assertIn("host-clock-review",r["quality_alerts"]);self.assertEqual(r["clock_status"],"review-discontinuity")
    def test_mock_overflow_rejected(self):
        p=self.d/"mock.zip"
        with patch.dict(sys.modules,{"sounddevice":self.mock(16000,fail=True)}):
            with self.assertRaises((ValueError,Disconnected)):calibration.acquire(p,"signal","test",1.123,16000,device=3)
        self.assertFalse(p.exists())
    def test_cli_no_consent(self):
        with patch("q1.calibration.acquire",side_effect=AssertionError("must not open")),contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(recovery_cli.main(["calibrate","--out",str(self.d/"x.zip"),"--role","signal","--setup","test","--device","3"]),1)
    def test_controller_no_consent(self):
        c=Controller(self.d/"out")
        with patch("q1.calibration.acquire",side_effect=AssertionError("must not open")):
            with self.assertRaises(ValueError):c.calibrate("signal","test",60,16000,3,False)
        self.assertFalse((self.d/"out").exists())
    def test_acceptance_missing_device_stops(self):
        def fake(d):return {"audio":{"devices":[]},"input_enumerated":False}
        with patch("q1.recovery_cli.preflight",fake),patch("q1.calibration.acquire",side_effect=AssertionError("must not open")):
            self.assertEqual(acceptance.run(self.d/"out",read=lambda _:self.fail("unexpected prompt"),show=lambda _:None),2)
    def test_acceptance_requires_each_confirmation(self):
        def fake(d):return {"audio":{"devices":[{"index":3}]},"input_enumerated":True}
        answers=iter(["3","","","","NO"])
        with patch("q1.recovery_cli.preflight",fake),patch("q1.calibration.acquire",side_effect=AssertionError("must not open")):
            self.assertEqual(acceptance.run(self.d/"out",read=lambda _:next(answers),show=lambda _:None),1)

if __name__=="__main__":unittest.main()
