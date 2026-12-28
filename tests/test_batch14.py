"""Claude B11 review integration checks, all numerical or mocked."""
import copy,json,tempfile,unittest,zipfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from q1 import acoustic,advanced,calibration,campaign,desktop,scientific
from q1.drivers.audio import synth

def feed(x,fs,profile,chunks=(2048,),legacy=False):
    d=acoustic.ClickDetector(fs,rebaseline=not legacy,**acoustic.PROFILES[profile]) if profile!="advanced" else acoustic.build_detector(fs)
    pos=0;i=0;events=[]
    while pos<len(x):
        b=x[pos:pos+chunks[i%len(chunks)]];events+=d.process(b,pos)
        pos+=len(b);i+=1
    events+=d.finish()
    return d,events

class NoiseTests(unittest.TestCase):
    def test_claude_noise_step_fixture(self):
        fs=48000;x,tr,_=synth(120,per_minute=60,fs=fs,seed=5,noise=.005)
        half=len(x)//2;x[half:]+=np.random.default_rng(9).normal(0,.015,len(x)-half).astype(np.float32)
        x=np.clip(x,-1,1)
        d,events=feed(x,fs,"standard")
        late=[t for t in tr if t>=half+fs]
        got=np.array([t for t,w in events])
        self.assertGreaterEqual(sum(np.min(np.abs(got-t))<=48 for t in late),len(late)-1)
        self.assertEqual(d.quality()["noise_rebaselines"],1)
        self.assertIn("background-level-change",acoustic.quality_alerts(d.quality()))
    def test_fallback_noise_steps_all_rates(self):
        for fs in (48000,96000,192000):
            rng=np.random.default_rng(42);x=rng.normal(0,.002,4*fs);x[fs:]*=12.5;t=np.arange(round(.005*fs))
            x[3*fs:3*fs+len(t)]+=.5*np.sin(2*np.pi*3500*t/fs)
            for p in acoustic.PROFILES:
                d,e=feed(x,fs,p);self.assertEqual(d.noise_rebaselines,1,(p,fs))
                self.assertEqual(len(e),1,(p,fs,e));self.assertLess(abs(e[0][0]-3*fs),fs*.001)
                self.assertEqual(d.quality()["rejected_long"],1)
    def test_fragmentation_after_noise_step(self):
        fs=48000;x=np.random.default_rng(5).normal(0,.002,4*fs);x[fs:]*=8
        a,e=feed(x,fs,"standard");b,f=feed(x,fs,"standard",(11,977,4099))
        self.assertEqual(e,f);self.assertEqual(a.quality(),b.quality())
    def test_legacy_settings_distinct(self):
        self.assertNotEqual(acoustic.settings("standard"),acoustic.settings("standard",legacy=True))
        self.assertEqual(acoustic.settings("advanced"),acoustic.settings("advanced",legacy=True))
    def test_tone_not_split_at_recovery(self):
        fs=48000;x=np.random.default_rng(5).normal(0,.002,3*fs)
        k=np.arange(round(.075*fs));x[fs:fs+len(k)]+=.4*np.sin(2*np.pi*1800*k/fs)
        d,e=feed(x,fs,"tone-beep");self.assertEqual(len(e),1);self.assertEqual(d.noise_rebaselines,0)
        a,e2=feed(x,fs,"advanced");self.assertEqual(len(e2),1);self.assertNotIn("noise_rebaselines",a.quality())
    def test_rebaseline_quality_schema_binding(self):
        fs=16000;x=np.random.default_rng(1).normal(0,.002,fs*2)
        d,e=feed(x,fs,"standard");q=d.quality()
        campaign.validate_quality(q,fs,len(x),len(e),settings=acoustic.settings("standard"))
        with self.assertRaises(ValueError):campaign.validate_quality(q,fs,len(x),len(e),settings=acoustic.settings("standard",legacy=True))
        for val in (-1,True,100):
            w=dict(q,noise_rebaselines=val)
            with self.assertRaises(ValueError):campaign.validate_quality(w,fs,len(x),len(e),settings=acoustic.settings("standard"))
        with self.assertRaises(ValueError):campaign.validate_quality({k:v for k,v in q.items() if k!="noise_rebaselines"},fs,len(x),len(e),settings=acoustic.settings("standard"))

class TimerTests(unittest.TestCase):
    def test_ticked_different_clock_and_control(self):
        fs=48000;rng=np.random.default_rng(3);dec=np.cumsum(.001+rng.exponential(3,600))
        for ppm in (80,-80):
            t=np.round(np.ceil(dec*1000)/1000/(1+ppm*1e-6)*fs).astype(np.int64)
            r=scientific.tick_scan(t,fs)
            self.assertEqual(r["status"],"periodic-grid-found");self.assertAlmostEqual(r["tick_period_ms"],1,places=2)
            self.assertEqual(r["physical_credit_bits"],0)
        r=scientific.tick_scan(np.round(dec*fs).astype(np.int64),fs)
        self.assertEqual(r["status"],"no-grid-found");self.assertIsNone(r["fundamental_hz"]);self.assertIsNone(r["tick_period_ms"])
    def test_sparse_and_regular(self):
        self.assertEqual(scientific.tick_scan(np.arange(60),48000)["status"],"insufficient-events")
        r=scientific.tick_scan(np.arange(100)*100,48000)
        self.assertEqual(r["status"],"regular-intervals");self.assertIsNone(r["tick_period_ms"])
        json.dumps(r,allow_nan=False)
    def test_nonmonotonic(self):
        with self.assertRaises(ValueError):scientific.tick_scan(np.zeros(100,dtype=int),48000)
    def test_bounded_interval_selection(self):
        t=np.cumsum(np.arange(1,4000,dtype=np.int64))
        def spectral(iv,fs,**kw):
            self.assertEqual(len(iv),scientific.TICK_MAX_INTERVALS)
            return dict(peak_hz=1000.,peak_power=0.,grid={},top=[])
        with patch("q1.scientific.analysis.spectral",spectral):
            r=scientific.tick_scan(t,48000)
        self.assertEqual(r["intervals_available"],3998);self.assertEqual(r["intervals_used"],2048)

class ComparisonTests(unittest.TestCase):
    def comparison(self,n,m,alerts=None):
        def fake(path):
            sig=path=="sig";count=n if sig else m
            return (dict(role="signal" if sig else "control",setup_id="s",detector="d",sample_rate_hz=48000,
                         exposure_samples=48000,input_identity="i",settings={},provenance="p",simulated=True,capture_id="a" if sig else "b"),
                    dict(candidates=count,candidate_rate_per_min=count,quality_alerts=(alerts or []) if sig else []))
        with patch("q1.campaign.verify",fake):return campaign.compare("sig","ctl")
    def test_trivial_excess(self):
        r=self.comparison(31,30)
        self.assertEqual(r["acoustic_pilot_status"],"excess-not-significant");self.assertGreaterEqual(r["candidate_excess_p"],.01)
    def test_significant_and_no_excess_and_review(self):
        self.assertEqual(self.comparison(31,3)["acoustic_pilot_status"],"candidate-excess-observed")
        self.assertEqual(self.comparison(0,0)["acoustic_pilot_status"],"no-candidate-excess")
        self.assertEqual(self.comparison(100,0,["background-level-change"])["acoustic_pilot_status"],"review-input-quality")
    def test_mic_check_filename(self):
        with tempfile.TemporaryDirectory() as d,patch("q1.desktop.campaign.acquire",lambda out,*a,**k:str(out)):
            c=desktop.Controller(d)
            self.assertTrue(c.capture("signal","pilot01",15,48000,0,True,name="mic-check")[1].endswith("mic-check.zip"))
            self.assertTrue(c.capture("signal","pilot01",600,48000,0,True)[1].endswith("signal.zip"))
            with self.assertRaises(ValueError):c.capture("signal","pilot01",15,48000,0,True,name="../escape")
            with self.assertRaises(ValueError):c.capture("signal","pilot01",600,48000,0,True,name="mic-check")

if __name__=="__main__":unittest.main()
