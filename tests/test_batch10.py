"""Fresh recovery tests; no physical detector is constructed or opened."""
import json, tempfile, threading, unittest, zipfile, time
from pathlib import Path
from unittest.mock import patch
import numpy as np
from q1 import campaign,scientific,analysis
from q1.desktop import Controller
from q1.events import Event,Flag

class Batch10Campaign(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.d=Path(self.temp.name)
    def tearDown(self):self.temp.cleanup()
    def capture(self,name,role="signal",seed=9,seconds=30):
        p=self.d/name;campaign.acquire(p,role,"pilot01",seconds,16000,practice=True,seed=seed);return p
    def test_batch09_compatibility(self):
        p=Path(__file__).parent.parent/"evidence"/"preflight"/"practice"/"SIMULATED-signal.zip"
        m,s=campaign.verify(p);self.assertEqual(m["version"],"0.2.3.dev9+recovery.1");self.assertGreater(s["candidates"],0)
    def test_new_identity_and_binding(self):
        p=self.capture("s.zip");m,s,ev,h=campaign.load_verified(p)
        self.assertRegex(m["capture_id"],r"^[a-f0-9]{32}$");self.assertEqual(s["candidates"],len(ev));self.assertEqual(len(h),64)
        self.assertEqual(m["physical_credit_bits"],0)
    def test_cancel_before_work(self):
        p=self.d/"cancel.zip";stop=threading.Event();stop.set()
        with self.assertRaises(InterruptedError):campaign.acquire(p,"signal","pilot01",30,16000,practice=True,cancel=stop)
        self.assertFalse(p.exists())
    def test_partial_capture_cancel(self):
        p=self.d/"cancel.zip";stop=threading.Event()
        from q1.drivers.base import Pulse
        def pulses(*a):
            yield Pulse(1,2)
            stop.set()
            yield Pulse(100,2)
        with patch("q1.campaign.practice_pulses",pulses):
            with self.assertRaises(InterruptedError):campaign.acquire(p,"signal","pilot01",30,16000,practice=True,cancel=stop)
        self.assertFalse(p.exists())
    def test_session_id_tamper(self):
        p=self.capture("s.zip");out=self.d/"bad.zip"
        with zipfile.ZipFile(p) as z:data={n:z.read(n) for n in z.namelist()}
        m=json.loads(data["metadata.json"]);m["capture_id"]="0"*32;data["metadata.json"]=campaign.obj_bytes(m)
        data["SHA256SUMS.txt"]="".join(f"{campaign.sha(data[n])}  {n}\n" for n in sorted(set(data)-{"SHA256SUMS.txt"})).encode()
        with zipfile.ZipFile(out,"w") as z:
            for n,b in data.items():z.writestr(n,b)
        with self.assertRaisesRegex(ValueError,"session"):campaign.verify(out)
    def test_duplicate_json_rejected(self):
        with self.assertRaisesRegex(ValueError,"Duplicate"):campaign.strict_json(b'{"x":1,"x":2}')
    def test_nonfinite_json_rejected(self):
        with self.assertRaisesRegex(ValueError,"Non-finite"):campaign.strict_json(b'{"x":NaN}')
    def test_sparse_pilot(self):
        p=self.capture("s.zip");r=scientific.diagnostic(p)
        self.assertEqual(r["full_analysis"]["status"],"insufficient-events")
        self.assertEqual(r["physical_credit_bits"],0)
        self.assertEqual(sum(r["raw_windows"]["counts"]),r["raw_candidate_summary"]["candidates"])
    def test_full_analysis(self):
        p=self.capture("s.zip",seconds=120);r=scientific.diagnostic(p)
        self.assertEqual(r["full_analysis"]["status"],"experimental-complete")
        self.assertEqual(r["physical_qualification"],"BLOCKED")
        self.assertIn("spectral",r["full_analysis"]["results"])
        json.dumps(r,allow_nan=False)
    def test_zero_candidate_control(self):
        p=self.capture("c.zip","control");r=scientific.diagnostic(p)
        self.assertEqual(r["raw_candidate_summary"]["candidates"],0);self.assertEqual(r["raw_windows"]["counts"],[0]*10)
    def test_multi_session(self):
        a=self.capture("a.zip",seed=9);b=self.capture("b.zip",seed=29)
        r=scientific.multi_session([a,b]);self.assertEqual(r["total_exposure_s"],60);self.assertEqual(len(r["sessions"]),2);self.assertEqual(r["physical_credit_bits"],0)
    def test_duplicate_session(self):
        a=self.capture("a.zip");b=self.capture("b.zip")
        with self.assertRaisesRegex(ValueError,"Duplicate"):scientific.multi_session([a,b])
    def test_role_mismatch(self):
        a=self.capture("a.zip");b=self.capture("b.zip","control")
        with self.assertRaisesRegex(ValueError,"mismatch"):scientific.multi_session([a,b])
    def test_controller_confirmation(self):
        c=Controller(self.d/"desktop")
        with patch("q1.campaign.acquire",side_effect=AssertionError("Must not open input")):
            with self.assertRaisesRegex(ValueError,"confirmed"):c.capture("signal","pilot01",600,48000,None,False)
        self.assertFalse((self.d/"desktop").exists())
    def test_controller_practice_compare_analyse(self):
        c=Controller(self.d/"desktop");p,r=c.practice()
        self.assertEqual(r["physical_credit_bits"],0)
        q,r=c.analyse(p/"SIMULATED-signal.zip");self.assertTrue((q/"analysis.json").exists())
        q,r=c.compare(p/"SIMULATED-signal.zip",p/"SIMULATED-control.zip");self.assertTrue((q/"comparison.json").exists())
    def test_window_exposure(self):
        r=scientific.windows(np.array([1,5,9]),1,10,n=10)
        self.assertEqual(r["counts"],[0,1,0,0,0,1,0,0,0,1]);self.assertEqual(sum(r["exposure_s"]),10)
    def test_long_pulses_excluded(self):
        ev=[Event(0,1,-1,48000,"x",quality_flags=int(Flag.WIDTH_LONG),width_ticks=2500)]
        self.assertEqual(analysis.clean(ev),([],1))
    def test_constant_serial_correlation(self):
        self.assertFalse(analysis.serial_correlation(np.zeros(20))["passed"])

class AudioBinding(unittest.TestCase):
    def mock(self,rate=48000,changed=False):
        from types import SimpleNamespace
        def query(dev,kind):
            return {"name":"different" if changed and dev==3 else "mock-input","hostapi":7}
        class Stream:
            def __init__(self,**kw):
                self.samplerate=rate;self.device=3;self.active=False;self.callback=kw["callback"];self.closed=False
            def start(self):self.active=True
            def stop(self):self.active=False
            def close(self):self.closed=True
        return SimpleNamespace(query_devices=query,InputStream=Stream)
    def test_device_binding(self):
        from q1.drivers.audio import AudioInput
        import sys
        with patch.dict(sys.modules,{"sounddevice":self.mock()}):
            d=AudioInput();d.open()
            try:
                self.assertEqual(d.input_identity,dict(index=3,name="mock-input",hostapi=7,sample_rate_hz=48000,channels=1))
                d.stream.callback(np.zeros((3,1)),2,None,False)
                self.assertTrue(d.q_overflow)
            finally:d.close()
    def test_rate_mismatch_rejected(self):
        from q1.drivers.audio import AudioInput
        from q1.drivers.base import Disconnected
        import sys
        with patch.dict(sys.modules,{"sounddevice":self.mock(44100)}):
            d=AudioInput()
            with self.assertRaises(Disconnected):d.open()
            self.assertIsNone(d.stream)
    def test_device_change_rejected(self):
        from q1.drivers.audio import AudioInput
        from q1.drivers.base import Disconnected
        import sys
        with patch.dict(sys.modules,{"sounddevice":self.mock(changed=True)}):
            d=AudioInput()
            with self.assertRaises(Disconnected):d.open()
            self.assertIsNone(d.stream)
if __name__=="__main__":unittest.main(verbosity=2)
