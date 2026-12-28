"""Fresh recovery qualification; all observations are synthetic or mock."""
import collections,dataclasses,json,math,re,tempfile,time,unittest,zipfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import q1
from q1 import analysis, estimators, storage, campaign
from q1.drivers.base import Pulse,Disconnected,Unsupported,Unwrapper,Corrupted
from q1.drivers.audio import ClickDetector,_AudioDriver
from q1.drivers.simulated import Simulated
from q1.events import DeviceInfo,Event,Flag
from q1.characterise import Model
from q1.conditioner import Conditioner
from q1.platform import Platform,Mode,ModeError
from q1.service import Server
HERE=Path(__file__).parent
def model(sim=True):
    return Model("SIMULATED","q1-sim 1","",2_000_000,8,3000,9000,10,40,20,100,1000,7,7,7,0,8,512,70,sim,True)
def collect(d,n):
    d.open();out=[]
    try:
        while len(out)<n:
            r=d.read()
            if isinstance(r,Pulse):
                i=len(out);prev=out[-1].timestamp_ticks if i else None
                fl=(Flag.SIMULATED if d.info.simulated else 0)|(Flag.FIRST_AFTER_CONNECT if not i else 0)
                if r.missing_before:fl|=Flag.MISSING_BEFORE
                out.append(Event(i,r.ticks,-1 if prev is None else r.ticks-prev,d.info.clock_frequency_hz,d.info.source,d.info.timestamp_origin,int(fl),r.width))
    finally:d.close()
    return out
class Estimators(unittest.TestCase):
    def test_exact_histograms(self):
        g=np.random.default_rng(42)
        for n in (2,3,7,12,30,64,100):
            for alphabet in (1,2,4,16,256):
                for _ in range(4):
                    x=g.integers(0,alphabet,n);pairs,big=estimators._prefix_histograms(x)
                    for t in range(1,n+1):
                        counts=collections.Counter(tuple(x[i:i+t]) for i in range(n-t+1))
                        self.assertEqual(pairs[t],sum(k*(k-1)//2 for k in counts.values()));self.assertEqual(big[t],max(counts.values()))
    def test_periodic(self):
        p,b=estimators._prefix_histograms(np.tile([1,2,3,4],5000))
        self.assertEqual(b[1],5000);self.assertEqual(b[19996],2);self.assertEqual(p[19996],1)
    def test_constant(self):self.assertEqual(estimators.non_iid(np.zeros(50000,int),8)["h"],0)
    def test_uniform_biased(self):
        g=np.random.default_rng(11);a=estimators.non_iid(g.integers(0,256,1500),8)["h"];b=estimators.non_iid(np.where(g.random(1500)<.65,0,g.integers(0,256,1500)),8)["h"]
        self.assertGreater(a,4);self.assertLess(b,1)
    def test_bad_alphabet(self):
        for x,b in (([0],8),([0,256],8),([-1,1],8),([0,2],1),([0,1],0)):
            with self.assertRaises(ValueError):estimators.non_iid(x,b)
    def test_digitisation(self):self.assertEqual(analysis.digitise([0,15,16,31,32,4101],8,16).tolist(),[0,0,1,1,2,0])
    def test_constant_tuples(self):
        for n in (100,1000):
            a,b=estimators.tuple_and_lrs(np.zeros(n,int));self.assertEqual(a,0);self.assertEqual(b,0)
class Gates(unittest.TestCase):
    def test_quantum_locked(self):
        with self.assertRaises(ModeError):Platform(Mode.QUANTUM,Simulated,model(False))
    def test_hybrid_locked(self):
        with self.assertRaises(ModeError):Platform(Mode.HYBRID,Simulated,model(False))
    def test_ipc_locked(self):
        with self.assertRaises(ModeError):Server(None)
    def test_usb_locked(self):
        from q1.drivers import GenesisArduino,Soeks,find
        with patch("q1.drivers.genesis.open_serial",side_effect=AssertionError("serial open called")):
            for d in (GenesisArduino("COM9"),Soeks("COM9")):
                with self.assertRaises(Unsupported):d.open()
            with self.assertRaises(Unsupported):find()
    def test_physical_model_zero(self):self.assertEqual(model(False).credit(100000),0)
    def test_lab_requires_synthetic(self):
        with self.assertRaises(ModeError):Platform(Mode.LABORATORY,Simulated,model(False))
    def test_conditioner_requires_label(self):
        with self.assertRaises(ValueError):Conditioner(model(False),experimental=True)
        with self.assertRaises(ValueError):Conditioner(model(),experimental=False)
    def test_unlabelled_event(self):
        with self.assertRaises(ValueError):Conditioner(model(),experimental=True).add(Event(0,1,-1,2000000,"candidate"))
    def test_synthetic_seed_budget(self):
        seeds=[];c=Conditioner(model(),experimental=True,on_seed=lambda seed,info:seeds.append((bytes(seed),info)))
        for e in collect(Simulated(seed=7),1000):c.add(e)
        self.assertTrue(seeds);self.assertTrue(all(len(s)==32 and i["synthetic"] and i["credited_input_bits"]>=320 for s,i in seeds))
    def test_lab_key_request_denied(self):
        with tempfile.TemporaryDirectory() as d:
            p=Platform(Mode.LABORATORY,Simulated,model(),data_dir=d)
            with self.assertRaises(ModeError):p.random_bytes(32)
            with self.assertRaises(ValueError):p.lab_bytes(33)
    def test_clock_binding(self):
        m=model();i=Simulated().open().info;self.assertTrue(m.matches(i));self.assertFalse(m.matches(dataclasses.replace(i,timestamp_origin="audio-sample-clock")))
class Storage(unittest.TestCase):
    def test_formats_crc(self):
        d=Simulated(seed=1);ev=collect(d,200)
        with tempfile.TemporaryDirectory() as tmp:
            for ext in (".q1ev",".csv",".jsonl"):
                p=str(Path(tmp)/("data"+ext));w=storage.writer(p,storage.meta_for(d.info))
                for e in ev:w.write(e)
                w.close();self.assertEqual(storage.read_events(p)[1],ev)
            p=Path(tmp)/"data.q1ev";data=p.read_bytes();p.write_bytes(data[:-20])
            m,v=storage.read_events(str(p));self.assertIn("read_warning",m);self.assertLess(len(v),len(ev))
            p.write_bytes(b"Q1EV")
            with self.assertRaises(ValueError):storage.read_events(str(p))
    def test_unwrapper(self):
        u=Unwrapper(8);self.assertEqual([u(i) for i in (250,255,1,2)],[250,255,257,258])
        with self.assertRaises(Corrupted):u(1)
class Audio(unittest.TestCase):
    def test_overflow(self):
        d=_AudioDriver();d._setup(48000)
        with self.assertRaises(Disconnected):d._feed(np.zeros(2048),True)
    def test_invalid_block(self):
        d=ClickDetector(48000)
        for b in (np.array([]),np.array([np.nan]),np.zeros((2,2))):
            with self.assertRaises(ValueError):d.process(b,0)
    def test_sample_position(self):
        g=np.random.default_rng(1);x=g.normal(0,.01,48000)
        for n in (5000,18000,37000):
            t=np.arange(100);x[n:n+100]+=.5*np.sin(t*.5)*np.exp(-t/30)
        det=ClickDetector(48000);p=[]
        for i in range(0,len(x),2048):p.extend(det.process(x[i:i+2048],i))
        self.assertEqual(len(p),3);self.assertTrue(all(abs(a[0]-t)<=2 for a,t in zip(p,(5000,18000,37000))))
class Campaign(unittest.TestCase):
    def setUp(self):self.tmp=tempfile.TemporaryDirectory();self.d=Path(self.tmp.name);self.a=self.d/"a.zip";self.b=self.d/"b.zip"
    def tearDown(self):self.tmp.cleanup()
    def pair(self):
        campaign.acquire(self.a,"signal","test01",30,16000,practice=True);campaign.acquire(self.b,"control","test01",30,16000,practice=True)
    def test_pair_zero_credit(self):
        self.pair();r=campaign.compare(self.a,self.b);self.assertEqual(r["physical_credit_bits"],0);self.assertEqual(r["physical_qualification"],"BLOCKED");self.assertGreater(r["signal"]["candidates"],10);self.assertEqual(r["control"]["candidates"],0)
    def test_pair_mismatch(self):
        self.pair()
        with self.assertRaises(ValueError):campaign.compare(self.b,self.a)
        self.b.unlink();campaign.acquire(self.b,"control","different",30,16000,practice=True)
        with self.assertRaisesRegex(ValueError,"setup_id"):campaign.compare(self.a,self.b)
    def test_changed_bytes(self):
        self.pair();out=self.d/"bad.zip"
        with zipfile.ZipFile(self.a) as z,zipfile.ZipFile(out,"w") as w:
            for n in z.namelist():w.writestr(n,z.read(n)+(b" " if n=="summary.json" else b""))
        with self.assertRaisesRegex(ValueError,"SHA256"):campaign.verify(out)
    def test_rehashed_false_count(self):
        self.pair();out=self.d/"bad.zip"
        with zipfile.ZipFile(self.a) as z:data={n:z.read(n) for n in z.namelist()}
        s=json.loads(data["summary.json"]);s["candidates"]+=1;data["summary.json"]=campaign.obj_bytes(s)
        data["SHA256SUMS.txt"]="".join(f"{campaign.sha(data[n])}  {n}\n" for n in sorted(set(data)-{"SHA256SUMS.txt"})).encode()
        with zipfile.ZipFile(out,"w") as z:
            for n,b in data.items():z.writestr(n,b)
        with self.assertRaisesRegex(ValueError,"Summary"):campaign.verify(out)
    def test_no_overwrite(self):
        campaign.acquire(self.a,"signal","test01",1,16000,practice=True);b=self.a.read_bytes()
        with self.assertRaises(ValueError):campaign.acquire(self.a,"signal","test01",1,16000,practice=True)
        self.assertEqual(b,self.a.read_bytes())
    def test_live_failure(self):
        class Fail:
            def __init__(self,*args):pass
            def set_sample_limit(self,n):self.limit=n
            def open(self):raise Disconnected("simulated failure")
            def close(self):pass
        with self.assertRaises(Disconnected):campaign.acquire(self.a,"signal","test01",1,16000,driver_factory=Fail)
        self.assertFalse(self.a.exists())
    def test_overflow_no_archive(self):
        class Over:
            def __init__(self,detector,dev,fs):self.fs=fs;self.pos=0;self.pending=[];self.q_overflow=True;self.info=DeviceInfo(detector,"mock","mic","mock",fs,timestamp_origin="audio-sample-clock")
            def set_sample_limit(self,n):self.limit=n
            def open(self):return self
            def close(self):pass
        with self.assertRaisesRegex(ValueError,"timing/queue"):campaign.acquire(self.a,"signal","test01",1,16000,driver_factory=Over)
        self.assertFalse(self.a.exists())
    def test_invalid_configuration(self):
        with self.assertRaises(ValueError):campaign.acquire(self.a,"signal","../test01",1,16000,practice=True)
class GuardianChecks(unittest.TestCase):
    def test_injected_faults(self):
        from q1.guardian import Guardian
        expect=dict(frozen="frozen",stuck_bits="proportion|repetition",replay="repeated exactly",rate_jump="detection rate",
                    lost="lost events",burst="detection rate|proportion")
        for fault in ("frozen","stuck_bits","replay","rate_jump","lost","burst",None):
            d=Simulated(seed=3,fault=fault,fault_after=1500)
            m=dataclasses.replace(model(False),rct_cutoff=6,apt_cutoff=22,rate_low_per_min=15,rate_high_per_min=26);crit=[]
            g=Guardian(m,live=True,on_critical=crit.append)
            ev=collect(d,2500);g.status("running","",dataclasses.replace(d.info,simulated=False))
            for e in ev:g.check(dataclasses.replace(e,quality_flags=e.quality_flags & ~int(Flag.SIMULATED)))
            if fault is None:self.assertEqual((crit,g.state),([],"healthy"))      # a clean source raises nothing
            else:self.assertTrue(crit and re.search(expect[fault],crit[0]),(fault,crit))   # and the right check fires
    def test_live_simulation_refused(self):
        from q1.guardian import Guardian
        d=Simulated(seed=3);ev=collect(d,5);crit=[];g=Guardian(model(False),live=True,on_critical=crit.append)
        g.status("running","",dataclasses.replace(d.info,simulated=False));g.check(ev[0]);self.assertTrue(crit)
class Vectors(unittest.TestCase):
    def test_180_vectors(self):
        H=bytes.fromhex;n=0
        for name in ("no_reseed","nopr","pr"):
            for line in (HERE/"vectors"/f"hmac_drbg_sha256_{name}.txt").read_text().splitlines():
                if line.startswith("#"):continue
                v=[H(x) for x in re.findall(r'"([0-9a-fA-F]*)"',line)]
                if not v:continue
                if name=="no_reseed":
                    e,c,a1,a2,out=v;d=q1.HmacDrbg(e[:32],e[32:],c);d.generate(len(out),a1);got=d.generate(len(out),a2)
                elif name=="nopr":
                    e,c,a1,a2,a3,out=v;d=q1.HmacDrbg(e[:32],e[32:48],c);d.reseed(e[48:80],a1);d.generate(len(out),a2);got=d.generate(len(out),a3)
                else:
                    e,c,a1,a2,out=v;d=q1.HmacDrbg(e[:32],e[32:48],c);d.reseed(e[48:80],a1);d.generate(len(out));d.reseed(e[80:112],a2);got=d.generate(len(out))
                self.assertEqual(got,out);n+=1
        self.assertEqual(n,180)
if __name__=="__main__":unittest.main(verbosity=2)
