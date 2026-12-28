"""Claude B11 debug legacy checks, ported to unittest so the installed-wheel/Windows runner collects them. All fixtures synthetic. Locked paths stay skipped."""

import base64, glob, json, os, re, threading, time, tempfile, unittest

from pathlib import Path

import numpy as np

import q1

from q1 import analysis, estimators, storage

from q1.guardian import Guardian, State

from helpers import LiveSim, collect, live_model, wait

HERE=os.path.dirname(__file__)

_assert=unittest.TestCase()

def _check_hmac_drbg_nist_vectors():
    H = bytes.fromhex
    n = 0
    for name in ('no_reseed', 'nopr', 'pr'):
        for line in (Path(HERE)/'vectors'/f'hmac_drbg_sha256_{name}.txt').read_text().splitlines():
            if line.startswith('#'):
                continue
            v = [H(x) for x in re.findall('"([0-9a-fA-F]*)"', line)]
            if name == 'no_reseed':
                e, c, a1, a2, out = v
                d = q1.HmacDrbg(e[:32], e[32:], c)
                d.generate(len(out), a1)
                got = d.generate(len(out), a2)
            elif name == 'nopr':
                e, c, a1, a2, a3, out = v
                d = q1.HmacDrbg(e[:32], e[32:48], c)
                d.reseed(e[48:80], a1)
                d.generate(len(out), a2)
                got = d.generate(len(out), a3)
            else:
                e, c, a1, a2, out = v
                d = q1.HmacDrbg(e[:32], e[32:48], c)
                d.reseed(e[48:80], a1)
                d.generate(len(out))
                d.reseed(e[80:112], a2)
                got = d.generate(len(out))
            assert got == out
            n += 1
    assert n == 180

def _check_storage_formats_and_crash(tmp_path):
    ev = collect(q1.Simulated(seed=2), 500)
    info = q1.Simulated(seed=2).open().info
    for ext in ('.q1ev', '.csv', '.jsonl'):
        p = str(tmp_path / ('a' + ext))
        w = storage.writer(p, storage.meta_for(info))
        for e in ev:
            w.write(e)
        w.close()
        meta, back = storage.read_events(p)
        assert back == ev and meta['clock_frequency_hz'] == 2000000
    d = (tmp_path / 'a.q1ev').read_bytes()
    (tmp_path / 'cut.q1ev').write_bytes(d[:-40])
    meta, back = storage.read_events(str(tmp_path / 'cut.q1ev'))
    assert 400 <= len(back) < 500 and back == ev[:len(back)] and ('read_warning' in meta)
    import struct
    hdr = 10 + struct.unpack_from('<I', d, 6)[0]
    bad = bytearray(d)
    bad[hdr + 30] ^= 1
    (tmp_path / 'bad.q1ev').write_bytes(bad)
    assert len(storage.read_events(str(tmp_path / 'bad.q1ev'))[1]) == 0
    bad = bytearray(d)
    bad[20] ^= 64
    (tmp_path / 'hdr.q1ev').write_bytes(bad)
    with _assert.assertRaisesRegex(ValueError, 'header'):
        storage.read_events(str(tmp_path / 'hdr.q1ev'))

def _check_event_json_schema():
    e = q1.Event(1024, 1728394102, 183241, 1000000, 'SOEKS-F4', 'device', 0)
    j = json.loads(e.to_json())
    for k in ('event_id', 'timestamp_ticks', 'interval_ticks', 'clock_frequency_hz', 'source', 'timestamp_origin', 'quality_flags'):
        assert k in j

def _check_estimators():
    g = np.random.default_rng(1)
    assert estimators.non_iid(g.integers(0, 256, 5000), 8)['h'] > 6
    biased = np.where(g.random(5000) < 0.5, 0, g.integers(0, 256, 5000))
    assert estimators.non_iid(biased, 8)['h'] < 1.2
    assert estimators.permutation_test(g.integers(0, 256, 2000), 300)['passed']
    assert not estimators.permutation_test(np.cumsum(g.integers(-3, 4, 2000)) % 256, 300)['passed']

def _check_analysis_detects(fault, check):
    a = analysis.analyse(collect(q1.Simulated(seed=4, fault=fault), 3000), permutations=0, firmware_gap_ticks=2000)
    assert check(a)
    assert analysis.report_markdown(a)

def _check_restart_analysis():
    sess = [analysis.digitise([e.timestamp_ticks for e in collect(q1.Simulated(seed=s), 200)]) for s in range(10)]
    r = analysis.restart_analysis(sess, 8, 6.0)
    assert r['passed']
    assert not analysis.restart_analysis([np.zeros(200, int)] * 10, 8, 6.0)['passed']

def run_guardian(fault, n=4000, after=1500, **kw):
    m = live_model()
    crit = []
    g = Guardian(m, live=True, on_critical=crit.append, **kw)
    g.status('running', '', LiveSim(seed=3).open().info)
    for e in collect(LiveSim(seed=3, fault=fault, fault_after=after), n):
        g.check(e)
    return (g, crit)

def _check_guardian_clean_source_and_startup():
    g, crit = run_guardian(None)
    assert not crit and g.state == State.HEALTHY
    assert g.counts['credited'] <= 4000 - 1024

def _check_guardian_detects(fault, expect):
    g, crit = run_guardian(fault)
    assert crit and re.search(expect, crit[0]), crit

def _check_guardian_rollback_disconnect_and_simulated_input():
    m = live_model()
    crit = []
    g = Guardian(m, live=True, on_critical=crit.append)
    info = LiveSim(seed=3).open().info
    g.status('running', '', info)
    ev = collect(LiveSim(seed=3), 1200)
    for e in ev:
        g.check(e)
    import dataclasses
    g.check(dataclasses.replace(ev[-1], event_id=99999, interval_ticks=5))
    assert 'rollback' in crit[-1]
    g.requalify()
    g.status('disconnected', 'USB connection lost.', info)
    assert g.state == State.STARTUP or 'disconnected' in crit[-1]
    g.requalify(operator=True)
    g.check(dataclasses.replace(ev[0], quality_flags=int(q1.Flag.SIMULATED)))
    assert 'simulated or replayed' in crit[-1]

def _check_guardian_pacing_lockout_and_wrong_device():
    m = live_model()
    crit = []
    g = Guardian(m, live=True, on_critical=crit.append)
    g.status('running', '', LiveSim(seed=3).open().info)
    g.heartbeat(0, 1000.0)
    g.heartbeat(int(70 * m.clock_frequency_hz * 1.1), 1070.0)
    assert 'injected or replayed' in crit[-1]
    g.requalify()
    g.check(q1.Event(0, 1, -1, m.clock_frequency_hz, 'x', 'device', int(q1.Flag.MISSING_BEFORE), 300))
    g.requalify()
    g.check(q1.Event(0, 1, -1, m.clock_frequency_hz, 'x', 'device', int(q1.Flag.MISSING_BEFORE), 300))
    assert g.state == State.LOCKED and (not g.requalify()) and g.requalify(operator=True)
    other = q1.Simulated(seed=1).open().info
    g.status('running', '', other)
    assert "doesn't match" in crit[-1]

def _check_replay_detected_across_sessions(tmp_path):
    m = live_model()
    store = str(tmp_path / 'hashes.bin')
    ev = collect(LiveSim(seed=8), 1500)
    for k in range(2):
        crit = []
        g = Guardian(m, live=True, on_critical=crit.append, replay_store=store)
        g.status('running', '', LiveSim(seed=8).open().info)
        for e in ev:
            g.check(e)
        g.close()
        assert bool(crit) == (k == 1)

def _audio_pulses(path):
    from q1.drivers.audio import AudioFile
    from q1.drivers.base import Pulse
    d, out = (AudioFile(path).open(), [])
    try:
        while True:
            r = d.read()
            if isinstance(r, Pulse):
                out.append((r.ticks, r.width))
    except EOFError:
        return np.array(out)

def _check_audio_click_detection(tmp_path):
    from scipy.io import wavfile
    from q1.drivers.audio import synth
    fs = 48000
    x, truth, _ = synth(300, per_minute=60, fs=fs, seed=3, interferers=8)
    wavfile.write(tmp_path / 'c.wav', fs, (x * 32767).astype(np.int16))
    p = _audio_pulses(str(tmp_path / 'c.wav'))
    near = np.array([np.min(np.abs(truth - o)) <= fs // 1000 for o in p[:, 0]])
    found = np.array([np.min(np.abs(p[:, 0] - t)) <= 2 for t in truth])
    assert found.mean() >= 0.99
    assert near.sum() >= len(truth) * 0.98 and (~near).sum() <= 2

def _check_audio_lab_pipeline(tmp_path):
    """Synthetic audio -> click detector -> qualification with 1 ms digitisation -> laboratory-mode seeds."""
    from scipy.io import wavfile
    from q1.drivers.audio import AudioFile, synth
    fs = 16000
    x, truth, _ = synth(720, per_minute=300, fs=fs, seed=4, interferers=5)
    wavfile.write(tmp_path / 's.wav', fs, (x * 32767).astype(np.int16))
    ev = collect(AudioFile(str(tmp_path / 's.wav'), 'TEST-COUNTER'), 10 ** 6)
    assert ev[0].timestamp_origin == 'audio-sample-clock' and ev[0].clock_frequency_hz == fs
    m = q1.characterise(ev, noise_per_minute=12, permutations=200, step=fs // 1000)
    assert m.qualified, m.reasons
    assert m.step_ticks == 16 and m.h_sample > 6
    p = q1.Platform(q1.Mode.LABORATORY, lambda: AudioFile(str(tmp_path / 's.wav'), 'TEST-COUNTER'), m, data_dir=str(tmp_path / 'lab'), reconnect=False).start()
    assert wait(lambda: p.pool.available() >= 1, 60)
    assert p.lab_bytes(16)[1]['synthetic']
    p.stop()
    with _assert.assertRaises(q1.ModeError):
        q1.Platform(q1.Mode.HYBRID, lambda: AudioFile(str(tmp_path / 's.wav')), m)

def _check_digitise_step():
    t = np.array([0, 15, 16, 31, 32, 16 * 256 + 5])
    assert analysis.digitise(t, 8, 16).tolist() == [0, 0, 1, 1, 2, 0]

class LegacyDebugChecks(unittest.TestCase):
    def test_hmac_drbg_nist_vectors(self):
        _check_hmac_drbg_nist_vectors()
    def test_storage_formats_and_crash(self):
        with tempfile.TemporaryDirectory() as d:
            _check_storage_formats_and_crash(Path(d))
    def test_event_json_schema(self):
        _check_event_json_schema()
    def test_estimators(self):
        _check_estimators()
    def test_analysis_periodic(self):
        _check_analysis_detects('periodic', lambda a: a['spectral']['mains_like'])
    def test_analysis_stuck_bits(self):
        _check_analysis_detects('stuck_bits', lambda a: not a['quantisation']['passed'])
    def test_analysis_burst(self):
        _check_analysis_detects('burst', lambda a: not a['intervals']['exponential_consistent'])
    def test_analysis_clean(self):
        _check_analysis_detects(None, lambda a: a['intervals']['exponential_consistent'] and not a['spectral']['mains_like'] and a['quantisation']['passed'] and a['autocorrelation']['independent'])
    def test_restart_analysis(self):
        _check_restart_analysis()
    def test_guardian_clean_source_and_startup(self):
        _check_guardian_clean_source_and_startup()
    def test_guardian_frozen(self):
        _check_guardian_detects('frozen','frozen')
    def test_guardian_stuck_bits(self):
        _check_guardian_detects('stuck_bits','proportion|repetition')
    def test_guardian_replay(self):
        _check_guardian_detects('replay','repeated exactly')
    def test_guardian_rate_jump(self):
        _check_guardian_detects('rate_jump','detection rate')
    def test_guardian_lost(self):
        _check_guardian_detects('lost','lost events')
    def test_guardian_burst(self):
        _check_guardian_detects('burst','detection rate|proportion')
    def test_guardian_rollback_disconnect_and_simulated_input(self):
        _check_guardian_rollback_disconnect_and_simulated_input()
    def test_guardian_pacing_lockout_and_wrong_device(self):
        _check_guardian_pacing_lockout_and_wrong_device()
    def test_replay_detected_across_sessions(self):
        with tempfile.TemporaryDirectory() as d:
            _check_replay_detected_across_sessions(Path(d))
    def test_audio_click_detection(self):
        with tempfile.TemporaryDirectory() as d:
            _check_audio_click_detection(Path(d))
    def test_audio_lab_pipeline(self):
        with tempfile.TemporaryDirectory() as d:
            _check_audio_lab_pipeline(Path(d))
    def test_digitise_step(self):
        _check_digitise_step()
    @unittest.skip('Physical/IPC release gates locked; original test retained in debug archive')
    def test_conditioner_budget_and_shake_guard(self):pass
    @unittest.skip('Physical/IPC release gates locked; original test retained in debug archive')
    def test_quantum_mode(self):pass
    @unittest.skip('Physical/IPC release gates locked; original test retained in debug archive')
    def test_hybrid_mode_and_fallback(self):pass
    @unittest.skip('Physical/IPC release gates locked; original test retained in debug archive')
    def test_scientific_and_laboratory_modes(self):pass
    @unittest.skip('Physical/IPC release gates locked; original test retained in debug archive')
    def test_auto_reconnect(self):pass
    @unittest.skip('Physical/IPC release gates locked; original test retained in debug archive')
    def test_service_and_sdk(self):pass
    @unittest.skip('USB capture gate locked; original test retained in debug archive')
    def test_genesis_driver_on_simulated_uno(self):pass
