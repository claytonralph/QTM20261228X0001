"""Microphone enumeration and requested-rate checks; no recording or hardware writes."""
import math
RATES=(16000,44100,48000,88200,96000,176400,192000)
def inventory():
    import sounddevice as sd
    devs=sd.query_devices()
    try:apis=sd.query_hostapis()
    except Exception:apis=[]
    out=[]
    for i,d in enumerate(devs):
        if int(d["max_input_channels"])<=0:continue
        host=int(d["hostapi"])
        out.append(dict(index=i,name=str(d["name"]),samplerate=int(d["default_samplerate"]),
                        max_input_channels=int(d["max_input_channels"]),hostapi=host,
                        hostapi_name=str(apis[host]["name"]) if 0<=host<len(apis) else None))
    return dict(status="enumerated-not-opened",devices=out,note="Choose the physical USB microphone by index/host API; names do not authenticate audio sources.")
def probe_rates(device):
    import sounddevice as sd
    if type(device) is not int or device<0:raise ValueError("Choose explicit microphone index")
    before=sd.query_devices(device,"input")
    results=[]
    for fs in RATES:
        try:
            sd.check_input_settings(device=device,channels=1,dtype="float32",samplerate=fs)
            results.append(dict(sample_rate_hz=fs,nominal_sample_us=1e6/fs,reported_supported=True))
        except Exception as e:results.append(dict(sample_rate_hz=fs,nominal_sample_us=1e6/fs,reported_supported=False,reason=str(e)))
    after=sd.query_devices(device,"input")
    if before["name"]!=after["name"] or before["hostapi"]!=after["hostapi"]:raise ValueError("Microphone identity changed during capability check")
    return dict(status="settings-checked-not-captured",index=device,name=before["name"],hostapi=int(before["hostapi"]),
                rates=results,physical_credit_bits=0,
                note="Host API reports whether requested mono float32 settings are supported. This does not measure native ADC rate, hidden resampling, actual timing precision or detector latency.")
