"""Build and smoke-test an unsigned Windows onedir application on Windows only."""
from pathlib import Path
import sys, subprocess, tempfile, struct, hashlib, shutil, importlib.metadata
if sys.platform!="win32" or struct.calcsize("P") != 8:
    raise SystemExit("Native Windows Python is required; do not cross-label a Linux build.")
import sounddevice
root=Path(__file__).resolve().parents[1]
out=root/"windows-build"
target=out/"Q1-Acoustic-Studio"
if target.exists():raise SystemExit("Move the previous windows-build/Q1-Acoustic-Studio directory away before rebuilding")
data=Path(sounddevice.__file__).parent/"_sounddevice_data"/"portaudio-binaries"
dlls=sorted(data.glob("*.dll"))
if not dlls:raise SystemExit("PortAudio DLLs missing from the Windows sounddevice installation")
cmd=[sys.executable,"-m","PyInstaller","--noconfirm","--clean","--onedir","--windowed",
     "--paths",str(root),"--name","Q1-Acoustic-Studio","--distpath",str(out),"--workpath",str(out/"work"),"--specpath",str(out),
     "--hidden-import","sounddevice","--hidden-import","_sounddevice","--collect-submodules","scipy.optimize","--collect-submodules","scipy.stats"]
for dll in dlls:cmd.extend(["--add-binary",str(dll)+";_sounddevice_data/portaudio-binaries"])
cmd.append(str(root/"tools"/"studio_entry.py"))
subprocess.run(cmd,check=True,cwd=root)
# Ensure the output really is an x86-64 Windows GUI executable.
exe=target/"Q1-Acoustic-Studio.exe"
with exe.open("rb") as f:
    if f.read(2)!=b"MZ":raise SystemExit("Missing DOS/PE signature")
    f.seek(0x3c);off=struct.unpack("<I",f.read(4))[0]
    f.seek(off)
    if f.read(4)!=b"PE\0\0" or struct.unpack("<H",f.read(2))[0]!=0x8664:
        raise SystemExit("Not a native x86-64 PE executable")
    f.seek(off+24)
    if struct.unpack("<H",f.read(2))[0]!=0x20b:raise SystemExit("Not PE32+")
    f.seek(off+24+68)
    if struct.unpack("<H",f.read(2))[0]!=2:raise SystemExit("Not a Windows GUI PE")
# Retain distribution notice files without copying unrelated interpreter files.
notices=target/"Third-party-notices"
notices.mkdir()
for name in ("numpy","scipy","sounddevice","cffi","pycparser","pyinstaller","pyinstaller-hooks-contrib"):
    try:dist=importlib.metadata.distribution(name)
    except importlib.metadata.PackageNotFoundError:continue
    for f in dist.files or []:
        if not (".dist-info/" in str(f).replace("\\","/") and any(k in f.name.lower() for k in ("license","licence","notice","copying"))):continue
        src=Path(dist.locate_file(f));dst=notices/name/str(f).split(".dist-info",1)[-1].lstrip("/\\")
        if src.is_file():dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
for candidate in (Path(sys.base_prefix)/"LICENSE.txt",Path(sys.base_prefix)/"LICENSE"):
    if candidate.is_file():shutil.copy2(candidate,notices/"CPython-LICENSE.txt");break
(out/"windows-pe.txt").write_text("PE32+ x86-64 Windows GUI executable verified. SHA256: "+hashlib.sha256(exe.read_bytes()).hexdigest()+"\n",encoding="utf-8")
with tempfile.TemporaryDirectory() as d:
    evidence=Path(d)/"smoke.txt"
    subprocess.run([str(target/"Q1-Acoustic-Studio.exe"),"--self-test",str(evidence)],check=True,timeout=120)
    if not evidence.exists() or "gate check passed" not in evidence.read_text():raise SystemExit("Packaged smoke failed")
    (out/"packaging-smoke.txt").write_text(evidence.read_text(),encoding="utf-8")
print("Unsigned native candidate:",target)
