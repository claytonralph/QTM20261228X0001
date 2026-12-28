"""No-overwrite, complete-file publication of verified evidence.

Stage in the destination directory/volume. Windows rename refuses an existing
destination; POSIX hard link creates a new name atomically without replacement.
If a filesystem cannot support the primitive, fail closed rather than expose
a partially copied final archive. This is not a power-loss durability proof.
"""
import os
from pathlib import Path

def publish(stage,out,cancel=None):
    stage,out=Path(stage),Path(out)
    # Flush the staged bytes before publishing the final name.
    with stage.open("r+b") as f:
        f.flush()
        os.fsync(f.fileno())
    if cancel is not None and cancel.is_set():raise InterruptedError("Capture cancelled before publication")
    if os.name=="nt":os.rename(stage,out)
    else:os.link(stage,out)
    # The caller owns a temporary directory and removes the stage on exit.
