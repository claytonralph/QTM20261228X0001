"""Q1: scientific entropy acquisition, analysis, conditioning and distribution. LABORATORY USE ONLY.

Programs that just want random bytes:      q1.connect().random_bytes(32)
Running the platform in-process:           q1.Platform(q1.Mode.HYBRID, make_driver, model).start()
Science on a recording:                    q1.analyse(q1.read_events("x.q1ev")[1])
"""
from .acquisition import Acquisition
from .analysis import analyse, report_markdown
from .characterise import Model, characterise
from .client import Client, Q1Error, connect
from .conditioner import Conditioner
from .drbg import HmacDrbg
from .drivers import (AudioFile, AudioInput, ClickDetector, Corrupted, DeviceError, Disconnected, Driver, GenesisArduino, Replay, Simulated, Soeks,
                      Unsupported, discover, find)
from .events import DeviceInfo, Event, Flag
from .guardian import Guardian, State
from .platform import Mode, ModeError, Platform
from .pool import InsufficientEntropy, Pool
from .storage import read_events, writer

__version__ = "0.3.2.dev18+recovery.1"
