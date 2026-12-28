"""SOEKS dosimeters. Identification only, for now.

Q1 can recognise a SOEKS device on USB, but it can't read individual pulses from it yet: the USB protocol isn't
published, and whether the device sends per-pulse time stamps is unknown. Run soeks_listen.py (listen-only) and
send the log; a read-only driver will be written from it. Q1 will never send commands to a SOEKS device that
could change its firmware or settings."""
from .base import Driver, Unsupported

USB_IDS = {(0x0E6A, 0x0122)}     # Megawin MA112 USB-to-UART bridge in the SOEKS driver package


class Soeks(Driver):
    def __init__(self, port, serial_number=""):
        self.port = port

    def open(self):
        raise Unsupported("SOEKS USB enumeration only; raw protocol and firmware unverified.")
