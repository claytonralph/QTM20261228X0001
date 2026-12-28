"""Non-overridable public release policy for the recovery milestone."""
PHYSICAL_RELEASE = SECURE_IPC_RELEASE = USB_CAPTURE_RELEASE = False
PHYSICAL_REASON = "Physical entropy release blocked pending real physical qualification."
IPC_REASON = "Secure IPC release blocked pending independent qualification."
USB_REASON = "USB enumeration only; no serial opening, probing or firmware changes."
