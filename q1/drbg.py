"""HMAC_DRBG with SHA-256, as specified in NIST SP 800-90A Rev. 1, section 10.1.2. Checked against the NIST CAVS
14.3 test vectors (tests/vectors). Security strength 256 bits."""
import hashlib
import hmac

from .secure import zeroise

OUTLEN = 32
MAX_REQUEST = 1 << 16                 # bytes per generate call (SP 800-90A allows 2^19 bits)
RESEED_INTERVAL = 1 << 48             # SP 800-90A maximum; Q1's reseed policy is far stricter


class ReseedRequired(Exception):
    pass


class HmacDrbg:
    def __init__(self, entropy_input, nonce, personalization=b""):
        if len(entropy_input) < 32:
            raise ValueError("HMAC_DRBG-SHA256 needs at least 256 bits of entropy input.")
        self.K = bytearray(OUTLEN)
        self.V = bytearray(b"\x01" * OUTLEN)
        self._update(bytes(entropy_input) + bytes(nonce) + bytes(personalization))
        self.reseed_counter = 1

    def _h(self, key, data):
        return hmac.new(bytes(key), data, hashlib.sha256).digest()

    def _update(self, provided=b""):
        K = self._h(self.K, bytes(self.V) + b"\x00" + provided)
        V = self._h(K, bytes(self.V))
        if provided:
            K = self._h(K, V + b"\x01" + provided)
            V = self._h(K, V)
        self.K[:], self.V[:] = K, V

    def reseed(self, entropy_input, additional=b""):
        if len(entropy_input) < 32:
            raise ValueError("Reseeding needs at least 256 bits of entropy input.")
        self._update(bytes(entropy_input) + bytes(additional))
        self.reseed_counter = 1

    def generate(self, n, additional=b""):
        if n > MAX_REQUEST:
            raise ValueError("At most %d bytes per request." % MAX_REQUEST)
        if self.reseed_counter > RESEED_INTERVAL:
            raise ReseedRequired()
        if additional:
            self._update(bytes(additional))
        out = bytearray()
        while len(out) < n:
            self.V[:] = self._h(self.K, bytes(self.V))
            out += self.V
        self._update(bytes(additional))
        self.reseed_counter += 1
        res = bytes(out[:n])
        zeroise(out)
        return res

    def destroy(self):
        zeroise(self.K)
        zeroise(self.V)
