"""HOTP (RFC 4226) and TOTP (RFC 6238) from scratch, for learning how 2FA codes work."""
import base64
import hashlib
import hmac
import secrets
import struct
import sys
import time


def new_secret(nbytes=20):
    """Random shared secret, base32 encoded as authenticator apps expect."""
    return base64.b32encode(secrets.token_bytes(nbytes)).decode()


def decode_secret(text):
    cleaned = text.replace(" ", "").replace("-", "").upper()
    return base64.b32decode(cleaned + "=" * (-len(cleaned) % 8))


def hotp(key, counter, digits=6, algo="sha1"):
    """HMAC the 8-byte counter, then dynamic truncation to `digits` decimal digits."""
    mac = hmac.new(key, struct.pack(">Q", counter), algo).digest()
    offset = mac[-1] & 0x0F
    value = struct.unpack(">I", mac[offset:offset + 4])[0] & 0x7FFFFFFF
    return str(value % 10 ** digits).zfill(digits)


def totp(key, now=None, step=30, digits=6, algo="sha1"):
    now = time.time() if now is None else now
    return hotp(key, int(now // step), digits, algo)


def verify_totp(key, code, now=None, step=30, digits=6, algo="sha1", window=1):
    """Accept codes from `window` steps either side of now (clock drift).

    Compares in constant time and checks every step so timing reveals nothing.
    """
    now = time.time() if now is None else now
    counter = int(now // step)
    ok = False
    for delta in range(-window, window + 1):
        expected = hotp(key, counter + delta, digits, algo)
        ok |= hmac.compare_digest(expected.encode(), str(code).encode())
    return ok


def main(argv):
    if len(argv) == 1:
        print("secret:", new_secret())
        print("usage: python3 otp.py BASE32SECRET   # print the current code")
        return 0
    try:
        key = decode_secret(argv[1])
    except ValueError:
        print("error: not a valid base32 secret")
        return 1
    now = time.time()
    print("%s  (valid for %ds)" % (totp(key, now), 30 - int(now % 30)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
