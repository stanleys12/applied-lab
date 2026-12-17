"""Single-use backup codes, stored only as salted hashes.

Codes are 10 chars from an unambiguous alphabet (~50 bits), shown to the user once.
The server keeps (salt, PBKDF2 hash) per code, so a database leak does not reveal
usable codes. Redeeming a code burns it. Input is normalised so users can type
`abcde-fghjk` in any case. Redemption goes through the throttle in real use.
"""
import hashlib
import hmac
import secrets

ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"  # no I, L, O, 0, 1
LENGTH = 10
ITERATIONS = 100_000


def _normalise(code):
    return code.replace("-", "").replace(" ", "").upper()


def _hash(salt, code):
    return hashlib.pbkdf2_hmac("sha256", code.encode(), salt, ITERATIONS)


def _pretty(code):
    return code[:LENGTH // 2] + "-" + code[LENGTH // 2:]


class BackupCodes:
    def __init__(self):
        self.store = {}  # user -> list of [salt, hash, used]

    def generate(self, user, count=8):
        """Replace any existing codes; return the plaintext codes (shown once)."""
        plain, entries = [], []
        for _ in range(count):
            code = "".join(secrets.choice(ALPHABET) for _ in range(LENGTH))
            salt = secrets.token_bytes(16)
            entries.append([salt, _hash(salt, code), False])
            plain.append(_pretty(code))
        self.store[user] = entries
        return plain

    def remaining(self, user):
        return sum(1 for e in self.store.get(user, []) if not e[2])

    def redeem(self, user, code):
        """True once per valid code. Checks every entry so timing is uniform."""
        code = _normalise(str(code))
        if len(code) != LENGTH or any(c not in ALPHABET for c in code):
            return False
        hit = None
        for entry in self.store.get(user, []):
            match = hmac.compare_digest(_hash(entry[0], code), entry[1])
            if match and not entry[2] and hit is None:
                hit = entry
        if hit is None:
            return False
        hit[2] = True
        return True


if __name__ == "__main__":
    b = BackupCodes()
    codes = b.generate("alice", 3)
    print("codes:", codes)
    print("redeem :", b.redeem("alice", codes[0].lower()))
    print("reuse  :", b.redeem("alice", codes[0]))
    print("left   :", b.remaining("alice"))
