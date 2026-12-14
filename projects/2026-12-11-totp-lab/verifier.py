"""Server-side TOTP verifier: rejects replayed codes and tracks per-user clock drift."""
import hmac
import time

from otp import hotp


class Verifier:
    """Stateful verifier. State per user: last accepted counter and observed drift.

    A code is only accepted if its time-step counter is strictly greater than the
    last accepted one (RFC 6238 section 5.2), so a code that was sniffed or
    shoulder-surfed cannot be used a second time, even within its window.
    """

    def __init__(self, step=30, digits=6, algo="sha1", window=1):
        self.step, self.digits, self.algo, self.window = step, digits, algo, window
        self.last_counter = {}   # user -> last accepted counter
        self.drift = {}          # user -> steps the client clock is off (client - server)

    def verify(self, user, key, code, now=None):
        """Return (ok, reason). reason is one of: ok, bad_format, invalid, replay."""
        now = time.time() if now is None else now
        code = str(code)
        if len(code) != self.digits or not code.isdigit():
            return False, "bad_format"
        base = int(now // self.step)
        matched = None
        for delta in range(-self.window, self.window + 1):  # no early exit
            expected = hotp(key, base + delta, self.digits, self.algo)
            if hmac.compare_digest(expected.encode(), code.encode()) and matched is None:
                matched = base + delta
        if matched is None:
            return False, "invalid"
        if matched <= self.last_counter.get(user, -1):
            return False, "replay"
        self.last_counter[user] = matched
        self.drift[user] = matched - base
        return True, "ok"

    def suggested_offset(self, user):
        """Seconds to shift server time to centre this user's window on their clock."""
        return self.drift.get(user, 0) * self.step


if __name__ == "__main__":
    from otp import decode_secret, new_secret, totp
    key, v, t = decode_secret(new_secret()), Verifier(), 1_700_000_000
    code = totp(key, t)
    print("first use :", v.verify("alice", key, code, t))
    print("replay    :", v.verify("alice", key, code, t + 5))
    print("drift     :", v.verify("alice", key, totp(key, t + 90), t + 60),
          "offset", v.suggested_offset("alice"))
