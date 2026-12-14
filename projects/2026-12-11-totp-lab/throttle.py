"""Attempt throttling: a 6-digit code has only 10^6 values, so guessing must be rate-limited.

Failed attempts within `fail_window` seconds count against a user. After
`max_failures`, the user is locked out for `base_lock` seconds, doubling for each
consecutive lockout (capped at `max_lock`). A success clears the counters. While
locked out, even a correct code is refused and does NOT reach the verifier, so an
attacker cannot learn whether a guess was right by watching for the lock.
"""
from verifier import Verifier


class ThrottledVerifier:
    def __init__(self, verifier=None, max_failures=5, fail_window=300,
                 base_lock=60, max_lock=3600):
        self.verifier = verifier or Verifier()
        self.max_failures, self.fail_window = max_failures, fail_window
        self.base_lock, self.max_lock = base_lock, max_lock
        self.failures = {}      # user -> list of failure timestamps
        self.locked_until = {}  # user -> timestamp
        self.lockouts = {}      # user -> consecutive lockout count

    def retry_after(self, user, now):
        return max(0, self.locked_until.get(user, 0) - now)

    def verify(self, user, key, code, now):
        """Return (ok, reason); reason adds 'locked' to the Verifier's reasons."""
        if self.retry_after(user, now) > 0:
            return False, "locked"
        ok, reason = self.verifier.verify(user, key, code, now)
        if ok:
            self.failures.pop(user, None)
            self.lockouts.pop(user, None)
            return True, "ok"
        recent = [t for t in self.failures.get(user, []) if now - t < self.fail_window]
        recent.append(now)
        self.failures[user] = recent
        if len(recent) >= self.max_failures:
            n = self.lockouts.get(user, 0)
            self.locked_until[user] = now + min(self.base_lock * 2 ** n, self.max_lock)
            self.lockouts[user] = n + 1
            self.failures[user] = []
        return False, reason


if __name__ == "__main__":
    from otp import totp
    key, tv, t = b"12345678901234567890", ThrottledVerifier(), 1_700_000_000
    for i in range(5):
        print("guess", i, tv.verify("alice", key, "%06d" % i, t + i))
    print("right code while locked:", tv.verify("alice", key, totp(key, t + 10), t + 10))
    print("retry after", tv.retry_after("alice", t + 10), "s")
    print("after lock:", tv.verify("alice", key, totp(key, t + 70), t + 70))
