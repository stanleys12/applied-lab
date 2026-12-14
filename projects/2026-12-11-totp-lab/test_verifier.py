import unittest

from otp import totp
from verifier import Verifier

KEY = b"12345678901234567890"
T = 1_700_000_010


class VerifierTest(unittest.TestCase):
    def test_accepts_then_rejects_replay(self):
        v = Verifier()
        code = totp(KEY, T)
        self.assertEqual(v.verify("a", KEY, code, T), (True, "ok"))
        self.assertEqual(v.verify("a", KEY, code, T + 1), (False, "replay"))

    def test_replay_is_per_user(self):
        v = Verifier()
        code = totp(KEY, T)
        self.assertTrue(v.verify("a", KEY, code, T)[0])
        self.assertTrue(v.verify("b", KEY, code, T)[0])

    def test_older_step_rejected_after_newer(self):
        v = Verifier()
        self.assertTrue(v.verify("a", KEY, totp(KEY, T + 30), T)[0])
        self.assertEqual(v.verify("a", KEY, totp(KEY, T - 30), T), (False, "replay"))

    def test_drift_tracking(self):
        v = Verifier()
        self.assertTrue(v.verify("a", KEY, totp(KEY, T + 30), T)[0])
        self.assertEqual(v.suggested_offset("a"), 30)

    def test_bad_format_and_invalid(self):
        v = Verifier()
        self.assertEqual(v.verify("a", KEY, "12ab56", T), (False, "bad_format"))
        self.assertEqual(v.verify("a", KEY, "123", T), (False, "bad_format"))
        self.assertEqual(v.verify("a", KEY, "000000", T), (False, "invalid"))
        self.assertEqual(v.verify("a", KEY, totp(KEY, T + 300), T), (False, "invalid"))


if __name__ == "__main__":
    unittest.main()
