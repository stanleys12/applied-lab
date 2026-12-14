import unittest

from otp import totp
from throttle import ThrottledVerifier

KEY = b"12345678901234567890"
T = 1_700_000_000


def fail(tv, n, start=T, user="a"):
    for i in range(n):
        tv.verify(user, KEY, "000000", start + i)


class ThrottleTest(unittest.TestCase):
    def test_locks_after_max_failures_even_for_right_code(self):
        tv = ThrottledVerifier(max_failures=3, base_lock=60)
        fail(tv, 3)
        self.assertEqual(tv.verify("a", KEY, totp(KEY, T + 5), T + 5), (False, "locked"))
        self.assertEqual(tv.retry_after("a", T + 5), 57)
        self.assertTrue(tv.verify("a", KEY, totp(KEY, T + 70), T + 70)[0])

    def test_backoff_doubles_and_caps(self):
        tv = ThrottledVerifier(max_failures=1, base_lock=60, max_lock=100)
        tv.verify("a", KEY, "000000", T)
        self.assertEqual(tv.retry_after("a", T), 60)
        tv.verify("a", KEY, "000000", T + 60)
        self.assertEqual(tv.retry_after("a", T + 60), 100)  # 120 capped

    def test_success_resets_counters(self):
        tv = ThrottledVerifier(max_failures=3)
        fail(tv, 2)
        self.assertTrue(tv.verify("a", KEY, totp(KEY, T + 3), T + 3)[0])
        fail(tv, 2, T + 40)
        self.assertNotEqual(tv.verify("a", KEY, "000000", T + 45)[1], "locked")

    def test_old_failures_expire_and_users_independent(self):
        tv = ThrottledVerifier(max_failures=3, fail_window=100)
        fail(tv, 2)
        tv.verify("a", KEY, "000000", T + 500)  # earlier two aged out
        self.assertEqual(tv.retry_after("a", T + 500), 0)
        fail(tv, 3, T, user="b")
        self.assertEqual(tv.retry_after("a", T + 501), 0)


if __name__ == "__main__":
    unittest.main()
