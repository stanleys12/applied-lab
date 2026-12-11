import unittest

from otp import decode_secret, hotp, new_secret, totp, verify_totp

K1 = b"12345678901234567890"
K256 = b"12345678901234567890123456789012"
K512 = b"1234567890123456789012345678901234567890123456789012345678901234"


class OtpTest(unittest.TestCase):
    def test_rfc4226_vectors(self):
        want = ["755224", "287082", "359152", "969429", "338314",
                "254676", "287922", "162583", "399871", "520489"]
        self.assertEqual([hotp(K1, i) for i in range(10)], want)

    def test_rfc6238_vectors(self):
        cases = [(59, "94287082", "sha1", K1), (59, "46119246", "sha256", K256),
                 (59, "90693936", "sha512", K512),
                 (1111111109, "07081804", "sha1", K1),
                 (20000000000, "65353130", "sha1", K1)]
        for now, code, algo, key in cases:
            self.assertEqual(totp(key, now, digits=8, algo=algo), code)

    def test_verify_window(self):
        code = totp(K1, 1000)
        self.assertTrue(verify_totp(K1, code, now=1000))
        self.assertTrue(verify_totp(K1, code, now=1000 + 30))
        self.assertFalse(verify_totp(K1, code, now=1000 + 90))
        self.assertFalse(verify_totp(K1, "000000", now=1000))

    def test_secret_roundtrip(self):
        secret = new_secret()
        self.assertEqual(len(decode_secret(secret)), 20)
        spaced = " ".join(secret[i:i + 4].lower() for i in range(0, len(secret), 4))
        self.assertEqual(decode_secret(spaced), decode_secret(secret))


if __name__ == "__main__":
    unittest.main()
