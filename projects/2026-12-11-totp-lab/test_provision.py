import unittest

from otp import decode_secret, totp
from provision import build_uri, parse_uri

SECRET = "GEZDGNBVGY3TQOJQGEZDGNBVGY3TQOJQ"  # RFC test key, base32


class ProvisionTest(unittest.TestCase):
    def test_round_trip_with_awkward_names(self):
        uri = build_uri(SECRET, "bob smith&co@x.com", "Acme: Inc".replace(":", ""),
                        algo="sha256", digits=8, period=60)
        info = parse_uri(uri)
        self.assertEqual(info["account"], "bob smith&co@x.com")
        self.assertEqual(info["issuer"], "Acme Inc")
        self.assertEqual((info["algo"], info["digits"], info["period"]), ("sha256", 8, 60))
        self.assertEqual(decode_secret(info["secret"]), b"12345678901234567890")

    def test_parsed_params_drive_totp(self):
        info = parse_uri(build_uri(SECRET, "a", "I"))
        key = decode_secret(info["secret"])
        self.assertEqual(totp(key, 59, info["period"], info["digits"], info["algo"]), "287082")

    def test_defaults_and_unprefixed_label(self):
        info = parse_uri("otpauth://totp/carol?secret=" + SECRET)
        self.assertEqual((info["account"], info["issuer"], info["digits"]), ("carol", "", 6))

    def test_rejections(self):
        bad = ["otpauth://hotp/a?secret=" + SECRET, "http://totp/a?secret=" + SECRET,
               "otpauth://totp/a", "otpauth://totp/a?secret=!!!",
               "otpauth://totp/a?secret=%s&digits=9" % SECRET,
               "otpauth://totp/a?secret=%s&algorithm=MD5" % SECRET,
               "otpauth://totp/A:a?secret=%s&issuer=B" % SECRET,
               "otpauth://totp/a?secret=%s&period=0" % SECRET]
        for uri in bad:
            with self.assertRaises(ValueError, msg=uri):
                parse_uri(uri)
        with self.assertRaises(ValueError):
            build_uri(SECRET, "a", "x:y")


if __name__ == "__main__":
    unittest.main()
