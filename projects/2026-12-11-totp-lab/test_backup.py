import unittest

from backup import BackupCodes


class BackupTest(unittest.TestCase):
    def setUp(self):
        self.b = BackupCodes()
        self.codes = self.b.generate("a", 4)

    def test_single_use(self):
        self.assertTrue(self.b.redeem("a", self.codes[0]))
        self.assertFalse(self.b.redeem("a", self.codes[0]))
        self.assertEqual(self.b.remaining("a"), 3)

    def test_normalisation(self):
        self.assertTrue(self.b.redeem("a", self.codes[1].lower().replace("-", " ")))

    def test_wrong_user_and_garbage(self):
        self.assertFalse(self.b.redeem("b", self.codes[0]))
        self.assertFalse(self.b.redeem("a", "short"))
        self.assertFalse(self.b.redeem("a", "0000000000"))  # outside alphabet

    def test_only_hashes_stored_and_regenerate_invalidates(self):
        for salt, digest, _ in self.b.store["a"]:
            for c in self.codes:
                self.assertNotIn(c.replace("-", "").encode(), digest + salt)
        self.b.generate("a", 2)
        self.assertFalse(self.b.redeem("a", self.codes[2]))
        self.assertEqual(self.b.remaining("a"), 2)

    def test_codes_unique(self):
        self.assertEqual(len(set(self.codes)), len(self.codes))


if __name__ == "__main__":
    unittest.main()
