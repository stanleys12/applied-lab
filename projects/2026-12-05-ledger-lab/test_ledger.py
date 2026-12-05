import datetime
import unittest

import ledger
from ledger import LedgerError

DAY = datetime.date(2026, 1, 1)


class AmountTest(unittest.TestCase):
    def test_parse_and_format(self):
        for text, cents in (("0", 0), ("12.5", 1250), ("-0.05", -5), ("3.07", 307)):
            self.assertEqual(ledger.parse_amount(text), cents)
        self.assertEqual(ledger.format_amount(-5), "-0.05")

    def test_rejects_ambiguous_input(self):
        for text in ("1.005", "1,000", "1e3", "", " 1", ".5", "NaN"):
            with self.assertRaises(LedgerError, msg=text):
                ledger.parse_amount(text)


class LedgerTest(unittest.TestCase):
    def setUp(self):
        self.book = ledger.Ledger()
        self.book.open("assets:bank")
        self.book.open("income:salary")

    def test_rejected_transactions_change_nothing(self):
        for postings in ([("assets:bank", 5)],
                         [("assets:bank", 5), ("income:salary", -4)],
                         [("assets:bank", 5), ("income:other", -5)],
                         [("assets:bank", 5.0), ("income:salary", -5.0)],
                         [("assets:bank", 0), ("income:salary", 0)]):
            with self.assertRaises(LedgerError):
                self.book.post(DAY, "bad", postings)
        self.assertEqual(self.book.transactions, [])

    def test_account_names(self):
        for name in ("bank", "assets:", "assets::x", "assets:bank"):
            with self.assertRaises(LedgerError, msg=name):
                self.book.open(name)

    def test_balance_covers_subaccounts_and_as_of(self):
        self.book.open("assets:bank:savings")
        self.book.open("assets:banknotes")
        for offset, account in enumerate(("assets:bank", "assets:bank:savings",
                                          "assets:banknotes")):
            self.book.post(DAY + datetime.timedelta(offset), "pay",
                           [(account, 100), ("income:salary", -100)])
        self.assertEqual(self.book.balance("assets:bank"), 200)
        self.assertEqual(self.book.balance("assets:bank", as_of=DAY), 100)

    def test_demo_trial_balance_sums_to_zero(self):
        rows = ledger.demo().trial_balance()
        self.assertEqual(sum(c for _, c in rows), 0)
        self.assertEqual(dict(rows)["assets:bank"], 275000)


if __name__ == "__main__":
    unittest.main()
