import unittest

from journal import parse_journal
from ledger import LedgerError
from reconcile import parse_statement, reconcile

with open("example.journal") as _h:
    BOOK = parse_journal(_h.read())
BANK = "assets:bank"


class ReconcileTest(unittest.TestCase):
    def test_example(self):
        with open("example.statement.csv") as handle:
            stmt = parse_statement(handle.read())
        matched, bank_only, ledger_only = reconcile(BOOK, BANK, stmt)
        self.assertEqual(len(matched), 3)
        self.assertEqual([r[3] for r in bank_only], [-450])
        self.assertEqual(ledger_only, [])

    def test_window_and_one_to_one(self):
        stmt = parse_statement("2026-01-01,a,10.00\n2026-01-01,b,10.00\n")
        book = parse_journal("open assets:bank\nopen income:x\n"
                             "2026-01-02 p\n assets:bank 10\n income:x\n")
        matched, bank_only, _ = reconcile(book, BANK, stmt)
        self.assertEqual((len(matched), len(bank_only)), (1, 1))
        _, bank_only, ledger_only = reconcile(book, BANK, stmt[:1], window=0)
        self.assertEqual((len(bank_only), len(ledger_only)), (1, 1))

    def test_bad_statement(self):
        for text in ("2026-01-01,a\n", "nope,a,1.00\n", "2026-01-01,a,1.005\n"):
            with self.assertRaises(LedgerError):
                parse_statement(text)


if __name__ == "__main__":
    unittest.main()
