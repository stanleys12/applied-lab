import unittest

from journal import parse_journal
from ledger import LedgerError

HEAD = "open assets:bank\nopen income:salary\n"


class JournalTest(unittest.TestCase):
    def test_example_file(self):
        with open("example.journal") as handle:
            book = parse_journal(handle.read())
        totals = dict(book.trial_balance())
        self.assertEqual(totals["assets:bank"], 275000)
        self.assertEqual(totals["liabilities:card"], -8640)
        self.assertEqual(len(book.transactions), 4)

    def test_inferred_amount_and_comments(self):
        book = parse_journal(HEAD + "2026-01-01 pay ; hi\n  assets:bank 5\n  income:salary\n")
        self.assertEqual(book.transactions[0].postings,
                         (("assets:bank", 500), ("income:salary", -500)))

    def test_errors_have_line_numbers(self):
        cases = {
            HEAD + "2026-01-01 x\n  assets:bank 5\n  income:salary -4\n": "line 3",
            HEAD + "  assets:bank 5\n": "line 3",
            HEAD + "2026-13-01 x\n": "line 3",
            HEAD + "2026-01-01 x\n  assets:bank\n  income:salary\n": "line 3",
            HEAD + "2026-01-01 x\n  assets:bank 1.005\n  income:salary\n": "line 4",
            "open bank\n": "line 1",
        }
        for text, where in cases.items():
            with self.assertRaises(LedgerError, msg=text) as ctx:
                parse_journal(text)
            self.assertTrue(str(ctx.exception).startswith(where), str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
