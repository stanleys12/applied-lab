import unittest

from chain import GENESIS, build_chain, verify
from journal import parse_journal

with open("example.journal") as _h:
    TEXT = _h.read()


class ChainTest(unittest.TestCase):
    def setUp(self):
        self.sealed = build_chain(parse_journal(TEXT))

    def test_intact(self):
        self.assertEqual(len(self.sealed), 4)
        self.assertIsNone(verify(parse_journal(TEXT), self.sealed, head=self.sealed[-1]))

    def test_edit_is_located(self):
        book = parse_journal(TEXT.replace("1450.00", "1400.00"))
        self.assertIn("transaction 3", verify(book, self.sealed))

    def test_reorder(self):
        book = parse_journal(TEXT)
        book.transactions[0], book.transactions[1] = book.transactions[1], book.transactions[0]
        self.assertIn("transaction 1", verify(book, self.sealed))

    def test_truncation_and_append(self):
        book = parse_journal(TEXT)
        book.transactions.pop()
        self.assertIn("missing", verify(book, self.sealed))
        # a re-sealed shorter chain only betrays itself against an anchored head
        shorter = build_chain(book)
        self.assertIsNone(verify(book, shorter))
        self.assertIn("anchored head", verify(book, shorter, head=self.sealed[-1]))
        self.assertIn("added", verify(parse_journal(TEXT), shorter))

    def test_empty_ledger(self):
        book = parse_journal("open assets:bank\n")
        self.assertEqual(build_chain(book), [])
        self.assertIn("anchored head", verify(book, [], head=self.sealed[-1]))
        self.assertIsNone(verify(book, [], head=GENESIS))


if __name__ == "__main__":
    unittest.main()
