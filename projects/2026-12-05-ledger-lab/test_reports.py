import datetime
import unittest

import reports
from journal import parse_journal


def example():
    with open("example.journal") as handle:
        return parse_journal(handle.read())


class ReportsTest(unittest.TestCase):
    def test_income_statement(self):
        income, expenses, net = reports.income_statement(example())
        self.assertEqual(income, [("income:salary", 320000)])
        self.assertEqual(expenses, [("expenses:food", 8640), ("expenses:rent", 145000)])
        self.assertEqual(net, 320000 - 8640 - 145000)

    def test_period_filter(self):
        _, _, net = reports.income_statement(
            example(), start=datetime.date(2026, 1, 6), end=datetime.date(2026, 1, 6))
        self.assertEqual(net, -145000)

    def test_balance_sheet_always_balances(self):
        book = example()
        for day in (None, datetime.date(2026, 1, 1), datetime.date(2026, 1, 7)):
            assets, liabilities, equity, check = reports.balance_sheet(book, day)
            self.assertEqual(check, 0, day)
        assets, liabilities, equity, _ = reports.balance_sheet(book)
        self.assertEqual(sum(c for _, c in assets), 275000)
        self.assertEqual(liabilities, [("liabilities:card", 8640)])

    def test_render_mentions_sections(self):
        text = reports.render(example())
        for word in ("INCOME STATEMENT", "BALANCE SHEET", "Net income", "Out of balance by 0.00"):
            self.assertIn(word, text)


if __name__ == "__main__":
    unittest.main()
