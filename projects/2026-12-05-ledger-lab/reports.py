"""Income statement and balance sheet built on Ledger.

Signs are flipped for display so income, liabilities and equity read as
positive numbers. The balance sheet folds net income into equity, which is
what makes assets == liabilities + equity hold before the books are closed.
"""
import datetime
import sys

from journal import parse_journal
from ledger import format_amount


def _section(book, kind, start, end):
    """Per-account totals for one account type within [start, end]."""
    totals = {}
    for t in book.transactions:
        if (start and t.date < start) or (end and t.date > end):
            continue
        for account, cents in t.postings:
            if account.split(":")[0] == kind:
                totals[account] = totals.get(account, 0) + cents
    return sorted((a, c) for a, c in totals.items() if c)


def income_statement(book, start=None, end=None):
    """Returns (income rows, expense rows, net income); income is shown positive."""
    income = [(a, -c) for a, c in _section(book, "income", start, end)]
    expenses = _section(book, "expenses", start, end)
    net = sum(c for _, c in income) - sum(c for _, c in expenses)
    return income, expenses, net


def balance_sheet(book, as_of=None):
    """Returns (assets, liabilities, equity, check) where check must be zero."""
    assets = _section(book, "assets", None, as_of)
    liabilities = [(a, -c) for a, c in _section(book, "liabilities", None, as_of)]
    equity = [(a, -c) for a, c in _section(book, "equity", None, as_of)]
    net = income_statement(book, None, as_of)[2]
    if net:
        equity.append(("equity:retained earnings (period)", net))
    check = (sum(c for _, c in assets) - sum(c for _, c in liabilities)
             - sum(c for _, c in equity))
    return assets, liabilities, equity, check


def _block(title, rows, total=None):
    lines = [title]
    lines += ["  %-30s %10s" % (a, format_amount(c)) for a, c in rows]
    lines.append("  %-30s %10s" % ("total", format_amount(
        sum(c for _, c in rows) if total is None else total)))
    return lines


def render(book, start=None, end=None):
    income, expenses, net = income_statement(book, start, end)
    lines = ["INCOME STATEMENT"] + _block("Income", income) + _block("Expenses", expenses)
    lines.append("Net income%24s" % format_amount(net))
    assets, liabilities, equity, check = balance_sheet(book, end)
    lines += ["", "BALANCE SHEET"] + _block("Assets", assets)
    lines += _block("Liabilities", liabilities) + _block("Equity", equity)
    lines.append("Out of balance by %s" % format_amount(check))
    return "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit("usage: python3 reports.py FILE.journal [YYYY-MM-DD as-of]")
    end = datetime.date.fromisoformat(sys.argv[2]) if len(sys.argv) == 3 else None
    with open(sys.argv[1]) as handle:
        print(render(parse_journal(handle.read()), end=end))
