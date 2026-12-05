"""A small double-entry ledger. Money is held as integer cents, never floats.

Each transaction is a set of postings that must sum to zero: positive amounts
are debits, negative amounts are credits.
"""
import datetime
import re
from dataclasses import dataclass

ACCOUNT_TYPES = ("assets", "liabilities", "equity", "income", "expenses")
_AMOUNT = re.compile(r"(-?)([0-9]+)(?:\.([0-9]{1,2}))?")


class LedgerError(ValueError):
    pass


def parse_amount(text):
    """'-12.5' -> -1250. Rejects anything that would need rounding."""
    match = _AMOUNT.fullmatch(text)
    if not match:
        raise LedgerError("bad amount: %r" % text)
    sign, whole, frac = match.groups()
    cents = int(whole) * 100 + int((frac or "").ljust(2, "0"))
    return -cents if sign else cents


def format_amount(cents):
    whole, frac = divmod(abs(cents), 100)
    return "%s%d.%02d" % ("-" if cents < 0 else "", whole, frac)


@dataclass(frozen=True)
class Transaction:
    date: datetime.date
    description: str
    postings: tuple  # ((account, cents), ...)


class Ledger:
    def __init__(self):
        self.accounts = set()
        self.transactions = []

    def open(self, name):
        """Open an account such as 'assets:bank'. The first part is its type."""
        parts = name.split(":")
        if parts[0] not in ACCOUNT_TYPES or not all(parts):
            raise LedgerError("account must start with one of %s: %r"
                              % (", ".join(ACCOUNT_TYPES), name))
        if name in self.accounts:
            raise LedgerError("account already open: %s" % name)
        self.accounts.add(name)

    def post(self, date, description, postings):
        """Validate everything first, so a rejected transaction changes nothing."""
        postings = tuple(postings)
        if len(postings) < 2:
            raise LedgerError("a transaction needs at least two postings")
        for account, cents in postings:
            if account not in self.accounts:
                raise LedgerError("unknown account: %s" % account)
            if type(cents) is not int or cents == 0:
                raise LedgerError("amounts must be non-zero integer cents")
        total = sum(cents for _, cents in postings)
        if total:
            raise LedgerError("unbalanced by %s" % format_amount(total))
        txn = Transaction(date, description, postings)
        self.transactions.append(txn)
        return txn

    def balance(self, prefix, as_of=None):
        """Sum for an account and its sub-accounts, up to and including `as_of`."""
        return sum(cents for t in self.transactions if as_of is None or t.date <= as_of
                   for account, cents in t.postings
                   if account == prefix or account.startswith(prefix + ":"))

    def trial_balance(self, as_of=None):
        """[(account, cents)] for every open account. The amounts sum to zero."""
        totals = dict.fromkeys(self.accounts, 0)
        for t in self.transactions:
            if as_of is None or t.date <= as_of:
                for account, cents in t.postings:
                    totals[account] += cents
        return sorted(totals.items())


def demo():
    book = Ledger()
    for name in ("assets:bank", "equity:opening", "income:salary",
                 "expenses:rent", "liabilities:card", "expenses:food"):
        book.open(name)
    day = datetime.date(2026, 1, 1)
    for offset, text, debit, credit, amount in (
            (0, "opening balance", "assets:bank", "equity:opening", "1000"),
            (4, "salary", "assets:bank", "income:salary", "3200"),
            (5, "rent", "expenses:rent", "assets:bank", "1450"),
            (9, "groceries on card", "expenses:food", "liabilities:card", "86.40")):
        cents = parse_amount(amount)
        book.post(day + datetime.timedelta(offset), text, [(debit, cents), (credit, -cents)])
    return book


if __name__ == "__main__":
    rows = demo().trial_balance()
    for account, cents in rows:
        print("%-20s %10s" % (account, format_amount(cents)))
    print("%-20s %10s" % ("total", format_amount(sum(c for _, c in rows))))
