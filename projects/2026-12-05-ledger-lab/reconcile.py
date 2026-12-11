"""Reconcile a bank statement (CSV: date,description,amount) with a ledger account.

Matching is one-to-one: a bank line matches a posting with the same amount
dated within `window` days. Closest date wins, ties go to the earliest entry.
Positive statement amounts are deposits (debits to the asset account).
"""
import csv
import datetime
import io
import sys

from ledger import LedgerError, format_amount, parse_amount
from journal import parse_journal


def parse_statement(text):
    """-> [(lineno, date, description, cents)]"""
    rows = []
    for lineno, row in enumerate(csv.reader(io.StringIO(text)), 1):
        if not row or row[0].strip().lower() == "date":
            continue
        try:
            if len(row) != 3:
                raise LedgerError("expected date,description,amount")
            date = datetime.date.fromisoformat(row[0].strip())
            rows.append((lineno, date, row[1].strip(), parse_amount(row[2].strip())))
        except (ValueError, LedgerError) as err:
            raise LedgerError("statement line %d: %s" % (lineno, err))
    return rows


def reconcile(book, account, statement, window=3):
    """-> (matched, bank_only, ledger_only).

    matched: [(statement row, (date, description, cents))]; the unmatched lists
    hold statement rows and ledger entries respectively.
    """
    entries = [(t.date, t.description, cents) for t in book.transactions
               for acct, cents in t.postings if acct == account]
    free = list(range(len(entries)))
    matched, bank_only = [], []
    for row in sorted(statement, key=lambda r: r[1]):
        _, date, _, cents = row
        options = [i for i in free if entries[i][2] == cents
                   and abs((entries[i][0] - date).days) <= window]
        if not options:
            bank_only.append(row)
            continue
        best = min(options, key=lambda i: (abs((entries[i][0] - date).days), entries[i][0], i))
        free.remove(best)
        matched.append((row, entries[best]))
    return matched, bank_only, [entries[i] for i in free]


def report(book, account, statement, window=3):
    matched, bank_only, ledger_only = reconcile(book, account, statement, window)
    out = ["Reconciliation of %s: %d matched" % (account, len(matched))]
    for _, date, desc, cents in bank_only:
        out.append("  on statement only  %s %-24s %10s" % (date, desc, format_amount(cents)))
    for date, desc, cents in ledger_only:
        out.append("  in ledger only     %s %-24s %10s" % (date, desc, format_amount(cents)))
    ledger_total = book.balance(account)
    bank_total = sum(r[3] for r in statement)
    out.append("statement total %s, ledger balance %s, difference %s"
               % (format_amount(bank_total), format_amount(ledger_total),
                  format_amount(bank_total - ledger_total)))
    return "\n".join(out)


def main(argv):
    if len(argv) not in (4, 5):
        print("usage: python3 reconcile.py FILE.journal STATEMENT.csv ACCOUNT [WINDOW_DAYS]")
        return 2
    try:
        with open(argv[1]) as handle:
            book = parse_journal(handle.read())
        with open(argv[2]) as handle:
            statement = parse_statement(handle.read())
        if argv[3] not in book.accounts:
            raise LedgerError("unknown account: %s" % argv[3])
        print(report(book, argv[3], statement, int(argv[4]) if len(argv) == 5 else 3))
    except (LedgerError, OSError, ValueError) as err:
        print("error:", err)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
