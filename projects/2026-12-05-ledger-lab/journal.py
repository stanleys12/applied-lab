"""Plain-text journal parser and CLI for ledger.py.

    open assets:bank
    2026-01-01 opening balance      ; text after ';' is a comment
        assets:bank       1000.00
        equity:opening              ; one amount may be left out; it is inferred

Postings are indented. Errors carry the line number.
"""
import datetime
import sys

from ledger import Ledger, LedgerError, format_amount, parse_amount


def _fail(lineno, message):
    raise LedgerError("line %d: %s" % (lineno, message))


def _flush(book, pending):
    if pending is None:
        return
    lineno, date, description, rows = pending
    blanks = [i for i, (_, cents) in enumerate(rows) if cents is None]
    if len(blanks) > 1:
        _fail(lineno, "only one posting may omit its amount")
    if blanks:
        rows[blanks[0]] = (rows[blanks[0]][0], -sum(c for _, c in rows if c is not None))
    try:
        book.post(date, description, rows)
    except LedgerError as err:
        _fail(lineno, str(err))


def parse_journal(text):
    book, pending = Ledger(), None
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.split(";", 1)[0].rstrip()
        if not line.strip():
            continue
        try:
            if raw[0] in " \t":
                if pending is None:
                    _fail(lineno, "posting outside a transaction")
                fields = line.split()
                if len(fields) > 2:
                    _fail(lineno, "expected 'account [amount]'")
                cents = parse_amount(fields[1]) if len(fields) == 2 else None
                pending[3].append((fields[0], cents))
                continue
            _flush(book, pending)
            pending = None
            word, _, rest = line.partition(" ")
            if word == "open":
                book.open(rest.strip())
            else:
                try:
                    date = datetime.date.fromisoformat(word)
                except ValueError:
                    _fail(lineno, "expected 'open ...' or a YYYY-MM-DD date")
                pending = (lineno, date, rest.strip(), [])
        except LedgerError as err:
            if str(err).startswith("line "):
                raise
            _fail(lineno, str(err))
    _flush(book, pending)
    return book


def main(argv):
    if len(argv) != 2:
        print("usage: python3 journal.py FILE.journal")
        return 2
    try:
        with open(argv[1]) as handle:
            book = parse_journal(handle.read())
    except (LedgerError, OSError) as err:
        print("error:", err)
        return 1
    rows = book.trial_balance()
    for account, cents in rows:
        print("%-24s %10s" % (account, format_amount(cents)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
