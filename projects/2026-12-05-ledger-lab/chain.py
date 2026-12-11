"""Hash-chain a ledger's transactions so edits to history are detectable.

Each entry's hash covers the previous hash plus a canonical form of the
transaction, so changing, reordering or removing any entry changes every hash
after it. Removing entries from the *end* leaves a valid shorter chain, so keep
the head hash somewhere else (and pass it to `verify`) to catch truncation.

    python3 chain.py seal FILE.journal CHAIN    # write one hash per transaction
    python3 chain.py verify FILE.journal CHAIN  # report the first mismatch
"""
import hashlib
import sys

from journal import parse_journal
from ledger import LedgerError

GENESIS = "0" * 64


def canonical(txn):
    lines = [txn.date.isoformat(), txn.description]
    lines += ["%s %d" % posting for posting in txn.postings]
    return "\n".join(lines)


def build_chain(book):
    """-> list of hex digests, one per transaction, in order."""
    hashes, prev = [], GENESIS
    for txn in book.transactions:
        prev = hashlib.sha256((prev + "\n" + canonical(txn)).encode()).hexdigest()
        hashes.append(prev)
    return hashes


def verify(book, recorded, head=None):
    """-> None if intact, else a message naming the first problem."""
    actual = build_chain(book)
    for i, (want, got) in enumerate(zip(recorded, actual), 1):
        if want != got:
            return "transaction %d (%s) does not match the sealed chain" % (
                i, book.transactions[i - 1].description)
    if len(actual) > len(recorded):
        return "%d transaction(s) added after sealing" % (len(actual) - len(recorded))
    if len(actual) < len(recorded):
        return "%d transaction(s) missing from the end" % (len(recorded) - len(actual))
    if head is not None and (actual[-1] if actual else GENESIS) != head:
        return "head hash differs from the anchored head"
    return None


def main(argv):
    if len(argv) != 4 or argv[1] not in ("seal", "verify"):
        print(__doc__.split("\n\n")[-1].strip("\n"))
        return 2
    try:
        with open(argv[2]) as handle:
            book = parse_journal(handle.read())
        if argv[1] == "seal":
            with open(argv[3], "w") as handle:
                handle.write("\n".join(build_chain(book)) + "\n")
            print("sealed %d transactions" % len(book.transactions))
            return 0
        with open(argv[3]) as handle:
            recorded = handle.read().split()
    except (LedgerError, OSError) as err:
        print("error:", err)
        return 1
    problem = verify(book, recorded)
    print("TAMPERED: " + problem if problem else "ok: chain intact (%d transactions)" % len(recorded))
    return 1 if problem else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
