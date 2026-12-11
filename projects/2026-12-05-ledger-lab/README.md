# ledger-lab

A double-entry ledger from scratch, to explore the bookkeeping invariants that
payment and banking systems rely on. A learning project, not accounting software.

## Vision
Balanced transactions in integer cents -> a plain-text journal and CLI ->
income statement and balance sheet -> bank statement reconciliation ->
hash-chained entries that make edits to history detectable.

## Run (from this folder)
    python3 ledger.py            # trial balance of a small example
    python3 journal.py example.journal   # parse a journal file
    python3 reports.py example.journal [YYYY-MM-DD]   # income statement + balance sheet
    python3 reconcile.py example.journal example.statement.csv assets:bank [WINDOW_DAYS]
    python3 chain.py seal example.journal example.chain   # then: verify
    python3 -m unittest

## Conventions
- Debits are positive, credits negative, and every transaction sums to zero.
  So income, liability and equity accounts normally show negative balances.
- One unnamed currency with two decimal places. Amounts needing rounding are
  rejected, not rounded.
- Account names start with `assets`, `liabilities`, `equity`, `income` or
  `expenses`, with `:` separating sub-accounts.

## Increments
1. Core ledger: exact amounts, validated postings, balances, trial balance (done)
2. Plain-text journal parser (`journal.py`): `open` lines, dated transactions, one inferred amount, `;` comments, line-numbered errors (done)
3. Reports (`reports.py`): income statement over a period, balance sheet as of a date with net income folded into equity and an out-of-balance check (done)
4. Reconciliation (`reconcile.py`): one-to-one matching of bank CSV lines to ledger postings by exact amount and date window, listing statement-only and ledger-only items with the difference (done)
5. Hash chain (`chain.py`): seal each transaction into a SHA-256 chain; `verify` pinpoints the first edited/reordered entry and flags additions, removals and (with an anchored head) truncation (done)
