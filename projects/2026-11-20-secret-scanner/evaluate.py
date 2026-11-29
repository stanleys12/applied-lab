"""Score the detectors against the labelled corpus (`python3 evaluate.py`).

A line is a true positive only if the *expected* rule fires on it. A secret line
where only some other rule fires counts as a miss, and any hit on a clean line
is a false positive. The numbers describe this small hand-written corpus, not
accuracy on real repositories.
"""
import corpus
import scanner


def evaluate(cases=corpus.CASES):
    """Return tp/fp/fn/tn counts plus the `missed` and `false_alarms` lines."""
    out = {"tp": 0, "fp": 0, "fn": 0, "tn": 0, "missed": [], "false_alarms": []}
    for line, expected in cases:
        found = {rule for rule, _ in scanner.scan_line(line)}
        if expected is None:
            if found:
                out["fp"] += 1
                out["false_alarms"].append(line)
            else:
                out["tn"] += 1
        elif expected in found:
            out["tp"] += 1
        else:
            out["fn"] += 1
            out["missed"].append(line)
    return out


def ratio(num, den):
    return num / den if den else 0.0


def main():
    r = evaluate()
    print("tp=%d fp=%d fn=%d tn=%d" % (r["tp"], r["fp"], r["fn"], r["tn"]))
    print("precision %.2f  recall %.2f" % (ratio(r["tp"], r["tp"] + r["fp"]),
                                           ratio(r["tp"], r["tp"] + r["fn"])))
    # Corpus values are fake, but truncate anyway so no whole value is printed.
    for title, key in (("missed", "missed"), ("false alarm", "false_alarms")):
        for line in r[key]:
            print("  %s: %s..." % (title, line[:24]))


if __name__ == "__main__":
    main()
