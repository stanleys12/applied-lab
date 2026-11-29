import contextlib
import io
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import corpus
import evaluate
import scanner


def run(*argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
        code = scanner.main(list(argv))
    return code, buf.getvalue()


class JsonOutputTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = os.path.join(self.tmp.name, "src")
        os.mkdir(self.root)

    def put(self, text):
        with open(os.path.join(self.root, "a.py"), "w") as fh:
            fh.write(text)

    def test_findings_are_redacted_and_carry_no_digest(self):
        self.put('api_key = "%s"\n' % corpus.VAL)
        code, out = run(self.root, "--format", "json")
        data = json.loads(out)
        self.assertEqual(code, 1)
        self.assertEqual(data["count"], 1)
        self.assertEqual(set(data["findings"][0]), {"path", "line", "rule", "redacted"})
        self.assertNotIn(corpus.VAL, out)
        self.assertIsNone(data["suppressed_by_baseline"])

    def test_clean_tree_with_stale_baseline(self):
        base = os.path.join(self.tmp.name, "base.json")
        self.put('api_key = "%s"\n' % corpus.VAL)
        run(self.root, "--write-baseline", base)
        self.put("x = 1\n")
        code, out = run(self.root, "--baseline", base, "--format", "json")
        data = json.loads(out)
        self.assertEqual((code, data["findings"]), (0, []))
        self.assertEqual(data["suppressed_by_baseline"], 0)
        self.assertEqual(data["stale_baseline_matches"], 1)

    def test_json_rejected_with_write_baseline(self):
        with self.assertRaises(SystemExit) as ctx:
            run(self.root, "--write-baseline", "unused.json", "--format", "json")
        self.assertEqual(ctx.exception.code, 2)


class CorpusTest(unittest.TestCase):
    def test_only_the_documented_gaps_remain(self):
        # Pinned exactly: a new miss, a new false alarm, or a silently fixed gap
        # all need a deliberate update here and in the README.
        r = evaluate.evaluate()
        self.assertEqual(r["missed"], ["API_KEY=" + corpus.VAL,
                                       'signing = "%s"' % corpus.VAL])
        self.assertEqual(r["false_alarms"],
                         ['auth_url = "https://id.test/oauth2/authorize"'])

    def test_reference_with_literal_default_is_still_reported(self):
        line = 'token = "${TOKEN:-%s}"' % corpus.VAL
        self.assertTrue(list(scanner.scan_line(line)))


if __name__ == "__main__":
    unittest.main()
