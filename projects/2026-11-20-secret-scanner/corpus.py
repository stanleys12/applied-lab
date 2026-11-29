"""Labelled lines for measuring the detectors. Every credential here is FAKE.

Token-shaped values are assembled at runtime so this file holds no literal that
a scanner (ours or a hosting provider's) would report.
"""
VAL = "q8Zr2" + "LmX9vTb4NcW7pKd"
AWS = "AKIA" + "Q7M2X9B4" * 2
GH = "ghp_" + "a1B2c3D4e5F6" * 3
SLACK = "xoxb-" + "1029384756-AbCdEfGhIj"
JWT = ".".join(("eyJ" + "hbGciOiJIUzI1NiJ9", "eyJ" + "zdWIiOiJmYWtlIn0", "c2lnbmF0dXJlZmFrZQ"))
PEM = "-----BEGIN %sPRIVATE " + "KEY-----"
ENTROPY = "high-entropy-assignment"

# (line, rule that should fire, or None if the line holds no secret)
CASES = [
    ("key_id = " + AWS, "aws-access-key-id"),
    ("export GH=" + GH, "github-token"),
    ("slack: " + SLACK, "slack-token"),
    ("Authorization: Bearer " + JWT, "jwt"),
    (PEM % "", "private-key-block"),
    (PEM % "RSA ", "private-key-block"),
    (PEM % "ENCRYPTED ", "private-key-block"),
    ('api_key = "%s"' % VAL, ENTROPY),
    ('{"api_key": "%s"}' % VAL, ENTROPY),
    ("cfg['client_secret'] = '%s'" % VAL, ENTROPY),
    ('password := "%s"' % VAL, ENTROPY),
    ("'auth_token' => '%s'," % VAL, ENTROPY),
    # Known misses: unquoted values, and names with no tell-tale keyword.
    ("API_KEY=" + VAL, ENTROPY),
    ('signing = "%s"' % VAL, ENTROPY),

    ('password = "password1234567890"', None),
    ('token = "aaaaaaaaaaaaaaaaaaaa"', None),
    ('api_key = "your_key_goes_in_here"', None),
    ('token = "${SERVICE_ACCOUNT_TOKEN}"', None),
    ('secret: "{{vault.service_secret}}"', None),
    ('api_key = "<INSERT-API-KEY-HERE>"', None),
    ('token = os.environ["SERVICE_ACCOUNT_TOKEN"]', None),
    ('if kind == "token": return "Qz8-unrelated-text"', None),
    ('checksum = "9f86d081884c7d659a2feaa0c55ad015"', None),
    ("-----BEGIN PUBLIC KEY-----", None),
    ("AKIA is the prefix of a long-term AWS key id", None),
    # Known false positive: a URL under an auth-ish name. Not suppressed, because
    # webhook-style URLs can carry the secret in their path.
    ('auth_url = "https://id.test/oauth2/authorize"', None),
]
