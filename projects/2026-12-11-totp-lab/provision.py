"""otpauth:// provisioning URIs (the Key URI Format authenticator apps scan as QR codes).

    otpauth://totp/Issuer:account?secret=BASE32&issuer=Issuer&algorithm=SHA1&digits=6&period=30

`build_uri` percent-encodes issuer/account (a ':' or '&' in a name must not break
the structure); `parse_uri` validates strictly and checks the secret decodes, so a
malformed or tampered enrolment link is rejected rather than silently half-used.
"""
import sys
from urllib.parse import parse_qs, quote, unquote, urlsplit

from otp import decode_secret, new_secret

ALGOS = ("SHA1", "SHA256", "SHA512")


def build_uri(secret, account, issuer, algo="SHA1", digits=6, period=30):
    if algo.upper() not in ALGOS:
        raise ValueError("unsupported algorithm: %s" % algo)
    if digits not in (6, 7, 8):
        raise ValueError("digits must be 6, 7 or 8")
    if ":" in issuer:
        raise ValueError("issuer must not contain ':'")
    decode_secret(secret)  # raises on bad base32
    label = quote(issuer, safe="") + ":" + quote(account, safe="")
    query = "secret=%s&issuer=%s&algorithm=%s&digits=%d&period=%d" % (
        secret.replace(" ", "").upper().rstrip("="), quote(issuer, safe=""),
        algo.upper(), digits, period)
    return "otpauth://totp/%s?%s" % (label, query)


def parse_uri(uri):
    """Return dict(secret, account, issuer, algo, digits, period) or raise ValueError."""
    parts = urlsplit(uri)
    if parts.scheme != "otpauth" or parts.netloc != "totp":
        raise ValueError("only otpauth://totp/ URIs are supported")
    q = {k: v[-1] for k, v in parse_qs(parts.query, keep_blank_values=True).items()}
    if "secret" not in q:
        raise ValueError("missing secret")
    try:
        decode_secret(q["secret"])
    except ValueError:
        raise ValueError("secret is not valid base32") from None
    label = unquote(parts.path.lstrip("/"))
    issuer, _, account = label.partition(":")
    if not account:  # no prefix: whole label is the account
        issuer, account = "", label
    if q.get("issuer") and issuer and q["issuer"] != issuer:
        raise ValueError("issuer in label and parameter disagree")
    algo = q.get("algorithm", "SHA1").upper()
    if algo not in ALGOS:
        raise ValueError("unsupported algorithm: %s" % algo)
    try:
        digits, period = int(q.get("digits", 6)), int(q.get("period", 30))
    except ValueError:
        raise ValueError("digits/period must be integers") from None
    if digits not in (6, 7, 8) or period <= 0:
        raise ValueError("digits or period out of range")
    return {"secret": q["secret"], "account": account.strip(),
            "issuer": q.get("issuer") or issuer, "algo": algo.lower(),
            "digits": digits, "period": period}


if __name__ == "__main__":
    uri = build_uri(new_secret(), "alice@example.com", "Example Corp")
    print(uri)
    print(parse_uri(uri))
    sys.exit(0)
