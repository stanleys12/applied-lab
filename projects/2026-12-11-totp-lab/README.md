# totp-lab

One-time-password 2FA from scratch, to understand what an authenticator app and
a server actually compute and where verification goes wrong. Educational and
defensive: the code generates and verifies codes for secrets you hold.

## Vision
HOTP/TOTP primitives checked against the RFC vectors -> a server-side verifier
that rejects replayed codes and tracks drift -> attempt throttling and lockout
-> single-use backup codes stored as hashes -> `otpauth://` provisioning URIs.

## Run (from this folder)
    python3 otp.py                  # generate a new secret
    python3 otp.py BASE32SECRET     # current code for a secret
    python3 verifier.py             # replay + drift demo
    python3 throttle.py             # lockout demo
    python3 backup.py               # backup code demo
    python3 provision.py            # otpauth:// URI build + parse
    python3 -m unittest

## Increments
1. HOTP/TOTP primitives (`otp.py`): RFC 4226/6238 test vectors, SHA-1/256/512, base32 secrets, constant-time windowed verification (done)
2. Replay-safe verifier (`verifier.py`): per-user last-accepted-counter rejects reused codes, drift tracking, distinct failure reasons (done)
3. Throttling (`throttle.py`): failure window, lockout with exponential backoff, locked users never reach the verifier, success resets (done)
4. Backup codes (`backup.py`): single-use recovery codes, salted PBKDF2 hashes only, input normalisation, regenerate invalidates old set (done)
5. Provisioning (`provision.py`): otpauth:// URI builder and strict parser (percent-encoding, algorithm/digits/period validation, issuer mismatch rejected) (done)
