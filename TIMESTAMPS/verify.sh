#!/bin/bash
# Run from anywhere: bash TIMESTAMPS/verify.sh
# Needs: shasum or sha256sum; OpenSSL 3 with the 'ts' command (set OPENSSL=/path/to/openssl if it is not the default; the LibreSSL that ships with macOS
# fails the DigiCert check). Optional: the OpenTimestamps client 'ots'.
cd "$(dirname "$0")"
OSSL=${OPENSSL:-openssl}
echo "== 1. every file against SHA256SUMS.txt"
( cd .. && if command -v shasum >/dev/null; then shasum -a 256 -c TIMESTAMPS/SHA256SUMS.txt --quiet; else sha256sum -c TIMESTAMPS/SHA256SUMS.txt --quiet; fi ) && echo "all files match"
echo "== 2. RFC 3161 receipts, checked against the stamped files themselves"
CAS=/etc/ssl/cert.pem; [ -f "$CAS" ] || CAS=/etc/ssl/certs/ca-certificates.crt
for pair in manifest:SHA256SUMS.txt commit:COMMIT_STAMPED.txt; do
  l=${pair%%:*}; f=${pair##*:}
  $OSSL ts -verify -data $f -in receipts/$l.freetsa.tsr -CAfile receipts/ca/freetsa_cacert.pem -untrusted receipts/ca/freetsa_tsa.crt 2>&1 | tail -1 | sed "s/^/$f, freetsa: /"
  $OSSL ts -verify -data $f -in receipts/$l.digicert.tsr -CAfile "$CAS" 2>&1 | tail -1 | sed "s/^/$f, digicert: /"
done
echo "== 3. time stamps issued"
for t in manifest commit; do for a in freetsa digicert; do $OSSL ts -reply -in receipts/$t.$a.tsr -text 2>/dev/null | grep "Time stamp:" | sed "s/^/$t, $a: /"; done; done
echo "== 4. OpenTimestamps (needs 'ots'; the receipt must have been upgraded once with: ots upgrade FILE.ots)"
if command -v ots >/dev/null; then ots verify SHA256SUMS.txt.ots; ots verify COMMIT_STAMPED.txt.ots; else echo "ots not installed: skipped"; fi
