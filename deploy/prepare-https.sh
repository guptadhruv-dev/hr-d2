#!/usr/bin/env bash
set -euo pipefail
umask 077

ROOT=$(cd "$(dirname "$0")/.." && pwd)
HTTPS_ROOT="$ROOT/data/https"
export CAROOT="$HTTPS_ROOT/ca"
SERVER="$HTTPS_ROOT/server"
IP=10.42.0.1

command -v mkcert >/dev/null || {
  echo "mkcert is required on the Mac. Install it with: brew install mkcert" >&2
  exit 1
}

mkdir -p "$CAROOT" "$SERVER"
chmod 700 "$HTTPS_ROOT" "$CAROOT" "$SERVER"
LOCK="$HTTPS_ROOT/.prepare-lock"
mkdir "$LOCK" 2>/dev/null || {
  echo "HR-D2 HTTPS preparation is already running (lock: $LOCK)." >&2
  exit 1
}
staging=""
cleanup() {
  if [[ -n $staging ]]; then rm -rf "$staging"; fi
  rmdir "$LOCK"
}
trap cleanup EXIT
ROOT_CERT="$CAROOT/rootCA.pem"
ROOT_KEY="$CAROOT/rootCA-key.pem"
if [[ -f $ROOT_CERT && ! -f $ROOT_KEY ]] || [[ -f $ROOT_KEY && ! -f $ROOT_CERT ]]; then
  echo "The HR-D2 CA is incomplete in $CAROOT. Restore its original certificate and key." >&2
  exit 1
fi

CERT="$SERVER/cert.pem"
KEY="$SERVER/key.pem"
if [[ ! -f $CERT || ! -f $KEY ]] ||
   ! openssl verify -CAfile "$ROOT_CERT" -purpose sslserver -verify_ip "$IP" "$CERT" >/dev/null 2>&1 ||
   ! openssl x509 -in "$CERT" -noout -checkend 2592000 >/dev/null 2>&1 ||
   ! cmp -s <(openssl x509 -in "$CERT" -noout -pubkey) <(openssl pkey -in "$KEY" -pubout); then
  staging=$(mktemp -d "$SERVER/staging.XXXXXXXX")
  mkcert -cert-file "$staging/cert.pem" -key-file "$staging/key.pem" "$IP"
  openssl verify -CAfile "$ROOT_CERT" -purpose sslserver -verify_ip "$IP" "$staging/cert.pem"
  mv "$staging/cert.pem" "$CERT"
  mv "$staging/key.pem" "$KEY"
fi

chmod 600 "$ROOT_KEY" "$KEY"
openssl x509 -in "$ROOT_CERT" -outform DER -out "$HTTPS_ROOT/HR-D2-Root-CA.cer"
echo "Phone trust certificate: $HTTPS_ROOT/HR-D2-Root-CA.cer"
openssl x509 -in "$CERT" -noout -enddate
