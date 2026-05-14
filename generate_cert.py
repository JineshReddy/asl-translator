"""
generate_cert.py
================
Generates a self-signed SSL certificate for HTTPS on the local network.
The certificate includes your LAN IP as a Subject Alternative Name (SAN)
so iOS Safari will accept it for camera access.

Run:  python generate_cert.py
Output: backend/cert.pem  and  backend/key.pem
"""

import socket
import ipaddress
from pathlib import Path
from datetime import datetime, timezone, timedelta

from cryptography import x509
from cryptography.x509.oid import NameOID
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa

# ── Detect local IP ─────────────────────────────────────────────
def get_local_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "192.168.1.1"

local_ip = get_local_ip()
print(f"\n[CERT] Detected local IP: {local_ip}")

# ── Generate RSA private key ─────────────────────────────────────
key = rsa.generate_private_key(public_exponent=65537, key_size=2048)

# ── Certificate details ──────────────────────────────────────────
subject = issuer = x509.Name([
    x509.NameAttribute(NameOID.COUNTRY_NAME,             "IN"),
    x509.NameAttribute(NameOID.STATE_OR_PROVINCE_NAME,   "Local"),
    x509.NameAttribute(NameOID.LOCALITY_NAME,            "Network"),
    x509.NameAttribute(NameOID.ORGANIZATION_NAME,        "ISL Translator"),
    x509.NameAttribute(NameOID.COMMON_NAME,              local_ip),
])

now = datetime.now(timezone.utc)

cert = (
    x509.CertificateBuilder()
    .subject_name(subject)
    .issuer_name(issuer)
    .public_key(key.public_key())
    .serial_number(x509.random_serial_number())
    .not_valid_before(now)
    .not_valid_after(now + timedelta(days=3650))   # 10 years
    # ── Subject Alternative Names (critical for iOS) ──────────────
    .add_extension(
        x509.SubjectAlternativeName([
            x509.IPAddress(ipaddress.IPv4Address(local_ip)),
            x509.IPAddress(ipaddress.IPv4Address("127.0.0.1")),
            x509.DNSName("localhost"),
        ]),
        critical=False,
    )
    .add_extension(
        x509.BasicConstraints(ca=True, path_length=None),
        critical=True,
    )
    .sign(key, hashes.SHA256())
)

# ── Save ─────────────────────────────────────────────────────────
out_dir = Path(__file__).parent / "backend"
out_dir.mkdir(exist_ok=True)

KEY_PATH  = out_dir / "key.pem"
CERT_PATH = out_dir / "cert.pem"

KEY_PATH.write_bytes(
    key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.TraditionalOpenSSL,
        serialization.NoEncryption(),
    )
)

CERT_PATH.write_bytes(cert.public_bytes(serialization.Encoding.PEM))

print(f"[CERT] ✓ Key  saved → {KEY_PATH}")
print(f"[CERT] ✓ Cert saved → {CERT_PATH}")
print()
print("=" * 60)
print("  Next: start the server")
print(f"  cd backend && python app.py")
print()
print("  Then on your iPhone:")
print(f"  1. Open Safari → https://{local_ip}:8443/cert")
print(f"  2. Tap 'Allow' → Install Profile → Install")
print(f"  3. Go to Settings → General → About →")
print(f"     Certificate Trust Settings → toggle ISL Translator ON")
print(f"  4. Open https://{local_ip}:8443 in Safari")
print("=" * 60)
print()
