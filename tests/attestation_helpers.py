import time

PACKAGE = "com.example.app"
CERT = "c2lnbmluZy1jZXJ0"


def valid_payload(nonce: str, now: float | None = None) -> dict:
    now = time.time() if now is None else now
    return {
        "requestDetails": {
            "requestPackageName": PACKAGE,
            "nonce": nonce,
            "timestampMillis": str(int(now * 1000)),
        },
        "appIntegrity": {
            "appRecognitionVerdict": "PLAY_RECOGNIZED",
            "packageName": PACKAGE,
            "certificateSha256Digest": [CERT],
            "versionCode": "1",
        },
        "deviceIntegrity": {"deviceRecognitionVerdict": ["MEETS_DEVICE_INTEGRITY"]},
        "accountDetails": {"appLicensingVerdict": "LICENSED"},
    }
