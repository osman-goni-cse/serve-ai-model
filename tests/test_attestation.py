import copy
from types import SimpleNamespace

import fakeredis
import pytest

from app.attestation import AttestationError, NonceStore, PlayIntegrityDecoder, check_verdict
from app.config import Settings
from tests.attestation_helpers import CERT, PACKAGE, valid_payload

NOW = 1_800_000_000.0
NONCE = "abc123"


@pytest.fixture
def store():
    return NonceStore(fakeredis.FakeRedis(decode_responses=True), ttl_seconds=300)


@pytest.fixture
def settings():
    return Settings(android_package_name=PACKAGE, android_cert_sha256_digests=[CERT])


# ---- nonces


def test_nonce_is_urlsafe_and_unique(store):
    a, b = store.issue("dev1"), store.issue("dev1")
    assert a != b
    assert len(a) >= 16 and all(c.isalnum() or c in "-_" for c in a)


def test_nonce_single_use(store):
    nonce = store.issue("dev1")
    assert store.consume(nonce, "dev1")
    assert not store.consume(nonce, "dev1")


def test_nonce_bound_to_device(store):
    nonce = store.issue("dev1")
    assert not store.consume(nonce, "dev2")
    assert not store.consume(nonce, "dev1")  # consumed by the failed attempt too


def test_unknown_nonce_rejected(store):
    assert not store.consume("never-issued", "dev1")


def test_nonce_has_ttl(store):
    nonce = store.issue("dev1")
    assert 0 < store._redis.ttl(f"nonce:{nonce}") <= 300


# ---- verdict policy


def test_valid_payload_passes(settings):
    check_verdict(valid_payload(NONCE, NOW), NONCE, settings, now=NOW)


def _set(path, value):
    def mutate(p):
        section, key = path
        p[section][key] = value

    return mutate


@pytest.mark.parametrize(
    "mutate,reason",
    [
        (_set(("requestDetails", "nonce"), "other"), "nonce mismatch"),
        (_set(("requestDetails", "requestPackageName"), "com.evil"), "package mismatch"),
        (_set(("requestDetails", "timestampMillis"), str(int((NOW - 301) * 1000))), "expired"),
        (_set(("requestDetails", "timestampMillis"), str(int((NOW + 120) * 1000))), "expired"),
        (_set(("appIntegrity", "appRecognitionVerdict"), "UNRECOGNIZED_VERSION"), "not recognized"),
        (_set(("appIntegrity", "packageName"), "com.evil"), "package mismatch"),
        (_set(("appIntegrity", "certificateSha256Digest"), ["other"]), "certificate"),
        (_set(("deviceIntegrity", "deviceRecognitionVerdict"), []), "device integrity"),
        (
            _set(("deviceIntegrity", "deviceRecognitionVerdict"), ["MEETS_BASIC_INTEGRITY"]),
            "device",
        ),
        (lambda p: p.pop("appIntegrity"), "not recognized"),
    ],
)
def test_bad_payload_rejected(settings, mutate, reason):
    payload = copy.deepcopy(valid_payload(NONCE, NOW))
    mutate(payload)
    with pytest.raises(AttestationError, match=reason) as exc:
        check_verdict(payload, NONCE, settings, now=NOW)
    assert exc.value.status_code == 403


def test_cert_check_skipped_when_not_configured():
    s = Settings(android_package_name=PACKAGE)
    payload = valid_payload(NONCE, NOW)
    payload["appIntegrity"]["certificateSha256Digest"] = ["anything"]
    check_verdict(payload, NONCE, s, now=NOW)


def test_licensing_enforced_when_required():
    s = Settings(android_package_name=PACKAGE, require_licensed=True)
    payload = valid_payload(NONCE, NOW)
    check_verdict(payload, NONCE, s, now=NOW)
    payload["accountDetails"]["appLicensingVerdict"] = "UNLICENSED"
    with pytest.raises(AttestationError, match="licensed"):
        check_verdict(payload, NONCE, s, now=NOW)


# ---- Google decode API response mapping


class FakeSession:
    def __init__(self, status_code=200, body=None, exc=None):
        self.status_code, self.body, self.exc = status_code, body, exc
        self.calls = []

    def post(self, url, json, timeout):
        self.calls.append((url, json))
        if self.exc:
            raise self.exc
        return SimpleNamespace(status_code=self.status_code, json=lambda: self.body, text="")


def _decoder(session):
    d = PlayIntegrityDecoder.__new__(PlayIntegrityDecoder)  # skip Google credential lookup
    d._session, d._url, d._timeout = session, "https://example/decode", 5
    return d


def test_decoder_returns_payload():
    session = FakeSession(body={"tokenPayloadExternal": {"ok": True}})
    assert _decoder(session).decode("tok") == {"ok": True}
    assert session.calls == [("https://example/decode", {"integrity_token": "tok"})]


@pytest.mark.parametrize(
    "session,code",
    [
        (FakeSession(status_code=400), 403),
        (FakeSession(status_code=500), 503),
        (FakeSession(exc=ConnectionError("down")), 503),
    ],
)
def test_decoder_errors(session, code):
    with pytest.raises(AttestationError) as exc:
        _decoder(session).decode("tok")
    assert exc.value.status_code == code
