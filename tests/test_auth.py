"""Google sign-in, allowlist, session cookie, logout, CSRF checks and sign-in rate limit (Google is faked)."""

import time

import jwt
import pytest
from fastapi.testclient import TestClient

from api.app import create_app
from api.auth import COOKIE, ISSUER, RevokedTokens, check_auth_config, make_session_token, read_session_token
from api.limits import RateLimiter
from buddy.config import Settings
from buddy.orchestrator import Orchestrator
from tests.test_api import GOOGLE, CyclingLLM
from tests.test_router_agents import FakeRetriever

SECRET = GOOGLE["secret_key"]
CRED = "x" * 40  # stands in for a Google ID token; the fake verifier decides what it means


def fake_verifier(claims_by_credential):
    def verify(credential, client_id):
        assert client_id == GOOGLE["google_client_id"]  # the audience we pass to Google is OUR client id
        if credential not in claims_by_credential:
            raise ValueError("Token used too late / wrong audience / bad signature")
        return claims_by_credential[credential]

    return verify


GOOD = {"email": "a@x.com", "email_verified": True}


def make(claims=None, **kw):
    settings = Settings()
    settings.usage_db_path = ":memory:"
    for k, v in {**GOOGLE, **kw}.items():
        setattr(settings, k, v)
    orch = Orchestrator(FakeRetriever(), CyclingLLM(), CyclingLLM(), settings)
    verifier = fake_verifier(claims if claims is not None else {CRED: GOOD})
    return create_app(orch, settings, google_verifier=verifier), settings


def sign_in(client, credential=CRED):
    return client.post("/auth/google", json={"credential": credential})


# ---------------- configuration fails fast ----------------

@pytest.mark.parametrize(
    "override,message",
    [
        ({"google_client_id": ""}, "GOOGLE_CLIENT_ID"),
        ({"google_client_id": "not-a-google-id"}, "GOOGLE_CLIENT_ID"),
        ({"secret_key": "short"}, "SECRET_KEY"),
        ({"allowed_emails": frozenset()}, "ALLOWED_EMAILS"),
    ],
)
def test_missing_or_weak_auth_config_stops_startup(override, message):
    s = Settings()
    for k, v in {**GOOGLE, **override}.items():
        setattr(s, k, v)
    with pytest.raises(RuntimeError, match=message):
        check_auth_config(s)


def test_auth_config_endpoint_exposes_only_the_public_client_id():
    app, _ = make()
    with TestClient(app) as c:
        body = c.get("/auth/config").json()
    assert body["auth_mode"] == "google" and body["google_client_id"] == GOOGLE["google_client_id"]
    assert set(body) == {"auth_mode", "google_client_id", "web_search", "uploads", "limits"}  # nothing else is exposed
    assert GOOGLE["secret_key"] not in str(body) and "a@x.com" not in str(body)


# ---------------- sign-in ----------------

def test_allowlisted_user_signs_in_and_can_chat():
    app, _ = make()
    with TestClient(app) as c:
        assert c.get("/auth/me").status_code == 401
        r = sign_in(c)
        assert r.status_code == 200 and r.json() == {"email": "a@x.com"}
        assert c.get("/auth/me").json()["email"] == "a@x.com"
        chat = c.post("/chat", json={"message": "what is rrf"})
        assert chat.status_code == 200 and chat.json()["intent"] == "qa"


def test_session_cookie_is_httponly_samesite_lax_and_secure_on_https():
    app, _ = make()
    with TestClient(app) as c:
        cookie = sign_in(c).headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=lax" in cookie and "path=/" in cookie
    assert "secure" not in cookie  # plain http://testserver (like http://localhost in development)
    with TestClient(app, base_url="https://testserver") as c:
        assert "secure" in sign_in(c).headers["set-cookie"].lower()


def test_cookie_is_secure_in_production(monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    app, _ = make()
    with TestClient(app) as c:
        assert "secure" in sign_in(c).headers["set-cookie"].lower()


def test_email_not_on_the_allowlist_gets_403_and_no_cookie():
    app, _ = make({CRED: {"email": "stranger@x.com", "email_verified": True}})
    with TestClient(app) as c:
        r = sign_in(c)
        assert r.status_code == 403 and "invite-only" in r.json()["detail"]
        assert "set-cookie" not in r.headers and c.get("/auth/me").status_code == 401


def test_allowlist_match_ignores_case_and_whitespace():
    app, _ = make({CRED: {"email": "  A@X.com ", "email_verified": True}})
    with TestClient(app) as c:
        assert sign_in(c).status_code == 200


def test_unverified_google_email_is_refused():
    for claims in ({"email": "a@x.com", "email_verified": False}, {"email": "a@x.com"}, {"email_verified": True}):
        app, _ = make({CRED: claims})
        with TestClient(app) as c:
            assert sign_in(c).status_code == 403


def test_invalid_google_token_gets_401():
    app, _ = make()
    with TestClient(app) as c:
        r = sign_in(c, "y" * 40)
        assert r.status_code == 401 and "set-cookie" not in r.headers


def test_malformed_login_body_is_rejected():
    app, _ = make()
    with TestClient(app) as c:
        assert c.post("/auth/google", json={}).status_code == 422
        assert c.post("/auth/google", json={"credential": "short"}).status_code == 422


def test_google_login_route_does_not_exist_in_dev_mode():
    app, _ = make(auth_mode="dev")
    with TestClient(app) as c:
        assert sign_in(c).status_code == 404


# ---------------- session token handling ----------------

def cookie_client(app, token):
    c = TestClient(app)
    c.cookies.set(COOKIE, token)
    return c


def test_forged_tampered_expired_and_wrong_issuer_cookies_are_rejected():
    app, _ = make()
    good, _, _ = make_session_token("a@x.com", SECRET, 8)
    now = int(time.time())
    bad_tokens = {
        "wrong secret": make_session_token("a@x.com", "z" * 40, 8)[0],
        "tampered": good[:-3] + ("AAA" if not good.endswith("AAA") else "BBB"),
        "expired": jwt.encode({"iss": ISSUER, "sub": "a@x.com", "iat": now - 100, "exp": now - 10, "jti": "1"}, SECRET, "HS256"),
        "wrong issuer": jwt.encode({"iss": "other", "sub": "a@x.com", "iat": now, "exp": now + 99, "jti": "1"}, SECRET, "HS256"),
        "no jti": jwt.encode({"iss": ISSUER, "sub": "a@x.com", "iat": now, "exp": now + 99}, SECRET, "HS256"),
        "alg none": jwt.encode({"iss": ISSUER, "sub": "a@x.com", "iat": now, "exp": now + 99, "jti": "1"}, None, "none"),
        "garbage": "not-a-jwt",
    }
    with TestClient(app) as probe:
        assert cookie_client(app, good).get("/auth/me").status_code == 200  # control: the real one works
    for name, tok in bad_tokens.items():
        with cookie_client(app, tok) as c:
            assert c.get("/auth/me").status_code == 401, name
            assert c.post("/chat", json={"message": "hi"}).status_code == 401, name


def test_token_for_an_email_not_on_the_allowlist_is_rejected():
    app, _ = make()
    tok, _, _ = make_session_token("stranger@x.com", SECRET, 8)  # validly signed but not allowed
    with cookie_client(app, tok) as c:
        assert c.get("/auth/me").status_code == 401


def test_removing_someone_from_the_allowlist_locks_them_out_immediately():
    app, settings = make()
    with TestClient(app) as c:
        sign_in(c)
        assert c.get("/auth/me").status_code == 200
        settings.allowed_emails = frozenset({"someone-else@x.com"})
        assert c.get("/auth/me").status_code == 401


def test_read_session_token_roundtrip():
    tok, jti, exp = make_session_token("a@x.com", SECRET, 1)
    claims = read_session_token(tok, SECRET)
    assert claims["sub"] == "a@x.com" and claims["jti"] == jti and claims["exp"] == exp
    assert read_session_token(tok, "other" * 10) is None


# ---------------- logout ----------------

def test_logout_clears_cookie_and_revokes_a_copied_token():
    app, _ = make()
    with TestClient(app) as c:
        token = sign_in(c).cookies[COOKIE]
        assert c.post("/auth/logout").status_code == 204
        assert c.get("/auth/me").status_code == 401
    with cookie_client(app, token) as replay:  # an attacker who copied the cookie before logout
        assert replay.get("/auth/me").status_code == 401


def test_logout_without_a_session_is_harmless():
    app, _ = make()
    with TestClient(app) as c:
        assert c.post("/auth/logout").status_code == 204


def test_revoked_tokens_are_forgotten_after_they_expire():
    now = [1000.0]
    r = RevokedTokens(clock=lambda: now[0])
    r.add("a", 1500)
    assert "a" in r
    now[0] = 2000
    assert "a" not in r


# ---------------- CSRF / origin ----------------

def test_cross_site_posts_are_blocked_but_same_origin_and_non_browser_clients_work():
    app, _ = make()
    with TestClient(app) as c:
        sign_in(c)
        evil = c.post("/chat", json={"message": "hi"}, headers={"Origin": "https://evil.example"})
        assert evil.status_code == 403
        assert c.delete("/sessions/x", headers={"Origin": "https://evil.example"}).status_code == 403
        assert c.post("/auth/logout", headers={"Origin": "https://evil.example"}).status_code == 403
        same = c.post("/chat", json={"message": "hi"}, headers={"Origin": "http://testserver"})
        assert same.status_code == 200
        assert c.post("/chat", json={"message": "hi"}).status_code == 200  # no Origin header (curl)


def test_configured_app_url_is_an_allowed_origin():
    app, _ = make(app_url="https://study.example.com")
    with TestClient(app) as c:
        sign_in(c)
        r = c.post("/chat", json={"message": "hi"}, headers={"Origin": "https://study.example.com"})
        assert r.status_code == 200


# ---------------- rate limiting ----------------

def test_sign_in_attempts_are_rate_limited_per_client():
    app, _ = make({}, auth_attempts_per_minute=3)
    with TestClient(app) as c:
        codes = [sign_in(c, "q" * 40).status_code for _ in range(5)]
    assert codes == [401, 401, 401, 429, 429]


def test_x_forwarded_for_is_only_trusted_when_configured():
    for trust, expected in ((False, [401, 401, 429]), (True, [401, 401, 401])):
        app, _ = make({}, auth_attempts_per_minute=2, trust_proxy=trust)
        with TestClient(app) as c:
            codes = [sign_in(c, "q" * 40) if False else c.post("/auth/google", json={"credential": "q" * 40}, headers={"X-Forwarded-For": f"9.9.9.{i}"}).status_code for i in range(3)]
        assert codes == expected, f"trust_proxy={trust}"


def test_rate_limiter_window():
    now = [0.0]
    rl = RateLimiter(2, 60, clock=lambda: now[0])
    assert rl.allow("ip") and rl.allow("ip") and not rl.allow("ip")
    assert rl.allow("other")
    now[0] = 61
    assert rl.allow("ip")


# ---------------- unaffected routes ----------------

def test_health_and_page_stay_public():
    app, _ = make()
    with TestClient(app) as c:
        assert c.get("/health").status_code == 200 and c.get("/").status_code == 200
        assert c.get("/static/app.js").status_code == 200
