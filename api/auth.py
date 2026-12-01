"""Authentication: Sign in with Google + an email allowlist + our own signed session cookie.

Flow
  1. The page gets the public client id from GET /auth/config and shows Google's sign-in button.
  2. Google hands the browser an ID token (a signed JWT). The page POSTs it to /auth/google.
  3. The server verifies it with google-auth (signature, audience = our client id, issuer, expiry), requires a
     verified email, and checks that email against ALLOWED_EMAILS. Anyone else gets 403.
  4. On success the server issues its OWN short-lived JWT in an HttpOnly, SameSite=Lax cookie. The Google token
     is discarded; no passwords are ever stored.
  5. Every protected route depends on `get_current_user`, which re-checks signature, expiry, revocation and the
     allowlist on each request, so removing an email takes effect immediately after a restart.
  6. POST /auth/logout clears the cookie and revokes the token id, so a copied cookie stops working too.

CSRF: SameSite=Lax cookies are not sent on cross-site POSTs, and state-changing requests whose Origin header
doesn't match this app's host are rejected as well.

AUTH_MODE=dev bypasses all of this for local development and is refused when APP_ENV=production.
"""

from __future__ import annotations

import logging
import os
import threading
import time
import uuid
from dataclasses import dataclass
from urllib.parse import urlparse

import jwt
from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, Field

from api.limits import RateLimiter
from buddy.config import Settings
from buddy.observability import hash_user

log = logging.getLogger("buddy.auth")

COOKIE = "sb_session"
ISSUER = "smart-study-buddy"
MIN_SECRET_CHARS = 32


@dataclass(frozen=True)
class User:
    id: str  # the verified email address, lowercase
    email: str | None = None


DEV_USER = User(id="dev@localhost", email="dev@localhost")


# ------------------------------------------------------------------ configuration

def check_auth_config(settings: Settings) -> None:
    """Fail fast at startup instead of running with weak or missing auth."""
    mode = settings.auth_mode
    if mode not in ("dev", "google"):
        raise RuntimeError(f"Unknown AUTH_MODE '{mode}' (use 'google' or 'dev')")
    if mode == "dev":
        if os.getenv("APP_ENV", "").lower() == "production":
            raise RuntimeError("AUTH_MODE=dev is not allowed when APP_ENV=production")
        return
    problems = []
    if not settings.google_client_id.endswith(".apps.googleusercontent.com"):
        problems.append("GOOGLE_CLIENT_ID must be a Google OAuth client id (ends with .apps.googleusercontent.com)")
    if len(settings.secret_key) < MIN_SECRET_CHARS:
        problems.append(f"SECRET_KEY must be at least {MIN_SECRET_CHARS} random characters")
    if not settings.allowed_emails:
        problems.append("ALLOWED_EMAILS must list at least one email address")
    if problems:
        raise RuntimeError("Auth is not configured: " + "; ".join(problems))


# ------------------------------------------------------------------ tokens

def make_session_token(email: str, secret: str, hours: int) -> tuple[str, str, int]:
    now = int(time.time())
    jti = uuid.uuid4().hex
    exp = now + hours * 3600
    token = jwt.encode({"iss": ISSUER, "sub": email, "iat": now, "exp": exp, "jti": jti}, secret, algorithm="HS256")
    return token, jti, exp


def read_session_token(token: str, secret: str) -> dict | None:
    """Return the claims if the token is genuine and unexpired, else None."""
    try:
        return jwt.decode(
            token, secret, algorithms=["HS256"], issuer=ISSUER, options={"require": ["exp", "iat", "sub", "jti"]}
        )
    except jwt.PyJWTError:
        return None


class RevokedTokens:
    """Token ids revoked by logout, kept until the token would have expired anyway."""

    def __init__(self, clock=time.time):
        self._items: dict[str, int] = {}
        self._clock = clock
        self._lock = threading.Lock()

    def add(self, jti: str, exp: int) -> None:
        with self._lock:
            now = self._clock()
            self._items = {j: e for j, e in self._items.items() if e > now}
            self._items[jti] = exp

    def __contains__(self, jti: str) -> bool:
        with self._lock:
            exp = self._items.get(jti)
            return exp is not None and exp > self._clock()


def verify_google_token(credential: str, client_id: str) -> dict:
    """Verify a Google ID token. Raises ValueError if invalid (bad signature, wrong audience/issuer, expired)."""
    from google.auth.transport import requests as google_requests
    from google.oauth2 import id_token

    return id_token.verify_oauth2_token(credential, google_requests.Request(), client_id)


# ------------------------------------------------------------------ request helpers

def get_current_user(request: Request) -> User:
    s: Settings = request.app.state.settings
    if s.auth_mode == "dev":
        return DEV_USER
    token = request.cookies.get(COOKIE)
    claims = read_session_token(token, s.secret_key) if token else None
    if (
        claims is None
        or claims["jti"] in request.app.state.revoked
        or claims["sub"] not in s.allowed_emails  # re-checked on every request
    ):
        raise HTTPException(status_code=401, detail="Not signed in")
    return User(id=claims["sub"], email=claims["sub"])


def origin_allowed(request: Request, app_url: str = "") -> bool:
    """Browsers attach Origin to cross-site POSTs. If present it must match this app's host."""
    origin = request.headers.get("origin")
    if not origin:
        return True  # non-browser clients (curl, tests); SameSite=Lax protects cookie-bearing browsers
    allowed = {request.headers.get("host", "")}
    if app_url:
        allowed.add(urlparse(app_url).netloc)
    return urlparse(origin).netloc in allowed


def client_ip(request: Request, trust_proxy: bool) -> str:
    if trust_proxy:
        forwarded = request.headers.get("x-forwarded-for", "")
        if forwarded:
            return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _cookie_secure(request: Request) -> bool:
    prod = os.getenv("APP_ENV", "").lower() == "production"
    proto = request.headers.get("x-forwarded-proto", request.url.scheme)
    return prod or proto == "https"  # plain http://localhost must still work in development


# ------------------------------------------------------------------ routes

class GoogleLogin(BaseModel):
    credential: str = Field(min_length=20, max_length=4096)


def build_auth_router(settings: Settings, verifier=verify_google_token) -> APIRouter:
    router = APIRouter()

    @router.get("/auth/config")
    def auth_config(request: Request):
        """Public. The Google client id is not a secret (it is visible in any sign-in page's source)."""
        orch = request.app.state.orchestrator
        has_uploads = getattr(orch, "uploads", None) is not None
        return {
            "auth_mode": settings.auth_mode,
            "google_client_id": settings.google_client_id if settings.auth_mode == "google" else None,
            "web_search": getattr(orch, "web", None) is not None,  # a search provider is configured
            "uploads": (
                {
                    "max_files": settings.upload_max_files,
                    "max_mb": settings.upload_max_mb,
                    "max_pages": settings.upload_max_pages,
                    "ttl_minutes": settings.upload_ttl_minutes,
                    "extensions": [".pdf", ".txt", ".md"],
                }
                if has_uploads
                else None
            ),
            # shown in the "How to use" tab so the guide always matches this deployment's real limits
            "limits": {
                "daily_user_cap": settings.daily_user_cap,
                "daily_web_cap": settings.daily_web_cap,
                "max_message_chars": settings.max_input_chars,
            },
        }

    @router.get("/auth/me")
    def me(request: Request):
        user = get_current_user(request)
        q = request.app.state.usage.status(hash_user(user.id), settings.daily_user_cap)
        return {
            "email": user.email,
            "auth_mode": settings.auth_mode,
            "quota": {"used": q.used, "limit": q.limit, "remaining": q.remaining, "resets_in_seconds": q.resets_in_seconds},
        }

    @router.post("/auth/google")
    def google_login(body: GoogleLogin, request: Request, response: Response):
        if settings.auth_mode != "google":
            raise HTTPException(404, "Not found")
        limiter: RateLimiter = request.app.state.auth_limiter
        if not limiter.allow(client_ip(request, settings.trust_proxy)):
            raise HTTPException(429, "Too many sign-in attempts. Please wait a minute.", headers={"Retry-After": "60"})
        try:
            claims = verifier(body.credential, settings.google_client_id)
        except Exception:
            log.warning("sign-in rejected: invalid Google token")
            raise HTTPException(401, "Sign-in failed. Please try again.")

        email = str(claims.get("email", "")).strip().lower()
        if not email or claims.get("email_verified") is not True:
            raise HTTPException(403, "Your Google account's email isn't verified.")
        if email not in settings.allowed_emails:
            log.warning("sign-in denied: user=%s not on the allowlist", hash_user(email))
            raise HTTPException(403, "This demo is invite-only. Ask the owner to add your email address.")

        token, _, _ = make_session_token(email, settings.secret_key, settings.session_hours)
        response.set_cookie(
            COOKIE, token, max_age=settings.session_hours * 3600, httponly=True,
            secure=_cookie_secure(request), samesite="lax", path="/",
        )
        log.info("sign-in ok: user=%s", hash_user(email))
        return {"email": email}

    @router.post("/auth/logout", status_code=204)
    def logout(request: Request):
        token = request.cookies.get(COOKIE)
        claims = read_session_token(token, settings.secret_key) if token else None
        if claims:
            request.app.state.revoked.add(claims["jti"], claims["exp"])
            uploads = getattr(request.app.state.orchestrator, "uploads", None)
            if uploads is not None:
                uploads.clear_user(claims["sub"])  # signing out also deletes the user's uploaded files
        out = Response(status_code=204)
        out.delete_cookie(COOKIE, path="/", httponly=True, secure=_cookie_secure(request), samesite="lax")
        return out

    return router
