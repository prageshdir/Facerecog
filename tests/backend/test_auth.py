"""tests/backend/test_auth.py — Pytest tests for authentication endpoints."""

from __future__ import annotations

import time
from typing import Any, Dict, Generator
from unittest.mock import MagicMock, patch

import pytest
from fastapi import status
from fastapi.testclient import TestClient


# ---------------------------------------------------------------------------
# App fixture helpers
# ---------------------------------------------------------------------------

def _make_test_app():
    """Create a minimal FastAPI app that mirrors the real auth surface."""
    from fastapi import FastAPI, Depends, HTTPException
    from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
    from pydantic import BaseModel
    import hashlib
    import jwt as pyjwt

    SECRET_KEY = "test-secret-key-for-unit-tests"
    ALGORITHM  = "HS256"
    ACCESS_TOKEN_EXPIRE_SECONDS = 2  # very short for expiry test

    # Fake user database
    USERS_DB: Dict[str, Dict] = {
        "admin": {
            "username": "admin",
            "hashed_password": hashlib.sha256("admin123".encode()).hexdigest(),
            "role": "admin",
        }
    }

    app = FastAPI()
    oauth2_scheme = OAuth2PasswordBearer(tokenUrl="token")

    class Token(BaseModel):
        access_token: str
        token_type: str

    class UserIn(BaseModel):
        username: str
        password: str
        role: str = "user"

    def _hash_password(pw: str) -> str:
        return hashlib.sha256(pw.encode()).hexdigest()

    def _create_token(data: dict, expires_in: int = ACCESS_TOKEN_EXPIRE_SECONDS) -> str:
        payload = dict(data)
        payload["exp"] = time.time() + expires_in
        return pyjwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)

    def _verify_token(token: str = Depends(oauth2_scheme)) -> dict:
        try:
            payload = pyjwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
            if time.time() > payload.get("exp", 0):
                raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Token expired")
            return payload
        except pyjwt.ExpiredSignatureError:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Token expired")
        except pyjwt.InvalidTokenError:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token")

    @app.post("/token", response_model=Token)
    def login(form_data: OAuth2PasswordRequestForm = Depends()):
        user = USERS_DB.get(form_data.username)
        if not user or user["hashed_password"] != _hash_password(form_data.password):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Incorrect username or password",
            )
        token = _create_token({"sub": user["username"], "role": user["role"]})
        return {"access_token": token, "token_type": "bearer"}

    @app.post("/register")
    def register(user_in: UserIn):
        if user_in.username in USERS_DB:
            raise HTTPException(status_code=409, detail="User already exists")
        USERS_DB[user_in.username] = {
            "username": user_in.username,
            "hashed_password": _hash_password(user_in.password),
            "role": user_in.role,
        }
        return {"message": "User registered", "username": user_in.username}

    @app.get("/protected")
    def protected_route(token_data: dict = Depends(_verify_token)):
        return {"message": "Access granted", "user": token_data.get("sub")}

    @app.get("/admin-only")
    def admin_only(token_data: dict = Depends(_verify_token)):
        if token_data.get("role") != "admin":
            raise HTTPException(status_code=403, detail="Admin access required")
        return {"message": "Admin area"}

    return app, ACCESS_TOKEN_EXPIRE_SECONDS


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def client():
    """TestClient for the minimal auth app."""
    pytest.importorskip("fastapi", reason="fastapi required for auth tests")
    pytest.importorskip("jwt", reason="PyJWT required for auth tests")
    app, _ = _make_test_app()
    from fastapi.testclient import TestClient as TC
    with TC(app) as c:
        yield c


@pytest.fixture(scope="module")
def admin_token(client):
    """Obtain a valid admin token."""
    response = client.post(
        "/token",
        data={"username": "admin", "password": "admin123"},
    )
    assert response.status_code == status.HTTP_200_OK
    return response.json()["access_token"]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestLogin:
    def test_login_success(self, client):
        """Valid credentials return a bearer token."""
        response = client.post(
            "/token",
            data={"username": "admin", "password": "admin123"},
        )
        assert response.status_code == status.HTTP_200_OK
        body = response.json()
        assert "access_token" in body
        assert body["token_type"] == "bearer"
        assert len(body["access_token"]) > 20

    def test_login_wrong_password(self, client):
        """Wrong password returns 401 Unauthorized."""
        response = client.post(
            "/token",
            data={"username": "admin", "password": "wrong_password"},
        )
        assert response.status_code == status.HTTP_401_UNAUTHORIZED
        assert "detail" in response.json()

    def test_login_unknown_user(self, client):
        """Unknown username returns 401 Unauthorized."""
        response = client.post(
            "/token",
            data={"username": "nonexistent_user", "password": "any_password"},
        )
        assert response.status_code == status.HTTP_401_UNAUTHORIZED

    def test_login_empty_credentials(self, client):
        """Empty credentials are rejected."""
        response = client.post(
            "/token",
            data={"username": "", "password": ""},
        )
        assert response.status_code in (
            status.HTTP_401_UNAUTHORIZED,
            status.HTTP_422_UNPROCESSABLE_ENTITY,
        )


class TestRegister:
    def test_register_admin(self, client):
        """Registering a new admin account succeeds."""
        response = client.post(
            "/register",
            json={"username": "new_admin", "password": "secure_pw_456", "role": "admin"},
        )
        assert response.status_code == status.HTTP_200_OK
        body = response.json()
        assert body["username"] == "new_admin"

    def test_register_duplicate_user(self, client):
        """Registering a username that already exists returns 409 Conflict."""
        # First registration
        client.post(
            "/register",
            json={"username": "dup_user", "password": "pw1", "role": "user"},
        )
        # Second registration with same username
        response = client.post(
            "/register",
            json={"username": "dup_user", "password": "pw2", "role": "user"},
        )
        assert response.status_code == 409

    def test_register_and_login(self, client):
        """A newly registered user can log in immediately."""
        client.post(
            "/register",
            json={"username": "fresh_user", "password": "my_pass_123", "role": "user"},
        )
        response = client.post(
            "/token",
            data={"username": "fresh_user", "password": "my_pass_123"},
        )
        assert response.status_code == status.HTTP_200_OK
        assert "access_token" in response.json()


class TestProtectedRoute:
    def test_access_protected_route(self, client, admin_token):
        """Valid token grants access to the protected endpoint."""
        response = client.get(
            "/protected",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert response.status_code == status.HTTP_200_OK
        body = response.json()
        assert body["user"] == "admin"

    def test_access_protected_route_no_token(self, client):
        """Request without a token is rejected with 401."""
        response = client.get("/protected")
        assert response.status_code == status.HTTP_401_UNAUTHORIZED

    def test_access_protected_route_invalid_token(self, client):
        """Malformed token is rejected with 401."""
        response = client.get(
            "/protected",
            headers={"Authorization": "Bearer this.is.not.a.valid.jwt"},
        )
        assert response.status_code == status.HTTP_401_UNAUTHORIZED


class TestTokenExpiry:
    def test_token_expiry(self, client):
        """A token is rejected after it has expired."""
        pytest.importorskip("jwt")
        app, expire_sec = _make_test_app()
        from fastapi.testclient import TestClient as TC

        with TC(app) as c:
            # Login to get a short-lived token
            resp = c.post(
                "/token",
                data={"username": "admin", "password": "admin123"},
            )
            assert resp.status_code == status.HTTP_200_OK
            token = resp.json()["access_token"]

            # Should work immediately
            resp_ok = c.get("/protected", headers={"Authorization": f"Bearer {token}"})
            assert resp_ok.status_code == status.HTTP_200_OK

            # Wait for expiry
            time.sleep(expire_sec + 1)

            resp_expired = c.get("/protected", headers={"Authorization": f"Bearer {token}"})
            assert resp_expired.status_code == status.HTTP_401_UNAUTHORIZED
