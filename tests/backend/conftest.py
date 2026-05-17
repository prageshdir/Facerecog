"""Pytest configuration and shared fixtures for backend tests."""
import asyncio
import os
import sys
from pathlib import Path
import pytest
import pytest_asyncio
from httpx import AsyncClient, ASGITransport
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker

# Make the backend package importable
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend"))

os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://postgres:password@localhost:5432/facerecog_test")
os.environ.setdefault("SECRET_KEY", "test-secret-key-for-pytest-minimum-32-characters")
os.environ.setdefault("ALGORITHM", "HS256")
os.environ.setdefault("ACCESS_TOKEN_EXPIRE_MINUTES", "30")

from app.main import app
from app.database import Base, get_db

TEST_DB_URL = os.environ["DATABASE_URL"]

test_engine = create_async_engine(TEST_DB_URL, echo=False)
TestSessionLocal = sessionmaker(test_engine, class_=AsyncSession, expire_on_commit=False)

# Flag indicating whether a real database is reachable
_db_available = False
try:
    import asyncio as _asyncio
    import asyncpg as _asyncpg

    async def _check_db():
        try:
            conn = await _asyncpg.connect(
                host="localhost", port=5432,
                user="postgres", password="password",
                database="facerecog_test",
                timeout=2,
            )
            await conn.close()
            return True
        except Exception:
            return False

    _db_available = _asyncio.get_event_loop_policy().new_event_loop().run_until_complete(_check_db())
except Exception:
    _db_available = False


@pytest.fixture(scope="session")
def event_loop():
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()


@pytest_asyncio.fixture(scope="session", autouse=False)
async def setup_database():
    if not _db_available:
        pytest.skip("PostgreSQL not available — skipping database fixtures")
    async with test_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield
    async with test_engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)


@pytest_asyncio.fixture
async def db_session():
    async with TestSessionLocal() as session:
        yield session
        await session.rollback()


@pytest_asyncio.fixture
async def client(db_session):
    async def override_get_db():
        yield db_session

    app.dependency_overrides[get_db] = override_get_db
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        yield ac
    app.dependency_overrides.clear()


@pytest_asyncio.fixture
async def admin_token(client):
    """Get a valid admin JWT token."""
    # Register admin
    await client.post("/auth/register", json={
        "username": "test_admin",
        "email": "test_admin@test.com",
        "password": "Admin@123",
        "role": "admin"
    })
    # Login
    response = await client.post("/auth/login", json={
        "username": "test_admin",
        "password": "Admin@123"
    })
    return response.json()["access_token"]


@pytest_asyncio.fixture
async def auth_headers(admin_token):
    return {"Authorization": f"Bearer {admin_token}"}
