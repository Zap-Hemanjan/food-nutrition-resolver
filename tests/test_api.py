from fastapi.testclient import TestClient

from nutrition_resolver.api import app
from nutrition_resolver.resolver import Resolver

from .conftest import FakeDecomposer


def make_client(usda, local_db):
    app.state.resolver = Resolver(usda=usda, local_db=local_db, decomposer=FakeDecomposer())
    return TestClient(app)


def test_health(usda, local_db):
    with make_client(usda, local_db) as c:
        body = c.get("/health").json()
    assert body["status"] == "ok"
    assert body["sources"]["local_chain_db"] == 3


def test_post_resolve(usda, local_db):
    with make_client(usda, local_db) as c:
        r = c.post("/v1/resolve", json={"query": "double stack burger", "restaurant": "Testburger Co"})
    assert r.status_code == 200
    assert r.json()["tier"] == "chain_local"


def test_get_resolve_and_404(usda, local_db):
    with make_client(usda, local_db) as c:
        ok = c.get("/v1/resolve", params={"q": "pizza slice cheese"})
        app.state.resolver = Resolver(usda=usda)
        missing = c.get("/v1/resolve", params={"q": "unobtainium sauce"})
    assert ok.json()["tier"] == "generic"
    assert missing.status_code == 404


def test_validation(usda, local_db):
    with make_client(usda, local_db) as c:
        assert c.post("/v1/resolve", json={"query": ""}).status_code == 422
        assert c.post("/v1/resolve", json={"query": "x", "quantity": 0}).status_code == 422
