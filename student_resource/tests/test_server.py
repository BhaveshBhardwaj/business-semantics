import server
from fastapi.testclient import TestClient

client = TestClient(server.app)


def test_pages_and_statistics():
    assert client.get("/").status_code == 200
    assert client.get("/api/status").status_code == 200
    assert client.get("/api/sample_matches").json()["samples"]
    stats = client.get("/api/stats").json()
    assert stats["feature_importances"] and stats["threshold"] == server.threshold
    assert client.get("/api/benchmark_scores").json()["macro_f05"] == stats["macro_f05"]


def test_live_match():
    for example in client.get("/api/examples").json()["examples"][:1]:
        result = client.post("/api/match_live", json=example).json()
        assert result["decision"] == "MATCH"
    different = {"s1_name": "Blue Bakery", "s1_addr": "12 Elm St", "cand_name": "Red Motors", "cand_addr": "9 Oak Ave"}
    assert client.post("/api/match_live", json=different).json()["decision"] == "NON-MATCH"


def test_benchmark_needs_the_dataset(monkeypatch):
    def missing(**_):
        raise FileNotFoundError

    monkeypatch.setattr(server, "run_eval_benchmark", missing)
    assert client.post("/api/run_benchmark", json={}).status_code == 503
