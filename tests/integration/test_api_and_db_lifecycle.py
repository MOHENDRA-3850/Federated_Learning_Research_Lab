"""Integration tests for FastAPI backend, SQLite persistence, reports, and security guards."""

import unittest
from fastapi.testclient import TestClient

from website.backend.app import app


class TestAPIAndDBLifecycle(unittest.TestCase):
    def test_overview_history_pagination_and_reports(self):
        client = TestClient(app)
        ov = client.get("/api/overview")
        self.assertEqual(ov.status_code, 200)
        body = ov.json()
        self.assertEqual(body["registered_algorithms"], 6)
        self.assertEqual(body["implemented_algorithms"], 6)

        hist = client.get("/api/experiments?page=1&page_size=5&sort_by=newest")
        self.assertEqual(hist.status_code, 200)
        self.assertGreaterEqual(hist.json()["total"], 2)

        rep = client.get("/api/experiments/prototype_run/report")
        self.assertEqual(rep.status_code, 200)
        self.assertIn("Held-Out Test Results", rep.json()["markdown"])

    def test_security_guards_and_validation(self):
        client = TestClient(app)
        # Invalid model name rejected by Pydantic
        bad = client.post("/api/simulation/start", json={"model_name": "NonExistentModel"})
        self.assertEqual(bad.status_code, 422)

        # Baseline experiments cannot be deleted even with confirm=true
        prot = client.request("DELETE", "/api/experiments/prototype_run", json={"confirm": True})
        self.assertEqual(prot.status_code, 403)


if __name__ == "__main__":
    unittest.main()
