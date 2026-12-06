"""Exercise the original local review-link routes on the synthetic publication corpus."""
from argparse import Namespace
from http.client import HTTPConnection
import json
from threading import Thread
import unittest

from demo import DEFAULT_QUESTION, ROOT
from serve_course_agent_release_v7 import LocalAgent, Server


class LocalWebTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        args = Namespace(data=ROOT / "examples/reviews.json", encoder=None, reranker=None,
                         strategy="fixed_fusion", expand=False, generate=False)
        cls.agent = LocalAgent(args)
        cls.server = Server(0, cls.agent)
        cls.thread = Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.thread.join()
        cls.server.server_close()
        cls.agent.close()

    def request(self, method, path, body=None):
        connection = HTTPConnection("127.0.0.1", self.server.server_port, timeout=3)
        try:
            connection.request(method, path, body=body, headers={"Content-Type": "application/json"})
            response = connection.getresponse()
            return response.status, response.read().decode("utf-8")
        finally:
            connection.close()

    def test_evidence_opens_exact_highlight_and_rejects_invalid_range(self):
        status, payload = self.request("POST", "/api/ask", json.dumps({"question": DEFAULT_QUESTION}))
        self.assertEqual(status, 200)
        result = json.loads(payload)["result"]
        row = result["evidence"][0]
        self.assertEqual(result["action"], "evidence_ready")
        self.assertNotIn("choice_details", result)
        path = f"/review/{row['review_id']}?start={row['start']}&end={row['end']}"
        status, html = self.request("GET", path)
        self.assertEqual(status, 200)
        self.assertIn(f"<mark>{row['excerpt']}</mark>", html)
        self.assertEqual(self.request("GET", "/review/1?start=10&end=9")[0], 404)

    def test_ambiguous_course_offers_both_instructors(self):
        _, payload = self.request("POST", "/api/ask", json.dumps({"question": "《回声设计实验》的作业要求是什么？"}))
        result = json.loads(payload)["result"]
        self.assertEqual(result["action"], "clarify")
        self.assertEqual({r["teacher_group"] for r in result["choice_details"]}, {"示例甲", "示例乙"})
