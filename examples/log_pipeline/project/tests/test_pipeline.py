import json
import unittest

from eventstats import summarize


class PipelineTests(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(summarize([]), [])

    def test_group_and_user_order(self):
        events = [
            {"kind": "b", "user": "u2", "amount": 4},
            {"kind": "a", "user": "u1", "amount": 7},
            {"kind": "b", "user": "u3", "amount": -2},
            {"kind": "b", "user": "u2", "amount": 1},
        ]
        lines = [json.dumps(event) for event in events]
        before = list(lines)
        self.assertEqual(summarize(lines), [
            {"kind": "b", "count": 3, "amount": 3, "users": ["u2", "u3"]},
            {"kind": "a", "count": 1, "amount": 7, "users": ["u1"]},
        ])
        self.assertEqual(lines, before)

    def test_invalid_json(self):
        with self.assertRaises(json.JSONDecodeError):
            summarize(["not-json"])

    def test_missing_key(self):
        with self.assertRaises(KeyError):
            summarize(['{"kind":"a"}'])
