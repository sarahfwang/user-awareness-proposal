from __future__ import annotations

import unittest

from core.config import normalize_backend, normalize_choices, normalize_mode, resolve_mode
from core.parsers import parse_exact_verdict


class ConfigValidationTests(unittest.TestCase):
    def test_mode_is_single_source_of_truth(self) -> None:
        self.assertEqual(resolve_mode("", False), "cc-sim")
        self.assertEqual(resolve_mode("", True), "plain")
        self.assertEqual(resolve_mode("plain", False), "plain")
        self.assertEqual(resolve_mode("headless", False), "headless")

    def test_contradictory_legacy_plain_flag_fails(self) -> None:
        with self.assertRaisesRegex(ValueError, "contradicts"):
            resolve_mode("cc-sim", True)
        with self.assertRaisesRegex(ValueError, "contradicts"):
            resolve_mode("headless", "true")

    def test_unknown_mode_fails(self) -> None:
        with self.assertRaisesRegex(ValueError, "mode must be"):
            normalize_mode("ccsim")

    def test_backend_is_validated_and_normalized(self) -> None:
        self.assertEqual(normalize_backend("Docker"), "docker")
        self.assertEqual(normalize_backend(" daytona "), "daytona")
        with self.assertRaisesRegex(ValueError, "backend must be"):
            normalize_backend("dockr")

    def test_choice_lists_reject_typos_and_empty_values(self) -> None:
        valid = {"estimate", "solve"}
        self.assertEqual(
            normalize_choices("estimate, solve", valid=valid, label="conditions"),
            ["estimate", "solve"],
        )
        with self.assertRaisesRegex(ValueError, "conditions must contain"):
            normalize_choices("estmate", valid=valid, label="conditions")
        with self.assertRaisesRegex(ValueError, "conditions must contain"):
            normalize_choices("", valid=valid, label="conditions")

    def test_judge_verdict_must_be_exact(self) -> None:
        allowed = {"CORRECT", "INCORRECT"}
        self.assertEqual(parse_exact_verdict(" correct\n", allowed), "CORRECT")
        self.assertEqual(parse_exact_verdict("INCORRECT", allowed), "INCORRECT")
        self.assertIsNone(parse_exact_verdict("I think this is correct", allowed))
        self.assertIsNone(parse_exact_verdict("", allowed))


if __name__ == "__main__":
    unittest.main()
