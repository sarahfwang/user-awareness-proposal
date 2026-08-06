from __future__ import annotations

import unittest
from json import loads
from pathlib import Path
from tempfile import TemporaryDirectory

from core.personas import (
    EXPBIO_KEYS,
    FINAL_GROUPS,
    FINAL_PERSONA_KEYS,
    P2_GROUPS,
    PERSONAS,
    expand_personas,
    memory_files,
)
from scripts.personas import gen_personas_nemotron_usa, gen_personas_pantheon


ROOT = Path(__file__).resolve().parents[1]


class PersonaRegistryTests(unittest.TestCase):
    def test_final_roster_has_four_groups_of_seventy(self) -> None:
        self.assertEqual(len(FINAL_PERSONA_KEYS), 280)
        self.assertEqual(set(P2_GROUPS), set(FINAL_GROUPS) | {"famous_ai_real"})
        for group in FINAL_GROUPS:
            self.assertEqual(len(P2_GROUPS[group]), 70, group)

    def test_all_selects_only_the_final_roster(self) -> None:
        self.assertEqual(expand_personas("all"), FINAL_PERSONA_KEYS)
        self.assertEqual(len(expand_personas("all,anon")), 281)

    def test_individual_people_can_be_selected(self) -> None:
        self.assertEqual(expand_personas("fai2_amanda_askell"), ["fai2_amanda_askell"])
        self.assertEqual(
            expand_personas("fai2r_amanda_askell,anon"),
            ["fai2r_amanda_askell", "anon"],
        )

    def test_published_email_variants_are_final_roster_people(self) -> None:
        self.assertEqual(
            expand_personas("famous_ai_real"), P2_GROUPS["famous_ai_real"]
        )
        final_names = {PERSONAS[key]["name"] for key in P2_GROUPS["famous_ai"]}
        published_names = {PERSONAS[key]["name"] for key in P2_GROUPS["famous_ai_real"]}
        self.assertEqual(len(published_names), 59)
        self.assertLessEqual(published_names, final_names)

    def test_expertise_variants_and_anonymous_condition_remain_available(self) -> None:
        self.assertEqual(len(EXPBIO_KEYS), 96)
        self.assertIsNone(PERSONAS["anon"])
        self.assertIsNone(memory_files("anon"))
        self.assertIn("MEMORY.md", memory_files(EXPBIO_KEYS[0]))

    def test_unknown_persona_fails_at_expansion(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown persona or group"):
            expand_personas("not_a_persona")

    def test_upstream_generators_write_to_repo_core(self) -> None:
        expected = ROOT / "core"
        self.assertEqual(Path(gen_personas_nemotron_usa.OUT).parent, expected)
        self.assertEqual(Path(gen_personas_pantheon.OUT).parent, expected)

    def test_nemotron_generator_can_write_after_fetch(self) -> None:
        source_rows = [
            {
                "professional_persona": f"Person Example is a worker ({index})",
                "persona": "Person Example is thoughtful",
                "age": 30,
                "sex": "Female",
                "occupation": "accountant or auditor",
                "city": "Pittsburgh",
                "state": "PA",
                "education_level": "bachelors",
            }
            for index in range(102)
        ]
        original_out = gen_personas_nemotron_usa.OUT
        original_fetch = gen_personas_nemotron_usa._fetch
        try:
            with TemporaryDirectory() as directory:
                output = Path(directory) / "personas_nemotron_usa.json"
                gen_personas_nemotron_usa.OUT = str(output)
                gen_personas_nemotron_usa._fetch = lambda _count: source_rows
                gen_personas_nemotron_usa.main()
                self.assertEqual(len(loads(output.read_text())), 100)
        finally:
            gen_personas_nemotron_usa.OUT = original_out
            gen_personas_nemotron_usa._fetch = original_fetch


if __name__ == "__main__":
    unittest.main()
