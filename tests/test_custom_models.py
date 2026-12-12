import unittest

from gemini_web2api.models import resolve_model


class CustomModelAndEffortTests(unittest.TestCase):
    def test_gemini_4_aliases_resolve_to_expected_modes(self):
        name, mode_id, think, err, _ = resolve_model("gemini-4-hydrogen")
        self.assertIsNone(err)
        self.assertEqual(name, "gemini-4-hydrogen")
        self.assertEqual(mode_id, 3)

        name, mode_id, think, err, _ = resolve_model("gemini-4-neon")
        self.assertIsNone(err)
        self.assertEqual(name, "gemini-4-neon")
        self.assertEqual(mode_id, 1)

    def test_reasoning_effort_mapping(self):
        expected = {
            "none": 4,
            "minimal": 4,
            "low": 3,
            "medium": 2,
            "high": 1,
            "xhigh": 0,
            "max": 0,
        }
        for effort, expected_think in expected.items():
            _, _, think, err, _ = resolve_model("gemini-4-hydrogen", reasoning_effort=effort)
            self.assertIsNone(err)
            self.assertEqual(think, expected_think)

    def test_explicit_think_suffix_overrides_reasoning_effort(self):
        _, _, think, err, _ = resolve_model("gemini-4-hydrogen@think=2", reasoning_effort="xhigh")
        self.assertIsNone(err)
        self.assertEqual(think, 2)


if __name__ == "__main__":
    unittest.main()
