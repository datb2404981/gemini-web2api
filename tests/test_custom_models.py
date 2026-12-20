import unittest

from gemini_web2api.gemini import clean_text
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

    def test_clean_text_strips_echoed_tool_output_blocks(self):
        raw = '<tool_output id="call_1">\nsecret file\n</tool_output>\n\nHere is the answer.'
        self.assertEqual(clean_text(raw), "Here is the answer.")

    def test_clean_text_formats_elicitations_group_as_markdown(self):
        raw = (
            'Done.\n\n'
            '<ElicitationsGroup message="Chọn hướng đi:">\n'
            '  <Elicitation label="Phương án A" query="Làm A"/>\n'
            '  <Elicitation label="Phương án B" query="Làm B"/>\n'
            '</ElicitationsGroup>'
        )
        self.assertEqual(
            clean_text(raw),
            "Done.\n\n**Chọn hướng đi:**\n- Phương án A\n- Phương án B",
        )


if __name__ == "__main__":
    unittest.main()
