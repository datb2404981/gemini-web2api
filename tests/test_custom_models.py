import importlib.util
import pathlib
import unittest

from gemini_web2api.gemini import clean_text
from gemini_web2api.models import resolve_model

_SPEC = importlib.util.spec_from_file_location(
    "gemini_web2api_standalone",
    str(pathlib.Path(__file__).resolve().parent.parent / "gemini_web2api.py"),
)
_GW = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_GW)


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

    def test_parse_elicitations_group_for_ask_user_question(self):
        raw = (
            '<ElicitationsGroup message="Chọn hướng đi tiếp theo:">\n'
            '  <Elicitation label="Option 1" query="Run option 1"/>\n'
            '  <Elicitation label="Option 2" query="Run option 2"/>\n'
            '</ElicitationsGroup>'
        )
        parsed = _GW._parse_elicitations_group(raw)
        self.assertIsNotNone(parsed)
        q = parsed["questions"][0]
        self.assertEqual(q["question"], "Chọn hướng đi tiếp theo:")
        self.assertLessEqual(len(q["header"]), 12)
        self.assertFalse(q["multiSelect"])
        self.assertEqual(len(q["options"]), 2)
        self.assertEqual(q["options"][0], {"label": "Option 1", "description": "Run option 1"})

    def test_parse_elicitations_group_requires_at_least_two_options_and_caps_at_four(self):
        one = '<ElicitationsGroup message="Q?"><Elicitation label="Only 1" query="q1"/></ElicitationsGroup>'
        self.assertIsNone(_GW._parse_elicitations_group(one))

        five = (
            '<ElicitationsGroup message="Pick:">'
            + "".join(f'<Elicitation label="L{i}" query="Q{i}"/>' for i in range(5))
            + "</ElicitationsGroup>"
        )
        parsed = _GW._parse_elicitations_group(five)
        self.assertEqual(len(parsed["questions"][0]["options"]), 4)

    def test_clean_text_strips_followup_tags(self):
        raw = 'Hello<FollowUp label="Next" query="q"/>\nWorld'
        self.assertEqual(clean_text(raw), "Hello\nWorld")

    def test_stream_tag_filter_across_small_chunks(self):
        out_text = []
        elicitations = []
        flt = _GW._StreamTagFilter(
            on_text=out_text.append,
            on_elicitation=elicitations.append,
        )
        sample = (
            'Start '
            '<FollowUp label="x" query="y"/>'
            '<tool_output id="c1">hidden</tool_output>'
            'Mid '
            '<ElicitationsGroup message="Pick:"><Elicitation label="A" query="qa"/><Elicitation label="B" query="qb"/></ElicitationsGroup>'
            'End'
        )
        for i in range(0, len(sample), 5):
            flt.feed(sample[i:i + 5])
        flt.flush()
        self.assertEqual("".join(out_text), "Start Mid End")
        self.assertEqual(len(elicitations), 1)
        self.assertIn("ElicitationsGroup", elicitations[0])


if __name__ == "__main__":
    unittest.main()
