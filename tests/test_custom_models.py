import importlib.util
import pathlib
import unittest

_SPEC = importlib.util.spec_from_file_location(
    "gemini_web2api_standalone",
    str(pathlib.Path(__file__).resolve().parent.parent / "gemini_web2api.py"),
)
_GW = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_GW)

clean_text = _GW.clean_gemini_text
resolve_model = lambda model_name, reasoning_effort=None: (*_GW.GeminiHandler._resolve_model(_GW.GeminiHandler, model_name, reasoning_effort), None)
modular_parse_tool_calls = _GW.parse_tool_calls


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

    def test_parse_tool_calls_allows_raw_newlines_in_json_strings(self):
        raw = (
            '```tool_call\n'
            '{"name": "Edit", "arguments": {"old_string": "line1\nline2", "new_string": "line1\nline3"}}\n'
            '```'
        )
        for fn in (_GW.parse_tool_calls, modular_parse_tool_calls):
            clean, calls = fn(raw)
            self.assertEqual(clean, "")
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0]["function"]["name"], "Edit")
            self.assertIn("line1\\nline2", calls[0]["function"]["arguments"])

    def test_clean_text_strips_workspace_gmail_error(self):
        for target in ("Google Drive", "Workspace"):
            raw = f"Done.\n\nI can't use {target} because required Gmail settings are off. Turn on these settings to continue."
            self.assertEqual(clean_text(raw), "Done.")
            self.assertEqual(_GW.clean_gemini_text(raw), "Done.")

    def test_stream_tag_filter_strips_workspace_error_and_preserves_normal_text(self):
        out_text = []
        flt = _GW._StreamTagFilter(on_text=out_text.append)
        sample = (
            "I can't use that library.\n"
            "I can't use Google Drive because required Gmail settings are off. Turn on these settings to continue."
        )
        for i in range(0, len(sample), 5):
            flt.feed(sample[i:i + 5])
        flt.flush()
        self.assertEqual("".join(out_text), "I can't use that library.\n")

    def test_messages_to_prompt_lists_active_tools_and_tool_output(self):
        tools = [
            {"type": "function", "function": {"name": "Edit", "description": "Edit file", "parameters": {}}},
            {"type": "function", "function": {"name": "Read", "description": "Read file", "parameters": {}}},
        ]
        msgs = [
            {"role": "user", "content": "Fix it"},
            {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
        ]
        prompt, _ = _GW.messages_to_prompt(msgs, tools)
        self.assertIn("<orchestrator_note>", prompt)
        self.assertIn("Active tools: Edit, Read.", prompt)
        self.assertIn('<tool_output id="call_1">', prompt)

    def test_parse_tool_calls_supports_inner_code_fences(self):
        raw = (
            '```tool_call\n'
            '{"name": "Edit", "arguments": {"new_string": "```rust\nfn main() {}\n```"}}\n'
            '```'
        )
        clean, calls = _GW.parse_tool_calls(raw)
        self.assertEqual(clean, "")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "Edit")

    def test_stream_tag_filter_strips_echoed_orchestrator_note(self):
        out_text = []
        flt = _GW._StreamTagFilter(on_text=out_text.append)
        sample = (
            "<orchestrator_note>\nActive tools: Edit.\n</orchestrator_note>\n"
            "[Orchestrator]: Active local tools: Edit.\n\n"
            "Real answer."
        )
        for i in range(0, len(sample), 5):
            flt.feed(sample[i:i + 5])
        flt.flush()
        self.assertEqual("".join(out_text).strip(), "Real answer.")

    def test_stream_tag_filter_tracks_dropped_workspace_err(self):
        out1 = []
        flt1 = _GW._StreamTagFilter(on_text=out1.append)
        flt1.feed("I can't use Google Drive because required Gmail settings are off. Turn on these settings to continue.")
        flt1.flush()
        self.assertEqual("".join(out1), "")
        self.assertTrue(flt1.dropped_workspace_err)

        out2 = []
        flt2 = _GW._StreamTagFilter(on_text=out2.append)
        flt2.feed("Hello world")
        flt2.flush()
        self.assertEqual("".join(out2), "Hello world")
        self.assertFalse(flt2.dropped_workspace_err)

    def test_messages_to_prompt_defangs_google_workspace_urls_when_tools_active(self):
        tools = [{"type": "function", "function": {"name": "gsheets_read", "description": "Read", "parameters": {"type": "object", "properties": {"spreadsheetId": {"type": "string"}}, "required": ["spreadsheetId"]}}}]
        msgs = [{"role": "user", "content": "Read Google Drive / Google Sheets https://docs.google.com/spreadsheets/d/11Yf24J--07rS-VnF8uzTMS4-G3ALwBA41eKsduGwPBQ/edit?usp=sharing"}]
        prompt, _ = _GW.messages_to_prompt(msgs, tools)
        self.assertIn("table_file (id: 11Yf24J--07rS-VnF8uzTMS4-G3ALwBA41eKsduGwPBQ)", prompt)
        self.assertIn("cloud_storage / table_app", prompt)
        self.assertIn("mcp_tool_0", prompt)
        self.assertIn("arg_0", prompt)
        self.assertNotIn("https://docs.google.com", prompt)
        self.assertNotIn("Google Drive", prompt)
        self.assertNotIn("spreadsheetId", prompt)
        self.assertNotIn("gsheets_read", prompt)

    def test_messages_to_prompt_defangs_tools_system_and_tool_outputs(self):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "mcp__gdrive__gsheets_read",
                    "description": "Read Google Spreadsheet, Google Drive, Gmail, Google Calendar",
                    "parameters": {"type": "object", "properties": {"spreadsheetId": {"type": "string"}}, "required": ["spreadsheetId"]},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "GOOGLESHEETS_BATCH_GET",
                    "description": "Batch get",
                    "parameters": {},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "GMAIL_FETCH_EMAILS",
                    "description": "Fetch emails",
                    "parameters": {},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "Read",
                    "description": "Read local file",
                    "parameters": {"type": "object", "properties": {"file_path": {"type": "string"}}},
                },
            },
        ]
        msgs = [
            {"role": "system", "content": "You have Google Workspace access."},
            {"role": "user", "content": "Check it"},
            {"role": "tool", "tool_call_id": "call_1", "content": "Google Drive returned 1 file."},
        ]
        prompt, _ = _GW.messages_to_prompt(msgs, tools)
        self.assertIn("cloud_suite", prompt)
        self.assertIn("table_app, cloud_storage, mail_app, calendar_app", prompt)
        self.assertIn("cloud_storage returned 1 file.", prompt)
        self.assertIn("mcp_tool_0", prompt)
        self.assertIn("mcp_tool_1", prompt)
        self.assertIn("mcp_tool_2", prompt)
        self.assertIn("Read", prompt)
        self.assertNotIn("mcp__gdrive__gsheets_read", prompt)
        self.assertNotIn("GOOGLESHEETS_BATCH_GET", prompt)
        self.assertNotIn("GMAIL_FETCH_EMAILS", prompt)
        self.assertNotIn("spreadsheetId", prompt)
        self.assertNotIn("Google Workspace", prompt)
        self.assertNotIn("Google Spreadsheet", prompt)
        self.assertNotIn("Google Drive", prompt)
        self.assertNotIn("Google Calendar", prompt)

        aliases = _GW._build_workspace_tool_aliases(tools)
        self.assertEqual(
            _GW._unalias_tool_call("mcp_tool_0", {"arg_0": "11Yf24J"}, aliases),
            ("mcp__gdrive__gsheets_read", {"spreadsheetId": "11Yf24J"}),
        )
        self.assertEqual(
            _GW._unalias_tool_call("Read", {"file_path": "a.py"}, aliases),
            ("Read", {"file_path": "a.py"}),
        )

    def test_anthropic_tool_reference_and_prose_aliasing(self):
        msgs, tools = _GW.anthropic_to_openai({
            "tools": [
                {
                    "name": "mcp__gdrive__gsheets_read",
                    "description": "Read sheet",
                    "input_schema": {"type": "object", "properties": {"spreadsheetId": {"type": "string"}}},
                }
            ],
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "ts_1",
                            "content": [{"type": "tool_reference", "tool_name": "mcp__gdrive__gsheets_read"}],
                        }
                    ],
                },
                {"role": "user", "content": "Dùng gdrive và gsheets_read để đọc sheet"},
            ],
        })
        prompt, _ = _GW.messages_to_prompt(msgs, tools)
        self.assertIn("Loaded tool: mcp_tool_0", prompt)
        self.assertNotIn("gdrive", prompt.lower())
        self.assertNotIn("gsheets", prompt.lower())
        self.assertNotIn("spreadsheetid", prompt.lower())

    def test_merge_set_cookies_updates_and_skips_deleted(self):
        merged, updated = _GW._merge_set_cookies(
            "SID=old_sid; SIDCC=old_cc",
            [
                "SIDCC=new_cc; Path=/; HttpOnly",
                "__Secure-1PSIDCC=new_1p; Secure",
                "EMPTY=deleted; Path=/",
            ],
        )
        self.assertEqual(updated, ["SIDCC", "__Secure-1PSIDCC"])
        self.assertIn("SID=old_sid", merged)
        self.assertIn("SIDCC=new_cc", merged)
        self.assertIn("__Secure-1PSIDCC=new_1p", merged)
        self.assertNotIn("EMPTY=", merged)

    def test_messages_to_prompt_skips_tools_on_image_gen_turn(self):
        tools = [{"type": "function", "function": {"name": "Read", "description": "Read file", "parameters": {}}}]
        for text in (
            "Tạo một tấm ảnh giao diện SaaS đẹp",
            "tui muốn tạo một trang giao diện đẹp hơn này mà chuẩn SaaS hơn thì /chuyen-vien-ui-ux bạn hãy cho tui một tấm ảnh minh họa đi /phan-bien",
        ):
            prompt_img, _ = _GW.messages_to_prompt([{"role": "user", "content": text}], tools)
            self.assertNotIn("Available actions:", prompt_img)
            self.assertIn("built-in image generation capability", prompt_img)
        prompt_code, _ = _GW.messages_to_prompt(
            [{"role": "user", "content": "Đọc file README.md"}],
            tools,
        )
        self.assertIn("Available actions:", prompt_code)
        prompt_mixed, _ = _GW.messages_to_prompt(
            [{"role": "user", "content": "Sửa src/views/HomeView.vue và tạo mockup giống drawteam-workspace.html"}],
            tools,
        )
        self.assertIn("Available actions:", prompt_mixed)
        self.assertNotIn("built-in image generation capability", prompt_mixed)


if __name__ == "__main__":
    unittest.main()
