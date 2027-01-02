import importlib.util
import json
import os
import pathlib
import tempfile
import unittest

_SPEC = importlib.util.spec_from_file_location(
    "gemini_web2api_perf_test",
    str(pathlib.Path(__file__).resolve().parent.parent / "gemini_web2api.py"),
)
gw = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(gw)


class TestPerfAndReliability(unittest.TestCase):
    def test_load_cookie_mtime_cache_and_auth_override(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            json.dump({
                "cookie": "SID=abc; SAPISID=xyz",
                "sapisid": "xyz",
                "xsrf_token": "fresh_xsrf_123",
                "gemini_bl": "boq_gemini-web-uiserver_20270101.01_p0",
            }, tf)
            path = tf.name
        old_cfg = dict(gw.CONFIG)
        try:
            gw.CONFIG["cookie_file"] = path
            gw.CONFIG["auto_rotate_cookies"] = False
            gw._COOKIE_FILE_CACHE["key"] = None
            c1, s1 = gw.load_cookie()
            self.assertEqual(c1, "SID=abc; SAPISID=xyz")
            self.assertEqual(s1, "xyz")
            self.assertEqual(gw.CONFIG["xsrf_token"], "fresh_xsrf_123")
            self.assertEqual(gw.CONFIG["gemini_bl"], "boq_gemini-web-uiserver_20270101.01_p0")
            c2, s2 = gw.load_cookie()
            self.assertEqual((c2, s2), (c1, s1))
        finally:
            gw.CONFIG.clear()
            gw.CONFIG.update(old_cfg)
            os.unlink(path)

    def test_tool_serialize_cache_returns_consistent_tuple(self):
        gw._TOOL_SERIALIZE_CACHE.clear()
        tools = [{"type": "function", "function": {"name": "gdrive_read", "description": "Read", "parameters": {"type": "object", "properties": {"sheet_id": {"type": "string"}}}}}]
        r1 = gw._prepare_tools_prompt(tools)
        r2 = gw._prepare_tools_prompt(tools)
        self.assertIs(r1, r2)
        self.assertIn("mcp_tool_0", r1[2])

    def test_compact_oversized_prompt_trims_old_tool_outputs(self):
        parts = [f'<tool_output id="t{i}">\n' + ("x" * 2000) + "\n</tool_output>" for i in range(12)]
        compacted = gw._compact_oversized_prompt(parts, budget=18000)
        self.assertLessEqual(sum(len(p) for p in compacted), 18000)
        self.assertIn("...[truncated ", compacted[0])
        self.assertEqual(compacted[-1], parts[-1])

    def test_bl_regex_matches_both_prefixes(self):
        self.assertIsNotNone(gw._BL_RE.search("boq_gemini-web-uiserver_20261218.13_p0"))
        self.assertIsNotNone(gw._BL_RE.search("boq_assistant-bard-web-server_20260716.08_p0"))

    def test_is_transient_gemini_error_matches_all_variants(self):
        for msg in (
            "I seem to be encountering an error. Can I try something else for you?",
            "I'm having a hard time fulfilling your request. Can I help you with something else instead?",
            "I encountered an error doing what you asked. Could you try again?",
            "Something went wrong. Please try again.",
        ):
            self.assertTrue(gw._is_transient_gemini_error(msg), msg)
        self.assertFalse(gw._is_transient_gemini_error("Here is how to fix the error in your code and try again later."))


if __name__ == "__main__":
    unittest.main()
