import importlib.util
import pathlib
import unittest

_SPEC = importlib.util.spec_from_file_location(
    "gemini_web2api_standalone_thinking_test",
    str(pathlib.Path(__file__).resolve().parent.parent / "gemini_web2api.py"),
)
gw = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(gw)


class TestStreamDeltaDedup(unittest.TestCase):
    def test_first_chunk_emits_full_text(self):
        delta, prev = gw._compute_stream_delta("", "Hello")
        self.assertEqual(delta, "Hello")
        self.assertEqual(prev, "Hello")

    def test_prefix_extension_emits_only_suffix(self):
        delta, prev = gw._compute_stream_delta("Hello", "Hello world")
        self.assertEqual(delta, " world")
        self.assertEqual(prev, "Hello world")

    def test_duplicate_or_shorter_prefix_emits_nothing(self):
        delta, prev = gw._compute_stream_delta("Hello world", "Hello")
        self.assertEqual(delta, "")
        self.assertEqual(prev, "Hello world")

    def test_non_prefix_replacement_does_not_splice_duplicates(self):
        first = "Draft one reasoning."
        second = "PR #7 looks clean overall with minor notes."
        delta, prev = gw._compute_stream_delta(first, second)
        self.assertEqual(delta, "")
        self.assertEqual(prev, first)

    def test_extract_non_prefix_continuation_uses_tail_anchor(self):
        prev = "Dùng Hello Interview AI Coding là cách rất tốt để luyện kỹ năng debugging."
        rewritten = (
            "**Dùng Hello Interview AI Coding** là cách rất tốt để luyện kỹ năng debugging. "
            "Bước 1: chọn một bài ngắn. Bước 2: tự tái hiện bug trước."
        )
        cont, is_full = gw._extract_non_prefix_continuation(prev, rewritten)
        self.assertFalse(is_full)
        self.assertEqual(cont, " Bước 1: chọn một bài ngắn. Bước 2: tự tái hiện bug trước.")

    def test_extract_non_prefix_continuation_emits_full_when_much_longer(self):
        prev = "Dùng Hello Interview AI Coding để luyện."
        rewritten = "Hướng dẫn chi tiết hoàn toàn mới: " + ("chi tiết " * 30)
        cont, is_full = gw._extract_non_prefix_continuation(prev, rewritten)
        self.assertTrue(is_full)
        self.assertEqual(cont, rewritten)

    def test_extract_non_prefix_continuation_ignores_small_rephrase(self):
        prev = "A" * 100
        rewritten = "B" * 110
        cont, is_full = gw._extract_non_prefix_continuation(prev, rewritten)
        self.assertFalse(is_full)
        self.assertEqual(cont, "")

    def test_extract_non_prefix_continuation_no_duplicate_on_broken_url(self):
        prev = (
            "Có, nhưng không có nền tảng nào đóng gói sẵn 100%.\n"
            "IDE / review workflow ([Cursor](https://leaddev.com/ai), [CodeRabbit](https://dev.to/del"
        )
        rewritten = (
            "Có, nhưng không có nền tảng nào đóng gói sẵn 100%.\n"
            "IDE / review workflow ([Cursor](https://leaddev.com/ai), [CodeRabbit](https://dev.to/del_rosario/top-10))\n"
            "Debugging, Delivery\n"
            "Phần tiếp theo của câu trả lời."
        )
        cont, is_full = gw._extract_non_prefix_continuation(prev, rewritten)
        self.assertFalse(is_full)
        self.assertNotIn("Có, nhưng không có nền tảng nào", cont)
        self.assertIn("Debugging, Delivery", cont)
        self.assertIn("Phần tiếp theo của câu trả lời.", cont)

    def test_extract_non_prefix_continuation_blocks_full_rewrite_on_common_prefix(self):
        prev = "Mở bài dài hơn 40 ký tự để kiểm tra common prefix guard khi bị rewrite.\nDòng giữa cũ."
        rewritten = (
            "Mở bài dài hơn 40 ký tự để kiểm tra common prefix guard khi bị rewrite.\n"
            "Dòng giữa đã được Gemini chỉnh sửa khác hẳn.\n"
            + ("Đoạn kết mới rất dài để vượt qua ngưỡng 1.25x. " * 4)
        )
        cont, is_full = gw._extract_non_prefix_continuation(prev, rewritten)
        self.assertFalse(is_full)
        self.assertNotIn("Mở bài dài hơn 40 ký tự", cont)
        self.assertIn("Đoạn kết mới rất dài", cont)


class TestThinkingSplitting(unittest.TestCase):
    def test_split_thinking_blocks_non_streaming(self):
        raw = "<think>Check diff carefully.</think>\n\nPR #7 looks good."
        thinking, visible = gw.split_thinking_blocks(raw)
        self.assertEqual(thinking, "Check diff carefully.")
        self.assertEqual(visible, "PR #7 looks good.")

    def test_split_thought_blocks_multiple(self):
        raw = "<thought>Step 1</thought>\n<think>Step 2</think>\nFinal answer"
        thinking, visible = gw.split_thinking_blocks(raw)
        self.assertEqual(thinking, "Step 1\n\nStep 2")
        self.assertEqual(visible, "Final answer")

    def test_stream_tag_filter_separates_thinking_across_chunks(self):
        thoughts = []
        texts = []
        f = gw._StreamTagFilter(on_text=texts.append, on_thinking=thoughts.append)
        for chunk in ["<thi", "nk>Plan: ", "review diff</th", "ink>\n\nFinal ", "reply"]:
            f.feed(chunk)
        f.flush()
        self.assertEqual("".join(thoughts), "Plan: review diff")
        self.assertEqual("".join(texts), "Final reply")

    def test_stream_tag_filter_preserves_tags_when_no_thinking_callback(self):
        texts = []
        f = gw._StreamTagFilter(on_text=texts.append)
        f.feed("<think>Plan</think>Done")
        f.flush()
        self.assertEqual("".join(texts), "<think>Plan</think>Done")


if __name__ == "__main__":
    unittest.main()
