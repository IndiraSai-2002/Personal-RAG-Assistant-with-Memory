import tempfile
import unittest
from pathlib import Path

from rag import find_document_paths, trim_chat_history


class FindDocumentPathsTests(unittest.TestCase):
    def test_returns_supported_files_recursively_in_stable_order(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            (root / "z.TXT").write_text("text", encoding="utf-8")
            (root / "a.md").write_text("notes", encoding="utf-8")
            (root / "nested").mkdir()
            (root / "nested" / "guide.pdf").write_bytes(b"pdf")
            (root / "image.png").write_bytes(b"image")

            paths = find_document_paths(root)

            self.assertEqual(
                [path.relative_to(root).as_posix() for path in paths],
                ["a.md", "nested/guide.pdf", "z.TXT"],
            )


class TrimChatHistoryTests(unittest.TestCase):
    def test_keeps_only_the_requested_number_of_recent_exchanges(self) -> None:
        history = list(range(30))

        self.assertEqual(trim_chat_history(history, 10), list(range(10, 30)))

    def test_rejects_a_non_positive_exchange_window(self) -> None:
        with self.assertRaises(ValueError):
            trim_chat_history([], 0)


if __name__ == "__main__":
    unittest.main()
