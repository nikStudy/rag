import json
import unittest
from pathlib import Path


NOTEBOOK_DIR = Path(__file__).resolve().parents[1] / "notebooks"


class NotebookCurriculumTests(unittest.TestCase):
    def test_each_lesson_has_multiple_executable_cells(self):
        notebooks = sorted(NOTEBOOK_DIR.glob("*.ipynb"))

        self.assertEqual(len(notebooks), 12)
        for path in notebooks:
            with self.subTest(notebook=path.name):
                notebook = json.loads(path.read_text(encoding="utf-8"))
                code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
                self.assertGreaterEqual(len(code_cells), 8)
                for cell in code_cells:
                    compile("".join(cell["source"]), f"{path.name}:cell", "exec")

    def test_provider_adapters_are_represented_in_each_lesson(self):
        notebooks = sorted(NOTEBOOK_DIR.glob("*.ipynb"))
        for path in notebooks:
            with self.subTest(notebook=path.name):
                notebook = json.loads(path.read_text(encoding="utf-8"))
                source = "\n".join(
                    "".join(cell.get("source", []))
                    for cell in notebook["cells"]
                    if cell["cell_type"] == "code"
                )
                self.assertIn("groq_chat", source)
                self.assertIn("tavily_search", source)
                self.assertIn("langsmith_tracing_enabled", source)

    def test_notebooks_follow_project_progression(self):
        for path in sorted(NOTEBOOK_DIR.glob("*.ipynb")):
            with self.subTest(notebook=path.name):
                notebook = json.loads(path.read_text(encoding="utf-8"))
                markdown = "\n".join(
                    "".join(cell.get("source", []))
                    for cell in notebook["cells"]
                    if cell["cell_type"] == "markdown"
                )
                self.assertIn("Project", markdown)
                self.assertIn("handoff", markdown.lower())


if __name__ == "__main__":
    unittest.main()
