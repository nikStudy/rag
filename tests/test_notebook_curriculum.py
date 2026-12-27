import contextlib
import io
import json
import unittest
from unittest.mock import patch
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

    def test_each_notebook_has_substantial_project_stages(self):
        for path in sorted(NOTEBOOK_DIR.glob("*.ipynb")):
            with self.subTest(notebook=path.name):
                notebook = json.loads(path.read_text(encoding="utf-8"))
                code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
                code_lines = sum(len("".join(cell["source"]).splitlines()) for cell in code_cells)
                headings = [
                    "".join(cell["source"]).splitlines()[0]
                    for cell in notebook["cells"]
                    if cell["cell_type"] == "markdown"
                    and "".join(cell["source"]).startswith("## ")
                ]
                self.assertGreaterEqual(code_lines, 120)
                self.assertGreaterEqual(len(headings), 12)
                self.assertTrue(any(any(term in heading.lower()
                                        for term in ("test", "validat", "gate", "evaluat", "compare"))
                                    for heading in headings))

    @unittest.skipUnless(
        (Path(__file__).resolve().parents[2] / "rag-datasets").exists(),
        "companion synthetic dataset is not checked out beside this repository",
    )
    def test_notebook_code_executes_in_order_without_hosted_calls(self):
        for path in sorted(NOTEBOOK_DIR.glob("*.ipynb")):
            with self.subTest(notebook=path.name):
                notebook = json.loads(path.read_text(encoding="utf-8"))
                scope = {"__name__": "__main__"}
                with patch.dict("os.environ", {"RUN_HOSTED_CALLS": "false"}):
                    for index, cell in enumerate(notebook["cells"]):
                        if cell["cell_type"] != "code":
                            continue
                        source = "".join(cell["source"])
                        with contextlib.redirect_stdout(io.StringIO()):
                            exec(compile(source, f"{path.name}:cell-{index}", "exec"), scope)


if __name__ == "__main__":
    unittest.main()
