import json
import re
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class PaperPipelineTests(unittest.TestCase):
    def test_all_svg_files_are_well_formed(self):
        svgs = sorted((ROOT / "paper" / "figures").glob("*.svg"))
        self.assertGreaterEqual(len(svgs), 6)
        for path in svgs:
            ET.fromstring(path.read_text(encoding="utf-8"))

    def test_all_figure_tex_balances_braces_and_environments(self):
        for path in sorted((ROOT / "paper" / "figures").glob("*.tex")):
            text = path.read_text(encoding="utf-8")
            depth = 0
            for char in text:
                if char == "{":
                    depth += 1
                elif char == "}":
                    depth -= 1
                self.assertGreaterEqual(depth, 0, path)
            self.assertEqual(depth, 0, path)
            self.assertEqual(text.count(r"\begin{"), text.count(r"\end{"), path)

    def test_macro_resolution_and_manifest(self):
        main = (ROOT / "paper" / "main.tex").read_text(encoding="utf-8")
        macros = (ROOT / "paper" / "macros.tex").read_text(encoding="utf-8")
        refs = set(re.findall(r"\\([A-Za-z][A-Za-z0-9]*)", main))
        defs = set(re.findall(r"\\newcommand\{\\([A-Za-z][A-Za-z0-9]*)\}", macros))
        ignored = {"begin", "end", "documentclass", "usepackage", "input", "bibliography",
                   "textsc", "emph", "operatorname", "caption", "section", "appendix",
                   "title", "author", "maketitle", "beta", "pgfplotsset"}
        undefined = sorted(refs - defs - ignored)
        self.assertEqual([], undefined)
        manifest = json.loads((ROOT / "paper" / "paper_metrics_manifest.json").read_text(encoding="utf-8"))
        self.assertGreater(len(manifest), 20)

    def test_explorer_embeds_both_datasets(self):
        html = (ROOT / "results" / "explorer.html").read_text(encoding="utf-8")
        self.assertIn('"dataset":"HotpotQA"', html)
        self.assertIn('"dataset":"2Wiki"', html)
        self.assertIn("Bipartite", html)


if __name__ == "__main__":
    unittest.main()
